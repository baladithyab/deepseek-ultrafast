"""Dynamo KV events from the native engine's advertised cache snapshots.

The native engine keeps at most one stored snapshot per cache scope and reports
them, metadata only, through `Engine.cache_snapshot_inventory`. A worker thread
polls that inventory and publishes the difference through vLLM's own
`ZmqEventPublisher`, so the topic, sequence framing and replay buffer are the
ones a stock vLLM worker produces.

Each snapshot is published as its full `block_size` blocks of prompt tokens,
chained from the root. Block IDs are content hashes of (scope, parent ID, block
tokens): the same prefix gets the same IDs on every poll and on every worker,
which Dynamo's lower-tier index needs to share edges between workers. A changed
snapshot removes its old tail leaf-first, then stores the new one; a reset epoch
becomes `AllBlocksCleared`.

The raw scope is published as `cache_salt` (Dynamo hashes the blocks in that
namespace) and is never logged. The one exception is `unsalted_scope`, the
adapter's default scope for requests without a salt: it is published with no
salt, because the router hashes those requests in the salt-less namespace.
"""

from __future__ import annotations

import hashlib
import struct
import threading
import time
from collections.abc import Sequence
from typing import NamedTuple

from vllm.config.kv_events import KVEventsConfig
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    EventPublisherFactory,
    KVCacheEvent,
    KVEventBatch,
)
from vllm.logger import init_logger

from ultrafast_vllm_adapter.errors import NativeProtocolError
from ultrafast_vllm_adapter.native import Engine

logger = init_logger("vllm.ultrafast_adapter")

# The native store is pageable host memory. Dynamo has no pageable host tier;
# `CPU_TIER1` is its host-overlap alias of the pinned tier. Advertising there is
# an opt-in approximation that never presents the blocks as GPU-resident; the
# router must weight this tier down.
MEDIUM = "CPU_TIER1"

DEFAULT_POLL_INTERVAL_S = 0.05

_HASH_PERSON = b"ultrafast-kv-v1"


class ScopedBlockStored(BlockStored, tag="BlockStored"):
    """vLLM's `BlockStored` plus the explicit `cache_salt` key Dynamo reads.

    vLLM carries the salt only inside per-block `extra_keys`; Dynamo's decoder
    computes the block's token hash in the `cache_salt` namespace.
    """

    cache_salt: str | None = None


class _Scope(NamedTuple):
    revision: int
    hashes: list[int]


class SnapshotEventBridge:
    """Publish `Engine.cache_snapshot_inventory` as KV events on a ZMQ socket.

    Construction binds the configured endpoint (data-parallel rank 0) and starts
    the poll thread. A failure of the native call or the publisher stops the
    thread, withdraws what was advertised (`AllBlocksCleared`) and sets `error`;
    the owner must treat the worker as unhealthy from then on.
    """

    def __init__(
        self,
        engine: Engine,
        kv_events_config: KVEventsConfig,
        block_size: int,
        *,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        unsalted_scope: str | None = None,
    ) -> None:
        if not kv_events_config.enable_kv_cache_events or kv_events_config.publisher != "zmq":
            raise ValueError("KV events need enable_kv_cache_events and the zmq publisher")
        if block_size < 1:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self._engine = engine
        self._block_size = block_size
        self._pack = struct.Struct(f"<{block_size}I").pack
        self._interval = poll_interval_s
        self._unsalted = unsalted_scope
        self._generation: int | None = None
        self._epoch: int | None = None
        self._scopes: dict[str, _Scope] = {}
        self._stop = threading.Event()
        self._closed = False
        self.error: BaseException | None = None
        self._publisher = EventPublisherFactory.create(kv_events_config, data_parallel_rank=0)
        self._thread = threading.Thread(
            target=self._run, name="ultrafast-kv-events", daemon=True
        )
        self._thread.start()

    @property
    def publisher_config(self) -> KVEventsConfig | None:
        """The bound publisher's resolved config; `None` once closed."""
        return None if self._closed else self._publisher.get_publisher_config()

    def close(self, timeout: float | None = None) -> None:
        """Stop polling, release the socket and forget the advertised state."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            logger.error(
                "UltraFast KV event poller still running after %ss; closing its publisher",
                timeout,
            )
        else:
            self._withdraw()
        self._publisher.shutdown()
        self._scopes = {}
        self._generation = None
        self._epoch = None

    def _run(self) -> None:
        try:
            while True:
                self._sync()
                if self._stop.wait(self._interval):
                    return
        except Exception as error:
            self._fail(error)

    def _fail(self, error: Exception) -> None:
        if self._stop.is_set():
            return  # closing: the engine or publisher went away under the last poll
        self.error = error
        logger.error(
            "UltraFast KV event publishing stopped; the worker reports unhealthy: %r",
            error,
            exc_info=error,
        )
        self._withdraw()

    def _withdraw(self) -> None:
        if self._scopes:
            try:
                self._publisher.publish(KVEventBatch(ts=time.time(), events=[AllBlocksCleared()]))
            except Exception:
                logger.exception("UltraFast could not withdraw its advertised KV blocks")
        self._scopes = {}

    def _sync(self) -> None:
        inventory = self._engine.cache_snapshot_inventory(self._generation)
        if inventory is None:
            return
        generation, epoch, entries = inventory
        events: list[KVCacheEvent] = []
        previous = self._scopes
        if epoch != self._epoch:
            if self._epoch is not None:
                events.append(AllBlocksCleared())
            previous = {}

        scopes: dict[str, _Scope] = {}
        removed: list[int] = []
        stored: list[ScopedBlockStored] = []
        for scope, revision, tokens in entries:
            if not scope:
                raise NativeProtocolError("native inventory advertised an unscoped snapshot")
            if scope in scopes:
                raise NativeProtocolError("native inventory listed one scope twice")
            known = previous.get(scope)
            if tokens is None:
                if known is None or known.revision != revision:
                    raise NativeProtocolError(
                        "native inventory omitted the tokens of a snapshot not seen before"
                    )
                scopes[scope] = known
                continue
            hashes = self._chain(scope, tokens)
            old = known.hashes if known is not None else []
            keep = _common_prefix(old, hashes)
            removed.extend(reversed(old[keep:]))
            if keep < len(hashes):
                stored.append(self._stored(scope, tokens, hashes, keep))
            scopes[scope] = _Scope(revision, hashes)
        for scope, known in previous.items():
            if scope not in scopes:
                removed.extend(reversed(known.hashes))

        if removed:
            events.append(BlockRemoved(block_hashes=removed, medium=MEDIUM))
        events.extend(stored)
        if events:
            self._publisher.publish(KVEventBatch(ts=time.time(), events=events))
        self._scopes = scopes
        self._generation = generation
        self._epoch = epoch

    def _chain(self, scope: str, tokens: Sequence[int]) -> list[int]:
        """IDs of the full blocks of `tokens`, each hashed over its parent's ID."""
        parent = hashlib.blake2b(scope.encode(), digest_size=16, person=_HASH_PERSON).digest()
        size = self._block_size
        hashes: list[int] = []
        for start in range(0, len(tokens) - size + 1, size):
            block = hashlib.blake2b(parent, digest_size=8, person=_HASH_PERSON)
            block.update(self._pack(*tokens[start : start + size]))
            parent = block.digest()
            hashes.append(int.from_bytes(parent, "big"))
        return hashes

    def _stored(
        self, scope: str, tokens: Sequence[int], hashes: list[int], keep: int
    ) -> ScopedBlockStored:
        size = self._block_size
        return ScopedBlockStored(
            block_hashes=hashes[keep:],
            parent_block_hash=hashes[keep - 1] if keep else None,
            token_ids=list(tokens[keep * size : len(hashes) * size]),
            block_size=size,
            lora_id=None,
            medium=MEDIUM,
            lora_name=None,
            cache_salt=None if scope == self._unsalted else scope,
        )


def _common_prefix(left: list[int], right: list[int]) -> int:
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count
