"""The frozen interface of the `ultrafast_native` extension, as the adapter uses it.

`ultrafast_native` is the PyO3 module built from this repository. Nothing here
implements an engine: the protocols document the contract so the adapter and
test doubles are checked against the same shape.
"""

from __future__ import annotations

import importlib
from collections.abc import Awaitable, Sequence
from typing import Protocol

from ultrafast_vllm_adapter.errors import UltraFastStartupError

EVENT_STARTED = "started"
EVENT_TOKENS = "tokens"
EVENT_DONE = "done"

FINISH_STOP = "stop"
FINISH_LENGTH = "length"
FINISH_CANCELLED = "cancelled"

NATIVE_MODULE = "ultrafast_native"

# `Engine.cache_snapshot_inventory`: (generation, reset epoch, one entry per
# advertised scope as (raw cache scope, revision, prompt token IDs)). Tokens are
# `None` only for an entry whose revision is at or before the `after` cursor.
SnapshotInventory = tuple[int, int, list[tuple[str, int, list[int] | None]]]


class TokenEvent(Protocol):
    """One event of a request stream. Fields not named for a kind are `None`."""

    @property
    def kind(self) -> str:
        """`started`, `tokens` or `done`."""

    @property
    def token_ids(self) -> Sequence[int] | None:
        """`tokens`: the new token IDs, in order."""

    @property
    def prompt_tokens(self) -> int | None:
        """`started`: prompt length the engine admitted."""

    @property
    def cached_tokens(self) -> int | None:
        """`started`: prompt tokens restored from the local store."""

    @property
    def finish_reason(self) -> str | None:
        """`done`: `stop`, `length` or `cancelled`."""

    @property
    def completion_tokens(self) -> int | None:
        """`done`: tokens emitted over the whole request, stop token included."""


class TokenStream(Protocol):
    def next_event(self) -> Awaitable[TokenEvent | None]:
        """Next event; `None` only after the sole `done`.

        Raises `RuntimeError` if the stream disconnects before `done`.
        """

    def cancel(self) -> None:
        """Ask the engine to stop this request. Dropping the stream also cancels."""


class Engine(Protocol):
    def submit(
        self,
        request_id: str,
        token_ids: list[int],
        max_tokens: int,
        seed: int,
        stop_token_ids: list[int],
        *,
        cache_scope: str | None = None,
    ) -> TokenStream:
        """Queue one request. `seed` is an unsigned 64-bit integer."""

    def cancel(self, request_id: str) -> bool:
        """Cancel a request by ID; `False` if the engine does not know it."""

    def is_running(self) -> bool:
        """Whether the runtime accepts work."""

    def reset_prefix_cache(self) -> bool:
        """`False` if busy; `True` only after the local store was cleared."""

    def cache_snapshot_inventory(self, after: int | None = None) -> SnapshotInventory | None:
        """Advertised scoped snapshots, metadata only; `None` iff `after` is the generation.

        Blocking but short; raises `RuntimeError` once the engine is closed.
        """

    def close(self) -> None:
        """Stop the runtime and release the GPUs; joins every rank thread."""


def load_engine_class() -> type[Engine]:
    """Import the extension and return its `Engine` class.

    A missing extension is a startup failure: there is no stand-in engine.
    """
    try:
        module = importlib.import_module(NATIVE_MODULE)
    except ImportError as error:
        raise UltraFastStartupError(
            f"cannot import {NATIVE_MODULE!r}; the UltraFast extension is not "
            "installed in this environment (not falling back to stock vLLM)"
        ) from error
    engine_class = getattr(module, "Engine", None)
    if engine_class is None:
        raise UltraFastStartupError(
            f"{NATIVE_MODULE!r} has no Engine class; wrong extension build"
        )
    return engine_class
