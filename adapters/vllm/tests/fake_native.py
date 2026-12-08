"""Test double for the `ultrafast_native` extension.

It implements the frozen extension interface in pure Python so the adapter's
shape, ordering, cancellation, failure and shutdown behavior can be tested
without a GPU. It is a test fixture: nothing in the adapter imports it, and a
pass here says nothing about the Rust engine or GPU conformance.

Two ways to drive a request:

* `scripted` (default): a worker task plays the request like the Rust decode
  loop does: `started` then the first token back to back, token batches that
  end at the first stop token or at `max_tokens`, one `done`, one running
  request at a time, cancellation observed between batches, a cancelled queued
  request finishing `done(cancelled, 0)` when it reaches the head.
* manual: the test pushes events into `engine.streams[request_id]` itself.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

U64_MAX = (1 << 64) - 1


@dataclass
class FakeEvent:
    kind: str
    token_ids: list[int] | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    finish_reason: str | None = None
    completion_tokens: int | None = None


def started(prompt_tokens: int, cached_tokens: int = 0) -> FakeEvent:
    return FakeEvent("started", prompt_tokens=prompt_tokens, cached_tokens=cached_tokens)


def tokens(*ids: int) -> FakeEvent:
    return FakeEvent("tokens", token_ids=list(ids))


def done(finish_reason: str, completion_tokens: int) -> FakeEvent:
    return FakeEvent("done", finish_reason=finish_reason, completion_tokens=completion_tokens)


class FakeStream:
    """`TokenStream`: events are delivered in order, then `None` after `done`."""

    def __init__(self, engine: FakeEngine, request_id: str) -> None:
        self._engine = engine
        self.request_id = request_id
        self._loop = asyncio.get_running_loop()
        self._thread = threading.get_ident()
        self._queue: asyncio.Queue[object] = asyncio.Queue()
        self._finished = False
        self.cancelled = False

    # -- driven by the engine or a test --
    def push(self, event: FakeEvent, *, release: bool = True) -> None:
        self._put(event)
        if event.kind == "done" and release:
            self._put(None)

    def end(self) -> None:
        """Close the stream, independently of its terminal event."""
        self._put(None)

    def fail(self, error: BaseException | None = None) -> None:
        """Premature disconnect: `next_event` raises."""
        self._put(error or RuntimeError("stream disconnected before done"))

    def _put(self, item: object) -> None:
        if threading.get_ident() == self._thread:
            self._queue.put_nowait(item)
        elif not self._loop.is_closed():  # a late close outlives the loop
            self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    # -- the TokenStream interface --
    async def next_event(self) -> FakeEvent | None:
        item = await self._queue.get()
        if isinstance(item, BaseException):
            raise item
        return item  # type: ignore[return-value]

    def cancel(self) -> None:
        self.cancelled = True
        self._engine.cancel(self.request_id)


@dataclass
class Submitted:
    request_id: str
    token_ids: list[int]
    max_tokens: int
    seed: int
    stop_token_ids: list[int]
    cache_scope: str | None


@dataclass
class Script:
    """What the scripted engine does for one request."""

    tokens: list[int]  # tokens to emit, in order; stop tokens end the request
    batch: int = 3
    cached_tokens: int = 0
    delay: float = 0.0  # sleep between batches


def default_script(job: Submitted) -> Script:
    return Script(tokens=[2 + (job.seed + i) % 20 for i in range(job.max_tokens)])


class FakeInventory:
    """`Engine.cache_snapshot_inventory` as the native contract states it.

    One snapshot per scope; every change bumps the generation, which is also the
    new entry's revision; a reset bumps the generation and the epoch. Thread
    safe, since the bridge polls from its own thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.generation = 0
        self.epoch = 0
        self._entries: dict[str, tuple[int, list[int]]] = {}
        self.calls: list[int | None] = []
        self.error: BaseException | None = None

    def install(self, scope: str, token_ids: Sequence[int]) -> None:
        with self._lock:
            self.generation += 1
            self._entries.pop(scope, None)
            self._entries[scope] = (self.generation, list(token_ids))

    def evict(self, scope: str) -> None:
        with self._lock:
            del self._entries[scope]
            self.generation += 1

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()
            self.generation += 1
            self.epoch += 1

    def __call__(self, after: int | None = None):
        with self._lock:
            self.calls.append(after)
            if self.error is not None:
                raise self.error
            if after == self.generation:
                return None
            full = after is None or after > self.generation
            return (
                self.generation,
                self.epoch,
                [
                    (scope, revision, list(ids) if full or revision > after else None)
                    for scope, (revision, ids) in self._entries.items()
                ],
            )


class FakeEngine:
    """`Engine` with one running slot and an unbounded queue."""

    # Set by tests that need one engine per test; read by the module-level class.
    instances: list[FakeEngine] = []

    def __init__(
        self,
        checkpoint: str,
        gpus: list[int],
        max_seq: int,
        chunk: int,
        *,
        scripted: bool = True,
        script: Callable[[Submitted], Script] = default_script,
    ) -> None:
        self.checkpoint = checkpoint
        self.gpus = gpus
        self.max_seq = max_seq
        self.chunk = chunk
        self.scripted = scripted
        self.script = script
        self.running = True
        self.close_calls = 0
        self.close_threads: list[int] = []
        self.drop_streams_on_close = False
        self.streams: dict[str, FakeStream] = {}
        self.submitted: list[Submitted] = []
        self.cancel_calls: list[str] = []
        self.reset_calls = 0
        self._cancelled: set[str] = set()
        self._queue: list[Submitted] = []
        self._current: str | None = None
        self._worker: asyncio.Task[None] | None = None
        self._lock = threading.Lock()
        self.inventory = FakeInventory()
        FakeEngine.instances.append(self)

    # -- Engine interface --
    def submit(
        self,
        request_id: str,
        token_ids: list[int],
        max_tokens: int,
        seed: int,
        stop_token_ids: list[int],
        *,
        cache_scope: str | None = None,
    ) -> FakeStream:
        if not self.running:
            raise RuntimeError("engine is closed")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        if not 0 <= seed <= U64_MAX:
            raise OverflowError("seed does not fit an unsigned 64-bit integer")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if request_id in self.streams:
            raise ValueError(f"duplicate request id {request_id}")
        job = Submitted(request_id, list(token_ids), max_tokens, seed, list(stop_token_ids), cache_scope)
        stream = FakeStream(self, request_id)
        self.streams[request_id] = stream
        self.submitted.append(job)
        if self.scripted:
            self._queue.append(job)
            if self._worker is None or self._worker.done():
                self._worker = asyncio.get_running_loop().create_task(self._run())
        return stream

    def cancel(self, request_id: str) -> bool:
        self.cancel_calls.append(request_id)
        if request_id not in self.streams:
            return False
        self._cancelled.add(request_id)
        return True

    def is_running(self) -> bool:
        return self.running

    def reset_prefix_cache(self) -> bool:
        self.reset_calls += 1
        with self._lock:
            busy = self._current is not None or bool(self._queue)
        return not busy

    def cache_snapshot_inventory(self, after: int | None = None):
        return self.inventory(after)

    def close(self) -> None:
        self.close_calls += 1
        self.close_threads.append(threading.get_ident())
        self.running = False
        for stream in list(self.streams.values()):
            if self.drop_streams_on_close:
                stream.fail()
            elif not stream._finished:
                stream._finished = True
                stream.push(done("cancelled", 0))

    # -- scripted worker --
    async def _run(self) -> None:
        while self._queue and self.running:
            job = self._queue.pop(0)
            stream = self.streams[job.request_id]
            if job.request_id in self._cancelled:
                self._finish(stream, "cancelled", 0)
                continue
            with self._lock:
                self._current = job.request_id
            try:
                await self._play(job, stream)
            finally:
                with self._lock:
                    self._current = None

    async def _play(self, job: Submitted, stream: FakeStream) -> None:
        script = self.script(job)
        stop_ids = set(job.stop_token_ids)
        emitted = 0
        stream.push(started(len(job.token_ids), script.cached_tokens))
        pending = list(script.tokens)
        first = True
        reason = None
        while reason is None:
            if job.request_id in self._cancelled:
                reason = "cancelled"
                break
            if not pending:
                reason = "length"
                break
            size = 1 if first else script.batch
            first = False
            batch: list[int] = []
            for token in pending[:size]:
                batch.append(token)
                if token in stop_ids:
                    reason = "stop"
                    break
                if emitted + len(batch) >= job.max_tokens:
                    reason = "length"
                    break
            del pending[: len(batch)]
            emitted += len(batch)
            stream.push(tokens(*batch))
            if script.delay:
                await asyncio.sleep(script.delay)
            else:
                await asyncio.sleep(0)
        self._finish(stream, reason, emitted)

    def _finish(self, stream: FakeStream, reason: str, completion_tokens: int) -> None:
        if stream._finished:
            return
        stream._finished = True
        stream.push(done(reason, completion_tokens))


@dataclass
class FakeNativeModule:
    """Stands in for the imported `ultrafast_native` module."""

    engine_factory: Callable[..., FakeEngine] = FakeEngine
    last: FakeEngine | None = field(default=None, init=False)

    def Engine(self, checkpoint: str, gpus: Sequence[int], max_seq: int, chunk: int) -> FakeEngine:  # noqa: N802
        engine = self.engine_factory(checkpoint, list(gpus), max_seq, chunk)
        self.last = engine
        return engine
