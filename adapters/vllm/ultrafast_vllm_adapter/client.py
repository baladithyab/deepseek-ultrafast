"""An `EngineCoreClient` backed by the in-process UltraFast native engine.

`AsyncLLM` keeps its renderer, `InputProcessor`, `OutputProcessor` and stat
plumbing. This client replaces only the engine core: requests arrive as
`EngineCoreRequest`, go to `ultrafast_native.Engine.submit` as exact token IDs,
and the native event streams come back as `EngineCoreOutputs`.

What the engine does not have is reported as not having it, never filled in:
`cache_config.num_gpu_blocks` stays unset (there are no paged KV blocks) and no
`SchedulerStats` are produced.

Failure modes, from least to most severe:

* Startup or a bad argument to `submit`: raised from the constructor or
  `add_request_async`; nothing is left running.
* A request's stream breaking while the engine is alive: that request ends with
  `FinishReason.ERROR` (vLLM raises `GenerationError` to its caller) and the
  other requests continue.
* KV event publishing failing (when enabled): `resources.engine_dead` turns
  true, so health checks fail and new requests are refused; in-flight requests
  finish.
* The runtime stopping under in-flight requests: `resources.engine_dead`, and
  `get_output_async` raises `EngineDeadError`, which `AsyncLLM` propagates to
  every request.
* A fatal rank error: the native runtime exits the whole process. Python cannot
  observe or handle that; there is no `EngineDeadError` on that path.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any

from vllm.config import VllmConfig
from vllm.config.kv_events import KVEventsConfig
from vllm.exceptions import GenerationError, VLLMValidationError
from vllm.logger import init_logger
from vllm.outputs import RequestError
from vllm.tasks import SupportedTask
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.core_client import EngineCoreClient
from vllm.v1.engine.exceptions import EngineDeadError

from ultrafast_vllm_adapter.errors import (
    NativeProtocolError,
    UltraFastStartupError,
    UltraFastUnsupportedError,
)
from ultrafast_vllm_adapter.events import RequestTranslator
from ultrafast_vllm_adapter.kv_events import SnapshotEventBridge
from ultrafast_vllm_adapter.native import Engine, TokenStream, load_engine_class
from ultrafast_vllm_adapter.requests import SubmitPlan, plan_request
from ultrafast_vllm_adapter.settings import (
    NativeSettings,
    disable_prefix_caching,
    kv_events_enabled,
    resolve_settings,
    validate_topology,
)

logger = init_logger("vllm.ultrafast_adapter")

_ERROR_CODE = "ultrafast_native_error"


class _Resources:
    """The slice of vLLM's `BackgroundResources` that `AsyncLLM` reads.

    `engine_dead` asks the runtime each time, so a runtime that stopped without
    any request noticing still reads as dead to `AsyncLLM.errored`. A failed KV
    event bridge reads as dead too: the router would act on stale blocks.
    """

    def __init__(self, engine: Engine, kv_events: SnapshotEventBridge | None) -> None:
        self._engine = engine
        self._kv_events = kv_events
        self.dead = False
        self.dead_reason: str | None = None
        self.closed = False
        self.stop_requested = False

    @property
    def engine_dead(self) -> bool:
        return (
            self.dead
            or self.closed
            or (self._kv_events is not None and self._kv_events.error is not None)
            or not self._engine.is_running()
        )


class _RequestState:
    __slots__ = ("plan", "stream", "translator", "aborted", "room", "task")

    def __init__(self, plan: SubmitPlan, stream: TokenStream) -> None:
        self.plan = plan
        self.stream = stream
        self.translator = RequestTranslator(plan)
        self.aborted = False
        # Set whenever the consumer drained this request's pending output.
        self.room = asyncio.Event()
        self.task: asyncio.Task[None] | None = None


def _unsupported(feature: str) -> Callable[..., Any]:
    async def method(self: UltraFastEngineCoreClient, *args: Any, **kwargs: Any) -> Any:
        raise UltraFastUnsupportedError(
            f"{feature} is not supported by the UltraFast native engine"
        )

    method.__name__ = feature
    return method


class UltraFastEngineCoreClient(EngineCoreClient):
    """Engine core client over `ultrafast_native.Engine`.

    One engine, one running request at a time; later requests queue natively.
    All asyncio state is touched only from the event loop that first used the
    client; `shutdown` may be called from any thread.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine: Engine,
        settings: NativeSettings,
        *,
        kv_events: SnapshotEventBridge | None = None,
    ) -> None:
        self.vllm_config = vllm_config
        self.engine = engine
        self.settings = settings
        self.kv_events = kv_events
        self.resources = _Resources(engine, kv_events)
        # One native engine, reported as rank 0 of a data-parallel group of one.
        self.engine_ranks_managed = [0]
        self.client_index = 0
        self.client_count = 1
        self._max_model_len = settings.max_model_len
        self._default_cache_scope = settings.default_cache_scope
        self._active: dict[str, _RequestState] = {}
        # Output waiting for `get_output_async`, one coalesced entry per request.
        self._ready: dict[str, EngineCoreOutput] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._wake = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._close_error: BaseException | None = None

    # -- request path ------------------------------------------------------

    def check_request(self, request: EngineCoreRequest) -> None:
        """Raise `VLLMValidationError` if the request cannot be served.

        `AsyncLLM.add_request` calls this before it registers the request, which
        is the only place `n > 1` is visible: vLLM expands it into child
        requests above the engine client.
        """
        plan_request(
            request, max_model_len=self._max_model_len, default_cache_scope=self._default_cache_scope
        )

    async def add_request_async(self, request: EngineCoreRequest) -> None:
        self._bind_loop()
        if self.resources.engine_dead:
            raise EngineDeadError()
        plan = plan_request(
            request, max_model_len=self._max_model_len, default_cache_scope=self._default_cache_scope
        )
        if plan.request_id in self._active:
            raise VLLMValidationError(
                f"request id {plan.request_id!r} is already in flight",
                parameter="request_id",
                value=plan.request_id,
            )
        try:
            stream = self.engine.submit(
                plan.request_id,
                plan.token_ids,
                plan.max_tokens,
                plan.seed,
                plan.stop_token_ids,
                cache_scope=plan.cache_scope,
            )
        except ValueError as error:
            raise VLLMValidationError(str(error)) from error
        except RuntimeError as error:
            if not self.engine.is_running():
                self._mark_dead(f"native engine stopped before accepting {plan.request_id}: {error}")
                raise EngineDeadError() from error
            raise GenerationError(f"native engine rejected the request: {error}") from error
        state = _RequestState(plan, stream)
        self._active[plan.request_id] = state
        task = asyncio.get_running_loop().create_task(
            self._pump(state), name=f"ultrafast-stream-{plan.request_id}"
        )
        state.task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def abort_requests_async(self, request_ids: list[str]) -> None:
        if self.resources.dead or self.resources.closed:
            return
        for request_id in request_ids:
            state = self._active.get(request_id)
            if state is None:
                continue  # finished, or never reached the engine
            state.aborted = True
            self._ready.pop(request_id, None)
            state.room.set()
            self.engine.cancel(request_id)

    async def get_output_async(self) -> EngineCoreOutputs:
        self._bind_loop()
        while True:
            if self._ready:
                return self._take_ready()
            if self.resources.dead or self.resources.closed:
                raise EngineDeadError(suppress_context=True)
            self._wake.clear()
            await self._wake.wait()

    def _take_ready(self) -> EngineCoreOutputs:
        outputs = list(self._ready.values())
        self._ready.clear()
        for output in outputs:
            state = self._active.get(output.request_id)
            if state is not None:
                state.room.set()
        return EngineCoreOutputs(outputs=outputs)

    # -- one task per request ----------------------------------------------

    async def _pump(self, state: _RequestState) -> None:
        """Read native output and keep the request active until the native job is released."""
        request_id = state.plan.request_id
        translator = state.translator
        try:
            while not translator.finished:
                await self._wait_for_room(state)
                try:
                    event = await state.stream.next_event()
                except RuntimeError as error:
                    self._on_stream_end(state, error)
                    return
                if event is None:
                    self._on_stream_end(state, None)
                    return
                output = translator.on_event(event)
                if translator.finished and await state.stream.next_event() is not None:
                    raise NativeProtocolError("native stream returned an event after done")
                if output is not None and not state.aborted:
                    self._publish(output)
            self._log_finished(state)
        except asyncio.CancelledError:
            raise
        except NativeProtocolError as error:
            self._fail_request(state, str(error))
        except Exception as error:
            # A bug here must end the request: an unhandled task exception would
            # leave its caller waiting forever.
            logger.exception("UltraFast stream task for %s failed", request_id)
            self._fail_request(state, f"adapter error: {error!r}")
        finally:
            if self._active.get(request_id) is state:
                del self._active[request_id]

    async def _wait_for_room(self, state: _RequestState) -> None:
        """Stop reading a stream whose consumer is behind.

        Unread output stays in the native channel instead of growing here, and
        tokens already waiting are coalesced into one delta per request.
        """
        request_id = state.plan.request_id
        limit = self.settings.max_pending_tokens
        while not state.aborted and self._pending_tokens(request_id) >= limit:
            state.room.clear()
            await state.room.wait()

    def _pending_tokens(self, request_id: str) -> int:
        pending = self._ready.get(request_id)
        return 0 if pending is None else len(pending.new_token_ids)

    def _publish(self, output: EngineCoreOutput) -> None:
        pending = self._ready.get(output.request_id)
        if pending is None:
            self._ready[output.request_id] = output
        else:
            pending.new_token_ids.extend(output.new_token_ids)
            if output.finish_reason is not None:
                pending.finish_reason = output.finish_reason
                pending.stop_reason = output.stop_reason
            if pending.prefill_stats is None:
                pending.prefill_stats = output.prefill_stats
        self._wake.set()

    def _on_stream_end(self, state: _RequestState, error: RuntimeError | None) -> None:
        """A stream ended, or disconnected, before its terminal event."""
        if state.aborted or self.resources.closed:
            return  # asked for: vLLM no longer waits, shutdown answers the rest
        detail = f"{error}" if error is not None else "stream closed without a terminal event"
        request_id = state.plan.request_id
        if not self.engine.is_running():
            self._mark_dead(f"native engine stopped with {request_id} in flight: {detail}")
            return
        self._fail_request(state, f"native stream ended before the request finished: {detail}")

    def _fail_request(self, state: _RequestState, message: str) -> None:
        """End one request with an error; every other request continues."""
        request_id = state.plan.request_id
        logger.error("UltraFast request %s failed: %s", request_id, message)
        self.engine.cancel(request_id)  # free the slot if the job still runs
        if state.aborted:
            return
        self._ready[request_id] = EngineCoreOutput(
            request_id=request_id,
            new_token_ids=[],
            finish_reason=FinishReason.ERROR,
            error=RequestError(code=_ERROR_CODE, message=message, retryable=False),
        )
        self._wake.set()

    def _mark_dead(self, reason: str) -> None:
        resources = self.resources
        if resources.dead:
            return
        resources.dead = True
        resources.dead_reason = reason
        logger.error("UltraFast engine is dead: %s", reason)
        current = asyncio.current_task()
        for task in list(self._tasks):
            if task is not current:
                task.cancel()
        self._wake.set()

    def _log_finished(self, state: _RequestState) -> None:
        translator = state.translator
        logger.info(
            "UltraFast request %s finished: finish=%s prompt_tokens=%d "
            "cached_tokens=%d completion_tokens=%d",
            state.plan.request_id,
            translator.finish,
            state.plan.prompt_tokens,
            translator.cached_tokens,
            translator.completion_tokens,
        )

    # -- engine-wide operations --------------------------------------------

    def get_kv_event_sources(self) -> dict[int, KVEventsConfig]:
        """The KV event publisher as rank 0 while it is bound; empty otherwise."""
        config = None if self.kv_events is None else self.kv_events.publisher_config
        return {} if config is None else {0: config}

    async def get_supported_tasks_async(self) -> tuple[SupportedTask, ...]:
        return ("generate",)

    async def reset_prefix_cache_async(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Clear the engine's local KV store; `False` while any request is in flight.

        vLLM's `reset_running_requests=True` re-queues running work, which the
        engine cannot do. `reset_connector` has nothing to reset: there is no
        connector.
        """
        if reset_running_requests:
            raise UltraFastUnsupportedError(
                "reset_prefix_cache(reset_running_requests=True) is not supported by "
                "the UltraFast native engine"
            )
        if self.resources.engine_dead:
            raise EngineDeadError()
        if self._active:
            return False
        loop = asyncio.get_running_loop()
        return bool(await loop.run_in_executor(None, self.engine.reset_prefix_cache))

    async def reset_mm_cache_async(self) -> None:
        """Nothing to clear: the path is text-only."""

    async def reset_encoder_cache_async(self) -> None:
        """Nothing to clear: there is no encoder."""

    async def is_sleeping_async(self) -> bool:
        return False

    async def is_scheduler_paused_async(self) -> bool:
        return False

    def dp_engines_running(self) -> bool:
        return bool(self._active)

    pause_generation_async = _unsupported("pause_generation")
    pause_scheduler_async = _unsupported("pause_scheduler")
    resume_scheduler_async = _unsupported("resume_scheduler")
    sleep_async = _unsupported("sleep")
    wake_up_async = _unsupported("wake_up")
    release_kv_cache_memory_async = _unsupported("release_kv_cache_memory")
    checkpoint_prepare_async = _unsupported("checkpoint_prepare")
    checkpoint_restore_async = _unsupported("checkpoint_restore")
    checkpoint_state_async = _unsupported("checkpoint_state")
    profile_async = _unsupported("profile")
    execute_dummy_batch_async = _unsupported("execute_dummy_batch")
    set_weight_version_async = _unsupported("set_weight_version")
    get_weight_version_async = _unsupported("get_weight_version")
    compute_weight_checksums_async = _unsupported("compute_weight_checksums")
    add_lora_async = _unsupported("add_lora")
    remove_lora_async = _unsupported("remove_lora")
    list_loras_async = _unsupported("list_loras")
    pin_lora_async = _unsupported("pin_lora")
    save_sharded_state_async = _unsupported("save_sharded_state")
    collective_rpc_async = _unsupported("collective_rpc")
    handle_fault = _unsupported("fault tolerance")
    get_status = _unsupported("get_status")
    prepare_elastic_ep = _unsupported("elastic expert parallelism")
    commit_elastic_ep = _unsupported("elastic expert parallelism")
    abort_external_elastic_ep = _unsupported("elastic expert parallelism")

    # -- lifecycle ---------------------------------------------------------

    def shutdown(self, timeout: float | None = None) -> None:
        """Stop admission, cancel in-flight work, then stop the native engine.

        Outstanding streams end with `abort` rather than hanging. The KV event
        bridge, if any, stops and releases its socket before the engine closes.
        `timeout` bounds each of those waits; a close still running after it is
        reported and left to finish in its own thread.
        """
        resources = self.resources
        if resources.closed:
            return
        resources.stop_requested = not resources.dead
        resources.closed = True
        for request_id in list(self._active):
            self.engine.cancel(request_id)
        self._finish_streams()
        try:
            if self.kv_events is not None:
                self.kv_events.close(timeout)
        finally:
            self._close_engine(timeout)

    def _finish_streams(self) -> None:
        """Answer every request still in flight, on the loop that owns them."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            on_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            on_loop = False
        if on_loop:
            self._abort_all()
        else:
            try:
                loop.call_soon_threadsafe(self._abort_all)
            except RuntimeError:
                pass  # the loop closed between the check and the call

    def _abort_all(self) -> None:
        for request_id, state in list(self._active.items()):
            if not state.aborted:
                self._ready[request_id] = EngineCoreOutput(
                    request_id=request_id,
                    new_token_ids=[],
                    finish_reason=FinishReason.ABORT,
                )
        self._active.clear()
        for task in list(self._tasks):
            task.cancel()
        self._wake.set()

    def _close_engine(self, timeout: float | None) -> None:
        def close() -> None:
            try:
                self.engine.close()
            except BaseException as error:  # reported to the caller of shutdown
                self._close_error = error

        thread = threading.Thread(target=close, name="ultrafast-engine-close", daemon=True)
        thread.start()
        thread.join(timeout)
        if thread.is_alive():
            logger.error(
                "UltraFast engine close still running after %ss; the GPUs are not "
                "released yet",
                timeout,
            )
        elif self._close_error is not None:
            raise self._close_error

    def _bind_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("UltraFastEngineCoreClient is bound to a different event loop")


def create_engine_core_client(
    *,
    vllm_config: VllmConfig,
    executor_class: type,
    log_stats: bool,
    client_addresses: dict[str, Any] | None = None,
    client_count: int = 1,
    client_index: int = 0,
    renderer: Any = None,
) -> UltraFastEngineCoreClient:
    """Build the client `AsyncLLM` uses in place of `make_async_mp_client`.

    Same keyword arguments as the stock call. `executor_class` is resolved by
    vLLM but never instantiated here: no vLLM executor or worker process starts.
    `renderer` is unused: there is no separate process to overlap its warmup with.

    Raises on any failure; the caller must not fall back to stock vLLM.
    """
    previous = disable_prefix_caching(vllm_config)
    if previous is not False:
        logger.warning(
            "cache_config.enable_prefix_caching was %s; set it to False. vLLM's block "
            "cache does not run on this path: reuse is the native engine's, scoped "
            "by cache_salt",
            previous,
        )
    validate_topology(
        vllm_config,
        client_addresses=client_addresses,
        client_count=client_count,
        client_index=client_index,
    )
    settings = resolve_settings(vllm_config)

    scheduler = vllm_config.scheduler_config
    if scheduler.max_num_queued_reqs is None:
        logger.warning(
            "scheduler_config.max_num_queued_reqs is unset: the native engine's own "
            "queue has no bound, so set it to bound admission"
        )
    if log_stats:
        logger.warning(
            "UltraFast reports no scheduler stats and no per-request queue or "
            "prefill timings. With vLLM stat loggers on, queue and prefill time "
            "metrics are not meaningful; use the engine's request_end log for timing."
        )

    engine_class = load_engine_class()
    logger.info(
        "Starting UltraFast native engine: checkpoint=%s gpus=%s max_seq=%d chunk=%d",
        settings.checkpoint,
        list(settings.gpus),
        settings.max_seq,
        settings.chunk,
    )
    try:
        engine = engine_class(
            settings.checkpoint, list(settings.gpus), settings.max_seq, settings.chunk
        )
    except Exception as error:
        raise UltraFastStartupError(
            f"UltraFast native engine failed to start: {error}"
        ) from error
    try:
        if not engine.is_running():
            raise UltraFastStartupError(
                "UltraFast native engine reports not running right after start"
            )
        kv_events = None
        if kv_events_enabled(vllm_config):
            try:
                kv_events = SnapshotEventBridge(
                    engine,
                    vllm_config.kv_events_config,
                    vllm_config.cache_config.block_size,
                    unsalted_scope=settings.default_cache_scope,
                )
            except Exception as error:
                raise UltraFastStartupError(
                    f"UltraFast KV event publisher failed to start: {error}"
                ) from error
            logger.info(
                "Publishing UltraFast cache snapshots as KV events on %s (block_size=%d)",
                kv_events.publisher_config.endpoint,
                vllm_config.cache_config.block_size,
            )
        return UltraFastEngineCoreClient(vllm_config, engine, settings, kv_events=kv_events)
    except BaseException:
        engine.close()
        raise
