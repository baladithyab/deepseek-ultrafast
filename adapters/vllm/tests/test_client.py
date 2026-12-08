"""`UltraFastEngineCoreClient` behavior against the manual native test double.

Real vLLM types throughout (`EngineCoreRequest`, `EngineCoreOutputs`,
`EngineDeadError`, `VLLMValidationError`); the engine is the double from
`fake_native.py`, driven event by event so ordering, coalescing, failure
isolation and shutdown can be checked exactly.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import time

import pytest

from fake_native import FakeEngine, done, started, tokens
from helpers import require_vllm, run, wait_until

require_vllm()

from vllm.exceptions import GenerationError, VLLMValidationError  # noqa: E402
from vllm.v1.engine import FinishReason  # noqa: E402
from vllm.v1.engine.exceptions import EngineDeadError  # noqa: E402

from factories import make_request  # noqa: E402
from ultrafast_vllm_adapter.client import (  # noqa: E402
    UltraFastEngineCoreClient,
    create_engine_core_client,
)
from ultrafast_vllm_adapter.errors import (  # noqa: E402
    UltraFastConfigError,
    UltraFastStartupError,
    UltraFastUnsupportedError,
)
from ultrafast_vllm_adapter.settings import NativeSettings  # noqa: E402


def make_client(vllm_config, *, max_pending=4096, engine=None):
    engine = engine or FakeEngine("ckpt", [0], 320, 128, scripted=False)
    settings = NativeSettings(
        checkpoint="ckpt",
        gpus=(0,),
        max_seq=320,
        chunk=128,
        max_model_len=256,
        max_pending_tokens=max_pending,
    )
    return UltraFastEngineCoreClient(vllm_config, engine, settings), engine


async def add(client, request_id, **kwargs):
    await client.add_request_async(make_request(request_id=request_id, **kwargs))


def by_id(outputs):
    return {o.request_id: o for o in outputs.outputs}


def test_started_and_first_tokens_arrive_as_one_output(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        engine.streams["a"].push(started(3, 1))
        engine.streams["a"].push(tokens(10))
        outputs = await client.get_output_async()
        out = by_id(outputs)["a"]
        assert out.new_token_ids == [10] and out.finish_reason is None
        assert out.prefill_stats.num_cached_tokens == 1
        assert outputs.scheduler_stats is None  # no stats are made up
        assert engine.submitted[0].token_ids == [5, 6, 7]
        assert engine.submitted[0].stop_token_ids == [1]

    run(scenario())


def test_slow_consumer_gets_coalesced_deltas_in_order(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        stream = engine.streams["a"]
        for event in (started(3, 0), tokens(10), tokens(11, 12), tokens(13)):
            stream.push(event)
        await wait_until(lambda: client._active["a"].translator.completion_tokens == 4)
        out = by_id(await client.get_output_async())["a"]
        assert out.new_token_ids == [10, 11, 12, 13]  # one delta, nothing lost
        assert out.prefill_stats is not None
        stream.push(done("length", 4))
        final = by_id(await client.get_output_async())["a"]
        assert final.new_token_ids == [] and final.finish_reason == FinishReason.LENGTH
        await wait_until(lambda: not client._active)

    run(scenario())


@pytest.mark.parametrize("extra_event", [False, True])
def test_done_waits_for_native_release(vllm_config, extra_event):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        stream = engine.streams["a"]
        stream.push(started(3, 0))
        stream.push(tokens(10))
        assert by_id(await client.get_output_async())["a"].new_token_ids == [10]

        stream.push(done("length", 1), release=False)
        await wait_until(stream._queue.empty)
        assert client.dp_engines_running()
        assert not await client.reset_prefix_cache_async()
        assert engine.reset_calls == 0

        if extra_event:
            stream.push(tokens(11))
        else:
            stream.end()
        out = by_id(await client.get_output_async())["a"]
        if extra_event:
            assert out.finish_reason == FinishReason.ERROR
            assert "after done" in out.error.message
        else:
            assert out.finish_reason == FinishReason.LENGTH
            assert await client.reset_prefix_cache_async()

    run(scenario())


def test_backpressure_stops_reading_a_stream_whose_output_is_not_consumed(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config, max_pending=4)
        await add(client, "a")
        stream = engine.streams["a"]
        for event in (started(3, 0), tokens(10, 11), tokens(12, 13), tokens(14), tokens(15)):
            stream.push(event)
        await wait_until(lambda: stream._queue.qsize() == 2)
        await asyncio.sleep(0.05)
        assert stream._queue.qsize() == 2  # not read: 4 tokens already wait
        assert len(client._ready["a"].new_token_ids) == 4
        first = by_id(await client.get_output_async())["a"]
        assert first.new_token_ids == [10, 11, 12, 13]
        await wait_until(lambda: stream._queue.qsize() == 0)
        second = by_id(await client.get_output_async())["a"]
        assert second.new_token_ids == [14, 15]

    run(scenario())


def test_abort_cancels_natively_drops_pending_output_and_drains_the_stream(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await client.abort_requests_async(["unknown"])
        assert engine.cancel_calls == []  # finished or unknown ids are ignored
        await add(client, "a")
        stream = engine.streams["a"]
        stream.push(started(3, 0))
        stream.push(tokens(10))
        await wait_until(lambda: "a" in client._ready)
        await client.abort_requests_async(["a"])
        assert engine.cancel_calls == ["a"]
        assert "a" not in client._ready
        stream.push(tokens(11))
        stream.push(done("cancelled", 2))
        await wait_until(lambda: not client._active)  # slot bookkeeping released
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(client.get_output_async(), 0.05)  # nothing delivered

    run(scenario())


def test_duplicate_request_id_is_rejected_before_native_submit(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        with pytest.raises(VLLMValidationError, match="already in flight"):
            await add(client, "a")
        assert len(engine.submitted) == 1

    run(scenario())


def test_unsupported_request_never_reaches_the_engine(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        with pytest.raises(VLLMValidationError):
            await add(client, "a", priority=3)
        assert engine.submitted == [] and client._active == {}

    run(scenario())


def test_submit_errors_map_to_vllm_errors(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)

        def reject(*args, **kwargs):
            raise ValueError("bad argument")

        engine.submit = reject
        with pytest.raises(VLLMValidationError, match="bad argument"):
            await add(client, "a")

        def refuse(*args, **kwargs):
            raise RuntimeError("queue closed")

        engine.submit = refuse
        with pytest.raises(GenerationError, match="queue closed"):
            await add(client, "b")
        assert not client.resources.engine_dead

        def stop_runtime(*args, **kwargs):
            engine.running = False  # the runtime stops under the call
            raise RuntimeError("runtime stopped")

        engine.submit = stop_runtime
        with pytest.raises(EngineDeadError):
            await add(client, "c")
        assert client.resources.dead and "runtime stopped" in client.resources.dead_reason

    run(scenario())


def test_one_dropped_stream_fails_only_that_request(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        await add(client, "b")
        engine.streams["a"].push(started(3, 0))
        engine.streams["b"].push(started(3, 0))
        engine.streams["a"].fail(RuntimeError("receiver dropped"))
        out_a = by_id(await client.get_output_async())["a"]
        assert out_a.finish_reason == FinishReason.ERROR
        assert out_a.error.code == "ultrafast_native_error"
        assert "receiver dropped" in out_a.error.message
        assert not out_a.error.retryable
        assert "a" in engine.cancel_calls  # frees the slot if the job still runs
        assert not client.resources.engine_dead
        # The other request is untouched.
        engine.streams["b"].push(tokens(10))
        engine.streams["b"].push(done("length", 1))
        got = by_id(await client.get_output_async())["b"]
        assert got.new_token_ids == [10]
        await wait_until(lambda: not client._active)

    run(scenario())


def test_stream_closing_without_a_terminal_event_fails_the_request(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        engine.streams["a"].push(started(3, 0))
        engine.streams["a"].end()
        out = by_id(await client.get_output_async())["a"]
        assert out.finish_reason == FinishReason.ERROR
        assert "without a terminal event" in out.error.message

    run(scenario())


def test_contract_violation_fails_the_request_and_cancels_the_job(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        engine.streams["a"].push(started(99, 0))  # not the prompt we sent
        out = by_id(await client.get_output_async())["a"]
        assert out.finish_reason == FinishReason.ERROR
        assert "engine admitted 99 prompt tokens" in out.error.message
        assert engine.cancel_calls == ["a"]
        assert not client.resources.engine_dead

    run(scenario())


def test_an_adapter_bug_ends_the_request_instead_of_hanging_it(vllm_config):
    class Exploding:
        @property
        def kind(self):
            raise ZeroDivisionError("bug")

    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        engine.streams["a"]._put(Exploding())
        out = by_id(await client.get_output_async())["a"]
        assert out.finish_reason == FinishReason.ERROR
        assert "adapter error" in out.error.message

    run(scenario())


def test_runtime_stopping_marks_the_engine_dead_and_get_output_raises(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        assert not client.resources.engine_dead
        await add(client, "a")
        await add(client, "b")
        engine.streams["a"].push(started(3, 0))
        engine.streams["a"].push(tokens(10))
        await wait_until(lambda: "a" in client._ready)
        engine.running = False
        assert client.resources.engine_dead  # read live from the runtime
        engine.streams["a"].fail(RuntimeError("runtime stopped"))
        outputs = await client.get_output_async()  # tokens already received first
        assert by_id(outputs)["a"].new_token_ids == [10]
        with pytest.raises(EngineDeadError):
            await client.get_output_async()
        assert "runtime stopped" in client.resources.dead_reason
        await wait_until(lambda: all(t.done() for t in list(client._tasks)))
        with pytest.raises(EngineDeadError):
            await add(client, "c")

    run(scenario())


def test_shutdown_cancels_in_flight_work_and_ends_streams_with_abort(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        await add(client, "b")
        engine.streams["a"].push(started(3, 0))
        client.shutdown()
        assert sorted(engine.cancel_calls) == ["a", "b"]
        assert engine.close_calls == 1
        assert engine.close_threads[0] != threading.get_ident()  # joined off the loop
        outputs = by_id(await client.get_output_async())
        assert {o.finish_reason for o in outputs.values()} == {FinishReason.ABORT}
        assert set(outputs) == {"a", "b"}
        with pytest.raises(EngineDeadError):
            await client.get_output_async()
        assert client.resources.stop_requested and client.resources.engine_dead
        with pytest.raises(EngineDeadError):
            await add(client, "c")
        client.shutdown()
        assert engine.close_calls == 1  # idempotent

    run(scenario())


def test_shutdown_from_another_thread_still_answers_the_loop(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        await add(client, "a")
        await asyncio.to_thread(client.shutdown)
        outputs = by_id(await asyncio.wait_for(client.get_output_async(), 5))
        assert outputs["a"].finish_reason == FinishReason.ABORT
        assert engine.close_calls == 1

    run(scenario())


def test_shutdown_timeout_bounds_a_slow_native_close(vllm_config):
    release = threading.Event()

    async def scenario():
        client, engine = make_client(vllm_config)
        real_close = engine.close

        def slow_close():
            release.wait(10)
            real_close()

        engine.close = slow_close
        started_at = time.monotonic()
        client.shutdown(timeout=0.05)
        assert time.monotonic() - started_at < 2  # returned without the join
        release.set()
        await wait_until(lambda: engine.close_calls == 1)

    run(scenario())


def test_shutdown_reports_a_failed_native_close(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)

        def failing_close():
            raise RuntimeError("rank thread panicked")

        engine.close = failing_close
        with pytest.raises(RuntimeError, match="rank thread panicked"):
            client.shutdown()

    run(scenario())


def test_prefix_cache_reset_semantics(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        assert await client.reset_prefix_cache_async() is True
        assert engine.reset_calls == 1
        await add(client, "a")
        assert await client.reset_prefix_cache_async() is False  # busy: native untouched
        assert engine.reset_calls == 1
        with pytest.raises(UltraFastUnsupportedError, match="reset_running_requests"):
            await client.reset_prefix_cache_async(reset_running_requests=True)
        engine.running = False
        with pytest.raises(EngineDeadError):
            await client.reset_prefix_cache_async()

    run(scenario())


def test_native_busy_still_makes_reset_false(vllm_config):
    async def scenario():
        client, engine = make_client(vllm_config)
        engine.reset_prefix_cache = lambda: False  # e.g. a job still finishing natively
        assert await client.reset_prefix_cache_async() is False

    run(scenario())


def test_capabilities_and_unsupported_features(vllm_config):
    async def scenario():
        client, _ = make_client(vllm_config)
        assert await client.get_supported_tasks_async() == ("generate",)
        assert client.engine_ranks_managed == [0]
        assert client.get_kv_event_sources() == {}
        assert await client.is_sleeping_async() is False
        assert await client.is_scheduler_paused_async() is False
        assert await client.reset_mm_cache_async() is None
        assert await client.reset_encoder_cache_async() is None
        for name, args in [
            ("sleep_async", ()),
            ("wake_up_async", ()),
            ("pause_generation_async", ()),
            ("resume_scheduler_async", ()),
            ("profile_async", ()),
            ("collective_rpc_async", ("m",)),
            ("add_lora_async", (None,)),
            ("checkpoint_prepare_async", ("wait",)),
            ("set_weight_version_async", ("v",)),
            ("handle_fault", (None,)),
        ]:
            with pytest.raises(UltraFastUnsupportedError):
                await getattr(client, name)(*args)

    run(scenario())


# -- construction ---------------------------------------------------------------


def start(vllm_config, **kwargs):
    kwargs.setdefault("log_stats", False)
    return create_engine_core_client(vllm_config=vllm_config, executor_class=object, **kwargs)


def test_missing_extension_is_a_startup_failure_not_a_fallback(vllm_config, monkeypatch):
    monkeypatch.setitem(sys.modules, "ultrafast_native", None)  # import raises
    with pytest.raises(UltraFastStartupError, match="not falling back"):
        start(vllm_config)


def test_engine_start_failure_is_reported(vllm_config, monkeypatch):
    class Module:
        @staticmethod
        def Engine(*args):  # noqa: N802
            raise RuntimeError("no such checkpoint")

    monkeypatch.setitem(sys.modules, "ultrafast_native", Module)
    with pytest.raises(UltraFastStartupError, match="no such checkpoint"):
        start(vllm_config)


def test_engine_not_running_after_start_is_closed_and_reported(vllm_config, monkeypatch):
    engines = []

    class Module:
        @staticmethod
        def Engine(*args):  # noqa: N802
            engine = FakeEngine(*args)
            engine.running = False
            engines.append(engine)
            return engine

    monkeypatch.setitem(sys.modules, "ultrafast_native", Module)
    with pytest.raises(UltraFastStartupError, match="not running"):
        start(vllm_config)
    assert engines[0].close_calls == 1


def test_construction_passes_real_values_to_the_engine(vllm_config, monkeypatch):
    seen = []

    class Module:
        @staticmethod
        def Engine(*args):  # noqa: N802
            engine = FakeEngine(*args)
            seen.append(args)
            return engine

    monkeypatch.setitem(sys.modules, "ultrafast_native", Module)
    monkeypatch.setenv("ULTRAFAST_MAX_PENDING_TOKENS", "7")
    client = start(vllm_config)
    checkpoint, gpus, max_seq, chunk = seen[0]
    assert checkpoint == vllm_config.model_config.model
    assert gpus == [0] and max_seq == 256 + 64 and chunk == 128
    assert client.settings.max_pending_tokens == 7


def test_bad_topology_fails_before_the_engine_starts(vllm_config, monkeypatch):
    class Module:
        @staticmethod
        def Engine(*args):  # noqa: N802
            raise AssertionError("must not start")

    monkeypatch.setitem(sys.modules, "ultrafast_native", Module)
    with pytest.raises(UltraFastConfigError, match="client_addresses"):
        start(vllm_config, client_addresses={"input_address": "x"})
