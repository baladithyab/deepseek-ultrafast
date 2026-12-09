"""The construction seam, end to end through real vLLM `AsyncLLM` code.

The patched `async_llm.py` is built from the installed file's exact bytes, a real
`VllmConfig` and renderer are created from a throwaway local checkpoint, and the
native engine is the Python test double. So `AsyncLLM`, `InputProcessor`,
`OutputProcessor`, the detokenizer and every vLLM type are real; only the engine
is a double. This proves how outputs map into `RequestOutput`, not that the Rust
engine does anything.
"""

from __future__ import annotations

import asyncio
import sys

import pytest

from fake_native import FakeEngine, FakeNativeModule, Script
from helpers import load_patched_async_llm, require_vllm, run, wait_until
from tiny_model import EOS_ID, make_tiny_checkpoint

require_vllm()

from vllm import TokensPrompt  # noqa: E402
from vllm.engine.arg_utils import AsyncEngineArgs  # noqa: E402
from vllm.exceptions import VLLMValidationError  # noqa: E402
from vllm.sampling_params import RequestOutputKind, SamplingParams  # noqa: E402
from vllm.v1.engine.exceptions import EngineDeadError  # noqa: E402

PROMPT = [5, 6, 7, 8]
MAX_MODEL_LEN = 256


@pytest.fixture
def seam(tmp_path, monkeypatch):
    """Build a patched `AsyncLLM` over the test double; returns a factory."""
    checkpoint = make_tiny_checkpoint(tmp_path / "ckpt")
    patched = load_patched_async_llm(tmp_path)
    module = FakeNativeModule()
    monkeypatch.setitem(sys.modules, "ultrafast_native", module)
    monkeypatch.setenv("ULTRAFAST_NATIVE_ENGINE", "1")
    monkeypatch.delenv("ULTRAFAST_CHECKPOINT", raising=False)
    monkeypatch.delenv("ULTRAFAST_GPUS", raising=False)

    created = []

    def build(*, script=None, log_stats=False, stat_loggers=None, **engine_args):
        if script is not None:
            module.engine_factory = lambda *a: _engine_with(script, *a)
        kwargs = dict(
            model=str(checkpoint),
            tokenizer=str(checkpoint),
            max_model_len=MAX_MODEL_LEN,
            max_num_seqs=1,
            max_num_batched_tokens=128,
            max_num_queued_reqs=8,
            enable_prefix_caching=False,
            tensor_parallel_size=1,
        )
        kwargs.update(engine_args)
        vllm_config = AsyncEngineArgs(**kwargs).create_engine_config()
        llm = patched.AsyncLLM.from_vllm_config(
            vllm_config, disable_log_stats=not log_stats, stat_loggers=stat_loggers
        )
        created.append(llm)
        return llm

    build.module = module
    build.patched = patched
    yield build
    for llm in created:
        llm.shutdown()


def _engine_with(script, *args):
    return FakeEngine(*args, script=script)


def collect(llm, token_ids, params, request_id):
    async def go():
        outputs = []
        async for output in llm.generate(TokensPrompt(prompt_token_ids=token_ids), params, request_id):
            outputs.append(output)
        return outputs

    return go()


def delta_params(**kwargs):
    kwargs.setdefault("max_tokens", 8)
    return SamplingParams(output_kind=RequestOutputKind.DELTA, **kwargs)


def test_switch_selects_the_shim_and_passes_real_startup_values(seam):
    async def scenario():
        llm = seam()
        core = llm.engine_core
        assert type(core).__name__ == "UltraFastEngineCoreClient"
        engine = seam.module.last
        assert engine.checkpoint.endswith("ckpt")
        assert engine.gpus == [0]
        assert engine.max_seq == MAX_MODEL_LEN + 64  # speculative headroom
        assert engine.chunk == 128
        # Unknown capacity stays unknown: no invented block count.
        assert llm.vllm_config.cache_config.num_gpu_blocks is None
        assert llm.vllm_config.cache_config.kv_cache_size_tokens is None
        assert core.engine_ranks_managed == [0]
        assert not llm.errored

    run(scenario())


def test_stock_mode_never_imports_the_adapter(seam, monkeypatch):
    """Switch off: the shim is never touched, and stock construction runs."""
    monkeypatch.setenv("ULTRAFAST_NATIVE_ENGINE", "0")
    monkeypatch.delitem(sys.modules, "ultrafast_native")
    monkeypatch.delitem(sys.modules, "ultrafast_vllm_adapter", raising=False)
    monkeypatch.delitem(sys.modules, "ultrafast_vllm_adapter.client", raising=False)

    reached_stock = []

    class StockReached(Exception):
        pass

    def fake_make_async_mp_client(**kwargs):
        reached_stock.append(sorted(kwargs))
        raise StockReached

    patched = seam.patched
    monkeypatch.setattr(
        patched.EngineCoreClient, "make_async_mp_client", staticmethod(fake_make_async_mp_client)
    )

    async def scenario():
        with pytest.raises(StockReached):
            seam()

    run(scenario())
    assert reached_stock == [
        [
            "client_addresses",
            "client_count",
            "client_index",
            "executor_class",
            "log_stats",
            "renderer",
            "vllm_config",
        ]
    ]
    assert "ultrafast_vllm_adapter" not in sys.modules


def test_invalid_switch_value_fails_instead_of_serving_stock(seam, monkeypatch):
    monkeypatch.setenv("ULTRAFAST_NATIVE_ENGINE", "yes")

    async def scenario():
        with pytest.raises(ValueError, match="ULTRAFAST_NATIVE_ENGINE"):
            seam()

    run(scenario())


def test_deltas_text_and_usage_map_into_request_outputs(seam):
    tokens = [10, 11, 12, 13, 14]

    async def scenario():
        llm = seam(script=lambda job: Script(tokens=tokens, batch=2, cached_tokens=3))
        outputs = await collect(llm, PROMPT, delta_params(max_tokens=5), "req-1")
        ids = [t for o in outputs for t in o.outputs[0].token_ids]
        assert ids == tokens  # each token delivered exactly once
        text = "".join(o.outputs[0].text for o in outputs)
        assert text == llm.tokenizer.decode(tokens)
        assert [o.finished for o in outputs] == [False] * (len(outputs) - 1) + [True]
        assert outputs[-1].outputs[0].finish_reason == "length"
        # `Started` rode on the first token: prompt stats reach RequestOutput.
        assert outputs[0].num_cached_tokens == 3
        assert all(o.num_cached_tokens == 3 for o in outputs)
        assert outputs[0].prompt_token_ids == PROMPT
        assert llm.output_processor.get_num_unfinished_requests() == 0
        assert llm.engine_core._active == {}

    run(scenario())


@pytest.mark.parametrize(
    ("salt", "skip_reading", "expected"),
    [("tenant-scope", False, "tenant-scope"), ("tenant-scope", True, None), (None, False, None)],
)
def test_generate_carries_effective_cache_scope_to_native(seam, salt, skip_reading, expected):
    async def scenario():
        llm = seam()
        prompt = TokensPrompt(prompt_token_ids=PROMPT, cache_salt=salt)
        params = delta_params(max_tokens=1, skip_reading_prefix_cache=skip_reading)
        outputs = [out async for out in llm.generate(prompt, params, "scope-check")]
        assert outputs[-1].finished
        submitted, = seam.module.last.submitted
        assert submitted.cache_scope == expected

    run(scenario())


@pytest.mark.parametrize(
    ("salt", "skip_reading", "expected"),
    [(None, False, "deployment"), ("tenant-scope", False, "tenant-scope"), (None, True, None)],
)
def test_salt_less_requests_share_the_configured_default_scope(seam, monkeypatch, salt, skip_reading, expected):
    monkeypatch.setenv("ULTRAFAST_DEFAULT_CACHE_SCOPE", "deployment")

    async def scenario():
        llm = seam()
        prompt = TokensPrompt(prompt_token_ids=PROMPT, cache_salt=salt)
        params = delta_params(max_tokens=1, skip_reading_prefix_cache=skip_reading)
        outputs = [out async for out in llm.generate(prompt, params, "default-scope")]
        assert outputs[-1].finished
        submitted, = seam.module.last.submitted
        assert submitted.cache_scope == expected

    run(scenario())


def test_harness_prefix_caching_is_turned_off_and_requests_still_scope(seam):
    """BIS's harness forces `enable_prefix_caching=True`; startup must not fail on it."""

    async def scenario():
        llm = seam(enable_prefix_caching=True)
        assert llm.vllm_config.cache_config.enable_prefix_caching is False
        prompt = TokensPrompt(prompt_token_ids=PROMPT, cache_salt="tenant-scope")
        outputs = [out async for out in llm.generate(prompt, delta_params(max_tokens=1), "pc-on")]
        assert outputs[-1].finished
        submitted, = seam.module.last.submitted
        assert submitted.cache_scope == "tenant-scope"

    run(scenario())


def test_final_only_and_cumulative_output_kinds(seam):
    tokens = [10, 11, 12, 13]

    async def scenario():
        llm = seam(script=lambda job: Script(tokens=tokens, batch=2))
        final = await collect(
            llm,
            PROMPT,
            SamplingParams(output_kind=RequestOutputKind.FINAL_ONLY, max_tokens=4),
            "final",
        )
        assert len(final) == 1
        assert list(final[0].outputs[0].token_ids) == tokens
        cumulative = await collect(
            llm,
            PROMPT,
            SamplingParams(output_kind=RequestOutputKind.CUMULATIVE, max_tokens=4),
            "cumulative",
        )
        assert list(cumulative[-1].outputs[0].token_ids) == tokens
        assert cumulative[-1].outputs[0].text == llm.tokenizer.decode(tokens)

    run(scenario())


def test_eos_stop_keeps_the_token_but_not_its_text(seam):
    async def scenario():
        llm = seam(script=lambda job: Script(tokens=[10, 11, EOS_ID, 12], batch=3))
        params = delta_params(max_tokens=8, skip_special_tokens=False)
        outputs = await collect(llm, PROMPT, params, "eos")
        ids = [t for o in outputs for t in o.outputs[0].token_ids]
        assert ids == [10, 11, EOS_ID]  # the stop token counts, nothing after it
        final = outputs[-1]
        assert final.finished and final.outputs[0].finish_reason == "stop"
        assert final.outputs[0].stop_reason is None  # EOS, not a custom stop token
        # Same as stock vLLM: a stop-terminated last token adds no text, even with
        # skip_special_tokens=False.
        text = "".join(o.outputs[0].text for o in outputs)
        assert text == llm.tokenizer.decode([10, 11])

    run(scenario())


def test_custom_stop_token_reports_stop_reason(seam):
    async def scenario():
        llm = seam(script=lambda job: Script(tokens=[10, 11, 12, 13], batch=2))
        outputs = await collect(llm, PROMPT, delta_params(max_tokens=8, stop_token_ids=[12]), "stop")
        final = outputs[-1]
        assert [t for o in outputs for t in o.outputs[0].token_ids] == [10, 11, 12]
        assert final.outputs[0].finish_reason == "stop"
        assert final.outputs[0].stop_reason == 12
        engine = seam.module.last
        assert engine.submitted[0].stop_token_ids == [EOS_ID, 12]  # native EOS + custom

    run(scenario())


def test_signed_seed_wraps_and_unset_seed_is_drawn(seam):
    async def scenario():
        llm = seam(script=lambda job: Script(tokens=[10]))
        await collect(llm, PROMPT, delta_params(max_tokens=1, seed=-2), "neg")
        await collect(llm, PROMPT, delta_params(max_tokens=1, seed=7), "pos")
        await collect(llm, PROMPT, delta_params(max_tokens=1), "none")
        seeds = [job.seed for job in seam.module.last.submitted]
        assert seeds[0] == (1 << 64) - 2  # -1 is vLLM's "unset" and never reaches us
        assert seeds[1] == 7
        assert 0 <= seeds[2] < (1 << 64)

    run(scenario())


@pytest.mark.parametrize(
    ("params", "parameter"),
    [
        (dict(n=2), "n"),
        (dict(temperature=0.5), "temperature"),
        (dict(top_p=0.9), "top_p"),
        (dict(top_k=5), "top_k"),
        (dict(stop=["x"]), "stop"),
        (dict(logprobs=1), "logprobs"),
        (dict(presence_penalty=0.5), "presence_penalty"),
        (dict(min_tokens=2), "min_tokens"),
        (dict(ignore_eos=True), "ignore_eos"),
        (dict(seed=3, logit_bias={1: 1.0}), "logit_bias"),
    ],
)
def test_unsupported_controls_fail_before_native_submit_and_leak_nothing(seam, params, parameter):
    async def scenario():
        llm = seam()
        with pytest.raises(VLLMValidationError) as excinfo:
            await collect(llm, PROMPT, delta_params(**params), "bad")
        assert excinfo.value.parameter == parameter
        assert seam.module.last.submitted == []  # never reached the engine
        assert llm.output_processor.get_num_unfinished_requests() == 0
        assert llm.engine_core._active == {}

    run(scenario())


def test_n_greater_than_one_is_rejected_above_child_expansion(seam):
    """vLLM expands n into children above the client; the early check sees it."""

    async def scenario():
        llm = seam()
        with pytest.raises(VLLMValidationError, match="n > 1"):
            await collect(llm, PROMPT, delta_params(n=3), "fan-out")
        assert seam.module.last.submitted == []
        assert llm.output_processor.get_num_unfinished_requests() == 0

    run(scenario())


def test_client_abort_cancels_natively_and_the_next_request_runs(seam):
    async def scenario():
        llm = seam(script=lambda job: Script(tokens=list(range(2, 40)) * 4, batch=1, delay=0.01))
        engine = seam.module.last
        seen = asyncio.Event()

        async def consume():
            async for _ in llm.generate(TokensPrompt(prompt_token_ids=PROMPT), delta_params(max_tokens=100), "a"):
                seen.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(seen.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        internal = engine.submitted[0].request_id
        assert internal.startswith("a-")  # vLLM's randomized internal id
        assert internal in engine.cancel_calls
        await wait_until(lambda: not llm.engine_core._active)
        assert llm.output_processor.get_num_unfinished_requests() == 0
        # The slot is free: a following request completes normally.
        engine.script = lambda job: Script(tokens=[10, 11])
        outputs = await collect(llm, PROMPT, delta_params(max_tokens=2), "b")
        assert outputs[-1].finished

    run(scenario())


def test_requests_queue_behind_the_single_running_slot(seam):
    async def scenario():
        llm = seam(script=lambda job: Script(tokens=[10, 11, 12], batch=1, delay=0.01))
        results = await asyncio.gather(
            *(collect(llm, PROMPT, delta_params(max_tokens=3), f"r{i}") for i in range(3))
        )
        for outputs in results:
            assert [t for o in outputs for t in o.outputs[0].token_ids] == [10, 11, 12]
            assert outputs[-1].finished
        assert len(seam.module.last.submitted) == 3

    run(scenario())


def test_native_runtime_stopping_fails_in_flight_requests_with_engine_dead(seam):
    async def scenario():
        llm = seam(script=lambda job: Script(tokens=list(range(2, 40)) * 4, batch=1, delay=0.01))
        engine = seam.module.last
        seen = asyncio.Event()

        async def consume():
            async for _ in llm.generate(TokensPrompt(prompt_token_ids=PROMPT), delta_params(max_tokens=100), "x"):
                seen.set()

        task = asyncio.create_task(consume())
        await asyncio.wait_for(seen.wait(), 5)
        engine.running = False
        engine.drop_streams_on_close = True
        engine.streams[engine.submitted[0].request_id].fail()
        with pytest.raises(EngineDeadError):
            await asyncio.wait_for(task, 5)
        assert llm.errored
        with pytest.raises(EngineDeadError):
            await collect(llm, PROMPT, delta_params(max_tokens=1), "later")

    run(scenario())


def test_one_broken_stream_fails_only_its_request(seam):
    async def scenario():
        llm = seam(script=lambda job: Script(tokens=[10, 11, 12], batch=1, delay=0.01))
        engine = seam.module.last
        first_seen = asyncio.Event()

        async def broken():
            async for _ in llm.generate(TokensPrompt(prompt_token_ids=PROMPT), delta_params(max_tokens=3), "bad"):
                first_seen.set()

        bad = asyncio.create_task(broken())
        await asyncio.wait_for(first_seen.wait(), 5)
        good = asyncio.create_task(collect(llm, PROMPT, delta_params(max_tokens=3), "good"))
        # The engine stays up; only this request's stream drops.
        engine.streams[engine.submitted[0].request_id].fail()
        from vllm.exceptions import GenerationError

        with pytest.raises(GenerationError, match="native stream ended"):
            await asyncio.wait_for(bad, 5)
        outputs = await asyncio.wait_for(good, 5)
        assert [t for o in outputs for t in o.outputs[0].token_ids] == [10, 11, 12]
        assert not llm.errored

    run(scenario())


def test_health_and_shutdown(seam):
    async def scenario():
        llm = seam()
        engine = seam.module.last
        await llm.check_health()
        assert not llm.errored
        assert await llm.reset_prefix_cache() is True  # idle: really cleared
        assert engine.reset_calls == 1
        with pytest.raises(NotImplementedError, match="reset_running_requests"):
            await llm.reset_prefix_cache(reset_running_requests=True)
        llm.shutdown()
        assert engine.close_calls == 1
        assert llm.engine_core.resources.stop_requested
        assert llm.errored
        with pytest.raises(EngineDeadError):
            await llm.check_health()
        with pytest.raises(EngineDeadError):
            await collect(llm, PROMPT, delta_params(max_tokens=1), "after")
        llm.shutdown()  # idempotent
        assert engine.close_calls == 1

    run(scenario())


def test_unsupported_engine_features_raise_instead_of_succeeding(seam):
    async def scenario():
        llm = seam()
        with pytest.raises(NotImplementedError, match="sleep"):
            await llm.sleep()
        with pytest.raises(NotImplementedError, match="collective_rpc"):
            await llm.collective_rpc("anything")
        with pytest.raises(NotImplementedError, match="add_lora"):
            await llm.add_lora(None)

    run(scenario())


def test_topology_violations_fail_startup_without_starting_the_engine(seam):
    async def scenario():
        from ultrafast_vllm_adapter.errors import UltraFastConfigError

        with pytest.raises(UltraFastConfigError, match="max_num_seqs"):
            seam(max_num_seqs=4)
        assert seam.module.last is None  # no engine was constructed

    run(scenario())


def test_invalid_checkpoint_fails_startup_and_does_not_fall_back(seam, monkeypatch, tmp_path):
    monkeypatch.setenv("ULTRAFAST_CHECKPOINT", str(tmp_path / "missing"))

    async def scenario():
        from ultrafast_vllm_adapter.errors import UltraFastConfigError

        with pytest.raises(UltraFastConfigError, match="not a local directory"):
            seam()
        assert seam.module.last is None

    run(scenario())


def test_streaming_input_prompts_are_rejected_without_leaking_state(seam):
    from vllm.engine.protocol import StreamingInput

    async def prompts():
        yield StreamingInput(prompt=TokensPrompt(prompt_token_ids=PROMPT))

    async def scenario():
        llm = seam()
        with pytest.raises(VLLMValidationError) as excinfo:
            async for _ in llm.generate(prompts(), delta_params(max_tokens=2), "stream-in"):
                pass
        assert excinfo.value.parameter == "resumable"
        assert seam.module.last.submitted == []
        assert llm.output_processor.get_num_unfinished_requests() == 0

    run(scenario())


def test_stat_loggers_run_with_real_iteration_stats_and_no_scheduler_stats(seam):
    """vLLM builds its logger manager even though the engine has no scheduler stats."""
    from vllm.v1.metrics.loggers import StatLoggerBase

    class Recorder(StatLoggerBase):
        records = []
        initialized = 0

        def __init__(self, vllm_config, engine_index=0):
            self.engine_index = engine_index

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            Recorder.records.append((scheduler_stats, iteration_stats, engine_idx))

        def log_engine_initialized(self):
            Recorder.initialized += 1

    async def scenario():
        llm = seam(
            script=lambda job: Script(tokens=[10, 11, 12], batch=2, cached_tokens=1),
            log_stats=True,
            stat_loggers=[Recorder],
        )
        assert llm.logger_manager is not None
        assert Recorder.initialized == 1
        outputs = await collect(llm, PROMPT, delta_params(max_tokens=3), "logged")
        assert outputs[-1].finished
        records = [r for r in Recorder.records if r[1] is not None]
        assert records and all(r[0] is None for r in Recorder.records)  # no stats invented
        assert all(r[2] == 0 for r in Recorder.records)  # engine index 0
        assert sum(r[1].num_generation_tokens for r in records) == 3
        assert sum(r[1].prompt_token_stats.total for r in records) == len(PROMPT)
        assert sum(r[1].prompt_token_stats.cached_tokens for r in records) == 1
        finished = [f for r in records for f in r[1].finished_requests]
        assert len(finished) == 1 and finished[0].num_cached_tokens == 1

    run(scenario())
