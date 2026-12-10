"""Engine conformance against a real checkpoint. Linux with CUDA only; skipped everywhere else.

Nothing here has been run: it needs the model on disk and the GPUs named below.

    ULTRAFAST_NATIVE_CKPT=/models ULTRAFAST_NATIVE_GPUS=0,1,2,3 pytest crates/python/tests/test_engine.py -v

Optional: ULTRAFAST_NATIVE_MAX_SEQ (default 65536), ULTRAFAST_NATIVE_CHUNK (default 8192),
ULTRAFAST_NATIVE_LONG_PROMPT_IDS (a JSON list of token ids whose completion runs long, for the slow-consumer test).

The engine is a once-per-process singleton, so the tests share one instance and the last test closes it. Ids come from
the public tokenizer for deepseek-ai/DeepSeek-V4.1-Flash (docs/BIS-VLLM-ADAPTER.md, section 9).
"""

import asyncio
import json
import os
import sys
import time

import pytest

import ultrafast_native as native

CKPT = os.environ.get("ULTRAFAST_NATIVE_CKPT")

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not native.ENGINE_AVAILABLE or not CKPT,
    reason="needs a Linux build with the engine and ULTRAFAST_NATIVE_CKPT pointing at the checkpoint",
)

HELLO = [19923, 14, 2058, 3]  # "Hello, world!"
CAPITAL = [671, 6102, 294, 8760, 344]  # "The capital of France is"
IMAGE_PLACEHOLDER = 129264
MAX_SEQ = int(os.environ.get("ULTRAFAST_NATIVE_MAX_SEQ", "65536"))
WAIT = 120  # seconds any one event may take, so a hang fails instead of stalling the run


@pytest.fixture(scope="module")
def engine():
    gpus = [int(g) for g in os.environ.get("ULTRAFAST_NATIVE_GPUS", "0,1,2,3").split(",")]
    eng = native.Engine(CKPT, gpus, MAX_SEQ, int(os.environ.get("ULTRAFAST_NATIVE_CHUNK", "8192")))
    yield eng
    eng.close()


async def next_event(stream):
    return await asyncio.wait_for(stream.next_event(), WAIT)


async def drain(stream):
    """Every event up to and including the terminal None."""
    events = []
    while (event := await next_event(stream)) is not None:
        events.append(event)
    return events


def run(coro):
    return asyncio.run(coro)


def submit(engine, request_id, tokens=HELLO, max_tokens=16, seed=7, stops=(), *, cache_scope=None):
    return engine.submit(request_id, list(tokens), max_tokens, seed, list(stops), cache_scope=cache_scope)


def terminal(events):
    done = [e for e in events if e.kind == "done"]
    assert len(done) == 1, [e.kind for e in events]
    assert events[-1] is done[0], "done must be the last event"
    return done[0]


def test_one_request_streams_started_tokens_done_then_none(engine):
    assert engine.is_running()

    async def go():
        stream = submit(engine, "contract", max_tokens=24)
        events = await drain(stream)
        assert await next_event(stream) is None  # None repeats
        return events

    events = run(go())
    assert events[0].kind == "started"
    assert events[0].prompt_tokens == len(HELLO)
    assert events[0].cached_tokens == 0
    assert events[0].token_ids is None and events[0].finish_reason is None
    done = terminal(events)
    assert done.finish_reason in ("stop", "length")
    assert done.token_ids is None and done.prompt_tokens is None
    tokens = [t for e in events if e.kind == "tokens" for t in e.token_ids]
    assert len(tokens) == done.completion_tokens <= 24
    assert all(isinstance(t, int) for t in tokens)
    if done.finish_reason == "length":
        assert done.completion_tokens == 24


def test_a_max_tokens_beyond_the_engine_limit_is_clamped_not_refused(engine):
    async def go():
        stream = submit(engine, "clamp", max_tokens=10**12)
        stream.cancel()  # do not generate the engine's whole output budget
        return await drain(stream)

    assert terminal(run(go())).finish_reason in ("cancelled", "stop", "length")


def test_invalid_requests_raise_value_error_and_leak_nothing(engine):
    bad = [
        dict(request_id=""),
        dict(tokens=[]),
        dict(tokens=[-1]),
        dict(tokens=[10**9]),
        dict(tokens=[IMAGE_PLACEHOLDER]),
        dict(tokens=[5] * MAX_SEQ),  # leaves no room for output
        dict(max_tokens=0),
        dict(max_tokens=-5),
        dict(stops=[-3]),
        dict(stops=[10**9]),
    ]
    for case in bad:
        args = dict(request_id="bad", tokens=HELLO, max_tokens=8, seed=1, stops=()) | case
        with pytest.raises(ValueError):
            submit(engine, **args)
    with pytest.raises(OverflowError):  # the caller wraps a signed seed into u64
        submit(engine, "bad", seed=-1)
    # The same id and seed wrapped by the caller are fine, and nothing above reserved the id or the engine.
    run(drain(submit(engine, "bad", seed=-1 & (2**64 - 1))))
    assert engine.reset_prefix_cache() is True


def test_a_live_request_id_is_reserved_and_reusable_once_the_stream_returns_none(engine):
    async def go():
        first = submit(engine, "dup", max_tokens=10**6)
        with pytest.raises(ValueError):
            submit(engine, "dup")
        assert engine.cancel("dup") is True
        events = await drain(first)
        assert terminal(events).finish_reason in ("cancelled", "stop", "length")
        # None is the release barrier: the id is free and the engine no longer holds the request.
        assert engine.cancel("dup") is False
        return await drain(submit(engine, "dup"))

    terminal(run(go()))


def test_cancel_in_flight_frees_the_slot_for_the_next_request(engine):
    async def go():
        stream = submit(engine, "cancel-mid", max_tokens=10**6)
        while (event := await next_event(stream)).kind != "tokens":
            pass
        stream.cancel()
        done = terminal([event] + await drain(stream))
        assert done.finish_reason in ("cancelled", "stop", "length")
        return await drain(submit(engine, "after-cancel", max_tokens=8))

    terminal(run(go()))


def test_a_dropped_stream_cancels_and_its_id_returns_once_the_engine_lets_go(engine):
    async def go():
        stream = submit(engine, "dropped", max_tokens=10**6)
        assert (await next_event(stream)).kind == "started"
        del stream  # cancels; the id stays reserved until the engine drops the job
        deadline = time.monotonic() + WAIT
        while True:
            try:
                return await drain(submit(engine, "dropped", max_tokens=8))
            except ValueError:
                assert time.monotonic() < deadline, "the engine never released the dropped request"
                await asyncio.sleep(0.05)

    terminal(run(go()))


def test_reset_is_false_while_any_request_is_active_and_true_once_idle(engine):
    async def go():
        stream = submit(engine, "busy", max_tokens=10**6)
        assert engine.reset_prefix_cache() is False  # queued or running
        assert (await next_event(stream)).kind == "started"
        assert engine.reset_prefix_cache() is False  # running
        stream.cancel()
        await drain(stream)
        return engine.reset_prefix_cache()

    assert run(go()) is True



def test_local_prefix_reuse_is_scope_isolated_and_reset_invalidates_it(engine):
    prefix = [0, *HELLO * 80]  # 321 tokens: at least MIN_SNAPSHOT_TOKENS, so its capture is stored
    extended = [*prefix, CAPITAL[0]]

    async def cached(request_id, prompt, scope):
        events = await drain(submit(engine, request_id, prompt, max_tokens=1, cache_scope=scope))
        assert events[0].prompt_tokens == len(prompt)
        terminal(events)
        return events[0].cached_tokens

    async def go():
        assert engine.reset_prefix_cache() is True
        assert await cached("warm", prefix, "test-scope") == 0
        assert await cached("other", extended, "different-scope") == 0
        assert await cached("anonymous", extended, None) == 0
        assert await cached("anonymous", extended, "") == 0
        assert await cached("extend", extended, "test-scope") == len(prefix)
        assert await cached("unrelated", CAPITAL, "test-scope") == 0
        # A request shorter than MIN_SNAPSHOT_TOKENS is not captured, so it leaves the long snapshot in place.
        assert await cached("after-short", extended, "test-scope") == len(prefix)
        assert engine.reset_prefix_cache() is True
        assert await cached("after-reset", extended, "test-scope") == 0

    run(go())


@pytest.mark.skipif(os.environ.get("ULTRAFAST_KV_EVENTS") != "1", reason="requires the vLLM adapter and ZeroMQ")
def test_one_worker_publishes_the_prefix_it_can_restore_then_removes_it(engine):
    import msgspec
    import zmq
    from ultrafast_vllm_adapter.kv_events import SnapshotEventBridge
    from vllm.config import KVEventsConfig

    block_size = 32
    prefix = [0, *HELLO * 80]  # 321 tokens: at least MIN_SNAPSHOT_TOKENS, so its capture is stored
    extended = [*prefix, CAPITAL[0]]
    unrelated = CAPITAL * 60  # 300 tokens: long enough to replace the snapshot
    blocks = len(prefix) // block_size
    scope = "wire-smoke"
    endpoint = "inproc://ultrafast-native-kv-smoke"
    context = zmq.Context.instance()
    assert engine.reset_prefix_cache() is True

    def cached(request_id, prompt, cache_scope):
        events = run(drain(submit(engine, request_id, prompt, max_tokens=1, cache_scope=cache_scope)))
        assert events[0].prompt_tokens == len(prompt)
        terminal(events)
        return events[0].cached_tokens

    with context.socket(zmq.SUB) as subscriber:
        subscriber.setsockopt(zmq.SUBSCRIBE, b"")
        subscriber.connect(endpoint)
        config = KVEventsConfig(enable_kv_cache_events=True, publisher="zmq", endpoint=endpoint)
        bridge = SnapshotEventBridge(engine, config, block_size)
        sequence = -1

        def wait_for_event(kind, predicate=lambda event: True):
            nonlocal sequence
            deadline = time.monotonic() + WAIT
            while subscriber.poll(max(0, int((deadline - time.monotonic()) * 1000))):
                _, seq, payload = subscriber.recv_multipart()
                next_sequence = int.from_bytes(seq, "big")
                assert next_sequence > sequence
                sequence = next_sequence
                _, events, rank = msgspec.msgpack.decode(payload)
                assert rank == 0
                for event in events:
                    if event["type"] == kind and predicate(event):
                        return event
            pytest.fail(f"no {kind} event matched on the worker's ZMQ stream")

        try:
            assert cached("wire-cold", prefix, scope) == 0
            stored = wait_for_event("BlockStored", lambda event: event.get("cache_salt") == scope)
            assert stored["block_size"] == block_size
            assert stored["token_ids"] == prefix[: blocks * block_size]
            assert stored["medium"] == "CPU_TIER1"
            assert len(stored["block_hashes"]) == blocks
            assert cached("wire-warm", extended, scope) == len(prefix)
            assert cached("wire-boundary", prefix[:64], scope) == 63
            assert cached("wire-other", extended, "other-wire-scope") == 0
            assert cached("wire-replace", unrelated, scope) == 0
            wait_for_event(
                "BlockRemoved", lambda event: sorted(event["block_hashes"]) == sorted(stored["block_hashes"])
            )
            assert engine.reset_prefix_cache() is True
            wait_for_event("AllBlocksCleared")
            assert cached("wire-after-reset", extended, scope) == 0
        finally:
            bridge.close()


def test_requests_queue_behind_the_single_running_slot(engine):
    async def go():
        streams = [submit(engine, f"q{i}", max_tokens=12) for i in range(3)]
        return await asyncio.gather(*(drain(s) for s in streams))

    for events in run(go()):
        assert terminal(events).completion_tokens <= 12


def test_a_slow_consumer_fails_with_runtime_error_instead_of_stalling_the_engine(engine):
    long_prompt = os.environ.get("ULTRAFAST_NATIVE_LONG_PROMPT_IDS")
    if not long_prompt:
        pytest.skip("set ULTRAFAST_NATIVE_LONG_PROMPT_IDS to a prompt whose completion runs for thousands of tokens")

    async def go():
        stream = submit(engine, "slow", tokens=json.loads(long_prompt), max_tokens=100_000)
        await asyncio.sleep(30)  # far longer than the event buffer holds at the decode rate
        try:
            events = await drain(stream)
        except RuntimeError as error:
            assert "overflowed" in str(error)
            assert await next_event(stream) is None  # waits for the release, then ends
            return True
        return events  # finished inside the buffer: nothing to prove

    outcome = run(go())
    if outcome is not True:
        pytest.skip("the request completed within the event buffer; use a longer completion")
    # The cancelled request freed the engine.
    terminal(run(drain(submit(engine, "after-slow", max_tokens=8))))


def test_zz_close_cancels_live_requests_is_final_and_idempotent(engine):
    async def go():
        stream = submit(engine, "closing", max_tokens=10**6)
        assert (await next_event(stream)).kind == "started"
        await asyncio.to_thread(engine.close)  # blocks until the runtime has drained and exited
        events = await drain(stream)
        assert terminal(events).finish_reason in ("cancelled", "stop", "length")

    run(go())
    engine.close()  # again: no error, nothing left to join
    assert engine.is_running() is False
    with pytest.raises(RuntimeError):
        submit(engine, "late")
    with pytest.raises(RuntimeError):
        engine.reset_prefix_cache()
    assert engine.cancel("closing") is False
    # The runtime is a once-per-process singleton: a new engine cannot be started after this one.
    with pytest.raises(RuntimeError):
        native.Engine(CKPT, [0], MAX_SEQ, 8192)
