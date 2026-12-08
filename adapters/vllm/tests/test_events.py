"""Native event stream -> vLLM `EngineCoreOutput`, with vLLM's real types."""

from __future__ import annotations

import pytest

from fake_native import done, started, tokens
from helpers import require_vllm

require_vllm()

from vllm.v1.engine import FinishReason  # noqa: E402

from ultrafast_vllm_adapter.errors import NativeProtocolError  # noqa: E402
from ultrafast_vllm_adapter.events import RequestTranslator  # noqa: E402
from ultrafast_vllm_adapter.requests import SubmitPlan  # noqa: E402

EOS = 1
CUSTOM_STOP = 12


def make_translator(prompt_tokens=4, max_tokens=10, stops=(EOS, CUSTOM_STOP)) -> RequestTranslator:
    plan = SubmitPlan(
        request_id="r",
        token_ids=list(range(5, 5 + prompt_tokens)),
        max_tokens=max_tokens,
        seed=1,
        stop_token_ids=list(stops),
        eos_token_id=stops[0],
        cache_scope=None,
    )
    return RequestTranslator(plan)


def test_started_rides_on_the_first_tokens_and_is_never_sent_alone():
    t = make_translator()
    assert t.on_event(started(4, 3)) is None
    first = t.on_event(tokens(10))
    assert first is not None and first.new_token_ids == [10]
    stats = first.prefill_stats
    assert (stats.num_prompt_tokens, stats.num_cached_tokens, stats.num_computed_tokens) == (4, 3, 1)
    assert stats.num_local_cached_tokens == 3 and stats.num_external_cached_tokens == 0
    second = t.on_event(tokens(11, 13))
    assert second.new_token_ids == [11, 13]
    assert second.prefill_stats is None  # vLLM reads stats from the first output only
    assert t.cached_tokens == 3


def test_each_token_is_delivered_exactly_once_and_done_carries_the_finish():
    t = make_translator()
    t.on_event(started(4, 0))
    out = [t.on_event(tokens(10)), t.on_event(tokens(11, 13)), t.on_event(tokens(14))]
    final = t.on_event(done("length", 4))
    delivered = [i for o in out for i in o.new_token_ids] + final.new_token_ids
    assert delivered == [10, 11, 13, 14]
    assert final.finish_reason == FinishReason.LENGTH
    assert final.stop_reason is None
    assert t.finished and t.finish == "length"


def test_eos_is_held_and_merged_into_the_finishing_output():
    t = make_translator()
    t.on_event(started(4, 0))
    assert t.on_event(tokens(10)).new_token_ids == [10]
    assert t.on_event(tokens(11, EOS)) is None  # held: it ends in a stop token
    final = t.on_event(done("stop", 3))
    assert final.new_token_ids == [11, EOS]
    assert final.finish_reason == FinishReason.STOP
    assert final.stop_reason is None  # EOS is not reported as a stop_reason


def test_custom_stop_token_becomes_stop_reason():
    t = make_translator()
    t.on_event(started(4, 0))
    assert t.on_event(tokens(10, CUSTOM_STOP)) is None
    final = t.on_event(done("stop", 2))
    assert final.new_token_ids == [10, CUSTOM_STOP]
    assert final.stop_reason == CUSTOM_STOP


def test_first_token_that_is_a_stop_token_keeps_prefill_stats_until_done():
    t = make_translator()
    t.on_event(started(4, 2))
    assert t.on_event(tokens(EOS)) is None
    final = t.on_event(done("stop", 1))
    assert final.new_token_ids == [EOS]
    assert final.prefill_stats.num_cached_tokens == 2


def test_held_batch_goes_out_with_the_next_tokens_if_the_engine_did_not_stop():
    t = make_translator()
    t.on_event(started(4, 0))
    assert t.on_event(tokens(10, CUSTOM_STOP)) is None
    merged = t.on_event(tokens(14))
    assert merged.new_token_ids == [10, CUSTOM_STOP, 14]
    assert merged.finish_reason is None
    assert merged.prefill_stats is not None  # still the first output


def test_done_length_after_a_stop_token_merges_the_held_batch():
    t = make_translator(max_tokens=2)
    t.on_event(started(4, 0))
    t.on_event(tokens(10))
    assert t.on_event(tokens(CUSTOM_STOP)) is None
    final = t.on_event(done("length", 2))
    assert final.new_token_ids == [CUSTOM_STOP]
    assert final.finish_reason == FinishReason.LENGTH
    assert final.stop_reason is None


def test_cancelled_while_queued_ends_with_abort_and_no_tokens():
    t = make_translator()
    final = t.on_event(done("cancelled", 0))  # discard emits this, no `started`
    assert final.finish_reason == FinishReason.ABORT
    assert final.new_token_ids == []
    assert final.prefill_stats is None


def test_cancelled_mid_request_reports_the_tokens_it_streamed():
    t = make_translator()
    t.on_event(started(4, 0))
    t.on_event(tokens(10, 11))
    final = t.on_event(done("cancelled", 2))
    assert final.finish_reason == FinishReason.ABORT


@pytest.mark.parametrize(
    ("events", "message"),
    [
        ([tokens(10)], "tokens before started"),
        ([started(4, 0), started(4, 0)], "second started"),
        ([started(5, 0)], "engine admitted 5 prompt tokens"),
        ([started(4, 5)], "cached_tokens=5"),
        ([started(4, 0), tokens(10), done("length", 2)], "completion_tokens=2"),
        ([started(4, 0), tokens(10), done("length", 0)], "completion_tokens=0"),
        ([done("stop", 0)], "stop finish before started"),
        ([started(4, 0), done("exploded", 0)], "unknown finish reason"),
        ([started(4, 0), tokens()], "tokens event without tokens"),
        ([started(4, 0), tokens(*range(2, 14))], "over max_tokens=10"),
    ],
)
def test_contract_violations_fail_the_request(events, message):
    t = make_translator()
    with pytest.raises(NativeProtocolError, match=message):
        for event in events:
            t.on_event(event)


def test_unknown_event_kind_and_events_after_the_terminal_event_fail():
    from fake_native import FakeEvent

    t = make_translator()
    with pytest.raises(NativeProtocolError, match="unknown event kind"):
        t.on_event(FakeEvent("warmup"))
    t.on_event(started(4, 0))
    t.on_event(tokens(10))
    t.on_event(done("length", 1))
    with pytest.raises(NativeProtocolError, match="after the terminal event"):
        t.on_event(tokens(11))
