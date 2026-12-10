"""Request validation and `Engine.submit` argument planning, on real vLLM types."""

from __future__ import annotations

import numpy as np
import pytest

from helpers import require_vllm

require_vllm()

from vllm.exceptions import VLLMValidationError  # noqa: E402
from vllm.v1.engine import EngineCoreRequest  # noqa: E402

from factories import EOS, make_request  # noqa: E402
from ultrafast_vllm_adapter.requests import plan_request  # noqa: E402

MAX_MODEL_LEN = 64


def plan(request: EngineCoreRequest):
    return plan_request(request, max_model_len=MAX_MODEL_LEN)


def test_defaults_plan_exact_token_ids_and_native_eos():
    p = plan(make_request())
    assert (p.request_id, p.token_ids, p.max_tokens) == ("req", [5, 6, 7], 8)
    assert p.stop_token_ids == [EOS]
    assert p.custom_stop_ids == frozenset()
    assert p.prompt_tokens == 3


def test_max_tokens_clamps_to_context_room_only():
    assert plan(make_request(params_kwargs={"max_tokens": 10_000})).max_tokens == MAX_MODEL_LEN - 3
    assert plan(make_request(params_kwargs={"max_tokens": 5})).max_tokens == 5
    request = make_request()
    request.sampling_params.max_tokens = None
    assert plan(request).max_tokens == MAX_MODEL_LEN - 3


def test_zero_max_tokens_is_rejected():
    request = make_request()
    request.sampling_params.max_tokens = 0  # past SamplingParams' own check
    with pytest.raises(VLLMValidationError, match="max_tokens"):
        plan(request)


def test_stop_tokens_are_native_eos_first_then_sorted_custom_stops():
    p = plan(make_request(params_kwargs={"stop_token_ids": [30, 12, EOS, 12]}))
    assert p.stop_token_ids == [EOS, 12, 30]
    assert p.custom_stop_ids == frozenset({12, 30})


def test_signed_seeds_wrap_and_unset_seeds_are_drawn():
    assert plan(make_request(params_kwargs={"seed": 5})).seed == 5
    assert plan(make_request(params_kwargs={"seed": -2})).seed == (1 << 64) - 2
    assert plan(make_request(params_kwargs={"seed": -(1 << 63)})).seed == 1 << 63
    drawn = {plan(make_request()).seed for _ in range(8)}
    assert len(drawn) > 1 and all(0 <= s < 1 << 64 for s in drawn)


def test_numpy_prompts_become_lists():
    p = plan(make_request(prompt=np.array([5, 6, 7], dtype=np.int32)))
    assert p.token_ids == [5, 6, 7] and isinstance(p.token_ids, list)


@pytest.mark.parametrize(
    ("params_kwargs", "parameter"),
    [
        ({"n": 2}, "n"),
        ({"temperature": 0.0}, "temperature"),
        ({"temperature": 0.7}, "temperature"),
        ({"top_p": 0.5}, "top_p"),
        ({"top_k": 40}, "top_k"),
        ({"min_p": 0.1}, "min_p"),
        ({"presence_penalty": 0.1}, "presence_penalty"),
        ({"frequency_penalty": 0.1}, "frequency_penalty"),
        ({"repetition_penalty": 1.1}, "repetition_penalty"),
        ({"logit_bias": {3: 1.0}}, "logit_bias"),
        ({"allowed_token_ids": [3]}, "allowed_token_ids"),
        ({"bad_words": ["x"]}, "bad_words"),
        ({"stop": ["x"]}, "stop"),
        ({"ignore_eos": True}, "ignore_eos"),
        ({"min_tokens": 1}, "min_tokens"),
        ({"logprobs": 1}, "logprobs"),
        ({"prompt_logprobs": 1}, "prompt_logprobs"),
        ({"logprob_token_ids": [3]}, "logprob_token_ids"),
        ({"extra_args": {"kv_transfer_params": {"a": 1}}}, "extra_args"),
    ],
)
def test_unsupported_sampling_controls_are_rejected_by_name(params_kwargs, parameter):
    with pytest.raises(VLLMValidationError) as error:
        plan(make_request(params_kwargs=params_kwargs))
    assert error.value.parameter == parameter


def test_neutral_values_of_unsupported_controls_are_accepted():
    plan(
        make_request(
            params_kwargs={
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "repetition_penalty": 1.0,
                "logit_bias": {},
                "stop": [],
                "min_tokens": 0,
            }
        )
    )


def test_a_thinking_budget_is_accepted_without_changing_the_plan():
    budgeted = plan(make_request(params_kwargs={"thinking_token_budget": 1024, "max_tokens": 40}))
    assert budgeted.max_tokens == 40 and budgeted.token_ids == [5, 6, 7]


@pytest.mark.parametrize(
    ("fields", "parameter"),
    [
        ({"priority": 1}, "priority"),
        ({"data_parallel_rank": 1}, "data_parallel_rank"),
        ({"resumable": True}, "resumable"),
        ({"abort_immediately": True}, "abort_immediately"),
        ({"mm_features": [object()]}, "mm_features"),
        ({"lora_request": object()}, "lora_request"),
        ({"kv_hints": object()}, "kv_hints"),
        ({"pooling_params": object()}, "pooling_params"),
    ],
)
def test_unsupported_request_fields_are_rejected_by_name(fields, parameter):
    with pytest.raises(VLLMValidationError) as error:
        plan(make_request(**fields))
    assert error.value.parameter == parameter


def test_session_id_is_not_a_cache_scope():
    assert plan(make_request(session_id="s", data_parallel_rank=0)).cache_scope is None


def test_a_request_without_a_salt_shares_the_default_scope_when_one_is_set():
    def scope(default, **fields):
        return plan_request(make_request(**fields), max_model_len=MAX_MODEL_LEN, default_cache_scope=default).cache_scope

    assert scope(None) is None, "no default: a key of its own"
    assert scope("shared") == "shared"
    assert scope("shared", cache_salt="") == "shared", "an empty salt is no salt"
    assert scope("shared", cache_salt="tenant") == "tenant", "a salt always wins"
    skip = make_request(params_kwargs={"skip_reading_prefix_cache": True})
    assert plan_request(skip, max_model_len=MAX_MODEL_LEN, default_cache_scope="shared").cache_scope is None


def test_prompt_problems():
    with pytest.raises(VLLMValidationError, match="empty"):
        plan(make_request(prompt=[]))
    with pytest.raises(VLLMValidationError, match="no room"):
        plan(make_request(prompt=list(range(MAX_MODEL_LEN))))
    plan(make_request(prompt=list(range(MAX_MODEL_LEN - 1))))  # one token of room


def test_a_request_without_an_eos_id_is_rejected():
    request = make_request()
    request.sampling_params._eos_token_id = None
    with pytest.raises(VLLMValidationError, match="EOS"):
        plan(request)
