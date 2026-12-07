"""Builders for real vLLM request objects. Imports vLLM; use after `require_vllm()`."""

from __future__ import annotations

from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest

EOS = 1


def make_request(prompt=None, eos=EOS, params_kwargs=None, **fields) -> EngineCoreRequest:
    """A processed request as vLLM's `InputProcessor` hands it to the engine client."""
    params = SamplingParams(**({"max_tokens": 8} | (params_kwargs or {})))
    params.update_from_generation_config({}, eos)
    values = dict(
        request_id="req",
        prompt_token_ids=[5, 6, 7] if prompt is None else prompt,
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    values.update(fields)
    return EngineCoreRequest(**values)
