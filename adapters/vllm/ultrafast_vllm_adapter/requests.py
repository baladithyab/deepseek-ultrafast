"""Request validation: what vLLM may ask for, and what the native engine accepts.

Everything here runs before a request reaches the native `submit`. A control the
engine does not implement is rejected with vLLM's `VLLMValidationError` (a 4xx),
never ignored: silently dropping `temperature=0.2` or a stop string would return
a plausible answer to a different question.

The checks read the processed `EngineCoreRequest`, after vLLM's `InputProcessor`
filled `max_tokens`, the EOS token and the generation-config stop tokens.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest

U64_MASK = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class SubmitPlan:
    """Arguments for `Engine.submit`, plus what the event translator checks."""

    request_id: str
    token_ids: list[int]
    max_tokens: int
    seed: int
    stop_token_ids: list[int]
    eos_token_id: int
    cache_scope: str | None

    @property
    def prompt_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def custom_stop_ids(self) -> frozenset[int]:
        """Stop tokens other than the model EOS (vLLM reports these as `stop_reason`)."""
        return frozenset(self.stop_token_ids[1:])


def _reject(what: str, parameter: str, value: object = None) -> VLLMValidationError:
    return VLLMValidationError(
        f"UltraFast native engine does not support {what}",
        parameter=parameter,
        value=value,
    )


def check_sampling_params(params: SamplingParams) -> None:
    """Raise `VLLMValidationError` for any sampling control the engine lacks.

    The engine samples at temperature 1 with no truncation, penalties or
    constraints, returns one sequence, and stops on token IDs only.
    """
    if params.n != 1:
        raise _reject(f"n > 1 (got n={params.n})", "n", params.n)
    if params.temperature != 1.0:
        raise _reject(
            f"temperature other than 1.0 (got {params.temperature})",
            "temperature",
            params.temperature,
        )
    if params.top_p != 1.0:
        raise _reject(f"top_p other than 1.0 (got {params.top_p})", "top_p", params.top_p)
    if params.top_k not in (0, -1):
        raise _reject(f"top_k (got {params.top_k})", "top_k", params.top_k)
    if params.min_p != 0.0:
        raise _reject(f"min_p (got {params.min_p})", "min_p", params.min_p)
    if params.presence_penalty != 0.0:
        raise _reject("presence_penalty", "presence_penalty", params.presence_penalty)
    if params.frequency_penalty != 0.0:
        raise _reject("frequency_penalty", "frequency_penalty", params.frequency_penalty)
    if params.repetition_penalty != 1.0:
        raise _reject("repetition_penalty", "repetition_penalty", params.repetition_penalty)
    if params.logit_bias:
        raise _reject("logit_bias", "logit_bias")
    if params.allowed_token_ids:
        raise _reject("allowed_token_ids", "allowed_token_ids")
    if params.bad_words:
        raise _reject("bad_words", "bad_words")
    if params.stop:
        raise _reject("stop strings (use stop_token_ids)", "stop", params.stop)
    if params.ignore_eos:
        raise _reject("ignore_eos", "ignore_eos", True)
    if params.min_tokens:
        raise _reject("min_tokens", "min_tokens", params.min_tokens)
    if params.logprobs is not None:
        raise _reject("logprobs", "logprobs", params.logprobs)
    if params.prompt_logprobs is not None:
        raise _reject("prompt_logprobs", "prompt_logprobs", params.prompt_logprobs)
    if params.prompt_logprob_token_ids is not None:
        raise _reject("prompt_logprob_token_ids", "prompt_logprob_token_ids")
    if params.logprob_token_ids:
        raise _reject("logprob_token_ids", "logprob_token_ids")
    if params.structured_outputs is not None:
        raise _reject("structured outputs", "structured_outputs")
    # thinking_token_budget is accepted and not enforced: the engine cannot end reasoning early, so a request thinks
    # until it closes </think> on its own or reaches max_tokens. Anthropic clients send budget_tokens with every
    # thinking request, and BIS turns it into this field, so rejecting it would disable Messages thinking.
    if params.repetition_detection is not None:
        raise _reject("repetition_detection", "repetition_detection")
    if params.trace_decode_token_ids:
        raise _reject("trace_decode_token_ids", "trace_decode_token_ids")
    if params.watermarking:
        raise _reject("watermarking", "watermarking", True)
    if params.extra_args:
        # Carries kv_transfer_params and plugin controls; the engine has no
        # connector and no plugin hook, so none can take effect.
        raise _reject(
            f"extra_args (keys: {sorted(params.extra_args)})",
            "extra_args",
            sorted(params.extra_args),
        )
    if params.max_tokens is not None and params.max_tokens < 1:
        raise _reject(f"max_tokens below 1 (got {params.max_tokens})", "max_tokens", params.max_tokens)


def plan_request(
    request: EngineCoreRequest, *, max_model_len: int, default_cache_scope: str | None = None
) -> SubmitPlan:
    """Validate a processed request and derive its `Engine.submit` arguments.

    `max_tokens` is clamped to the context room (`max_model_len - prompt`) and
    nothing else: the engine applies its own output cap and finishes `length`.
    An unset `seed` draws a fresh one; a signed seed wraps to unsigned 64 bits.
    """
    if request.pooling_params is not None or request.sampling_params is None:
        raise _reject("pooling or embedding requests", "pooling_params")
    if request.prompt_embeds is not None or request.prompt_is_token_ids is not None:
        raise _reject("prompt_embeds", "prompt_embeds")
    if request.mm_features:
        raise _reject("multimodal inputs (the path is text-only)", "mm_features")
    if request.lora_request is not None:
        raise _reject("LoRA adapters", "lora_request")
    if request.priority != 0:
        raise _reject(f"request priority (got {request.priority})", "priority", request.priority)
    if request.data_parallel_rank not in (None, 0):
        raise _reject("data_parallel_rank other than 0", "data_parallel_rank", request.data_parallel_rank)
    if request.resumable:
        raise _reject("streaming-input prompts", "resumable", True)
    if request.abort_immediately:
        raise _reject("abort_immediately requests", "abort_immediately", True)
    if request.kv_hints is not None:
        raise _reject("kv_hints", "kv_hints")

    params = request.sampling_params
    check_sampling_params(params)

    token_ids = request.prompt_token_ids
    if token_ids is None or len(token_ids) == 0:
        raise VLLMValidationError("the prompt is empty", parameter="prompt_token_ids")
    if not isinstance(token_ids, list):
        token_ids = token_ids.tolist()

    room = max_model_len - len(token_ids)
    if room < 1:
        raise VLLMValidationError(
            f"the prompt ({len(token_ids)} tokens) leaves no room for output within "
            f"max_model_len={max_model_len}",
            parameter="prompt_token_ids",
            value=len(token_ids),
        )
    max_tokens = room if params.max_tokens is None else min(params.max_tokens, room)

    eos = params.eos_token_id
    if eos is None:
        raise VLLMValidationError(
            "the request carries no EOS token id, which the native engine needs as "
            "a stop token",
            parameter="eos_token_id",
        )
    custom = sorted(set(params.stop_token_ids or ()) - {eos})

    seed = secrets.randbits(64) if params.seed is None else params.seed & U64_MASK

    return SubmitPlan(
        request_id=request.request_id,
        token_ids=token_ids,
        max_tokens=max_tokens,
        seed=seed,
        stop_token_ids=[eos, *custom],
        eos_token_id=eos,
        # A request that skips prefix-cache reads keeps a key of its own; one without a salt shares the default.
        cache_scope=None
        if params.skip_reading_prefix_cache
        else (request.cache_salt or default_cache_scope),
    )
