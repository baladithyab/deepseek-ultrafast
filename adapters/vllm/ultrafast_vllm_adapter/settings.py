"""Startup topology validation and native engine settings.

The native engine is one process, one running request, `--gpus` tensor-parallel
ranks. vLLM's own scheduler, block manager and parallelism machinery do not run
on this path, so any vLLM setting that asks for them is rejected here, before
any GPU work, instead of being silently ignored. The one exception is prefix
caching, which `disable_prefix_caching` turns off (see there).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ultrafast_vllm_adapter.errors import UltraFastConfigError

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Speculative headroom the engine keeps past the context: 4 * MAX_M
# (`crates/model/src/limits.rs`). The engine's context is
# `max_seq = max_model_len + SPECULATIVE_HEADROOM_TOKENS`, so a request that
# fits vLLM's `max_model_len` also fits the engine.
SPECULATIVE_HEADROOM_TOKENS = 64

# Tokens one request may hold undelivered before the adapter stops reading its
# native stream (see `UltraFastEngineCoreClient._wait_for_room`).
DEFAULT_MAX_PENDING_TOKENS = 4096

ENV_CHECKPOINT = "ULTRAFAST_CHECKPOINT"
ENV_GPUS = "ULTRAFAST_GPUS"
ENV_MAX_PENDING_TOKENS = "ULTRAFAST_MAX_PENDING_TOKENS"
# `1` publishes the native snapshot inventory as KV events (see `kv_events.py`);
# without it, `kv_events_config.enable_kv_cache_events` is rejected.
ENV_KV_EVENTS = "ULTRAFAST_KV_EVENTS"
# Cache scope for requests that carry no `cache_salt`. Unset, each such request
# gets a key of its own and reuses nothing. Set it only where every request may
# share cached prefixes with every other, such as a deployment serving one
# organization: it is what vLLM's own prefix cache does with salt-less requests.
ENV_DEFAULT_CACHE_SCOPE = "ULTRAFAST_DEFAULT_CACHE_SCOPE"

# vLLM parallelism sizes that must be 1: the native engine does its own tensor
# parallelism and has no pipeline, context or data parallel dimension.
_PARALLEL_SIZES_MUST_BE_ONE = (
    "pipeline_parallel_size",
    "prefill_context_parallel_size",
    "decode_context_parallel_size",
    "data_parallel_size",
)
_PARALLEL_FLAGS_MUST_BE_OFF = (
    "enable_expert_parallel",
    "enable_eplb",
    "enable_elastic_ep",
    "enable_fault_tolerance",
    "enable_dbo",
    "data_parallel_external_lb",
    "data_parallel_hybrid_lb",
)
# Subsystems of VllmConfig that only make sense with vLLM's own engine core.
_CONFIGS_MUST_BE_UNSET = (
    "speculative_config",
    "lora_config",
    "kv_transfer_config",
    "ec_transfer_config",
    "watermark_config",
    "diffusion_config",
)


@dataclass(frozen=True, slots=True)
class NativeSettings:
    """Arguments of `ultrafast_native.Engine` plus adapter flow control."""

    checkpoint: str
    gpus: tuple[int, ...]
    max_seq: int
    chunk: int
    max_model_len: int
    max_pending_tokens: int
    default_cache_scope: str | None = None


def disable_prefix_caching(vllm_config: VllmConfig) -> bool | None:
    """Turn vLLM's prefix caching off and return the value it had.

    There is no vLLM block cache on this path: reuse is the native engine's,
    scoped by `cache_salt`, so vLLM must not advertise its own. A deployment
    cannot always turn it off: the managed BIS vLLM harness defaults
    `enable_prefix_caching` to true in its structured engine config, which wins
    over `--no-enable-prefix-caching`, and rejects `engine_config` for custom
    engines. Normalizing here keeps every later reader on the truthful value.
    """
    cache_config = vllm_config.cache_config
    previous = cache_config.enable_prefix_caching
    cache_config.enable_prefix_caching = False
    return previous


def validate_topology(
    vllm_config: VllmConfig,
    *,
    client_addresses: Mapping[str, object] | None,
    client_count: int,
    client_index: int,
    environ: Mapping[str, str] | None = None,
) -> None:
    """Raise `UltraFastConfigError` naming every setting the engine cannot honor."""
    problems: list[str] = []

    if client_addresses is not None:
        problems.append("externally managed engines (client_addresses) are not supported")
    if client_count != 1 or client_index != 0:
        problems.append(
            "multiple API server processes sharing one engine are not supported "
            f"(client_count={client_count}, client_index={client_index})"
        )

    parallel = vllm_config.parallel_config
    for name in _PARALLEL_SIZES_MUST_BE_ONE:
        value = getattr(parallel, name)
        if value != 1:
            problems.append(f"parallel_config.{name} must be 1, got {value}")
    for name in _PARALLEL_FLAGS_MUST_BE_OFF:
        if getattr(parallel, name):
            problems.append(f"parallel_config.{name} must be off")

    scheduler = vllm_config.scheduler_config
    if scheduler.max_num_seqs != 1:
        problems.append(
            f"scheduler_config.max_num_seqs must be 1 (the engine runs one request "
            f"at a time), got {scheduler.max_num_seqs}"
        )

    for name in _CONFIGS_MUST_BE_UNSET:
        if getattr(vllm_config, name) is not None:
            problems.append(f"{name} must be unset")

    problems.extend(_kv_events_problems(vllm_config, os.environ if environ is None else environ))

    if problems:
        raise UltraFastConfigError(
            "vLLM configuration is not servable by the UltraFast native engine:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )


def resolve_settings(
    vllm_config: VllmConfig, environ: Mapping[str, str] | None = None
) -> NativeSettings:
    """Derive the engine arguments from the vLLM config and `ULTRAFAST_*` variables."""
    env = os.environ if environ is None else environ
    problems: list[str] = []

    checkpoint = env.get(ENV_CHECKPOINT) or vllm_config.model_config.model
    if not os.path.isdir(checkpoint):
        problems.append(
            f"checkpoint {checkpoint!r} is not a local directory; set "
            f"{ENV_CHECKPOINT} to the checkpoint directory"
        )

    tensor_parallel_size = vllm_config.parallel_config.tensor_parallel_size
    gpus = _parse_gpus(env.get(ENV_GPUS), tensor_parallel_size, problems)

    max_pending = _parse_positive_int(
        env.get(ENV_MAX_PENDING_TOKENS),
        ENV_MAX_PENDING_TOKENS,
        DEFAULT_MAX_PENDING_TOKENS,
        problems,
    )

    max_model_len = vllm_config.model_config.max_model_len
    chunk = vllm_config.scheduler_config.max_num_batched_tokens

    if problems:
        raise UltraFastConfigError(
            "UltraFast native engine settings are invalid:\n"
            + "\n".join(f"  - {problem}" for problem in problems)
        )
    return NativeSettings(
        checkpoint=checkpoint,
        gpus=gpus,
        max_seq=max_model_len + SPECULATIVE_HEADROOM_TOKENS,
        chunk=chunk,
        max_model_len=max_model_len,
        max_pending_tokens=max_pending,
        default_cache_scope=env.get(ENV_DEFAULT_CACHE_SCOPE, "").strip() or None,
    )


def kv_events_enabled(vllm_config: VllmConfig) -> bool:
    """Whether to publish KV events; `validate_topology` has checked the opt-in."""
    kv_events = vllm_config.kv_events_config
    return kv_events is not None and kv_events.enable_kv_cache_events


def _kv_events_problems(vllm_config: VllmConfig, env: Mapping[str, str]) -> list[str]:
    raw = env.get(ENV_KV_EVENTS, "0")
    if raw not in ("0", "1"):
        return [f"{ENV_KV_EVENTS}={raw!r} must be 0 or 1"]
    enabled = kv_events_enabled(vllm_config)
    if raw == "0":
        if enabled:
            return [
                (
                    "kv_events_config.enable_kv_cache_events must be off unless "
                    f"{ENV_KV_EVENTS}=1 publishes the native snapshot inventory"
                )
            ]
        return []
    if not enabled:
        return [f"{ENV_KV_EVENTS}=1 needs kv_events_config.enable_kv_cache_events"]
    problems = []
    publisher = vllm_config.kv_events_config.publisher
    if publisher != "zmq":
        problems.append(f"kv_events_config.publisher must be 'zmq', got {publisher!r}")
    cache = vllm_config.cache_config
    if not cache.user_specified_block_size:
        problems.append(
            "cache_config.block_size must be set explicitly to the router's KV block "
            "size when publishing KV events"
        )
    return problems


def _parse_gpus(raw: str | None, tensor_parallel_size: int, problems: list[str]) -> tuple[int, ...]:
    if raw is None:
        return tuple(range(tensor_parallel_size))
    try:
        gpus = tuple(int(part) for part in raw.split(",") if part.strip())
    except ValueError:
        problems.append(f"{ENV_GPUS}={raw!r} is not a comma-separated list of GPU indices")
        return ()
    if any(gpu < 0 for gpu in gpus) or len(set(gpus)) != len(gpus):
        problems.append(f"{ENV_GPUS}={raw!r} must hold distinct non-negative indices")
    if len(gpus) != tensor_parallel_size:
        problems.append(
            f"{ENV_GPUS} lists {len(gpus)} GPUs but tensor_parallel_size is "
            f"{tensor_parallel_size}; the GPU count is the tensor-parallel degree"
        )
    return gpus


def _parse_positive_int(raw: str | None, name: str, default: int, problems: list[str]) -> int:
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        problems.append(f"{name}={raw!r} must be a positive integer")
        return default
    return value
