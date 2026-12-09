"""Startup topology validation and engine settings, on a real `VllmConfig`."""

from __future__ import annotations

import pytest

from helpers import require_vllm

require_vllm()

from ultrafast_vllm_adapter.errors import UltraFastConfigError  # noqa: E402
from ultrafast_vllm_adapter.settings import (  # noqa: E402
    SPECULATIVE_HEADROOM_TOKENS,
    disable_prefix_caching,
    resolve_settings,
    validate_topology,
)


def validate(config, **kwargs):
    kwargs.setdefault("client_addresses", None)
    kwargs.setdefault("client_count", 1)
    kwargs.setdefault("client_index", 0)
    kwargs.setdefault("environ", {})
    validate_topology(config, **kwargs)


def test_the_expected_topology_is_accepted(vllm_config):
    validate(vllm_config)


@pytest.mark.parametrize(
    ("target", "attribute", "value", "message"),
    [
        ("parallel_config", "pipeline_parallel_size", 2, "pipeline_parallel_size must be 1"),
        ("parallel_config", "data_parallel_size", 2, "data_parallel_size must be 1"),
        ("parallel_config", "decode_context_parallel_size", 2, "decode_context_parallel_size"),
        ("parallel_config", "prefill_context_parallel_size", 2, "prefill_context_parallel_size"),
        ("parallel_config", "enable_expert_parallel", True, "enable_expert_parallel must be off"),
        ("parallel_config", "enable_elastic_ep", True, "enable_elastic_ep must be off"),
        ("parallel_config", "enable_fault_tolerance", True, "enable_fault_tolerance"),
        ("scheduler_config", "max_num_seqs", 4, "max_num_seqs must be 1"),
        ("", "speculative_config", object(), "speculative_config must be unset"),
        ("", "lora_config", object(), "lora_config must be unset"),
        ("", "kv_transfer_config", object(), "kv_transfer_config must be unset"),
        ("", "watermark_config", object(), "watermark_config must be unset"),
    ],
)
def test_each_incompatible_setting_is_named(vllm_config, monkeypatch, target, attribute, value, message):
    owner = getattr(vllm_config, target) if target else vllm_config
    monkeypatch.setattr(owner, attribute, value)
    with pytest.raises(UltraFastConfigError, match=message):
        validate(vllm_config)


@pytest.mark.parametrize("value", [True, None, False])
def test_prefix_caching_is_turned_off_and_its_old_value_returned(vllm_config, monkeypatch, value):
    monkeypatch.setattr(vllm_config.cache_config, "enable_prefix_caching", value)
    assert disable_prefix_caching(vllm_config) is value
    assert vllm_config.cache_config.enable_prefix_caching is False
    validate(vllm_config)


def test_kv_events_are_rejected_only_when_enabled(vllm_config, monkeypatch):
    from vllm.config.kv_events import KVEventsConfig

    monkeypatch.setattr(vllm_config, "kv_events_config", KVEventsConfig(enable_kv_cache_events=False))
    validate(vllm_config)
    monkeypatch.setattr(vllm_config, "kv_events_config", KVEventsConfig(enable_kv_cache_events=True))
    with pytest.raises(UltraFastConfigError, match="enable_kv_cache_events"):
        validate(vllm_config)


def events_config(**fields):
    from vllm.config.kv_events import KVEventsConfig

    return KVEventsConfig(**({"enable_kv_cache_events": True} | fields))


def test_kv_events_opt_in_accepts_zmq_with_an_explicit_block_size(make_vllm_config):
    config = make_vllm_config(block_size=4, kv_events_config=events_config())
    validate(config, environ={"ULTRAFAST_KV_EVENTS": "1"})
    with pytest.raises(UltraFastConfigError, match="enable_kv_cache_events must be off"):
        validate(config, environ={"ULTRAFAST_KV_EVENTS": "0"})


@pytest.mark.parametrize(
    ("overrides", "env", "message"),
    [
        ({"block_size": 4}, "1", "needs kv_events_config.enable_kv_cache_events"),
        ({"block_size": 4, "kv_events_config": events_config()}, "yes", "must be 0 or 1"),
        (
            {"block_size": 4, "kv_events_config": events_config(publisher="null")},
            "1",
            "publisher must be 'zmq'",
        ),
        ({"kv_events_config": events_config()}, "1", "block_size must be set explicitly"),
    ],
)
def test_kv_events_opt_in_problems_are_named(make_vllm_config, overrides, env, message):
    config = make_vllm_config(**overrides)
    with pytest.raises(UltraFastConfigError, match=message):
        validate(config, environ={"ULTRAFAST_KV_EVENTS": env})


def test_external_and_multi_client_setups_are_rejected(vllm_config):
    with pytest.raises(UltraFastConfigError, match="client_addresses"):
        validate(vllm_config, client_addresses={"input_address": "ipc://x"})
    with pytest.raises(UltraFastConfigError, match="client_count=2"):
        validate(vllm_config, client_count=2, client_index=1)


def test_every_violation_is_listed_at_once(vllm_config, monkeypatch):
    monkeypatch.setattr(vllm_config.scheduler_config, "max_num_seqs", 8)
    monkeypatch.setattr(vllm_config.parallel_config, "pipeline_parallel_size", 2)
    with pytest.raises(UltraFastConfigError) as error:
        validate(vllm_config)
    assert "max_num_seqs" in str(error.value) and "pipeline_parallel_size" in str(error.value)


def test_settings_derive_from_the_config(vllm_config, checkpoint_dir):
    settings = resolve_settings(vllm_config, {})
    assert settings.checkpoint == str(checkpoint_dir)
    assert settings.gpus == (0,)
    assert settings.max_model_len == 256
    assert settings.max_seq == 256 + SPECULATIVE_HEADROOM_TOKENS
    assert settings.chunk == 128


def test_environment_overrides(vllm_config, tmp_path):
    settings = resolve_settings(
        vllm_config,
        {"ULTRAFAST_CHECKPOINT": str(tmp_path), "ULTRAFAST_GPUS": "3", "ULTRAFAST_MAX_PENDING_TOKENS": "9"},
    )
    assert settings.checkpoint == str(tmp_path)
    assert settings.gpus == (3,) and settings.max_pending_tokens == 9


def test_default_cache_scope_is_opt_in(vllm_config):
    assert resolve_settings(vllm_config, {}).default_cache_scope is None
    assert resolve_settings(vllm_config, {"ULTRAFAST_DEFAULT_CACHE_SCOPE": "  "}).default_cache_scope is None
    settings = resolve_settings(vllm_config, {"ULTRAFAST_DEFAULT_CACHE_SCOPE": "deployment"})
    assert settings.default_cache_scope == "deployment"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"ULTRAFAST_CHECKPOINT": "/does/not/exist"}, "not a local directory"),
        ({"ULTRAFAST_GPUS": "0,1"}, "lists 2 GPUs but tensor_parallel_size is 1"),
        ({"ULTRAFAST_GPUS": "a"}, "comma-separated"),
        ({"ULTRAFAST_GPUS": "-1"}, "non-negative"),
        ({"ULTRAFAST_MAX_PENDING_TOKENS": "0"}, "positive integer"),
        ({"ULTRAFAST_MAX_PENDING_TOKENS": "many"}, "positive integer"),
    ],
)
def test_invalid_environment_is_rejected(vllm_config, env, message):
    with pytest.raises(UltraFastConfigError, match=message):
        resolve_settings(vllm_config, env)


def test_a_model_name_that_is_not_a_directory_is_rejected(vllm_config, monkeypatch):
    monkeypatch.setattr(vllm_config.model_config, "model", "deepseek-ai/DeepSeek-V4.1-Flash")
    with pytest.raises(UltraFastConfigError, match="ULTRAFAST_CHECKPOINT"):
        resolve_settings(vllm_config, {})
