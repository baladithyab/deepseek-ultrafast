"""Test setup.

The adapter tests need the real vLLM at the pinned commit (its types are used
unmodified, never stubbed). Point `PYTHONPATH` at a pinned checkout or install
the pinned build; without importable vLLM the vLLM-dependent tests skip and the
patch-tool tests still run. See README.md.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# vLLM builds a CPU platform on hosts without a GPU only when asked to.
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@pytest.fixture(scope="session")
def checkpoint_dir(tmp_path_factory):
    pytest.importorskip("vllm", reason="pinned vLLM is not importable")
    from tiny_model import make_tiny_checkpoint

    return make_tiny_checkpoint(tmp_path_factory.mktemp("tiny") / "ckpt")


@pytest.fixture(scope="session")
def make_vllm_config(checkpoint_dir):
    """Build a real `VllmConfig` over the throwaway checkpoint."""
    from vllm.engine.arg_utils import AsyncEngineArgs

    def make(**overrides):
        kwargs = dict(
            model=str(checkpoint_dir),
            tokenizer=str(checkpoint_dir),
            max_model_len=256,
            max_num_seqs=1,
            max_num_batched_tokens=128,
            max_num_queued_reqs=8,
            enable_prefix_caching=False,
            tensor_parallel_size=1,
        )
        kwargs.update(overrides)
        return AsyncEngineArgs(**kwargs).create_engine_config()

    return make


@pytest.fixture(scope="session")
def vllm_config(make_vllm_config):
    return make_vllm_config()
