"""Shared helpers for the adapter tests."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import ModuleType
from typing import TypeVar

import pytest

T = TypeVar("T")

TIMEOUT = 15.0


def run(coro: Awaitable[T], timeout: float = TIMEOUT) -> T:
    """Run a coroutine to completion, failing instead of hanging."""

    async def bounded() -> T:
        return await asyncio.wait_for(coro, timeout)

    return asyncio.run(bounded())


async def wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.002)


def require_vllm() -> None:
    pytest.importorskip("vllm", reason="pinned vLLM is not importable")


def load_patched_async_llm(tmp_path: Path) -> ModuleType:
    """Load `vllm/v1/engine/async_llm.py` with the UltraFast patch applied.

    The patch is applied to the exact bytes of the installed file (refusing any
    other version) and the result is imported as a separate module, so the
    process's own `vllm.v1.engine.async_llm` stays stock.
    """
    import vllm.v1.engine.async_llm as stock

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    try:
        import vllm_patch
    finally:
        sys.path.pop(0)

    patch = vllm_patch.Patch(Path(stock.__file__).parents[3])
    if patch.state() != vllm_patch.PRISTINE:
        pytest.skip("the installed vLLM is not the pinned commit's async_llm.py")
    patched_path = tmp_path / "patched_async_llm.py"
    patched_path.write_bytes(patch.patched_bytes(patch.read()))
    spec = importlib.util.spec_from_file_location("ultrafast_patched_async_llm", patched_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
