"""UltraFast native engine adapter for vLLM's `AsyncLLM`.

Imported only when the opt-in patch is applied and `ULTRAFAST_NATIVE_ENGINE=1`;
stock vLLM never imports it. See `adapters/vllm/README.md`.
"""

from ultrafast_vllm_adapter.client import UltraFastEngineCoreClient, create_engine_core_client

# The vLLM commit this adapter is written and tested against.
PINNED_VLLM_COMMIT = "9c1d45c21836370104d4eb51d3b46eda20719c47"

__all__ = [
    "PINNED_VLLM_COMMIT",
    "UltraFastEngineCoreClient",
    "create_engine_core_client",
]
