# UltraFast engine client for vLLM `AsyncLLM`

An opt-in `EngineCoreClient` that serves vLLM's `AsyncLLM` from the in-process UltraFast native engine (the `ultrafast_native` extension) instead of vLLM's engine-core process. Contract and rationale: [`docs/BIS-VLLM-ADAPTER.md`](../../docs/BIS-VLLM-ADAPTER.md) (M1 seam, section 3 startup, 4 stream mapping, 5 lifecycle, 6 controls).

The CPU tests use the pinned vLLM interfaces and a Python test double of the extension. The one-worker GPU fixture separately checks that a real native restore agrees with the events published on ZMQ.

## What is in the directory

| Path | Purpose |
|---|---|
| `patches/0001-async-llm-ultrafast-engine-core.patch` | The only change to vLLM: one file, two hunks. |
| `PIN.json` | vLLM commit, target file, and the pristine and patched content hashes. |
| `tools/vllm_patch.py` | `status` / `check` / `apply` / `revert`; standard library only. |
| `ultrafast_vllm_adapter/` | The client, loaded lazily by the patch. |
| `tests/`, `tools/test_env.sh` | Tests and a recipe for a GPU-less environment that imports the pinned vLLM. |

## The patch and the switch

Pinned to vLLM `9c1d45c21836370104d4eb51d3b46eda20719c47`, file `vllm/v1/engine/async_llm.py` (git blob `5ce033688a3ece19a003888134d9232dc12045a8`, sha256 in `PIN.json`).

```sh
python adapters/vllm/tools/vllm_patch.py check  --vllm-dir <dir holding vllm/>   # exit 0 only if it applies
python adapters/vllm/tools/vllm_patch.py apply  --vllm-dir <dir holding vllm/>
python adapters/vllm/tools/vllm_patch.py revert --vllm-dir <dir holding vllm/>
```

`apply` refuses any file that is not byte-identical to the pristine pin (no fuzz, no offsets), refuses a git checkout whose `HEAD` is not the pinned commit, writes atomically, and verifies the result against the recorded patched hash. Applying twice is a no-op; `revert` restores the pristine bytes and refuses a locally edited file.

What the patch does:

1. In `AsyncLLM.__init__` it reads `ULTRAFAST_NATIVE_ENGINE`. `0` (default) runs the stock `EngineCoreClient.make_async_mp_client(...)` call, unchanged apart from indentation (`git diff -w` shows only additions). `1` imports `ultrafast_vllm_adapter` and builds the shim client with the same arguments. Any other value raises, so a typo cannot silently serve stock vLLM.
2. In `AsyncLLM.add_request`, after the request is processed and **before** it is registered anywhere, it calls the shim's `check_request`. This is the only point where `n > 1` is still visible: vLLM expands it into child requests above the client. In stock mode the hook is `None`.

The adapter is never imported in stock mode. If the switch is on and the extension is missing or fails to start, construction raises; there is no fallback.

## Startup

`create_engine_core_client` validates before touching a GPU and lists every violation:

| Setting | Required |
|---|---|
| `tensor_parallel_size` | equals the GPU count (`ULTRAFAST_GPUS`, default `0..tp-1`) |
| `pipeline`, `prefill/decode context`, `data` parallel sizes | 1 |
| expert parallel, EPLB, elastic EP, fault tolerance, DBO, external/hybrid DP LB | off |
| `max_num_seqs` | 1 (the engine runs one request at a time; later requests queue natively) |
| `enable_prefix_caching` | set to `false` by the shim, with a warning if it was on or unset (the managed BIS harness forces it on) |
| speculative, LoRA, KV transfer, EC transfer, watermark, diffusion configs | unset |
| KV events | off by default; the aggregated worker can opt in to the ZMQ bridge below |
| `client_addresses`, `client_count != 1` | not supported |

Engine arguments: `checkpoint` = `ULTRAFAST_CHECKPOINT` or `model_config.model` (must be a local directory), `max_seq = max_model_len + 64` (the engine's speculative headroom, `4 * MAX_M`), `chunk = max_num_batched_tokens`. The call is `ultrafast_native.Engine(checkpoint, gpus, max_seq, chunk)`, synchronous, and it must report `is_running()` before the client is returned. vLLM's executor class is resolved by `AsyncLLM` but never instantiated: no vLLM worker process starts.

Unknown stays unknown: `cache_config.num_gpu_blocks`, `kv_cache_size_tokens` and `block_size` are left as vLLM set them, and the client emits **no** `SchedulerStats`. `engine_ranks_managed` is `[0]` so vLLM's stat-logger manager (created whenever `disable_log_stats=False` or custom `stat_loggers` are passed) works and receives real `IterationStats` with `scheduler_stats=None`. The engine reports no admission or scheduling time, so vLLM's per-request queue and prefill timing metrics are not meaningful; the client logs a warning at startup when stat logging is on. Set `max_num_queued_reqs` (the client warns when it is unset) and `max_num_queued_tokens`: the native queue has no bound.

Other knobs: `ULTRAFAST_MAX_PENDING_TOKENS` (default 4096), see backpressure below.

## Requests

Each request becomes `Engine.submit(request_id, token_ids, max_tokens, seed, stop_token_ids, cache_scope=...)` with the exact prompt token IDs and vLLM's randomized internal request ID. `max_tokens` is clamped to the context room (`max_model_len - prompt`) and nothing else; the engine applies its own output cap and finishes `length`. The seed is unsigned 64-bit: a signed seed wraps, an unset seed is drawn (vLLM maps `-1` to unset). `stop_token_ids` is the model EOS first, then the request's other stop tokens, sorted. The EOS is the one vLLM resolved from the tokenizer; that it equals the engine's own EOS is **not verified**.

Rejected before native submission with `VLLMValidationError` (it names the parameter): `n != 1`, `temperature != 1`, `top_p != 1`, `top_k`, `min_p`, penalties, `logit_bias`, `allowed_token_ids`, `bad_words`, stop strings, `ignore_eos`, `min_tokens`, all logprobs forms, structured outputs, repetition detection, trace replay, watermarking, any `extra_args` (this carries `kv_transfer_params`), non-zero `priority`, `data_parallel_rank != 0`, LoRA, multimodal, prompt embeds, pooling, streaming-input prompts, `kv_hints`, an empty prompt or one with no output room, and a duplicate in-flight request ID. Accepted and ignored: `session_id`, `trace_headers`, and `thinking_token_budget` (the engine cannot end reasoning early; `max_tokens` still bounds the reply). BIS drops chat `logprobs` before the worker unless the deployment sets `bis_llm.config.ignore_return_log_probs_for_worker: false`; with it, they reach the adapter and are rejected.

The processed `cache_salt` is the local reuse scope. BIS derives it at its trust boundary; any other caller must supply an opaque, access-scoped key. A missing or empty salt, or `skip_reading_prefix_cache=True`, leaves that request isolated and does not update a shared namespace, unless the deployment sets `ULTRAFAST_DEFAULT_CACHE_SCOPE`: then salt-less requests (but not skip-read ones) share that scope, the way vLLM's prefix cache shares salt-less requests, and its KV events are published without a salt so the router matches them. Set it only where every request may share cached prefixes, such as a deployment serving one organization. vLLM's own prefix cache stays off.

## One-worker KV events

With `ULTRAFAST_KV_EVENTS=1` and vLLM's ZMQ event publisher enabled, the shim publishes complete blocks from committed, scoped text snapshots. It excludes truncated snapshots and generated tokens. Replacement and eviction remove stale blocks; resetting the store clears the worker's entries.

In BIS, set the same explicit event block size on the worker and subscriber. For the first smoke use one aggregated worker, TCS off, and `b10_routing_config.use_kv_events=false`. The publisher test does not exercise router selection.

The wire medium is `CPU_TIER1`. Dynamo maps it to its host tier; UltraFast stores the bytes in pageable memory and restores through pinned staging buffers. Before using these events for selection, qualify the host restore weight and check prompts that end on a block boundary: the engine always recomputes the final prompt token.

Run the conformance check on a Linux GPU worker with the native CUDA wheel and this adapter installed:

```sh
ULTRAFAST_KV_EVENTS=1 ULTRAFAST_NATIVE_CKPT=/models ULTRAFAST_NATIVE_GPUS=0,1,2,3 \
  python -m pytest crates/python/tests/test_engine.py \
  -k one_worker_publishes_the_prefix_it_can_restore_then_removes_it -v
```

## Streams to outputs

One task per request reads its native stream. Each native event becomes at most one `EngineCoreOutput`, and every token is delivered exactly once.

* `started` is never sent alone: its prompt and cached token counts ride on the first output as `PrefillStats`, the only place vLLM reads them.
* A `tokens` batch ending in a stop token is held for the `done` that follows, then merged into the finishing output. That matches stock vLLM, which excludes a stop-terminated final token's text but keeps its ID and count. If the engine does not finish, the held batch goes out with the next tokens.
* `done` maps `stop`/`length`/`cancelled` to `STOP`/`LENGTH`/`ABORT`; a custom stop token is reported as `stop_reason`, the EOS is not. `done.completion_tokens` must equal the tokens streamed, `started.prompt_tokens` must equal the prompt, no event may follow `done`, and no non-`cancelled` finish may precede `started`; a violation fails that request.
  The adapter publishes the final output only after `next_event()` returns `None`, which confirms native release.

## Failures, cancellation, backpressure, shutdown

* **Fatal rank error:** the native runtime exits the whole process. Python cannot observe it; no `EngineDeadError` runs on that path. This is distinct from everything below.
* **Early errors:** a failing `Engine(...)` or bad topology raises from construction; `submit` raising `ValueError` becomes `VLLMValidationError`, other `RuntimeError`s `GenerationError` (or `EngineDeadError` if the runtime stopped).
* **Dropped or broken stream, engine still running:** that request ends with `FinishReason.ERROR` (`GenerationError` to its caller); the native job is cancelled; other requests continue. Same for a contract violation or a bug in the stream task, so no request is left hanging.
* **Runtime no longer running:** `resources.engine_dead` is read live from `Engine.is_running()`; a stream ending while it is false marks the engine dead, remaining stream tasks stop, and `get_output_async` raises `EngineDeadError` after delivering what already arrived. `AsyncLLM` then fails every request.
* **Abort** (`abort_requests_async`): `Engine.cancel(id)`, drop undelivered output, and drain the stream until native release. Unknown or finished IDs are ignored.
* **Backpressure:** unread output is kept as one coalesced delta per request. At `ULTRAFAST_MAX_PENDING_TOKENS` undelivered tokens a request's stream is no longer read until the consumer drains it, leaving the rest in the native channel.
* **`reset_prefix_cache`:** `False` while any request is in flight (without calling native) or if native is busy; `True` only after `Engine.reset_prefix_cache()` cleared the store; `reset_running_requests=True` raises. `reset_mm_cache`/`reset_encoder_cache` are no-ops (text only).
* **`shutdown(timeout)`:** closes admission, cancels in-flight jobs, ends their streams with `abort`, and calls `Engine.close()` in a helper thread. The synchronous caller waits up to `timeout` for that thread (indefinitely when `None`). An unfinished close is logged and left to finish. `AsyncLLM.shutdown()` cancels its output handler right after, so callers still iterating `generate()` must be cancelled by their owner, as with stock vLLM.
* Unsupported optional features (pause, sleep, checkpoint, LoRA, profiling, weights, `collective_rpc`, fault tolerance, elastic EP) raise `UltraFastUnsupportedError`; none returns success.

Per request, the client logs `UltraFast request <id> finished: finish=… prompt_tokens=… cached_tokens=… completion_tokens=…` with the internal request ID passed to native, for linking to the engine's own log line.

## Running the tests

```sh
adapters/vllm/tools/test_env.sh [ENV_DIR]     # partial clone of the pinned vLLM + venv
cd adapters/vllm
PYTHONPATH=<ENV_DIR>/vllm-src ULTRAFAST_VLLM_SRC=<ENV_DIR>/vllm-src <ENV_DIR>/venv/bin/python -m pytest tests -q
```

`VLLM_TARGET_DEVICE=cpu` is set by `tests/conftest.py` so vLLM builds a CPU platform. Without importable vLLM, the vLLM tests skip and the patch-tool tests still run. `tests/test_async_llm_seam.py` loads the patched file (built from the installed file's exact bytes) as a separate module, builds a real `VllmConfig` and renderer from a throwaway tokenizer, and drives `AsyncLLM.generate` over the double.

## Not verified here

The CPU adapter tests do not load the CUDA extension. They also do not qualify end-to-end BIS worker selection, the EOS identity comparison, multimodal checkpoints, a Linux run of `test_env.sh`, or the unpatched sync `LLMEngine` path.
