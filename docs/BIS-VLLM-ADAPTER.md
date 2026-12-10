# BIS vLLM adapter contract for the UltraFast shim

Fork issue [#5](https://github.com/baladithyab/deepseek-ultrafast/issues/5) (epic [#4](https://github.com/baladithyab/deepseek-ultrafast/issues/4)). Implementers use this to build [#6](https://github.com/baladithyab/deepseek-ultrafast/issues/6)–[#13](https://github.com/baladithyab/deepseek-ultrafast/issues/13). It is a contract, not a release note: **nothing here has run on a GPU.** Internal evaluation only; the engine license (`LICENSE`) still applies.

**Implementation status:** the adapter described here has since been built and run on B200 and B300 deployments. [`BIS-VLLM-ARCHITECTURE.md`](BIS-VLLM-ARCHITECTURE.md) describes what was built, with diagrams and measurements; statements below about nothing having run are from before that.

Scope: text-only, aggregated, one replica, TP4 on four B200, explicit context cap, no Redis, no peer fetch. SGLang, multimodal, prefill/decode split, 1M qualification and peer KV transfer are out of scope (#4).

Evidence tags: **[read]** confirmed by reading source at the pinned revisions. **[inference]** reasoned from source, not executed. **[reported]** observed by the integrator in a non-public worker driver; no reference is given, so the conformance checks below re-establish it. **[open]** needs evidence from a named issue.

Links are public and pinned. `U` = [deepseek-ultrafast@49153cc](https://github.com/basetenlabs/deepseek-ultrafast/tree/49153cc4130160bce3e673ecb0e4b4350c984c3c), `V` = [vllm@9c1d45c](https://github.com/vllm-project/vllm/tree/9c1d45c21836370104d4eb51d3b46eda20719c47), `D` = [dynamo@529655f](https://github.com/ai-dynamo/dynamo/tree/529655f149262e2ee97a86ef5610790f2d1dd0d3) (public Dynamo vLLM worker, used only as a reference for how a native adapter drives `AsyncLLM`).

## 1. Pins

| Item | Pin | Status |
|---|---|---|
| vLLM | `9c1d45c21836370104d4eb51d3b46eda20719c47` (2026-11-19, "[Model Loader] Remove the torchao reload decorator (#68329)") | **Exact.** Every `V` link. |
| UltraFast | `49153cc4130160bce3e673ecb0e4b4350c984c3c` | **Exact.** Every `U` link; the contract worktree is checked out at that commit. |
| Reference worker | Dynamo `529655f149262e2ee97a86ef5610790f2d1dd0d3` | Reference only. That the BIS driver matches it is **[open]**. |
| Checkpoint | HF `deepseek-ai/DeepSeek-V4.1-Flash` at `314113f8a7dadb388215396ba5fbee2c610a04d6` (public API, read 2026-12-07); `tokenizer.json` sha256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b` (downloaded from `main` in the same session as the API read) | Candidate. #10 must freeze it. |
| Serving image | Selected by `gpuTRTImage`, which takes precedence over `engine_backend` ([BIS config](https://docs.baseten.co/engines/bis-llm/bis-llm-config.md), L70-78) | **Unverified.** No tag or digest recorded. |
| Python ABI | Upstream allows `>=3.11,<3.15` ([`pyproject.toml#L34`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/pyproject.toml#L34)); upstream Dockerfile defaults to 3.12 ([`Dockerfile#L26`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/docker/Dockerfile#L26)) | **Unverified** for the BIS image. The PyO3 wheel must be built for the image's ABI (#8, #10). |
| CUDA | Upstream Dockerfile `CUDA_VERSION=13.2.1` ([`Dockerfile#L25`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/docker/Dockerfile#L25)); UltraFast builds and runs on `13.0.1` ([`Dockerfile#L1`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/deploy/Dockerfile#L1), [`Dockerfile#L19`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/deploy/Dockerfile#L19)), `cudarc` feature `cuda-13000` ([`Cargo.toml#L11`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/Cargo.toml#L11)) | **Unverified** pairing. 13.0 vs 13.2 in one image is untested. |
| Torch | Upstream `torch==2.14.0` ([`cuda.txt#L7`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/requirements/cuda.txt#L7)) | **Unverified** for the BIS image. |
| cuDNN | UltraFast installs `libcudnn9-cuda-13=9.14.0.64-1` ([`Dockerfile#L20`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/deploy/Dockerfile#L20)); Torch wheels bring their own | **Unverified** coexistence in one process. Check loaded libraries at first import (section 7). |
| GPU smoke | None. No UltraFast image, wheel or passing GPU run exists in this repo. README speed figures are the upstream author's claims, not reproduced here | State this in every result. |

Build prerequisites (Linux, CUDA 13 toolkit, `DSUF_SM=sm_100a` for B200) are in [`README.md#L26-L44`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/README.md#L26-L44). A macOS host cannot build the kernels crate, so no Rust or Python check was run for this document.

## 2. Mismatches the implementers must know first

Issue #5 says to stop and document a mismatch the native adapter cannot satisfy without changes outside the fork. None of these needs a change outside the fork; M1, M3 and M4 need fork changes before anything can start.

| # | Finding | Evidence | Consequence |
|---|---|---|---|
| M1 | No configuration seam replaces the engine core. `AsyncLLM.__init__` builds `EngineCoreClient.make_async_mp_client` inline; `from_vllm_config` only resolves an `Executor` class. A custom `Executor` keeps vLLM's scheduler and KV manager above it, which contradicts "UltraFast owns scheduling". | [`async_llm.py#L194-L202`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L194-L202), [`async_llm.py#L250-L277`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L250-L277), [`abstract.py#L66-L103`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/executor/abstract.py#L66-L103) | The fork patches the construction at `L194-L202` to build a shim `EngineCoreClient` (section 3). **[read]** |
| M2 | Stock vLLM already serves this checkpoint: `DeepseekV41ForCausalLM` is in the model registry and the HF `config.json` names it. A broken shim can fall back to a working stock engine and still return 200. | [`registry.py#L382-L385`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/model_executor/models/registry.py#L382-L385); public HF `config.json` | The Rust-path proof (section 7) is mandatory, and the shim must fail startup rather than fall back. **[read]** |
| M3 | UltraFast has no per-request error event and exits the process on a rank error. | `Event` has `Started`, `Tokens`, `Done` only ([`generation.rs#L38-L55`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/generation.rs#L38-L55)); `std::process::exit(1)` in [`engine.rs#L229-L234`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/engine.rs#L229-L234) | In-process, that kills the Python worker. #6 adds a terminal error event and a fatal state that maps to `EngineDeadError`. **[read]** |
| M4 | The engine cannot start without Redis and RDMA today. `PeerCache::start` requires a routable bind address, starts the RDMA data plane and opens a Redis client. | [`lib.rs#L305-L327`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/kv-transfer/src/lib.rs#L305-L327), [`peer.rs#L55-L68`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/peer.rs#L55-L68) | #7's local-only mode is a prerequisite for the first start, not an optimisation. **[read]** |
| M5 | The engine runs one job at a time. | Single `while let Some(job) = shared.next_job(...) { w.job(&job)? }` loop ([`engine.rs#L219-L223`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/engine.rs#L219-L223)) | Real running concurrency is 1; later requests queue. Report `max_num_seqs` honestly. TTFT under load is queue wait. **[read]** |
| M6 | UltraFast has no paged KV blocks, so `num_gpu_blocks` has no native value. Its reuse store is a byte-budgeted snapshot store. | [`peer.rs#L55-L68`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/peer.rs#L55-L68) | Do not invent a block count. Unknown stays unknown (section 5). **[read]** |
| M7 | The worker driver is reported not to pass the request's user/session identity to aggregate `generate`; the prompt can carry `cache_salt`. The public reference worker does pass `session_id` ([`handlers.py#L3485-L3499`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/handlers.py#L3485-L3499)), but `scheduler.py` at the pinned revision never references it, and it only labels events ([`kv_events.py#L89-L94`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/distributed/kv_events.py#L89-L94)). | **[reported]** + the cited public code | Session identity is an unproven contract. Until #12 proves one, every request gets a request-local scope and reports zero reuse (section 8). |
| M8 | The public reference health canary sends `temperature: 0.0`, which UltraFast rejects (temperature is fixed at 1). | [`health_check.py#L82-L91`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/health_check.py#L82-L91), [`SERVER.md#L78-L79`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L78-L79) | Health must be `check_health` only, or the canary must use `temperature=1.0`. The driver is reported to await `check_health`. |
| M9 | A positive `kv_cache_usage` consumer (the reference publisher computes `num_gpu_block * kv_cache_usage`) and a zero `num_gpu_blocks` ("no known capacity") both exist downstream. | [`publisher.py#L75-L76`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/publisher.py#L75-L76), [`main.py#L1014-L1029`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/main.py#L1014-L1029) | A zero stat is a claim of "idle". Do not publish zeros as measurements (section 5). |
| M10 | The reported driver builds a local KV-event subscriber at startup even when no request uses event routing. | **[reported]** | Stock-startup success with an empty event stream is unqualified. Run the startup conformance check (section 5) before promising it. |

## 3. Construction seam and startup contract

**Seam (M1).** Keep real `AsyncEngineArgs` → `create_engine_config` → `AsyncLLM.from_vllm_config`. In the fork, replace only the `engine_core` construction at [`async_llm.py#L194-L202`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L194-L202) with a shim `EngineCoreClient`, selected by an explicit switch. Everything else stays stock and in-process: `renderer`, `InputProcessor` ([`async_llm.py#L168-L171`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L168-L171)), `OutputProcessor` ([`async_llm.py#L181-L187`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L181-L187)), stat-logger plumbing ([`async_llm.py#L204-L215`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L204-L215)), `generate`, `abort`. Switch off ⇒ byte-identical stock behavior (#9). `Executor.get_class` still runs at [`async_llm.py#L267`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L267); it resolves a class and the shim never instantiates it **[inference]**; confirm no vLLM worker process starts.

**Client surface the shim must provide** (everything `AsyncLLM` calls on `engine_core`; full list in [`async_llm.py#L1213-L1476`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L1213-L1476) and the abstract class [`core_client.py#L96-L389`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/core_client.py#L96-L389)):

| `engine_core` member | Used by | Shim behavior |
|---|---|---|
| `add_request_async(EngineCoreRequest)` | `add_request` ([`async_llm.py#L581-L601`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L581-L601)) | Validate (section 6), then submit token IDs to the Rust runtime. |
| `get_output_async() -> EngineCoreOutputs` | output handler ([`async_llm.py#L890-L896`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L890-L896)) | Await batched events; build `EngineCoreOutput`s (section 4). |
| `abort_requests_async(ids)` | `abort`, stop-string abort ([`async_llm.py#L967-L978`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L967-L978)) | Set the job's cancel flag; idempotent for finished ids. |
| `get_supported_tasks_async()` | first `add_request` ([`async_llm.py#L404-L409`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L404-L409)) | `generate` only. **[inference]** on the literal; check in #9. |
| `reset_prefix_cache_async(...)` | cache admin | Section 5. |
| `reset_mm_cache_async`, `reset_encoder_cache_async` | resets | Truthful no-ops: text-only, nothing cached. |
| `shutdown(timeout)` | `shutdown` ([`async_llm.py#L306-L318`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L306-L318)) | Section 5. |
| `resources.engine_dead`, `resources.stop_requested`, `engine_status`, `engine_ranks_managed`, `get_kv_event_sources()` | `errored`, health, loggers, events | Real values; `get_kv_event_sources()` is `{}` until stage 3. |
| `pause_generation_async`, `sleep_async`, `wake_up_async`, `checkpoint_*`, LoRA, `collective_rpc_async`, weight update, elastic EP, `profile_async` | optional features | Raise an explicit unsupported error. Never return success. |

**Startup values.** Set through the BIS `engine_config`, which takes vLLM's native names ([BIS config](https://docs.baseten.co/engines/bis-llm/bis-llm-config.md), L80-89; `AsyncEngineArgs` in [`arg_utils.py#L3287-L3290`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/engine/arg_utils.py#L3287-L3290)):

| Field | Value | Why |
|---|---|---|
| `tensor_parallel_size` | 4 | `--gpus` count is the TP degree ([`engine.rs#L120`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/engine.rs#L120)). |
| `max_model_len` | `max_seq - 64`, explicit | UltraFast keeps `4 * MAX_M = 64` tokens of speculative headroom ([`generation.rs#L57-L61`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/generation.rs#L57-L61), [`limits.rs#L1-L3`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/model/src/limits.rs#L1-L3)). A vLLM-side prompt+output check then implies the engine-side check. The 1M default ([`SERVER.md#L43-L49`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L43-L49)) is not qualified here. |
| `max_num_seqs` | 1 | M5. Whether the BIS frontend accepts 1 is **[open]** (#9, #11). |
| `max_num_batched_tokens` | the engine's `--chunk` (default 8192, [`SERVER.md#L29`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L29)) | It is the prefill chunk, not a batch budget **[inference]**. |
| `max_num_queued_reqs`, `max_num_queued_tokens` | set | Real admission control in the frontend ([`async_llm.py#L326-L397`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L326-L397), fields [`arg_utils.py#L616-L617`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/engine/arg_utils.py#L616-L617)). The engine's pending queue has no cap ([`request_queue.rs#L64-L69`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/request_queue.rs#L64-L69)). |
| `enable_prefix_caching` | `false`, set by the shim | There is no vLLM block cache on this path; the default is derived ([`arg_utils.py#L3118`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/engine/arg_utils.py#L3118)). Do not advertise prefix caching that is not vLLM's. A managed custom-engine deployment cannot turn it off from its config: the serving harness enables it by default, that default wins over `--no-enable-prefix-caching`, and the harness does not accept an engine config override. So the shim turns it off before validation and logs the old value. |
| `kv_events_config` | unset until stage 3 | [`kv_events.py#L10-L54`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/config/kv_events.py#L10-L54) |
| `speculative_config`, LoRA, structured outputs, multimodal | unset | UltraFast speculates internally; BIS speculation does not apply ([BIS advanced features](https://docs.baseten.co/engines/bis-llm/advanced-features.md), L130-170). |
| `stream_interval` | default | The frontend already splits and merges token batches ([`output_processor.py#L382-L403`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/output_processor.py#L382-L403)). |

Startup must block until all ranks finish warm-up and graph capture (the engine signals ready at [`engine.rs#L206-L217`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/engine.rs#L206-L217)) and must raise on failure. `from_vllm_config` is synchronous ([`async_llm.py#L250-L277`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L250-L277)), so a blocking start matches stock. After the handshake the shim writes only real values into `vllm_config` the way the stock client does ([`core_client.py#L884-L960`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/core_client.py#L884-L960), payload [`__init__.py#L109-L165`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/__init__.py#L109-L165)): `max_model_len` (real), `block_size`/`num_gpu_blocks` (see M6).

## 4. Request and stream contract

**Input.** `generate(prompt, sampling_params, request_id, **kwargs)` is an async iterator ([`async_llm.py#L740-L868`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L740-L868)). The prompt is a `TokensPrompt(prompt_token_ids=[...])`, optionally with `cache_salt`; the reference worker builds exactly that ([`engine_generate.py#L318-L325`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/engine_generate.py#L318-L325)) and forces `output_kind=DELTA` ([`engine_generate.py#L316`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/engine_generate.py#L316)). vLLM's `InputProcessor` turns it into an `EngineCoreRequest` ([`async_llm.py#L497-L527`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L497-L527), fields [`__init__.py#L168-L238`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/__init__.py#L168-L238)) and checks prompt length against `max_model_len` ([`input_processor.py#L558-L603`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/input_processor.py#L558-L603)). The shim hands `prompt_token_ids` to the runtime unchanged: **no detokenize/retokenize, no template**. Match mode is `TokenMatch::Exact` ([`snapshot.rs#L44-L49`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/kv-transfer/src/snapshot.rs#L44-L49)); `SameText` re-aligns tokens from cached text ([`SERVER.md#L72-L76`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L72-L76)) and is not allowed here.

**Output mapping.** The shim emits `EngineCoreOutputs` ([`__init__.py#L268-L368`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/__init__.py#L268-L368)); `OutputProcessor` does detokenization, stop-string checks, DELTA slicing and usage ([`output_processor.py#L731-L897`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/output_processor.py#L731-L897)).

| UltraFast event ([`generation.rs#L38-L55`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/generation.rs#L38-L55)) | `EngineCoreOutput` | Result seen by the driver |
|---|---|---|
| `Started{prompt_tokens, cached_tokens}` followed by `Tokens([first])` (sent back to back, [`engine.rs#L319-L320`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/engine.rs#L319-L320)) | **One** output: `new_token_ids=[first]`, `prefill_stats` from `PrefillStats.set(prompt_tokens, cached_tokens, 0)` ([`stats.py#L332-L345`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/metrics/stats.py#L332-L345)) | `RequestOutput.num_cached_tokens` ([`output_processor.py#L793-L797`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/output_processor.py#L793-L797)) |
| `Tokens(batch)` (accepted speculative tokens arrive as one batch) | `new_token_ids=batch` | `outputs[0].token_ids` delta |
| `Done{Stop}` | final `finish_reason=STOP` | `"stop"` |
| `Done{Length}` | `LENGTH` | `"length"` |
| `Done{Cancelled}` | `ABORT` | `"abort"` |
| terminal error (new, #6) | `FinishReason.ERROR` with `error=RequestError` ([`__init__.py#L311-L312`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/__init__.py#L311-L312)) | raised into `generate` ([`output_processor.py#L767-L775`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/output_processor.py#L767-L775)) |

Rules that follow from the code:

- `prefill_stats` is read **only on the first output of a request** (`is_prefilling`, [`output_processor.py#L793-L803`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/output_processor.py#L793-L803)). If the first output lacks it, cached tokens read 0 silently. Coalescing `Started` with the first token is required, not an optimisation.
- Usage: `completion_tokens` is the sum of emitted token IDs, and UltraFast counts the EOS token it emits ([`engine.rs#L357-L359`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/engine.rs#L357-L359), [`SERVER.md#L88`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L88)). Whether vLLM's DELTA `token_ids` should include the EOS ID is **[open]**: the golden fixture (section 9) decides, and the shim and runtime counts must agree with it.
- Stop: UltraFast stops only on its EOS list ([`api.rs#L352`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/api.rs#L352)). Stop strings are matched in the HTTP layer, not the engine ([`api.rs#L339-L361`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/api.rs#L339-L361)); see section 6.
- Output budget: the engine caps at `min(256000, max_seq - 64 - prompt)` ([`generation.rs#L57-L61`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/generation.rs#L57-L61)). vLLM fills an unset `max_tokens` up to `max_model_len` ([`input_processor.py#L477-L480`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/input_processor.py#L477-L480)), so the shim clamps and finishes with `length`, matching UltraFast's own cap ([`SERVER.md#L83-L87`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L83-L87)).
- Seed: pass `seed` as `u64`; UltraFast casts `i64` with `as u64` ([`api.rs#L344-L347`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/api.rs#L344-L347)). Negative seeds wrap; fixture it explicitly.
- `n > 1` fan-out ([`async_llm.py#L548-L579`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L548-L579)) is never reached because `n != 1` is rejected.

## 5. Lifecycle, capacity and failure

| Call | Contract |
|---|---|
| **Health** | `check_health` raises iff `errored` ([`async_llm.py#L1148-L1153`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L1148-L1153), [`async_llm.py#L1413-L1415`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L1413-L1415)). The shim sets `resources.engine_dead` on a Rust fatal state; the reference worker exits on `EngineDeadError` ([`handlers.py#L4437-L4441`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/handlers.py#L4437-L4441)). It never reports healthy during startup or after shutdown begins. |
| **Fatal error (M3)** | The Rust runtime reports a fatal state instead of `exit(1)`; the shim fails all pending requests, then sets `engine_dead`. In-process `exit(1)` is not acceptable. |
| **Queue readings** | `get_num_unfinished_requests` and `get_num_queued_tokens` are counted client-side in the frontend ([`async_llm.py#L320-L324`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L320-L324)) and are real with no shim work. `check_admission` enforces the limits from section 3. |
| **Scheduler stats** | `SchedulerStats` ([`stats.py#L224-L260`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/metrics/stats.py#L224-L260)) arrives via `EngineCoreOutputs.scheduler_stats`. The shim may fill `num_running_reqs` (0/1) and `num_waiting_reqs` from the real queue, and `prefix_cache_stats` from real `cached_tokens`. It has **no** `kv_cache_usage`; do not publish `0.0` as a measurement. Either run with stat logging disabled at the driver (`disable_log_stats`, [`async_llm.py#L250-L263`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L250-L263)) or confirm in the conformance check that the consumer tolerates the field being absent. |
| **Capacity** | `max_model_len` real. `num_gpu_blocks`/`block_size`: none natively (M6). Report absent/zero as "unknown" only if the driver treats zero as unknown (**[reported]**); never a made-up positive number. Any capacity the shim does expose comes from the engine's real limits (context cap, one running slot, snapshot-store byte budget). |
| **Cancellation** | `generate` cancel/close → `abort` ([`async_llm.py#L821-L826`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L821-L826), [`async_llm.py#L967-L978`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L967-L978)) → `abort_requests_async` → set the job's cancel flag. In flight: the decode loop reads it every iteration and ends with `Done{Cancelled}` ([`engine.rs#L331-L371`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/engine.rs#L331-L371)). Queued: `discard` emits `Done{Cancelled, 0}` ([`generation.rs#L34-L37`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/generation.rs#L34-L37)). Both must free the request slot, and a following request must succeed (#11). Stop-string aborts arrive the same way ([`async_llm.py#L933-L936`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L933-L936)). |
| **Cache reset** | Mirror vLLM: `reset_prefix_cache(reset_running_requests=False, reset_connector=True)` returns `False` and changes nothing while a request runs, `True` after clearing the store when idle ([`scheduler.py#L3331-L3368`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/core/sched/scheduler.py#L3331-L3368), [`core.py#L931-L936`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/core.py#L931-L936)). `reset_running_requests=True` re-queues running work in vLLM; UltraFast cannot, so raise unsupported. A reset also invalidates published events (stage 3). The reference calls it with `reset_connector=True` and treats `False` as failure ([`handlers.py#L2354-L2362`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/handlers.py#L2354-L2362)). |
| **Shutdown** | `shutdown(timeout)` ([`async_llm.py#L306-L318`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L306-L318)) closes admission ([`engine.rs#L146-L149`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/engine.rs#L146-L149)), cancels or drains in-flight jobs within the timeout, joins rank threads and releases the GPUs. Outstanding streams end with `ABORT`, not a hang. Reject new submissions first: `Queue::push` asserts if called after close ([`request_queue.rs#L64-L69`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/request_queue.rs#L64-L69)), which would panic a shutting-down worker. #6 covers this. |

**Startup conformance check** (no routing, no events; run in #9 against the shim, record each line, do not pass if a line is blank):

1. Construct through the same `from_vllm_config` call shape the driver uses and record which of `cache_config.block_size`, `cache_config.num_gpu_blocks`, `scheduler_config.max_num_seqs`, `scheduler_config.max_num_batched_tokens`, `model_config.max_model_len` are set, and to what.
2. Run the driver's publisher/metrics initialisation with event routing off and record whether it requires a positive block count, an event source, or all DP ranks local (M10).
3. Run once with stat logging disabled and once with limited real stats. Record, per consumer, what it does with each missing signal.
4. Any signal the driver requires and the engine cannot supply is recorded as a mismatch. It is not filled with a placeholder.

## 6. Unsupported and constrained controls

Rule: validate **before** the job is enqueued and raise `VLLMValidationError`; `generate` re-raises it as a client error ([`async_llm.py#L835-L841`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L835-L841)) and aborts the registered request. Test that no per-request state leaks, because the check runs after `OutputProcessor` registration ([`async_llm.py#L581-L601`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L581-L601)). Fields from [`sampling_params.py#L285-L419`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/sampling_params.py#L285-L419).

| Control | Behavior | Basis |
|---|---|---|
| `n` | `1` only | [`api.rs#L328-L330`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/api.rs#L328-L330) |
| `temperature`, `top_p` | must equal `1.0` | [`SERVER.md#L78-L79`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L78-L79) |
| `top_k`, `min_p`, penalties, `logit_bias`, `allowed_token_ids` | neutral values only (`0`, `0.0`, `0.0`/`1.0`, empty) | Not in `Job` ([`generation.rs#L6-L18`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/generation.rs#L6-L18)) **[inference]** |
| `seed` | supported | section 4 |
| `max_tokens` | clamp to engine cap, finish `length` | section 4 |
| `min_tokens > 0`, `ignore_eos` | reject | Not in `Job` **[inference]** |
| `stop_token_ids` | pass into `Job.stop_ids` once #6 exposes it; until then reject | `stop_ids` exists ([`generation.rs#L15`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/generation.rs#L15)) |
| `stop` strings | **Reject in stage 1.** Open decision (#6/#11): a string stop ends the request by an after-the-fact abort, so the engine has already produced tokens past the stop and a snapshot could contain them | [`output_processor.py#L827-L836`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/output_processor.py#L827-L836) **[inference]** |
| `logprobs`, `prompt_logprobs`, `logprob_token_ids` | reject | [`SERVER.md#L89`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L89) |
| `structured_outputs` | reject | [`SERVER.md#L89`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L89) |
| `output_kind` | all three kinds (DELTA/CUMULATIVE/FINAL_ONLY) work; handled in the frontend | [`output_processor.py#L397-L403`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/output_processor.py#L397-L403) |
| streaming-input prompts (`AsyncGenerator`) | reject | [`async_llm.py#L452-L469`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L452-L469) |
| `lora_request`, `prompt_embeds`, multimodal features | reject | Text-only |
| `priority` | non-zero rejected; whether frontends send non-zero is **[open]** (#11) | The reference maps routing priority into it ([`engine_generate.py#L340-L349`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/engine_generate.py#L340-L349)) |
| `data_parallel_rank` | `None` or `0` | DP=1 |
| `kv_transfer_params`, `kv_hints` | reject non-null | No connector, no peer fetch |
| `session_id` | accepted, **not trusted as cache identity** | M7, section 8 |
| `trace_headers` | ignored (tracing off) | [`async_llm.py#L435-L437`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/v1/engine/async_llm.py#L435-L437) |
| pause/sleep/checkpoint/weights/profile/`collective_rpc` | explicit unsupported error | Section 3 |

Frontend-level controls (tools, templates, reasoning parsing, response format) belong to BIS and are not the shim's. UltraFast's own HTTP limits ([`SERVER.md#L89-L90`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L89-L90)) bind only controls that reach the engine.

## 7. Proving requests reach UltraFast, not stock vLLM

**Why these do not satisfy the contract:**

- **A `return` smoke** (an adapter that returns canned text/tokens, or exits early, after `AsyncLLM` plumbing works) proves nothing about the engine. M2: stock vLLM can serve the same checkpoint, so "HTTP 200 with tokens" does not tell the two apart.
- **Regular HTTP** (forwarding to UltraFast's `serve`) is a different design: it re-renders templates and re-tokenizes inside UltraFast ([`SERVER.md#L65-L76`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L65-L76)), needs Redis and RDMA ([`SERVER.md#L5-L8`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L5-L8)), and bypasses BIS-owned tokenization. #4 excludes it and #2 is a separate path.
- **No-op metrics** (zero usage, zero capacity, empty events) feed downstream consumers a claim of "idle and empty" (M9) and hide a broken engine. #9 forbids fabricated capacity or metrics.

**Required evidence, all four, on one run (#9, #11):**

1. **Construction.** `type(engine.engine_core)` is the shim class, and no vLLM EngineCore or worker child process exists. Record the process tree (title naming is **[inference]**).
2. **GPU ownership.** `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` shows the four GPUs held by the single worker process that loaded the extension. A stock engine shows separate worker processes.
3. **Per-request linkage.** The shim logs `request_id` ↔ UltraFast's `request_end` line with `average_iteration_ms` and `average_accept_length` ([`README.md#L122-L124`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/README.md#L122-L124)), and the engine's `cached_tokens` equals the `num_cached_tokens` returned to the driver. Only UltraFast produces the acceptance figure.
4. **Negative controls.** (a) Starting the shim against an invalid checkpoint path fails startup; it does not fall back. (b) With the switch off, the same request is served by stock behavior, and the log lacks the UltraFast linkage line. Both must be shown.

Also record, at first import, whether two cuDNN/cuBLAS copies are mapped into the process (Python `/proc/self/maps` listing); the CUDA/Torch pairing in section 1 is unverified until this is clean.

## 8. KV reuse: three stages, in order

**Stage 1: exact-token local KV (#7).** One in-process snapshot store, bounded by bytes, with no Redis client, no peer listener, no RDMA probe, no remote lookup. Reuse requires an identical token prefix. Identity binds model config, tokenizer, `max_seq`, TP and decode numerics ([`peer.rs#L18-L27`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/peer.rs#L18-L27), [`cache_identity.rs#L3-L5`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/server/src/cache_identity.rs#L3-L5)). The reusable range is a window, not any prefix: tokens `[tail_start + 256, len]`, with the last prompt token always recomputed ([`snapshot.rs#L154-L178`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/kv-transfer/src/snapshot.rs#L154-L178), tail sizes [`snapshot.rs#L8-L9`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/crates/kv-transfer/src/snapshot.rs#L8-L9)). The scope key comes from `cache_salt` (namespaced as the reference does, [`handlers.py#L443-L468`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/components/src/dynamo/vllm/handlers.py#L443-L468)) or, absent that, a **request-local** scope with no reuse (M7). A deployment whose requests may all share prefixes, such as one serving a single organization, can opt in to `ULTRAFAST_DEFAULT_CACHE_SCOPE`: salt-less requests then share that scope, as vLLM's own prefix cache shares salt-less requests, and its KV events carry no salt so the router matches them. A header value is never an identity. Acceptance is the #7 matrix: cold request runs; same-scope extension reports real `cached_tokens`; an unrelated scope reuses nothing; eviction and restart give a safe miss and recompute. Until BIS delivers an identity, the same-scope case is proven at the Rust/PyO3 level with an explicit scope; through BIS it is proven only when a caller sets `cache_salt` or the deployment sets the default scope **[open]**.

**Stage 2: session affinity (#12).** BIS pins related requests to one replica by header `x-session-affinity` ([BIS sticky sessions](https://docs.baseten.co/engines/bis-llm/advanced-features.md), L59-61). Affinity only helps if the worker's cache scope derives from the same key. If it does not, the result is a miss, which is safe. Show same-session turns on the same worker with real `cached_tokens`, isolation of another session, and a safe recompute after the warm worker is removed. Do not claim event routing here.

**Stage 3: resident-block events (#13).** Dynamo scores workers from KV events and credits by medium ([`routing-concepts.md#L22-L36`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/routing-concepts.md?plain=1#L22-L36), [`routing-concepts.md#L84`](https://github.com/ai-dynamo/dynamo/blob/529655f149262e2ee97a86ef5610790f2d1dd0d3/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/routing-concepts.md?plain=1#L84)). The public event types are `BlockStored` (hashes, parent, token IDs, `block_size`, `extra_keys`, `medium`, `session_id`), `BlockRemoved` and `AllBlocksCleared` ([`kv_events.py#L56-L97`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/distributed/kv_events.py#L56-L97), [`kv_events.py#L123-L145`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/distributed/kv_events.py#L123-L145)), published by the `zmq` publisher ([`kv_events.py#L10-L54`](https://github.com/vllm-project/vllm/blob/9c1d45c21836370104d4eb51d3b46eda20719c47/vllm/config/kv_events.py#L10-L54)). Separate two questions the router cannot separate:

- **Resident:** a block exists in the local store. The event stream can say this.
- **Eligible for this request:** same scope, same identity, inside the restorable window, token-exact. Only the engine knows this, and it reports it as `cached_tokens` at run time.

A block-hash event over an arbitrary prefix would predict hits UltraFast cannot serve: another scope's blocks; prefixes shorter than `tail_start + 256`; the always-recomputed last token. So publish only blocks inside the restorable window, bind the scope as the salt (`extra_keys`), use the host medium, and emit removals on eviction, `reset_prefix_cache` and restart (`AllBlocksCleared`). Accept stage 3 only with the #13 evidence: predicted overlap equals engine-reported reuse, **zero** positive predictions with actual reuse 0, evicted entries stop attracting requests. If the router cannot represent the engine's eligibility without false hits, keep stage 2 and write down the missing contract. Dynamo selects the worker; it does not move snapshots.

**Advertising ceiling and the saved tail (2026-12-09).** The local inventory advertises a scoped text snapshot only when it restores from token 0 (`Advert::of`, `crates/kv-transfer/src/inventory.rs`), that is when its saved tail covers the whole sequence. The capture used to save `generated + 512` tokens of per-token state, so no prompt longer than about 512 tokens was ever advertised: a two-worker BIS run with 1,025-token prompts sent zero events and routed warm requests at chance (2/8), while the same run with 449-token prompts routed 8/8 with full reuse. The capture now saves the whole sequence up to `SAVED_TAIL` (8,192 tokens, `SNAPSHOT_TAIL` in `crates/server/src/publisher.rs`). Every snapshot up to 8,192 tokens is advertised and any shared prefix reuses it; longer sequences are still not advertised. The cost is 32 KiB of raw per-token state (the sliding-window rows of the 20 encoder layers plus the compressor history of three source layers) on top of about 1 KiB per token of FP4 compressed KV and a fixed 5 MiB. A 1,025-token prompt grows from 22 to 38 MiB and an 8,192-token one from 46 to 270 MiB, so the same host budget holds 1.7 to 6 times fewer snapshots. Advertising a later restore point instead would predict hits for requests that share fewer tokens than `tail_start + 256`, which the stage 3 acceptance rule forbids.

## 9. Golden fixtures

Inputs below are observed, not assumed: the public tokenizer file above, the Python `tokenizers` package `0.23.3`, `add_special_tokens=False`. (UltraFast pins Rust `tokenizers =1.0.0-rc.5`, [`Cargo.toml#L17`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/Cargo.toml#L17); re-record the IDs with it, and with the BIS frontend, before trusting them.) BOS = 0, EOS = 1, vocab = 129280 (public `config.json`; `<｜begin▁of▁sentence｜>` and `<｜end▁of▁sentence｜>` map to 0 and 1).

| Text | Token IDs |
|---|---|
| `Hello, world!` | `[19923, 14, 2058, 3]` |
| `The capital of France is` | `[671, 6102, 294, 8760, 344]` |

Templated chat prompts are rendered by the BIS frontend with `deepseek-recipe` at `8cadfede7063c896b944e7bae05daa3549ae97ea` ([`SERVER.md#L66`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/docs/SERVER.md#L66)); capture them from the frontend, do not hand-write them.

Output fixtures cannot be produced without a GPU run, so none exist. On the first run record per case: input IDs, `seed`, `max_tokens`, output token IDs per chunk, finish reason, `prompt_tokens`, `completion_tokens`, `cached_tokens`, and the UltraFast `request_end` line. Assert at three levels: **L0** structure (DELTA chunks concatenate to the final output, one terminal chunk, usage consistent); **L1** same seed repeated gives the same IDs, recorded as a result because determinism is unverified; **L2** golden ID equality only if L1 holds, otherwise assert L0 plus section 7 evidence.

## 10. Acceptance matrix

All rows are **open** until run. The first column names the evidence a reviewer should expect.

| # | Requirement | Evidence | Issue |
|---|---|---|---|
| A1 | Image digest, Python ABI, CUDA, Torch, cuDNN, checkpoint revision recorded | Pin table with every cell filled; import/startup check on the digest | #10 |
| A2 | Native construction yields shim-backed `AsyncLLM`; switch off is stock | Type assertion; stock regression run | #9 |
| A3 | Token IDs in, DELTA token IDs out, no retokenization | Runtime test plus golden fixture L0/L1 | #6, #8, #9 |
| A4 | Finish reasons and usage (prompt, completion, cached) agree across engine, shim and frontend | Per-case table | #9, #11 |
| A5 | Queued and in-flight cancel free the slot; next request succeeds | Runtime test; BIS mid-stream cancel probe | #6, #8, #11 |
| A6 | Health, fatal error → `errored`, shutdown with no hang | Fault injection results | #6, #9 |
| A7 | Startup conformance check complete; no fabricated capacity/metrics | Filled section 5 checklist | #9 |
| A8 | Reset semantics (`False` when busy, `True` when idle, unsupported on `reset_running_requests=True`) | Test results | #7, #9 |
| A9 | Every row of section 6 fails clearly, before enqueue, no leaked state | Negative test per row | #9, #11 |
| A10 | Rust path proven (four signals plus both negative controls) | Section 7 bundle | #9, #11 |
| A11 | Local KV matrix (cold, extension, unrelated, evict/restart) with no Redis/RDMA | Test log with network off | #7 |
| A12 | Affinity: same worker, real `cached_tokens`, isolation, safe failover | Worker IDs and counts | #12 |
| A13 | Events: predicted overlap = actual reuse; no false hits; eviction/restart; or documented blocker | Evidence bundle | #13 |
| A14 | Three-API streaming, usage, cancel through the BIS endpoint; one worker; deactivated to zero replicas | Redacted result matrix | #11 |

## 11. Runnable plan

What exists and runs today (read-only, no GPU):

```sh
# pins resolve
gh api repos/vllm-project/vllm/commits/9c1d45c21836370104d4eb51d3b46eda20719c47 --jq .sha
git -C <deepseek-ultrafast checkout> cat-file -t 49153cc4130160bce3e673ecb0e4b4350c984c3c
curl -sfL https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash | jq -r .sha

# input fixtures (section 9)
curl -sfL https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/tokenizer.json -o tokenizer.json
sha256sum tokenizer.json
uv run --with tokenizers python - <<'EOF'
from tokenizers import Tokenizer
t = Tokenizer.from_file("tokenizer.json")
for s in ["Hello, world!", "The capital of France is"]:
    print(repr(s), t.encode(s, add_special_tokens=False).ids)
EOF
```

What must be built first; each command is defined by its issue, because none exists at the pinned commit:

1. **#7** local-only snapshot mode, so the engine starts without Redis or RDMA (M4).
2. **#6** embeddable runtime: token submit, batched events, terminal error, cancel, shutdown.
3. **#8** PyO3 wheel on the image's ABI (A1).
4. **#9** shim `EngineCoreClient` and the construction switch; run the section 5 conformance check and the section 6 negative tests; collect section 7 evidence.
5. **#10** digest-pinned image, import and startup checks.
6. **#11** one-worker BIS smoke; then **#12** affinity on two workers; then **#13** events.

The first Linux/CUDA 13 build of [`README.md#L41-L44`](https://github.com/basetenlabs/deepseek-ultrafast/blob/49153cc4130160bce3e673ecb0e4b4350c984c3c/README.md#L41-L44) and the first four-B200 run are the earliest points at which anything above becomes executable evidence; until then every runtime claim stays **[open]**.

## 12. Constraints

No Slack content, secrets, environment identifiers or non-public serving source or references are used or cited here; the **[reported]** rows state a conclusion only. Sampling and cache behavior outside the pinned revisions is not covered. Publishing anything from this document (issues, PRs, public posts) needs separate approval.
