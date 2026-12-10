# UltraFast on BIS: implemented architecture

This document describes what branch `bis-vllm-adapter` builds and runs: the DeepSeek-UltraFast native engine serving behind a managed Baseten BIS deployment (`bis_llm.config.custom_engine`, framework `vllm`), with exact-prefix KV reuse and KV-aware routing. [`BIS-VLLM-ADAPTER.md`](BIS-VLLM-ADAPTER.md) is the contract this implements (pins, mismatches, acceptance matrix); read it for why each rule exists. Measurements below come from Baseten deployments on 4×B200 in December 2026.

## 1. Components

BIS owns the HTTP surface, chat templating, tool and reasoning parsing, and routing. The worker runs vLLM's `AsyncLLM`, patched so that its engine core is the UltraFast adapter instead of vLLM's scheduler. The adapter hands token IDs to the native engine through PyO3. The native engine owns the GPUs, runs one request at a time with speculative decoding, and keeps per-scope KV snapshots in host memory. A bridge thread advertises those snapshots to the router as KV events.

```mermaid
flowchart LR
    Client([Client: OpenAI or Anthropic API])
    subgraph BIS["BIS frontend and router"]
        FE["Frontend<br/>chat_processor deepseek_v41_flash<br/>tool_call_parser and reasoning_parser deepseek_v41"]
        Router["KV router<br/>use_kv_events, router_active_request_weight"]
        Index[("Block index<br/>per cache_salt namespace")]
    end
    subgraph Worker["Worker pod, 4×B200"]
        BW["BIS vLLM worker"]
        subgraph Py["Python: vLLM AsyncLLM, patched"]
            Client2["UltraFastEngineCoreClient<br/>(ultrafast_vllm_adapter)"]
            Bridge["SnapshotEventBridge<br/>polls inventory every 50 ms"]
        end
        subgraph Native["Rust: ultrafast_native.Engine (PyO3)"]
            Ingress["Ingress and admission queue"]
            Prep["KV prep thread<br/>looks up candidates ahead"]
            Ranks["Rank threads ×4 (TP)<br/>prefill, speculative decode"]
            Pub["Publisher thread<br/>copy, hash, publish"]
            Store[("Snapshot store<br/>host memory, LRU by bytes,<br/>one snapshot per scope")]
        end
    end
    Client --> FE --> Router --> BW --> Client2
    Client2 -- "submit(token ids, cache_scope)" --> Ingress
    Ingress --> Prep --> Ranks
    Store -- "resident snapshot" --> Prep
    Ranks -- "capture" --> Pub --> Store
    Store -- "inventory" --> Bridge
    Bridge -- "ZMQ KV events" --> Index --> Router
    Ranks -- "token stream" --> Client2
```

| Component | Code | Role |
| --- | --- | --- |
| vLLM patch | `adapters/vllm/patches/0001-async-llm-ultrafast-engine-core.patch` | With `ULTRAFAST_NATIVE_ENGINE=1`, `AsyncLLM` builds its engine core with `create_engine_core_client` instead of `make_async_mp_client` |
| Adapter client | `adapters/vllm/ultrafast_vllm_adapter/client.py`, `requests.py` | Validates each request (sampling must be neutral), derives the cache scope, submits, and turns native token batches into vLLM outputs |
| Event bridge | `adapters/vllm/ultrafast_vllm_adapter/kv_events.py` | Publishes the native snapshot inventory as Dynamo `BlockStored`/`BlockRemoved` events on medium `CPU_TIER1` |
| Settings | `adapters/vllm/ultrafast_vllm_adapter/settings.py` | Rejects vLLM settings the engine cannot honor; reads `ULTRAFAST_*` variables |
| PyO3 binding | `crates/python/src/engine.rs`, `request.rs` | `Engine.submit`, `cancel`, `cache_snapshot_inventory`, `reset_prefix_cache`; maps a scope to a session key |
| Engine runtime | `crates/server/src/engine.rs`, `runtime.rs` | Ingress, KV prep, rank threads, admission wait, restore, capture |
| Publisher | `crates/server/src/publisher.rs` | Two export slots, the publication thread, in-flight tracking (`Pending`) |
| Snapshot store | `crates/kv-transfer/src/lib.rs`, `snapshot.rs` | Local backend: revisions, fences, LRU by bytes, inventory |

## 2. One request

The ingress thread queues each submission. A KV prep thread looks up each queued job's resident snapshot before the job reaches the GPU, so rank 0 only revalidates it. Prefill starts after the reused prefix; decode runs as captured CUDA graphs. Two captures may happen per request: one after prefill (skipped unless both export slots are free) and one after decode. Both are published off the request's critical path.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant FE as BIS frontend and router
    participant AD as Adapter (Python)
    participant EN as Native engine, rank 0
    participant ST as Snapshot store
    participant PB as Publisher thread
    C->>FE: POST /v1/chat/completions
    FE->>FE: template, tokenize, pick worker by KV overlap and load
    FE->>AD: EngineCoreRequest (token ids, cache_salt)
    AD->>AD: validate, derive cache_scope
    AD->>EN: submit(ids, max_tokens, seed, stops, cache_scope)
    EN->>ST: lookup(session, prompt) by the KV prep thread
    ST-->>EN: candidate with resident snapshot
    EN->>EN: admission wait only if an in-flight capture could add reuse
    EN->>ST: revalidate candidate
    EN->>EN: restore reusable prefix to GPU, prefill the rest
    EN-)PB: prefill capture (only with 2 free slots)
    EN-->>AD: Started (prompt tokens, cached tokens), first token
    loop speculative decode
        EN-->>AD: token batches
        AD-->>FE: RequestOutput deltas
        FE-->>C: SSE chunks
    end
    EN-->>AD: Done (finish reason)
    EN-)PB: completion capture (prompt + output)
    PB->>ST: publish snapshot, new revision
```

## 3. Cache scope

The cache scope decides which requests may share KV. It is one string per request; the native engine keeps at most one snapshot per scope, and only exact token prefixes are reused. BIS derives `cache_salt` at its trust boundary. Without a salt, a request is isolated unless the deployment opts in to a shared default.

```mermaid
flowchart TD
    R["Request reaches the adapter"] --> S{"skip_reading_prefix_cache?"}
    S -- yes --> L["Request-local key<br/>no reuse, nothing shared"]
    S -- no --> K{"cache_salt set and non-empty?"}
    K -- yes --> SALT["scope = cache_salt<br/>events carry the salt"]
    K -- no --> D{"ULTRAFAST_DEFAULT_CACHE_SCOPE set?"}
    D -- yes --> DEF["scope = default<br/>events carry no salt"]
    D -- no --> L
```

Events for the default scope carry no salt because the router hashes a salt-less request's blocks in the salt-less namespace; events for any other scope carry that scope as `cache_salt`. Set the default only where every request may share cached prefixes, such as a deployment that serves one organization. That is what vLLM's own prefix cache does with salt-less requests. Measured on 2 replicas: eight salt-less requests sharing a 4,957-token system prompt all went to one worker, and the last seven each reused 4,949 tokens. BIS health checks are salt-less too and run about every 10 s per replica. Their 2-token snapshots used to replace the shared one, so a request 60 s after another with the same 4,579-token prefix reused 1 token. Sequences shorter than 256 tokens (`MIN_SNAPSHOT_TOKENS`) are now not captured, and the same test reuses 4,571.

## 4. Snapshots: capture, publication, restore

A snapshot is the state needed to resume a sequence: compressed (FP4) main KV for every token, plus raw per-token state (sliding-window KV and compressor history) for the last `SAVED_TAIL` = 8,192 tokens. Saving the whole sequence up to 8,192 tokens makes it restorable from token 0, so any shared prefix can reuse it and the inventory can advertise it. Longer sequences restore only from `len − 8,192 + 256` and are not advertised.

| Snapshot of | Size |
| --- | --- |
| Formula | ~5 MiB + ~1,064 B per token (FP4 KV) + 32 KiB per token of saved tail |
| 1,025 tokens | 38 MiB |
| 4,096 + 128 tokens | ~137 MiB |
| 8,006 + 128 tokens | ~263 MiB |
| Largest (`max_snapshot`) | 329,177,344 bytes |

Rank 0 queues the capture copy and FP4 pack on its own stream into one of two export slots (GPU buffers), then hands the slot to the publisher thread. The publisher copies the slot to host through two halves of an 8 MiB pinned buffer, hashing each half (BLAKE3) while the other transfers, then validates the manifest and publishes the snapshot. A snapshot built in this process is not hashed a second time on publish; snapshots received from a peer are.

```mermaid
sequenceDiagram
    participant R0 as Rank 0 stream
    participant SL as Export slot (GPU)
    participant PB as Publisher thread
    participant PH as Pinned staging halves
    participant ST as Snapshot store
    participant BR as Event bridge
    R0->>SL: device copy and FP4 pack, record ready
    R0-)PB: Work(session, tokens, fence)
    PB->>SL: wait ready on slot stream
    loop each chunk, two halves alternate
        SL->>PH: async copy of chunk i+1 into the free half
        PB->>PH: wait for chunk i, hash it, append it
    end
    PB->>PB: validate_published (manifest, length, encoding)
    PB->>ST: announce under fence (revision check)
    PB-->>SL: return slot to the free list
    ST-->>BR: inventory generation advances
    BR->>BR: diff by scope, chain block hashes
    BR-)BR: publish BlockRemoved then BlockStored
```

Publication costs ~43 ms for a 137 MB snapshot and ~80 ms for 263 MB on the hosts measured (about 3.2 GB/s, bound by host copy and hashing). It never blocks the GPU, but it used to block the next request of the same scope; section 5 removes that.

## 5. Admission wait

Before a job starts, rank 0 may wait (at most 2 s) for an in-flight publication of the same session, so that the job can reuse the newest snapshot. `Pending` records the tokens of every in-flight capture. A capture can offer at most its common token prefix with the prompt, never the prompt's last token. So rank 0 waits only while some in-flight capture shares more of the prompt than the snapshot the KV prep thread already found.

```mermaid
flowchart TD
    J["Rank 0 takes the next job"] --> P{"In-flight capture of the same session?"}
    P -- no --> GO(["Start the job"])
    P -- yes --> B["bound = common prefix of capture and prompt,<br/>capped at prompt length − 1"]
    B --> CMP{"bound > reuse the resident snapshot offers?"}
    CMP -- no --> GO
    CMP -- yes --> W["Wait for that publication, at most 2 s"] --> RV["Revalidate the candidate"] --> GO
```

With a shared prefix, each request's capture extends past what the next request shares, so the next request no longer waits. A follow-up turn that extends the previous sequence still waits, so it reuses the whole previous turn. Measured saturated occupancy per worker (median gap between completions on one worker, 2 replicas in one cluster, OSL 128):

| Shape | Old image (short tail) | Full tail, waits on every publication | Full tail, faster publication | Full tail, wait only when useful |
| --- | --- | --- | --- | --- |
| 2K shared of 4K, c=8 | 324 ms | 363 ms | 354 ms | 313 ms |
| 6K shared of 8K, c=8 | 379 ms | 416 ms | 388 ms | 322 ms |

## 6. KV events and routing

The bridge polls `cache_snapshot_inventory` every 50 ms. Each advertised snapshot becomes its full 32-token blocks of prompt tokens, chained from the root; block IDs are content hashes of scope, parent and tokens, so the same prefix gets the same IDs on every worker. A changed snapshot removes its old tail leaf-first and stores the new one. Events go out on medium `CPU_TIER1`, which tells the router the blocks are host-resident, not on the GPU.

The router scores each worker by cached-prefix overlap minus `router_active_request_weight` × its active requests. The weight is set in `bis_llm.config.b10_routing_config` and reaches the selector through the router config map. At the default 0.1, overlap dominated and a long shared prefix piled onto one worker; 300 spread both shapes in the sweep. With 2 replicas, the 1,025-token routing probe sends 8/8 warm requests to the worker that holds the snapshot.

**Sessions.** A session sends the `x-session-affinity` header (or the body `user`), and the router keeps it on one worker for `session_affinity_ttl_secs` (180 s by default). Affinity picks the worker; reuse also needs the session's turns in one cache scope. Measured with 4 interleaved sessions of 4 turns on 2 replicas: every session stayed on one worker, and each turn after the first reused the whole previous conversation (2,635–2,691 of 2,653–2,709 tokens). Two sessions with their own `cache_salt` shared a worker without disturbing each other. After scaling to one replica, the session whose worker was removed got 200 with a full recompute, and the sessions whose worker stayed kept reusing (2,719 tokens). Salt-less sessions share the default scope, which holds one snapshot per worker, so concurrent salt-less sessions on one worker replace each other's snapshot; sessions that want reuse should send a `cache_salt`.

**Admission and overload.** The BIS frontend turns any worker error into 500 except input errors (400), so a full worker queue (vLLM `QueueOverflowError` from `--max-num-queued-reqs`) answered 500: 44 of 96 requests at 32 clients on 2 replicas. Only the router can answer 429. So the router owns admission: `router_queue_threshold: 1.0` marks a worker busy once its queued prompts exceed one `max_num_batched_tokens` (4,096), `router_queue_threshold_decode_tokens: 12288` once its routed requests hold 12,288 tokens; while every worker is busy, requests wait in the router queue; `router_queue_by_incoming_missing_isl: [[0, 16384]]` caps that queue at 16,384 prompt tokens per worker and answers 429 beyond it. The worker cap stays as a backstop at 64 requests. Measured on 2 replicas with ~1K-token prompts: 32 clients got 96 of 96 200s, 64 clients 144 × 200 and 48 × 429 (`KV router backpressure: max_queued_isl_tokens_exceeded`), no 500s. Both gates count tokens, so a flood of very short prompts could still reach the backstop and get 500.

## 7. Build and deployment

```mermaid
flowchart LR
    subgraph Wheels["Stage 1: wheels (CUDA toolchain)"]
        Src["crates/, adapters/vllm"] --> Mat["maturin build crates/python<br/>features gpu, kernels for DSUF_SM"]
        Src --> Whl["pip wheel adapters/vllm"]
    end
    subgraph Final["Stage 2: pinned vLLM image"]
        Inst["pip install both wheels"] --> Patch["vllm_patch.py apply<br/>(checks file hashes)"] --> Smoke["import ultrafast_native and the adapter"]
    end
    Mat --> Inst
    Whl --> Inst
    Smoke --> Hub[("Docker Hub image<br/>pinned by digest")]
    Hub --> Cfg["bis_llm.config.custom_engine.image"]
```

`DSUF_SM` selects the kernel architecture: `sm_100a` for B200, `sm_103a` for B300 and GB300. The kernels compile for one architecture, and the Dockerfile is amd64-only, so GB300 needs another build. The deployment config that the measurements used:

| Setting | Value | Why |
| --- | --- | --- |
| `resources.accelerator` | `B200:4`, `tensor_parallel_size: 4` | Engine runs TP4 |
| `extra_engine_args` | `--max-num-seqs=1 --max-num-batched-tokens=4096 --max-model-len=16384 --max-num-queued-reqs=64 --block-size=32 --no-enable-prefix-caching --enforce-eager --generation-config=vllm --reasoning-parser=deepseek_v41` | One request at a time; vLLM's own cache off; block size matches event blocks; the queue cap is only a backstop (section 6). The BIS frontend refuses to start with `reasoning_parser: deepseek_v41` unless vLLM also has `--reasoning-parser` |
| `custom_engine` | `framework: vllm`, `baseten_patches: false`, image by digest | Stock BIS vLLM worker around the patched `AsyncLLM` |
| Worker env | `ULTRAFAST_NATIVE_ENGINE=1`, `ULTRAFAST_KV_EVENTS=1`, `TCS_ENABLED=0`, optional `ULTRAFAST_DEFAULT_CACHE_SCOPE` | Native engine on; events on; shared scope for salt-less requests |
| `b10_routing_config` | `use_kv_events: true`, `router_active_request_weight: 300`, `router_queue_threshold: 1.0`, `router_queue_threshold_decode_tokens: 12288`, `router_queue_by_incoming_missing_isl: [[0, 16384]]` | KV-aware routing that still spreads load; the router queues excess requests and answers 429 past its cap |
| Parsers | `chat_processor: deepseek_v41_flash`, `tool_call_parser: deepseek_v41`, `reasoning_parser: deepseek_v41` | V4.1 template, tool calls, reasoning split. With the reasoning parser, thinking comes back in `reasoning_content` (unary and streaming); without it, it lands in `content` |
| Logprobs | `ignore_return_log_probs_for_worker: false` | BIS otherwise drops chat `logprobs` before the worker and answers 200 without them; with it, the adapter rejects them with 400 |
| Sampling | `default_sampling_params: {temperature: 1, top_p: 1, top_k: 0}` | The engine supports only neutral sampling. BIS fills an omitted `top_k` with 50, which the engine rejects, so `top_k: 0` must be a default; without it every request that omits `top_k` gets 400 |

## 8. Behavior and limits

- **Throughput.** The engine serves one request per replica, so per-replica throughput is one stream's speed and extra concurrency only adds queueing. Batch-bench sweep (2026-12-10, 1 replica, concurrency 1–32, random prompts, thinking off, `ignore_eos` off), against the stock BIS SGLang config for the same model on B200×4:

  | Shape, hardware | Per stream at c=1 | Best total TPM per replica | Per GPU | At c=32 |
  |---|---|---|---|---|
  | 1K in / ~600 out, UltraFast B200×4 | 478 tok/s, TPOT 1.9 ms | 88.5K (c=2) | 22K | 84% shed with 429, TTFT 12 s |
  | same, UltraFast B300×4 | 679 tok/s, TPOT 1.25 ms | 134K (c=16) | 34K | 83% shed |
  | same, stock SGLang B200×4 | 293 tok/s, TPOT 2.75 ms | 535K (c=32, still rising) | 134K | 0 errors, TPOT 7.7 ms, TTFT 0.46 s |
  | 12K in / ~240 out, UltraFast B200×4 | 302 tok/s | 967K (c=2) | 242K | from c=4, 67–97% shed |
  | same, UltraFast B300×4 | 339 tok/s | 1.08M (c=2) | 269K | from c=4, 73–97% shed |
  | same, stock SGLang B200×4 | 185 tok/s | 3.52M (c=32) | 881K | 0 errors, TTFT 1.2 s |

  UltraFast wins only on one stream: 1.6× (B200) to 2.3× (B300) the stock per-stream speed. From two concurrent requests the stock config matches it, and at 32 it serves 4–6× the tokens per GPU with no errors.
- **API surface.** `/v1/models`, Chat Completions, Completions, Responses and Anthropic Messages work, unary and streaming, including tool-call round trips, separated reasoning on Chat and `thinking` blocks on Messages. Anthropic `budget_tokens` is accepted but not enforced: reasoning ends on its own or at `max_tokens`. `temperature ≠ 1`, `n > 1`, stop strings, structured outputs, `logprobs` and over-context prompts get 400.
- **Reuse.** Exact token prefixes only, one snapshot per scope, host memory only (no peer transfer). Sequences shorter than 256 tokens are not stored. Sequences over 8,192 tokens are reused only near their tail and are not advertised.
- **Cancellation.** A client that disconnects mid-stream ends the engine request (`finish=cancelled` after 202 tokens), and the next request starts at once (0.57 s end to end). A request that disconnects while queued is discarded when it reaches the head of the queue with 0 tokens generated; it never runs.
- **Unsupported controls.** All 20 cases (`n`, sampling and penalty controls, `logit_bias`, `min_tokens`, `ignore_eos`, stop strings, `logprobs`, `prompt_logprobs`, both `response_format` kinds, `priority`, image input, `max_tokens=0`, over-context) return 400 naming the control: the adapter rejects 14 of them, and BIS rejects 6 itself before the worker. A plain request after each succeeds, and the engine logs exactly one finished request per accepted request, so no rejected request reaches it. BIS's Chat Completions drops a client `seed` (`check_seed`); Completions keeps it.
- **Failure.** Any engine error after startup ends the process with exit code 1, by design: the rank threads share GPU barriers and cannot recover one failed rank (see `engine::run`). Tested with the opt-in hook `ULTRAFAST_FAULT_SEED`. The failing request's stream ends after 33 tokens with an explicit error frame, `data: {"error": {"message": "... Stream ended before generation completed", "type": "internal_server_error", "code": 500}}`, then `[DONE]` and no `finish_reason`, so SDKs that check frames for `error` raise. Any other request on the failed worker gets a retriable 503 inside the frontend, which retries it. With 2 replicas, requests routed to the dying worker were served by the other one and clients saw only 200s. With 1 replica, a request queued behind the failing one waited for the restart and returned 200 after 98 s. The process exits 5–12 s after the error, and the replica serves again about 86–96 s after it.
- **Shutdown.** Deactivating sends SIGTERM within a second and starts a graceful shutdown: the request in flight finished all its tokens 11 s later, nothing hung, and the deployment reached 0 replicas.

## 9. Commit map

| Commit | What it adds |
| --- | --- |
| `78b965e`, `f6f9543`, `451d4d7`, `120ac51` | Rust runtime ready for embedding; bounded token streams and local KV reset; request-ID correlation; the PyO3 binding |
| `6eada9e`, `ef89298` | The pinned vLLM adapter and patch; vLLM success fenced on native job release |
| `ee7106f`, `9c97032` | `cache_salt` carried as the native cache scope; snapshot inventory published as KV events |
| `fab9f37`, `3451422`, `242664f` | Standalone BIS engine image; UCX excluded from the local engine; kernel architecture as a build argument |
| `5ab7ada` | vLLM prefix caching forced off even when the BIS harness turns it on |
| `25ea508` | Snapshots save the whole sequence up to `SAVED_TAIL`, so shared prefixes reuse them and the router sees them |
| `b70986c` | Publication overlaps the host copy with hashing and drops the publish-time re-hash |
| `6f4bc22`, `509b807` | Admission waits for a publication only when it could add reuse |
| `b9a0da1` | Opt-in default scope for requests without `cache_salt` |
| `741a701` | `thinking_token_budget` accepted without enforcement, so Anthropic Messages thinking works |
| `72d2d26` | Sequences shorter than 256 tokens are not snapshotted, so health checks no longer evict a shared prefix |
| `44b2627` | Opt-in fault injection (`ULTRAFAST_FAULT_SEED`) for failure tests |
