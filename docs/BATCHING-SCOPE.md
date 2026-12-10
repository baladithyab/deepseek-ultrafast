# Scoping more than one request per replica

Status: scoping only, no code. Question: what would it take for the UltraFast engine to serve several requests at once per replica, so that throughput per GPU rises, and is it worth it?

Tags: **[read]** seen in code at the cited place; **[measured]** from BIS runs recorded in `BIS-VLLM-ARCHITECTURE.md` §8; **[inference]** reasoned, not run.

## 1. Where we are

On 4×B200 (TP4), one replica serves one request at a time [measured]:

| Workload | Per stream | Per replica | Per GPU |
|---|---|---|---|
| Chat, 1K in / 1K out | 467 tok/s | 53.6K total TPM | 13.4K total TPM |
| Code, 30 in / 1K out | 1,124 tok/s | 65.8K output TPM | 16.4K output TPM |
| Long context, 7.5K in / 300 out | — | 564K total TPM | 141K total TPM |

Decode dominates chat and code; prefill (about 56K tok/s at 7.8K tokens) dominates long context. Batching mainly helps decode.

## 2. Why the engine is single-sequence

The assumption runs from the kernels up to the adapter:

- **Sequence state is allocated once.** `Rank::new` allocates one set of per-layer caches (`win`, `comp`, `idx_k`, `kv_hist`, `sc_hist`) sized `max_seq` [read: `crates/engine/src/model.rs:682-696`]. There is no slot index.
- **One position per step.** `Meta` carries a single `pos`, a row count `m` and up to 16 tokens [read: `model.rs:31-35`]. Every attention and indexer kernel reads its cache through that one `pos`.
- **Decode kernels serve at most 8 rows.** The tensor-core MoE and the tcgen05 decode GEMVs take at most 8 rows; above that, the step falls to different kernels with different numerics [read: `model.rs:2449-2462`]. `MAX_M = 16` caps rows per decode step [read: `crates/model/src/limits.rs:1`]. Speculative decode already uses 6 rows per step: a 5-token draft plus its anchor (`dspark_block_size = 5` in the checkpoint config). So even two sequences would not fit the fast decode path.
- **One speculative state.** `spec_begin` seeds one anchor and one position; `spec_state`, `out_count` and `out_tokens` are single buffers [read: `model.rs:4054-4066`, `4085-4088`]. The captured decode CUDA graph bakes in these pointers and the 6-row shape [read: `model.rs:3936-3990`].
- **One job at a time.** `Worker::job` runs a request from prefill to the end of decode before the next job [read: `crates/server/src/engine.rs:330`]. Snapshot restore and capture work on that one sequence.
- **The adapter enforces it.** `scheduler.max_num_seqs` must be 1 [read: `adapters/vllm/ultrafast_vllm_adapter/settings.py:130-133`].
- **Kernel volume.** 40 CUDA sources, about 14,000 lines [read: `crates/kernels/cu/`]. Most are tuned for the low-row decode shapes.

**Memory is not the constraint.** Per-sequence state is about 0.9 GiB per GPU at `max_seq = 16,448` and about 3.6 GiB at 65,536 [inference: computed from the checkpoint config and the allocation sizes above]. Weights take about 122 GB per GPU at TP4, which leaves room for 16 or more sequences at 16K context on a 192 GB B200.

## 3. Options

### A. Multiple smaller engines per node, no engine change

- **B200:** not possible. Weights are about 490 GB, so TP2 needs about 245 GB per GPU, more than a B200 has.
- **B300 (288 GB):** TP2 fits with about 40 GB to spare. Four TP2 engines could replace one TP8 engine on an 8-GPU node.
- **Gain:** small [inference]. Each TP2 engine reads its weights with a quarter of TP8's memory bandwidth, so a single stream runs roughly 2–3× slower. The measured TP8 rate is about 2,100 tok/s, or 262 tok/s per GPU. Four TP2 engines would give about 175–350 tok/s per GPU. It needs a TP2 kernel profile (only Base, TP4 and TP8 profiles exist [read: `model.rs:670-674`]) and a B300 capacity test.
- **Effort:** 1–2 weeks. **Verdict:** not worth it alone.

### B. Fixed-slot batching (N sequences, joined at step boundaries)

What changes:
- **State:** per-slot caches and `Meta`. Kernels take a slot table with per-row `pos` and cache pointers ("varlen" attention and indexer).
- **Decode kernels:** new tensor-core MoE and GEMV variants for 6×N rows (12–48 for N = 2–8), with the same numerics as today's 8-row path so that speculative and plain decode stay consistent.
- **Speculation:** per-slot acceptance and commit, and one captured CUDA graph per N.
- **Server:** the job loop becomes a scheduler that admits a new job into a free slot and runs that job's prefill between decode steps.
- **Snapshots:** restore into a slot and capture from a slot.
- **Adapter:** `max_num_seqs = N`.

Effort: about 10–16 engineer-weeks for someone already fluent in this kernel set [inference]. The MoE and GEMV kernels and the varlen attention take most of it. Risks:
- Numerics drift between batch sizes; `model.rs:2460` already guards against exactly this.
- Speculative acceptance can fall when slots run at different positions.
- One captured graph per N costs memory and startup time.
- Prefill stalls every slot's decode unless it is chunked.

Expected gain: decode is bound by memory bandwidth, mostly weight reads [inference]:
- At N = 1, a step reads attention and shared weights plus at most 36 of 384 routed experts per MoE layer (6 rows × 6 active experts).
- At N = 4 (24 rows), at most 144 experts (37%); at N = 8 (48 rows), at most 288 (75%).
- Bytes read per generated token fall sharply up to N ≈ 4, then flatten as expert coverage saturates.

My estimate is about 2.5–3.5× decode throughput per GPU at N = 4 and 4–6× at N = 8, at a modest cost in per-stream speed. That moves chat and code from about 13–17K to roughly 40–90K TPM per GPU. Both estimates are unmeasured.

### C. Full continuous batching

Option B plus:
- requests joining and leaving at any step;
- prefill chunks mixed into decode steps;
- preemption and eviction under memory pressure.

Effort: B plus about 6–10 weeks [inference]. The extra gain over B is better tail latency and utilization under bursty load, not peak throughput. Do it only after B proves out.

### D. Cheaper partial steps

- **Overlap the next request's prefill with the current request's decode.** This is a latency win only: it hides queue time, but the GPUs are already busy. About 2–4 weeks, because two streams would have to share the ranks' barriers.
- **Router admission tuning.** Already done; it fixed overload behavior, not throughput.

Neither changes throughput per GPU.

## 4. Recommendation

Run a 1–2 day experiment before committing to option B. Measure how the cost of one decode step scales with rows on a single sequence, using the existing prefill-path kernels (any `m`): step time at 6, 12, 24 and 48 rows on 4×B200. That bounds what batching can save on weights and MoE, the dominant cost. Attention per sequence is small at 16K context.

| Result | Decision |
|---|---|
| 24 rows cost ≤ 1.5× and 48 rows ≤ 2.5× the 6-row step | Batching can deliver ≥ 3× at N = 4–8. Fund option B, starting with the 12–48-row MoE and GEMV kernels |
| 24 rows cost ≥ 3× the 6-row step | Steps are not weight-bound at these sizes, and batching gains stay small. Position UltraFast as the single-stream, low-latency tier: its speed per stream (1,150 tok/s code, 2,100 tok/s on 8×B300) is its advantage, and it can sit beside a batched vLLM or SGLang deployment for bulk traffic |

The experiment needs a small benchmark binary next to `crates/engine/src/bin/test_block_verify.rs`, run on the same 4×B200 dev box as the engine tests. It uses the prefill kernels, so it gives an upper bound on what new decode kernels would achieve, not their exact cost.
