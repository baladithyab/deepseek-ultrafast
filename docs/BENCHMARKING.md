# Comparing inference revisions

`tools/benchmark_server.py` runs the README's Tetris workload against a release
server. It records each request as JSONL, including the revision, seed, session,
prompt and output hashes, server-reported token counts, time to first content,
end-to-end time, and decode tokens per second. Its throughput calculation follows
the README: completion tokens divided by elapsed time after the first content.

Run upstream and candidate servers sequentially on the same supported GPU host
with the same checkpoint, CUDA/driver versions, GPU topology, context capacity,
chunk size, and output limits. See [the server requirements](SERVER.md) for Redis
and RDMA setup. Run the client on the server host to avoid network differences.

For each revision, build with eight workers and start the server using the
Quickstart configuration. Then run:

```sh
python3 tools/benchmark_server.py \
  --label upstream \
  --revision '<upstream commit>' \
  --output upstream.jsonl \
  --warmup 3 --runs 30 --seed 1000
```

Repeat against the candidate server with `--label candidate`, its exact commit,
and a new output filename. Warmups are recorded but excluded from the summary.
Every request uses a unique session ID; record the reported cached-token count
instead of assuming a cache hit. Output files are created exclusively so an
existing result is never overwritten.

For longer outputs, use `--prompt-file` and sweep `--max-tokens` through 8192,
32768, and 100000. Record actual output lengths and finish reasons: a larger
requested limit does not ensure that the model generates a longer answer.
Compare cases with matching seeds and comparable output lengths.

Retain the server's `request_end` logs to compare iteration time, acceptance
length, queue time, and cached tokens. Record process launch to readiness
separately, including checkpoint hashing and whether files were already cached
by the operating system. This revision hashes checkpoint shards once at startup
with four workers, and changed checkpoint identities start with cold KV caches.

Before reporting GPU validation, run the incremental-transfer regression on an
NVIDIA GPU:

```sh
cargo test --locked -p deepseek-ultrafast-cuda --lib \
  download_reads_each_output_token_once -j 8 -- --ignored --test-threads=8
```

Verify raw token-ID requests against both cold and warm caches, and verify that
replicas using different checkpoint weights cannot reuse one another's state.
Compilation and the benchmark client's loopback tests do not establish model
throughput or GPU runtime correctness. No live model benchmark result is included
with this change.

The benchmark client uses the Python standard library. Its targeted tests run
without a model or GPU:

```sh
python3 -m unittest discover -s tools -p 'test_benchmark_server.py' -v
```
