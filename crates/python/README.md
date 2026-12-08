# ultrafast_native

In-process Python binding of the UltraFast runtime for the native BIS/vLLM adapter
([`docs/BIS-VLLM-ADAPTER.md`](../../docs/BIS-VLLM-ADAPTER.md), issue #8). Exact token ids in, token ids out; text only;
TP over the GPUs you name, one process, one running request at a time, process-local KV, no Redis, no peer fetch.
Surface and docstrings: [`ultrafast_native.pyi`](ultrafast_native.pyi).

```python
import ultrafast_native as native

engine = native.Engine("/models", [0, 1, 2, 3], max_seq=65536, chunk=8192)   # blocks for the model load, GIL released
stream = engine.submit("req-1", token_ids, max_tokens=256, seed=1, stop_token_ids=[])
while (event := await stream.next_event()) is not None:                      # started, tokens..., done, then None
    ...
engine.close()                                                               # blocks until the runtime has exited
```

## Behavior worth knowing

* **`None` is a release barrier.** `done` is delivered as soon as the engine emits it. `next_event()` then returns `None`
  only once the engine has dropped the job, which is after its post-job KV bookkeeping. From then on the request id is
  reusable and `reset_prefix_cache()` no longer counts the request. A request id stays reserved while the engine holds
  the job, even if the caller dropped or cancelled the stream.
* **Slot lifetime** is tied to a watch that closes when the last event sender inside the engine's `Job` is dropped, not to
  Python consuming `done`. Abort, terminal handling, a dropped stream and id reuse all go through that one signal; a new
  request with a reused id can only replace a slot that has already been released.
* **`reset_prefix_cache()`** returns `False`, touching nothing, while any slot is live; otherwise it clears the local cache
  with new submissions held off, and returns `True` only if the clear succeeded. It raises on a runtime error.
* **Back-pressure.** Each request has a bounded event pipe (1024 events, `EVENT_PIPE_CAPACITY` in `src/engine.rs`). The
  engine pushes with a non-blocking `try_send`, so a slow consumer never stalls a rank thread. If the pipe fills, the
  request is cancelled and `next_event()` raises `RuntimeError("... overflowed ...")` once. At the engine's reported
  ~3.3 ms decode step that is roughly three seconds of consumer stall. The engine's own admission queue is unbounded
  and stays so: bound it above this layer with the frontend's `max_num_queued_reqs`.
* **`close()`** refuses new requests, cancels live ones, joins the engine thread (GIL released) and shuts the runtime
  down. A second `close()` waits for the first. An `Engine` dropped without `close()` runs the same shutdown and warns on
  stderr; the runtime is never left without an owner.
* **Fatal rank errors still exit the whole process.** That is the runtime's behavior (the ranks share GPU barriers and
  cannot be resynchronised) and is not turned into an exception. What a Python caller can see are the early failures
  (`Engine(...)` raises `RuntimeError` for a bad checkpoint or CUDA setup), per-request errors (`next_event()` raises
  `RuntimeError` for overflow or an engine that dropped the request without `done`) and `ValueError` for bad arguments.
* One engine per process, ever: the CUDA profile is process-global, so a second `Engine(...)` raises `RuntimeError` even
  after `close()`.
* Pass a non-empty `cache_scope` to reuse exact-token prefixes in this process. Scope the key to the caller's access. If the key is absent or empty, the request stays isolated. This does not enable Redis, peer transfers, or KV events.

## Build

`gpu` (the default) pulls in the real engine and needs **Linux with the CUDA 13 toolkit**; there is no stand-in. Build
requirements are the engine's own (`deploy/Dockerfile`, build stage): `nvcc`, `DSUF_SM=sm_100a` (B200), `build-essential
pkg-config cmake clang-18 libclang-18-dev libibverbs-dev librdmacm-dev libopencv-dev` with `CLANG_PATH` and
`LIBCLANG_PATH` set, the toolchain in `rust-toolchain.toml`, Python >= 3.11 and `maturin >= 1.9.4`. At run time the
loading process needs the CUDA driver, `libibverbs1 ibverbs-providers librdmacm1`, cuDNN 9 for CUDA 13 and the OpenCV
imgcodecs/imgproc libraries. The extension links OpenCV and ibverbs dynamically, so it is not manylinux-compliant:

```sh
cd crates/python
DSUF_SM=sm_100a maturin build --release --compatibility linux --locked -o dist   # expected cp311-abi3 linux wheel; not run: needs CUDA 13
```

`pyproject.toml` turns on `extension-module` and `abi3` (stable ABI, one wheel for CPython 3.11 to 3.14, the vLLM pin's
range), so the image's exact interpreter does not matter. Leave both features off for `cargo test`.

Without the engine (any host, used for checks on macOS): `maturin build --release --no-default-features`. That wheel
imports, has `ENGINE_AVAILABLE == False` and no `Engine`.

## Tests

```sh
# Any host with a CPython to link against (run with 3.12): relay, registry, validation, and the asyncio bridge through an embedded interpreter
PYO3_PYTHON=/path/to/python3 cargo test -p deepseek-ultrafast-python --no-default-features

# Python surface against an installed wheel (no GPU): 3 tests pass, the engine tests skip
pytest crates/python/tests

# Engine conformance: Linux, built with the engine, a real checkpoint and the GPUs. Not yet run anywhere.
ULTRAFAST_NATIVE_CKPT=/models ULTRAFAST_NATIVE_GPUS=0,1,2,3 pytest crates/python/tests/test_engine.py -v
```

## Wheel license check

The wheel carries the engine's license through the crate's `license-file = "../../LICENSE"` (the Elastic License 2.0 text;
redistribution has to keep it complete, with the notice for modified copies from the root README). After a build:

```sh
unzip -p dist/ultrafast_native-*.whl 'ultrafast_native-*.dist-info/licenses/LICENSE' | cmp - ../../LICENSE   # no output = identical
unzip -p dist/ultrafast_native-*.whl 'ultrafast_native-*.dist-info/METADATA' | grep '^License-File: LICENSE'
```

Both held for the no-engine wheel built on macOS.
