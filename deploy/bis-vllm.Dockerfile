# syntax=docker/dockerfile:1
ARG VLLM_IMAGE=docker.io/vllm/vllm-openai@sha256:a1ee9e877587c96b7fb36bfc9e92f466d62e3c785d4cc097e7f7acf319e20139

FROM ${VLLM_IMAGE} AS wheels
USER root
ARG TARGETARCH
# sm_100a for B200, sm_103a for B300 and GB300. The kernels are compiled for one architecture.
ARG DSUF_SM=sm_100a
RUN test "$TARGETARCH" = amd64 && command -v nvcc && \
    apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates clang-18 cmake curl git libclang-18-dev \
        libopencv-dev pkg-config && \
    rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo \
    CLANG_PATH=/usr/bin/clang-18 LIBCLANG_PATH=/usr/lib/llvm-18/lib \
    DSUF_SM=${DSUF_SM} CARGO_PROFILE_RELEASE_PANIC=abort
ENV PATH=/opt/cargo/bin:$PATH
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none && \
    python3 -m pip install 'maturin>=1.9.4,<2'
WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml LICENSE ./
COPY crates crates
COPY adapters/vllm adapters/vllm
RUN --mount=type=cache,target=/opt/cargo/registry \
    --mount=type=cache,target=/opt/cargo/git \
    --mount=type=cache,id=ultrafast-bis-${DSUF_SM},target=/src/target \
    cd crates/python && \
    maturin build --release --locked --compatibility linux --out /wheels && \
    python3 -m pip wheel --no-deps ../../adapters/vllm --wheel-dir /wheels

FROM ${VLLM_IMAGE}
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopencv-imgcodecs406 libopencv-imgproc406 && \
    rm -rf /var/lib/apt/lists/*
COPY LICENSE README.md /usr/share/doc/deepseek-ultrafast/
RUN --mount=type=bind,from=wheels,source=/wheels,target=/wheels,readonly \
    --mount=type=bind,from=wheels,source=/src/adapters/vllm,target=/tmp/ultrafast-adapter,readonly \
    set -eu; \
    python3 -m pip install --no-deps /wheels/*.whl; \
    vllm_root="$(python3 -c 'from importlib.metadata import distribution; print(distribution("vllm").locate_file(""))')"; \
    python3 /tmp/ultrafast-adapter/tools/vllm_patch.py apply --vllm-dir "$vllm_root"; \
    python3 -c 'from importlib.metadata import distribution; from pathlib import Path; p = distribution("torch").locate_file("nvidia/cudnn/lib"); assert (p / "libcudnn.so.9").is_file(), p; Path("/etc/ld.so.conf.d/ultrafast-cudnn.conf").write_text(str(p) + "\n")'; \
    ldconfig; \
    python3 -c 'from ctypes import CDLL; CDLL("libcudnn.so.9"); import ultrafast_native; assert ultrafast_native.ENGINE_AVAILABLE and hasattr(ultrafast_native.Engine, "cache_snapshot_inventory"); from ultrafast_vllm_adapter.kv_events import SnapshotEventBridge; from vllm.v1.engine.async_llm import AsyncLLM'
