#!/usr/bin/env bash
# Build a throwaway environment that imports the pinned vLLM on a host without a
# GPU, for running the adapter tests. Nothing here starts a model.
#
#   adapters/vllm/tools/test_env.sh [ENV_DIR]
#
# Needs git, uv and python3. Verified on macOS arm64 (Python 3.12, torch 2.14.0);
# not run on Linux. vLLM is used from the pinned source tree through PYTHONPATH,
# never installed, so the pinned file stays pristine for the patch tests.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
pin="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["vllm_commit"])' "$here/../PIN.json")"
env_dir="${1:-${TMPDIR:-/tmp}/ultrafast-vllm-test-env}"
src="$env_dir/vllm-src"
venv="$env_dir/venv"

mkdir -p "$env_dir"
if [ ! -d "$src/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/vllm-project/vllm.git "$src"
fi
git -C "$src" sparse-checkout set vllm requirements
git -C "$src" checkout --detach "$pin"
test "$(git -C "$src" rev-parse HEAD)" = "$pin"

if [ ! -x "$venv/bin/python" ]; then
  uv venv "$venv" --python 3.12
fi
extra=()
if [ "$(uname -s)" != "Darwin" ]; then
  extra=(--extra-index-url https://download.pytorch.org/whl/cpu)
fi
uv pip install --python "$venv/bin/python" ${extra[@]+"${extra[@]}"} -r "$src/requirements/cpu.txt" pytest

cat <<EOF

pinned vLLM source: $src ($pin)
python:             $venv/bin/python

run the tests:
  cd $(cd "$here/.." && pwd)
  PYTHONPATH=$src ULTRAFAST_VLLM_SRC=$src $venv/bin/python -m pytest tests -q
EOF
