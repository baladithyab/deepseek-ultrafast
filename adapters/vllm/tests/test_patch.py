"""The opt-in patch: reproducible against the exact pinned file, inert for stock mode.

Needs the pinned vLLM source for the apply tests: set `ULTRAFAST_VLLM_SRC` to a
checkout (or site-packages directory) holding `vllm/v1/engine/async_llm.py` at
the pinned commit. Without it the apply tests use the importable `vllm` if that
is the pinned file and skip otherwise; the pin/patch consistency tests always run.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vllm_patch  # noqa: E402

PIN = vllm_patch.load_pin()
TARGET = PIN["target"]
PATCH_PATH = vllm_patch.PIN_PATH.parent / PIN["patch"]


def _find_vllm_root() -> Path | None:
    explicit = os.environ.get("ULTRAFAST_VLLM_SRC")
    if explicit:
        return Path(explicit)
    spec = importlib.util.find_spec("vllm")
    if spec is not None and spec.origin:
        return Path(spec.origin).parents[1]
    return None


@pytest.fixture
def pristine_tree(tmp_path):
    """A scratch tree holding the pristine pinned file, or skip."""
    root = _find_vllm_root()
    source = root / TARGET if root else None
    if source is None or not source.is_file():
        pytest.skip("no vLLM source found (set ULTRAFAST_VLLM_SRC)")
    data = source.read_bytes()
    if vllm_patch.digests(data) != PIN["pristine"]:
        pytest.skip(f"{source} is not the pristine file of vLLM {PIN['vllm_commit']}")
    tree = tmp_path / "tree"
    target = tree / TARGET
    target.parent.mkdir(parents=True)
    target.write_bytes(data)
    return tree


def test_pin_names_the_commit_and_file():
    assert len(PIN["vllm_commit"]) == 40
    assert PIN["target"] == "vllm/v1/engine/async_llm.py"
    for side in ("pristine", "patched"):
        assert len(PIN[side]["git_blob_sha1"]) == 40 and len(PIN[side]["sha256"]) == 64


def test_patch_is_one_file_and_agrees_with_the_pin():
    text = PATCH_PATH.read_text()
    assert text.count("diff --git ") == 1
    vllm_patch.Patch(Path("/nonexistent"))  # parses; index line must equal PIN
    assert f"a/{TARGET}" in text and f"b/{TARGET}" in text


def test_patch_only_adds_lines_and_reindents_the_stock_call():
    """Ignoring indentation, every removed line is re-added: stock code is unchanged."""
    removed: Counter[str] = Counter()
    added: Counter[str] = Counter()
    for hunk in vllm_patch.parse_patch(PATCH_PATH.read_text(), TARGET):
        for op, text in hunk.body:
            if op == "-":
                removed[text.strip()] += 1
            elif op == "+":
                added[text.strip()] += 1
    assert removed, "the stock make_async_mp_client call is expected to be re-indented"
    assert not (removed - added), f"removed but not re-added: {removed - added}"


def test_apply_check_status_and_revert_round_trip(pristine_tree, capsys):
    root = str(pristine_tree)
    target = pristine_tree / TARGET
    pristine = target.read_bytes()

    assert vllm_patch.main(["status", "--vllm-dir", root]) == 0
    assert capsys.readouterr().out.strip() == "pristine"
    assert vllm_patch.main(["check", "--vllm-dir", root]) == 0
    assert target.read_bytes() == pristine  # check never writes

    assert vllm_patch.main(["apply", "--vllm-dir", root]) == 0
    assert vllm_patch.digests(target.read_bytes()) == PIN["patched"]  # exact bytes
    assert vllm_patch.main(["status", "--vllm-dir", root]) == 0
    assert capsys.readouterr().out.strip().endswith("patched")

    assert vllm_patch.main(["apply", "--vllm-dir", root]) == 0  # idempotent
    assert "already applied" in capsys.readouterr().out
    assert vllm_patch.digests(target.read_bytes()) == PIN["patched"]

    assert vllm_patch.main(["revert", "--vllm-dir", root]) == 0
    assert target.read_bytes() == pristine
    assert vllm_patch.main(["revert", "--vllm-dir", root]) == 0  # idempotent
    assert target.read_bytes() == pristine


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_python_applier_matches_git_apply_byte_for_byte(pristine_tree, tmp_path):
    git_tree = tmp_path / "git_tree"
    shutil.copytree(pristine_tree, git_tree)
    check = subprocess.run(
        ["git", "apply", "--check", str(PATCH_PATH)], cwd=git_tree, capture_output=True, text=True
    )
    assert check.returncode == 0, check.stderr
    applied = subprocess.run(
        ["git", "apply", str(PATCH_PATH)], cwd=git_tree, capture_output=True, text=True
    )
    assert applied.returncode == 0, applied.stderr

    assert vllm_patch.main(["apply", "--vllm-dir", str(pristine_tree)]) == 0
    assert (pristine_tree / TARGET).read_bytes() == (git_tree / TARGET).read_bytes()


@pytest.mark.parametrize("command", ["check", "apply"])
def test_any_other_file_content_is_refused_and_left_untouched(pristine_tree, command, capsys):
    target = pristine_tree / TARGET
    target.write_bytes(target.read_bytes() + b"# local edit\n")
    before = target.read_bytes()
    assert vllm_patch.main([command, "--vllm-dir", str(pristine_tree)]) == 1
    assert "error:" in capsys.readouterr().err
    assert target.read_bytes() == before


def test_a_modified_patched_file_is_not_reverted(pristine_tree):
    root = str(pristine_tree)
    assert vllm_patch.main(["apply", "--vllm-dir", root]) == 0
    target = pristine_tree / TARGET
    target.write_bytes(target.read_bytes() + b"# local edit\n")
    before = target.read_bytes()
    assert vllm_patch.main(["revert", "--vllm-dir", root]) == 1
    assert target.read_bytes() == before


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_a_git_checkout_at_another_commit_is_refused(pristine_tree):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "not the pinned commit"]):
        subprocess.run(["git", *args], cwd=pristine_tree, check=True, env=env, capture_output=True)
    target = pristine_tree / TARGET
    before = target.read_bytes()
    assert vllm_patch.main(["apply", "--vllm-dir", str(pristine_tree)]) == 1
    assert target.read_bytes() == before


def test_patched_file_compiles_and_keeps_stock_mode_free_of_the_adapter(pristine_tree):
    patch = vllm_patch.Patch(pristine_tree)
    patched_source = patch.patched_bytes(patch.read()).decode()
    pristine_source = patch.read().decode()
    compile(patched_source, TARGET, "exec")

    patched_tree = ast.parse(patched_source)
    pristine_tree_ast = ast.parse(pristine_source)

    # The adapter is imported only inside the opt-in branch of AsyncLLM.__init__.
    adapter_imports = [
        node
        for node in ast.walk(patched_tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("ultrafast_vllm_adapter")
    ]
    assert len(adapter_imports) == 1
    assert not any(
        isinstance(node, (ast.Import, ast.ImportFrom))
        and "ultrafast" in ast.dump(node)
        for node in patched_tree.body
    ), "no module-level import of the adapter"

    def stock_calls(tree: ast.Module) -> list[str]:
        return [
            ast.dump(node)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "make_async_mp_client"
        ]

    assert stock_calls(patched_tree) == stock_calls(pristine_tree_ast)
    assert len(stock_calls(patched_tree)) == 1  # the stock call survives, unchanged
