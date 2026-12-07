#!/usr/bin/env python3
"""Apply, check or revert the opt-in UltraFast patch to a pinned vLLM tree.

The patch changes one file, `vllm/v1/engine/async_llm.py`, and only applies to
the exact bytes of that file at the vLLM commit in PIN.json. Nothing is fuzzed:
the file's git blob SHA-1 and SHA-256 must match the pristine values before the
patch is applied, and the result must match the recorded patched values, or the
file is left untouched.

    vllm_patch.py status --vllm-dir DIR    # print pristine / patched / unknown
    vllm_patch.py check  --vllm-dir DIR    # exit 0 only if the patch applies
    vllm_patch.py apply  --vllm-dir DIR
    vllm_patch.py revert --vllm-dir DIR

DIR holds the `vllm/` package: a source checkout root or a site-packages
directory. If it is a git checkout, its HEAD must also be the pinned commit.
Standard library only, so it runs in any serving image.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
PIN_PATH = HERE.parent / "PIN.json"

PRISTINE = "pristine"
PATCHED = "patched"
UNKNOWN = "unknown"


class PatchError(Exception):
    """The patch cannot be applied; the target file was not modified."""


class Hunk(NamedTuple):
    old_start: int  # 0-based index of the first old line the hunk covers
    new_start: int
    body: tuple[tuple[str, str], ...]  # (' ' | '-' | '+', line with newline)


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def digests(data: bytes) -> dict[str, str]:
    return {"git_blob_sha1": git_blob_sha1(data), "sha256": hashlib.sha256(data).hexdigest()}


def load_pin() -> dict:
    return json.loads(PIN_PATH.read_text())


_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_patch(patch_text: str, target: str) -> list[Hunk]:
    """Parse a one-file `git diff` of `target` into hunks."""
    lines = patch_text.splitlines(keepends=True)
    headers = [i for i, line in enumerate(lines) if line.startswith("diff --git ")]
    if len(headers) != 1:
        raise PatchError(f"patch must touch exactly one file, found {len(headers)}")
    if lines[headers[0]].split() != ["diff", "--git", f"a/{target}", f"b/{target}"]:
        raise PatchError(f"patch does not target {target}")

    hunks: list[Hunk] = []
    i = headers[0] + 1
    while i < len(lines) and not lines[i].startswith("@@"):
        i += 1
    while i < len(lines):
        match = _HUNK_HEADER.match(lines[i])
        if match is None:
            raise PatchError(f"malformed hunk header: {lines[i]!r}")
        old_start, new_start = int(match.group(1)), int(match.group(3))
        old_count = int(match.group(2)) if match.group(2) is not None else 1
        new_count = int(match.group(4)) if match.group(4) is not None else 1
        body: list[tuple[str, str]] = []
        seen_old = seen_new = 0
        i += 1
        while i < len(lines) and (seen_old < old_count or seen_new < new_count):
            op, text = lines[i][:1], lines[i][1:]
            if op == "\\":
                raise PatchError("patches without a trailing newline are not supported")
            if op not in (" ", "-", "+") or not text.endswith("\n"):
                raise PatchError(f"unexpected hunk line: {lines[i]!r}")
            body.append((op, text))
            seen_old += op != "+"
            seen_new += op != "-"
            i += 1
        if (seen_old, seen_new) != (old_count, new_count):
            raise PatchError("a hunk is shorter than its header says")
        hunks.append(
            Hunk(
                old_start=old_start - 1 if old_count else old_start,
                new_start=new_start - 1 if new_count else new_start,
                body=tuple(body),
            )
        )
    if not hunks:
        raise PatchError("patch has no hunks")
    return hunks


def reverse_hunks(hunks: list[Hunk]) -> list[Hunk]:
    swap = {" ": " ", "-": "+", "+": "-"}
    return [
        Hunk(h.new_start, h.old_start, tuple((swap[op], text) for op, text in h.body))
        for h in hunks
    ]


def apply_hunks(source: bytes, hunks: list[Hunk]) -> bytes:
    """Apply hunks with exact context at the exact recorded lines, or raise."""
    old = source.decode().splitlines(keepends=True)
    out: list[str] = []
    cursor = 0
    for hunk in hunks:
        if hunk.old_start < cursor:
            raise PatchError("hunks overlap or are out of order")
        out.extend(old[cursor : hunk.old_start])
        position = hunk.old_start
        for op, text in hunk.body:
            if op == "+":
                out.append(text)
                continue
            if position >= len(old) or old[position] != text:
                raise PatchError(f"context mismatch at line {position + 1}: expected {text!r}")
            position += 1
            if op == " ":
                out.append(text)
        cursor = position
    out.extend(old[cursor:])
    return "".join(out).encode()


class Patch:
    """The recorded patch, its pin, and the target file inside a vLLM tree."""

    def __init__(self, vllm_dir: Path, pin: dict | None = None) -> None:
        self.pin = pin if pin is not None else load_pin()
        self.target = self.pin["target"]
        self.path = vllm_dir / self.target
        patch_text = (PIN_PATH.parent / self.pin["patch"]).read_text()
        self.hunks = parse_patch(patch_text, self.target)
        self._check_patch_matches_pin(patch_text)

    def _check_patch_matches_pin(self, patch_text: str) -> None:
        match = re.search(r"^index ([0-9a-f]+)\.\.([0-9a-f]+)", patch_text, re.MULTILINE)
        if match is None:
            raise PatchError("patch has no index line (generate it with --full-index)")
        old, new = match.groups()
        if old != self.pin["pristine"]["git_blob_sha1"] or new != self.pin["patched"]["git_blob_sha1"]:
            raise PatchError("patch index line disagrees with PIN.json")

    def read(self) -> bytes:
        try:
            return self.path.read_bytes()
        except FileNotFoundError:
            raise PatchError(f"{self.path} does not exist") from None

    def state(self, data: bytes | None = None) -> str:
        found = digests(self.read() if data is None else data)
        if found == self.pin["pristine"]:
            return PRISTINE
        if found == self.pin["patched"]:
            return PATCHED
        return UNKNOWN

    def patched_bytes(self, pristine: bytes) -> bytes:
        result = apply_hunks(pristine, self.hunks)
        if digests(result) != self.pin["patched"]:
            raise PatchError("applying the patch did not produce the recorded patched file")
        return result

    def pristine_bytes(self, patched: bytes) -> bytes:
        result = apply_hunks(patched, reverse_hunks(self.hunks))
        if digests(result) != self.pin["pristine"]:
            raise PatchError("reversing the patch did not produce the recorded pristine file")
        return result


def check_checkout_commit(vllm_dir: Path, pinned_commit: str) -> None:
    """If `vllm_dir` is a git checkout, its HEAD must be the pinned commit."""
    if not (vllm_dir / ".git").exists():
        return
    result = subprocess.run(
        ["git", "-C", str(vllm_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise PatchError(f"{vllm_dir} looks like a git checkout but `git rev-parse` failed")
    head = result.stdout.strip()
    if head != pinned_commit:
        raise PatchError(f"{vllm_dir} is at {head}, the patch is pinned to {pinned_commit}")


def write_atomically(path: Path, data: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp_name, path.stat().st_mode & 0o7777)
        os.replace(tmp_name, path)
    except BaseException:
        os.unlink(tmp_name)
        raise


def run(command: str, vllm_dir: Path) -> int:
    patch = Patch(vllm_dir)
    data = patch.read()
    state = patch.state(data)

    if command == "status":
        print(state)
        return 0
    if command == "check":
        if state == UNKNOWN:
            raise PatchError(
                f"{patch.path} is neither the pristine nor the patched file of "
                f"vLLM {patch.pin['vllm_commit']}"
            )
        check_checkout_commit(vllm_dir, patch.pin["vllm_commit"])
        if state == PRISTINE:
            patch.patched_bytes(data)  # would apply, byte for byte
        print(f"ok: {state}")
        return 0
    if command == "apply":
        if state == PATCHED:
            print("already applied")
            return 0
        if state != PRISTINE:
            raise PatchError(
                f"{patch.path} is not the pristine file of vLLM {patch.pin['vllm_commit']}; "
                "refusing to patch"
            )
        check_checkout_commit(vllm_dir, patch.pin["vllm_commit"])
        write_atomically(patch.path, patch.patched_bytes(data))
        print(f"applied to {patch.path}")
        return 0
    if command == "revert":
        if state == PRISTINE:
            print("already pristine")
            return 0
        if state != PATCHED:
            raise PatchError(f"{patch.path} is not the patched file; refusing to revert")
        write_atomically(patch.path, patch.pristine_bytes(data))
        print(f"reverted {patch.path}")
        return 0
    raise AssertionError(command)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("status", "check", "apply", "revert"))
    parser.add_argument("--vllm-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        return run(args.command, args.vllm_dir)
    except PatchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
