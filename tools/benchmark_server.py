#!/usr/bin/env python3
"""Run the README's streaming benchmark against a locally hosted release server."""
import argparse
import hashlib
import http.client
import json
import math
import statistics
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

PROMPT = "implement the tetris game. output HTML code directly - no explanation."

def measure(url, prompt, seed, session, timeout, max_tokens=None):
    endpoint = urlsplit(url)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.username or endpoint.password:
        raise ValueError("url must be an HTTP(S) endpoint without embedded credentials")
    connection_type = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(endpoint.hostname, endpoint.port, timeout=timeout)
    body = {
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": prompt}],
        "thinking": {"type": "disabled"},
        "temperature": 1,
        "top_p": 1,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens is not None:
        body["max_completion_tokens"] = max_tokens
    started = time.perf_counter()
    deadline = started + timeout
    first = None
    usage = None
    finish_reason = None
    output_hash = hashlib.sha256()
    wire_bytes = 0
    done = False
    path = endpoint.path or "/"
    if endpoint.query:
        path += "?" + endpoint.query
    try:
        connection.request("POST", path, json.dumps(body), headers={
            "Content-Type": "application/json",
            "X-Session-ID": session,
        })
        connection.sock.settimeout(max(0.001, deadline - time.perf_counter()))
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"server returned HTTP {response.status}: {response.read(4096).decode(errors='replace')}")
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise TimeoutError("benchmark request exceeded its deadline")
            if connection.sock is not None:
                connection.sock.settimeout(remaining)
            line = response.readline(1 << 20)
            if not line:
                break
            wire_bytes += len(line)
            if len(line) == 1 << 20 or wire_bytes > 64 << 20:
                raise RuntimeError("benchmark response exceeded its size limit")
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(f"generation failed: {chunk['error']}")
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
                content = choice.get("delta", {}).get("content")
                if content:
                    if first is None:
                        first = time.perf_counter()
                    output_hash.update(content.encode())
        ended = time.perf_counter()
    finally:
        connection.close()
    if not done or first is None or usage is None or finish_reason is None:
        raise RuntimeError("incomplete stream: content, usage, finish reason, and [DONE] are required")
    completion_tokens = usage["completion_tokens"]
    if not isinstance(completion_tokens, int) or completion_tokens <= 0:
        raise RuntimeError("server reported no completion tokens")
    return {
        "session": session,
        "seed": seed,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": completion_tokens,
        "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
        "finish_reason": finish_reason,
        "ttft_ms": (first - started) * 1000,
        "elapsed_ms": (ended - started) * 1000,
        "decode_tokens_per_second": completion_tokens / (ended - first),
        "output_sha256": output_hash.hexdigest(),
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--label", required=True, help="upstream or candidate")
    parser.add_argument("--revision", required=True, help="commit ID or commit ID plus patch SHA256")
    parser.add_argument("--output", type=Path, required=True, help="new JSONL results file")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0 or args.timeout <= 0 or (args.max_tokens is not None and args.max_tokens < 1):
        parser.error("runs, timeout and max-tokens must be positive; warmup must be nonnegative")
    prompt = args.prompt_file.read_text() if args.prompt_file else PROMPT
    records = []
    with args.output.open("x") as output:
        for run in range(-args.warmup, args.runs):
            result = measure(args.url, prompt, args.seed + run, f"benchmark-{uuid.uuid4()}", args.timeout, args.max_tokens)
            result.update(label=args.label, revision=args.revision, run=run, warmup=run < 0, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
            output.write(json.dumps(result) + "\n")
            output.flush()
            if run >= 0:
                records.append(result)
            print(json.dumps(result), flush=True)
        summary = {"label": args.label, "revision": args.revision, "runs": len(records)}
        for name in ("ttft_ms", "elapsed_ms", "decode_tokens_per_second", "completion_tokens"):
            values = sorted(record[name] for record in records)
            summary[name] = {"median": statistics.median(values), "p95": values[math.ceil(len(values) * .95) - 1], "min": values[0], "max": values[-1]}
        output.write(json.dumps({"summary": summary}) + "\n")
        print(json.dumps({"summary": summary}), flush=True)

if __name__ == "__main__":
    main()
