#!/usr/bin/env python3
"""Prefix-reuse check: a 3-turn greedy chat against `inkling serve`, with reuse vs without.

Each later request drops the previous assistant turns' reasoning_content, as OpenAI clients do, so
reuse has to come from the checkpoint taken after each prompt feed (or from a --state-dir snapshot).
Prints per-turn TTFT (time to the first streamed delta) and checks that the outputs are identical.

Usage: prefix-reuse.py <inkling> <model> [--state-dir DIR] [--extra "serve flags"]
"""
import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.request

SYSTEM = ("You are a patient science tutor for a public library's evening class. " * 2 +
          "Answer accurately, keep answers short, avoid jargon, and when a learner asks for a "
          "simpler version, keep every fact from the previous answer but change the wording. " * 6)
TURNS = [
    "In two sentences, why does the Moon have phases?",
    "Now explain it to a five-year-old in one sentence.",
    "Give the same explanation as a short rhyming couplet.",
]


def wait_ready(port, proc):
    for _ in range(600):
        if proc.poll() is not None:
            raise SystemExit("server exited during startup")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=1)
            return
        except OSError:
            time.sleep(0.5)
    raise SystemExit("server did not start")


def turn(port, messages, max_tokens):
    body = json.dumps({"model": "inkling", "messages": messages, "stream": True, "temperature": 0,
                       "max_tokens": max_tokens, "reasoning_effort": "low"}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    start = time.monotonic()
    ttft, content, reasoning = None, "", ""
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"]
            if ttft is None and ("content" in delta or "reasoning_content" in delta):
                ttft = time.monotonic() - start
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning_content") or ""
    return ttft, content, reasoning


def conversation(args, port, extra, turns=TURNS, history=()):
    """Runs `turns` after `history` (earlier (user, assistant content) pairs, not sent to this server)."""
    cmd = [args.inkling, "serve", "-m", args.model, "--port", str(port), *extra]
    proc = subprocess.Popen(cmd, stderr=open(f"{args.log}-{port}.log", "w"))
    try:
        wait_ready(port, proc)
        messages, results = [{"role": "system", "content": SYSTEM}], []
        for user, content in history:
            messages += [{"role": "user", "content": user}, {"role": "assistant", "content": content}]
        for text in turns:
            messages.append({"role": "user", "content": text})
            ttft, content, reasoning = turn(port, messages, args.max_tokens)
            results.append((ttft, content, reasoning))
            # Drop reasoning_content from history, like OpenAI-compatible clients.
            messages.append({"role": "assistant", "content": content})
        return results
    finally:
        proc.terminate()
        proc.wait()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inkling")
    p.add_argument("model")
    p.add_argument("--state-dir")
    p.add_argument("--extra", default="")
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--log", default="m8b-serve")
    args = p.parse_args()
    extra = shlex.split(args.extra)
    runs = {"no reuse": conversation(args, 8091, [*extra, "--no-reuse"]),
            "reuse": conversation(args, 8092, extra)}
    base = runs["no reuse"]
    if args.state_dir:
        state = ["--state-dir", args.state_dir]
        conversation(args, 8093, [*extra, *state], TURNS[:2])
        # A fresh server: turn 3's prefix can only come from the disk snapshot after turn 2's prompt.
        history = [(TURNS[i], base[i][1]) for i in range(2)]
        runs["disk"] = [(None, "", "")] * 2 + conversation(args, 8094, [*extra, *state], TURNS[2:], history)
    ok = True
    for name, results in runs.items():
        ttfts = " ".join("-" if t is None else f"{t:.2f}" for t, _, _ in results)
        same = all(r[1:] == b[1:] for r, b in zip(results, base) if r[0] is not None)
        ok &= same
        print(f"{name:9} TTFT s per turn: {ttfts}  output {'identical' if same else 'DIFFERS'}")
    for i, (_, content, reasoning) in enumerate(base):
        print(f"turn {i + 1}: {len(reasoning)} reasoning chars, content {content[:80]!r}")
    sys.exit(0 if ok else 1)


main()
