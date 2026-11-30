#!/usr/bin/env python3
"""Regenerate llama.cpp fixtures and compare the Rust runtime."""
import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "golden"
MODEL = Path.home() / "Downloads" / "Inkling-2-Mini-UD-Q4_K_XL.gguf"
RSS_LIMIT_KIB = 6 * 1024 * 1024


def read_json(name):
    return json.loads((GOLDEN / name).read_text())


def write_json(name, value):
    (GOLDEN / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def guarded(command, log_dir, env=None, *, rss_limit_kib=RSS_LIMIT_KIB):
    """Check anonymous/shared RSS without charging mmap-backed model pages."""
    log_dir.mkdir(parents=True, exist_ok=True)
    peak = 0
    with (log_dir / "stdout.log").open("wb") as out, (log_dir / "stderr.log").open("wb") as err:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=err, env=env)
        while child.poll() is None:
            try:
                status = Path(f"/proc/{child.pid}/status").read_text()
            except (FileNotFoundError, ProcessLookupError):
                break
            anon, shared = (
                int(m.group(1)) if (m := re.search(rf"^{key}:\s+(\d+)", status, re.M)) else 0
                for key in ("RssAnon", "RssShmem")
            )
            peak = max(peak, anon + shared)
            if peak > rss_limit_kib:
                child.kill()
                child.wait()
                raise RuntimeError(f"Stopped {child.pid}: non-file RSS {peak} KiB exceeded "
                                   f"{rss_limit_kib} KiB. Logs: {log_dir}")
            time.sleep(0.1)
        if child.wait():
            raise RuntimeError(f"Command exited {child.returncode}. Logs: {log_dir}")
    (log_dir / "peak-kib.txt").write_text(f"{peak}\n")
    return peak


def tokenizer(args):
    exe = args.scratch / "llama.cpp/build/bin/llama-tokenize"
    fixtures = []
    for prompt in read_json("tokenizer-prompts.json"):
        result = subprocess.run([exe, "-m", args.model, "--ids", "--no-bos", "--no-escape", "--stdin"],
                                input=prompt.encode(), capture_output=True, check=True)
        fixtures.append({"text": prompt, "ids": json.loads(result.stdout)})
    write_json("tokenizer.json", fixtures)
    print(f"{len(fixtures)} llama-tokenize cases")


def ids(path):
    return [int(x) for x in path.read_text().splitlines()]


def floats(path):
    length = path.stat().st_size
    if length % 4:
        raise RuntimeError(f"Invalid F32 dump length {length} for {path}")
    output = array("f")
    with path.open("rb") as src:
        output.fromfile(src, length // 4)
    return output


def baseline(args):
    source = args.scratch / "llama.cpp"
    binary = source / "build/bin"
    large = args.artifacts
    large.mkdir(parents=True, exist_ok=True)
    capture = large / "llama-capture.so"
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", ROOT / "scripts/llama-capture.cpp",
                    "-I", source / "include", "-I", source / "ggml/include", "-ldl", "-o", capture],
                   check=True)
    fixtures = []
    for case in read_json("forward-prompts.json"):
        name = case["name"]
        out = large / name
        out.mkdir(exist_ok=True)
        for filename in ("prompt.ids", "greedy.ids", "logits.f32"):
            (out / filename).unlink(missing_ok=True)
        env = dict(os.environ, LD_PRELOAD=str(capture), INKLING_CAPTURE_DIR=str(out))
        if args.tensors:
            env["INKLING_CAPTURE_TENSORS"] = "1"
        mode = ["--no-conversation"] if case["raw"] else ["--conversation", "--jinja", "--single-turn"]
        command = [binary / "llama-completion", "-m", args.model, "-t", str(args.threads), "-tb", str(args.threads),
                   "-ngl", "0", "-c", "256", "--temp", "0", "-n", "32", "--no-warmup", "--no-escape",
                   "--simple-io", "--no-display-prompt", *mode, "-p", case["prompt"]]
        peak = guarded(command, out, env, rss_limit_kib=args.rss_limit_mib * 1024)
        prompt_ids, greedy_ids = ids(out / "prompt.ids"), ids(out / "greedy.ids")
        logits = floats(out / "logits.f32")
        if len(greedy_ids) != 32 or not prompt_ids or len(logits) != 200058:
            raise RuntimeError(f"{name}: captured {len(prompt_ids)} prompt IDs, "
                               f"{len(greedy_ids)} greedy IDs and {len(logits)} logits")
        best = sorted(range(len(logits)), key=lambda i: -logits[i])[:10]
        fixtures.append({**case, "prompt_ids": prompt_ids, "greedy_ids": greedy_ids,
                         "top_logits": [[i, logits[i]] for i in best]})
        print(f"{name}: top-1 {best[0]}, {len(greedy_ids)} greedy IDs, peak {peak / 1024:.0f} MiB", flush=True)
    write_json("forward.json", fixtures)


def cosine(actual, expected):
    return math.fsum(a * b for a, b in zip(actual, expected)) / (
        math.sqrt(math.fsum(a * a for a in actual)) *
        math.sqrt(math.fsum(b * b for b in expected)))


def compare(args):
    fixtures = {case["name"]: case for case in read_json("forward.json")}
    failures = []
    for name in args.case or fixtures:
        if name not in fixtures:
            raise SystemExit(f"Unknown forward fixture {name!r}")
        case = fixtures[name]
        out = args.artifacts / name
        reference = args.reference or args.math == "f32"
        rust = out / ("rust-f32" if args.math == "f32" else
                      "rust-reference" if reference else "rust-fast")
        command = [args.inkling, "run", "-m", args.model, "-n", "32", "--prompt", case["prompt"],
                   "--threads", str(args.threads)]
        if args.math:
            command += ["--math", args.math]
        if args.reference:
            command += ["--reference"]
        if args.tensors:
            command += ["--trace"]
        if case["raw"]:
            command += ["--raw"]
        peak = guarded([*command, "--capture", rust], rust, rss_limit_kib=args.rss_limit_mib * 1024)
        baseline_path = out / "logits.f32"
        baseline_logits = floats(baseline_path)
        actual_logits = floats(rust / "logits.f32")
        if len(actual_logits) != len(baseline_logits):
            raise RuntimeError(f"{name}: logit count {len(actual_logits)} != {len(baseline_logits)}")
        similarity = cosine(actual_logits, baseline_logits)
        top = max(range(len(actual_logits)), key=actual_logits.__getitem__)
        expected_top = case["top_logits"][0][0]
        prompt_match = ids(rust / "prompt.ids") == case["prompt_ids"]
        actual_ids = ids(rust / "greedy.ids")
        expected_ids = case["greedy_ids"]
        prefix = next((i for i, (a, b) in enumerate(zip(actual_ids, expected_ids)) if a != b),
                      min(len(actual_ids), len(expected_ids)))
        greedy_match = actual_ids == expected_ids
        timing = (rust / "stderr.log").read_text().strip().splitlines()[-1]
        print(f"{name}: prompt IDs {'equal' if prompt_match else 'differ'}, "
              f"top-1 {top}/{expected_top}, cosine {similarity:.9f}, greedy {prefix}/32, "
              f"peak {peak / 1024:.0f} MiB, {timing}", flush=True)
        floor = 0.999
        if not reference:
            oracle = out / "rust-reference" / "logits.f32"
            if oracle.is_file() and oracle.stat().st_mtime_ns >= baseline_path.stat().st_mtime_ns:
                oracle_logits = floats(oracle)
                if len(oracle_logits) != len(baseline_logits):
                    raise RuntimeError(f"{name}: scalar oracle returned {len(oracle_logits)} logits")
                oracle_similarity = cosine(oracle_logits, baseline_logits)
                floor = oracle_similarity - 1e-4
                print(f"{name}: scalar oracle cosine {oracle_similarity:.9f}, fast gate {floor:.9f}",
                      flush=True)
            elif args.check_prefill:
                raise SystemExit(f"{name}: refresh scalar logits with compare --reference before checking prefill")
        if not (prompt_match and top == expected_top and similarity >= floor and greedy_match):
            failures.append(f"{name} vs llama.cpp")
        if args.check_prefill:
            serial = out / "rust-fast-serial"
            guarded([*command, "--token-prefill", "--capture", serial], serial, rss_limit_kib=args.rss_limit_mib * 1024)
            serial_logits = floats(serial / "logits.f32")
            if len(serial_logits) != len(actual_logits):
                raise RuntimeError(f"{name}: serial prefill returned {len(serial_logits)} logits")
            similarity = cosine(actual_logits, serial_logits)
            greedy_match = actual_ids == ids(serial / "greedy.ids")
            print(f"{name}: tiled vs serial cosine {similarity:.9f}, "
                  f"logits {'bit-identical' if actual_logits.tobytes() == serial_logits.tobytes() else 'differ'}, "
                  f"greedy IDs {'equal' if greedy_match else 'differ'}", flush=True)
            if not (similarity > 0.9999 and greedy_match):
                failures.append(f"{name} tiled vs serial")
    if failures:
        raise SystemExit("Failed forward gates: " + ", ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["tokenizer", "baseline", "compare"])
    parser.add_argument("--scratch", type=Path, default=os.environ.get("INKLING_SCRATCH"),
                        help="task scratchpad containing llama.cpp")
    parser.add_argument("--artifacts", type=Path, help="directory for temporary binaries, logits and logs")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rss-limit-mib", type=int, default=RSS_LIMIT_KIB // 1024)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--inkling", type=Path, default=ROOT / "target/release/inkling")
    parser.add_argument("--tensors", action="store_true", help="capture baseline graph intermediates")
    parser.add_argument("--case", action="append", help="compare only the selected fixture(s)")
    parser.add_argument("--math", choices=["f32", "ggml"], help="override the runtime's scalar math mode")
    parser.add_argument("--reference", action="store_true", help="compare the scalar oracle")
    parser.add_argument("--check-prefill", action="store_true", help="also compare tiled and serial fast prefill")
    args = parser.parse_args()
    if args.check_prefill and (args.mode != "compare" or args.reference or args.math == "f32"):
        parser.error("--check-prefill requires a fast-path comparison")
    if args.scratch is None:
        parser.error("provide --scratch or INKLING_SCRATCH")
    args.artifacts = args.artifacts or args.scratch / "golden"
    {"tokenizer": tokenizer, "baseline": baseline, "compare": compare}[args.mode](args)


if __name__ == "__main__":
    main()
