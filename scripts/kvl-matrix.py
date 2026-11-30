#!/usr/bin/env python3
"""Run each KV-L benchmark cell twice in fresh processes and report round two."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = (16384, 32768, 65536, 131072, 262144, 524288, 1048576)
MODEL_PROCESSES = {
    "inkling", "llama-bench", "llama-cli", "llama-completion", "llama-server",
    "llama-perplexity", "llama-run",
}
MODEL_PATTERN = "|".join(sorted(MODEL_PROCESSES)) + "|kv_long-.*"
COLUMNS = {
    "context": "Context",
    "initial_rows": "Initial rows",
    "mode": "Mode",
    "tier": "Tier",
    "key_codec": "Codec",
    "expert_gib": "Expert GiB",
    "decode_p50_tok_s": "p50 tok/s",
    "decode_p95_tok_s": "p95 tok/s",
    "decode_p95_ms": "p95 ms",
    "ttft_s": "Restored TTFT s",
    "rss_high_water_mib": "Peak RAM MiB",
    "vm_swap_kib": "Swap KiB",
    "host_swap_out_pages": "Host swap writes",
    "kv_read_mib_per_token": "KV read MiB/tok",
    "kv_write_mib_per_token": "KV write MiB/tok",
    "expert_demand_mib_per_token": "Demand MiB/tok",
    "expert_spec_mib_per_token": "Spec MiB/tok",
    "expert_warm_mib_per_token": "Warm MiB/tok",
    "disk_read_mib_per_token": "Disk read MiB/tok",
    "disk_write_mib_per_token": "Disk write MiB/tok",
    "kv_wait_ms_per_token": "KV wait ms/tok",
    "kv_stalls_per_token": "KV stalls/tok",
    "expert_wait_ms_per_token": "Expert wait ms/tok",
    "round_one_status": "Round one",
    "status": "Result",
    "reason": "Reason",
}


def host_busy():
    for item in Path("/proc").iterdir():
        if not item.name.isdigit():
            continue
        try:
            command = (item / "comm").read_text().strip()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if command in MODEL_PROCESSES or command.startswith("kv_long-"):
            return f"other model process ({command})"
    load = os.getloadavg()[0]
    return f"load average {load:.2f}" if load >= 3 else None


def wait_for_host():
    last = None
    while reason := host_busy():
        if reason != last:
            print(f"Waiting for idle host ({reason})", file=sys.stderr, flush=True)
            last = reason
        time.sleep(60)


def display(value):
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value).replace("|", r"\|").replace("\n", " ") if value is not None else "—"


def report(rows, path):
    with path.open("w") as out:
        print("# KV-L matrix, second round\n", file=out)
        print("| " + " | ".join(COLUMNS.values()) + " |", file=out)
        print("|" + " --- |" * len(COLUMNS), file=out)
        for row in rows:
            print("| " + " | ".join(display(row.get(field)) for field in COLUMNS) + " |", file=out)


def cell(args, job, round_id, text):
    context, tier, codec, gib = job
    replay = context > 32768 and (context != 65536 or args.prefill_rate < 50)
    options = [
        str(args.bin), "kv-bench", "-m", str(args.model), "-c", str(context),
        "-n", str(args.decode), "-t", str(args.threads), "--expert-cache-gib", str(gib),
        "--text", str(text), "--data", str(args.data),
        "--cache-type-k", codec, "--cache-type-v", codec, "--prefill-chunk", str(args.chunk),
    ]
    if replay:
        options.append("--replay")
    if args.expert_prefetch:
        options.append("--prefetch")
    if tier != "T0":
        options += ["--kv-stream-dir", str(args.data), "--kv-resident-rows", str(args.resident_rows)]
    if tier == "T2":
        options += ["--kv-sparse", "--kv-sparse-mib", str(args.sparse_mib)]
    key = f"{context}-{tier}-{codec}-expert{gib}-r{round_id}"
    if args.dry_run:
        print(key, "replay" if replay else "real")
        return {}
    wait_for_host()
    subprocess.run(["uptime"], check=True)
    model_check = subprocess.run(["pgrep", "-x", MODEL_PATTERN], check=False)
    while model_check.returncode == 0:
        wait_for_host()
        subprocess.run(["uptime"], check=True)
        model_check = subprocess.run(["pgrep", "-x", MODEL_PATTERN], check=False)
    options += ["--prepared-dir", str(args.prepared_dir)]
    print(key, flush=True)
    stdout = args.output / f"{key}.json"
    stderr = args.output / f"{key}.log"
    with stdout.open("w") as output, stderr.open("w") as log:
        run = subprocess.run(options, cwd=ROOT, stdout=output, stderr=log, check=False)
    try:
        row = json.loads(stdout.read_text())
    except json.JSONDecodeError:
        row = {
            "context": context, "tier": tier, "mode": "replay" if replay else "real",
            "key_codec": codec, "expert_gib": gib, "status": "failed",
            "reason": f"exit {run.returncode}, see {stderr.name}",
        }
    row["round"] = round_id
    with (args.output / "results.jsonl").open("a") as out:
        print(json.dumps(row), file=out)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "target/release/inkling")
    parser.add_argument("--model", type=Path, default=os.environ.get("INKLING_MODEL"))
    parser.add_argument("--data", type=Path, default=Path("target/kv-data"))
    parser.add_argument("--output", type=Path, default=ROOT / "target/kvl-matrix")
    parser.add_argument("--text", type=Path, help="text with at least 65,536 tokens for the largest real prefill")
    parser.add_argument("--contexts", type=int, choices=CONTEXTS, nargs="+", default=CONTEXTS)
    parser.add_argument("--tiers", choices=("T0", "T1", "T2"), nargs="+", default=("T0", "T1", "T2"))
    parser.add_argument("--codecs", nargs="+", default=("f16", "q8_0", "q4_0", "int4"))
    parser.add_argument("--expert-gibs", choices=(2, 3, 4, 5), type=int, nargs="+", default=(2, 3, 4, 5))
    parser.add_argument("--prefill-rate", type=float, default=0,
                        help="measured long-context prefill tok/s, enables real 64K at 50 or above")
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--resident-rows", type=int, default=2048)
    parser.add_argument("--sparse-mib", type=int, default=4)
    parser.add_argument("--expert-prefetch", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.prefill_rate) or args.prefill_rate < 0:
        parser.error("--prefill-rate must be finite and nonnegative")
    if args.model is None and not args.dry_run:
        parser.error("supply --model or set INKLING_MODEL to the packed .les.gguf")
    args.bin = args.bin.resolve()
    args.output = args.output.resolve()
    args.data = args.data.resolve()
    if args.model is not None:
        args.model = args.model.resolve()
    text = args.text.resolve() if args.text else args.output / "fixture.txt"
    if not args.dry_run:
        args.output.mkdir(parents=True)
        if args.text is None:
            source = ROOT / "tests/data/m5-tide-station.txt"
            text.write_text(source.read_text() * 80)
    if args.dry_run:
        return run_matrix(args, text)
    args.data.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="matrix-prepared-", dir=args.data) as directory:
        args.prepared_dir = Path(directory)
        return run_matrix(args, text)


def run_matrix(args, text):
    second = []
    failed = False
    for job in itertools.product(args.contexts, args.tiers, args.codecs, args.expert_gibs):
        first = cell(args, job, 1, text)
        row = cell(args, job, 2, text)
        if not args.dry_run:
            row["round_one_status"] = first["status"]
            failed |= any(r["status"] not in {"ok", "skipped"} for r in (first, row))
            failed |= first["status"] != "ok" and row["status"] == "ok"
            second.append(row)
            report(second, args.output / "matrix.md")
    return int(failed)



if __name__ == "__main__":
    raise SystemExit(main())
