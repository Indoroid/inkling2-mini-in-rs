#!/usr/bin/env python3
"""Run the same perplexity chunks on the reference engine and pinned llama.cpp."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import time

from golden import ROOT, guarded

EXPECTED_SHA256 = "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"
TYPES = ["f16", "q8_0", "f8_e4m3", "q4_0", "int4"]


def model_identity(model):
    stat = model.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def verify_model(model):
    identity = model_identity(model)
    digest = subprocess.check_output(["sha256sum", "--", model], text=True).split()[0]
    if digest != EXPECTED_SHA256 or model_identity(model) != identity:
        raise SystemExit(f"Unexpected or changed GGUF ({digest}): {model}")
    print(f"Verified GGUF SHA-256 {digest}", flush=True)
    return identity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--llama", type=Path, required=True)
    p.add_argument("--inkling", type=Path, default=ROOT / "target/release/inkling")
    p.add_argument("--model", type=Path,
                   default=Path.home() / "Downloads/Inkling-2-Mini-UD-Q4_K_XL.gguf")
    p.add_argument("--output", type=Path, default=ROOT / "target/m5/quality")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--chunks", type=int, default=1)
    p.add_argument("--type", choices=TYPES, action="append", dest="types")
    p.add_argument("--text", type=Path, default=ROOT / "tests/data/m5-tide-station.txt")
    p.add_argument("--threads", type=int, default=4)
    # The same weights as --model, e.g. the LES-packed file (bit-identical logits, faster).
    p.add_argument("--rust-model", type=Path)
    args = p.parse_args()
    model_stat = verify_model(args.model)
    text = args.text
    common = ["-t", str(args.threads), "-f", text,
              "-c", str(args.context), "--chunks", str(args.chunks)]
    # Packed codecs on the Rust side use unit scales and no Hadamard rotation.
    env = dict(os.environ, LLAMA_ATTN_ROT_DISABLE="1")
    fail = False

    def require_model():
        if model_identity(args.model) != model_stat:
            raise SystemExit("GGUF changed during the run. Discard these measurements.")

    for ty in args.types or TYPES:
        commands = {
            "llama": [args.llama, "-m", args.model, *common, "-tb", str(args.threads), "-ngl", "0",
                      "--fit", "off",
                      "-fa", "on", "-b", str(args.context), "-ub", str(args.context),
                      "--no-warmup", "-ctk", ty, "-ctv", ty],
            "rust": [args.inkling, "perplexity", "-m", args.rust_model or args.model, *common,
                     "--cache-type-k", ty, "--cache-type-v", ty],
        }
        for backend, command in commands.items():
            output = args.output / ty / backend
            require_model()
            start = time.monotonic()
            try:
                peak = guarded(command, output, env, rss_limit_kib=2 * 1024**2)
                require_model()
                logs = (output / "stdout.log").read_text() + (output / "stderr.log").read_text()
                match = re.search(r"Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)", logs)
                if not match:
                    raise RuntimeError(f"Missing PPL estimate in {output}")
                print(f"{ty} {backend}: PPL {match[1]} +/- {match[2]}, "
                      f"peak {peak / 1024:.1f} MiB, {time.monotonic() - start:.1f} s", flush=True)
            except RuntimeError as error:
                if ty == "int4" and backend == "llama" and "Unsupported cache type: int4" in (
                    output / "stderr.log"
                ).read_text():
                    print("int4 llama: blocked by unsupported cache type", flush=True)
                    continue
                fail = True
                print(f"{ty} {backend}: {error}", flush=True)
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
