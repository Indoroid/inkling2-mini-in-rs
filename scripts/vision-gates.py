#!/usr/bin/env python3
"""Capture and compare vision (mmproj) output on the checksum-verified Inkling text model."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time
import zlib

from golden import MODEL, ROOT, floats, guarded, ids

MODEL_SHA = "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"
MMPROJ = Path.home() / "Downloads/mmproj-BF16.gguf"
PHOTO = Path("/usr/share/wallpapers/FallenLeaf/contents/screenshot.jpg")
ROWS_WIDTH = 2304
NONFILE_KIB = 2560 * 1024
PROMPT = "Describe this image"
MARKER = "<__media__>"


def model_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def image_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_model(path):
    before = model_identity(path)
    result = subprocess.check_output(["sha256sum", "--", path], text=True)
    actual = result.split()[0]
    if actual != MODEL_SHA or model_identity(path) != before:
        raise RuntimeError(f"Expected stable model SHA-256 {MODEL_SHA}, observed {actual}")
    print(f"Verified text model SHA-256 {actual}", flush=True)
    return before


def png(path):
    # A landscape with a blue sky, gold sun, green hill and red house.
    width, height = 157, 77
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            if (x - 119) ** 2 + (y - 20) ** 2 <= 10 ** 2:
                color = (255, 210, 57)
            elif 53 <= x < 89 and 38 <= y < 65:
                color = (164, 66, 45)
            elif 27 <= y < 38 and abs(x - 71) <= (y - 27) * 2:
                color = (108, 43, 39)
            elif y >= 52 - round(8 * math.sin(x / 26)):
                color = (71, 136, 55)
            else:
                color = (82, 163, 219)
            raw.extend(color)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw))
                     + chunk(b"IEND", b""))


def cli_template(path):
    template = path.read_text()
    anchor = "{%- if message.content is string and"
    if template.count(anchor) != 1:
        raise RuntimeError("Inkling Jinja template string-content branch not found")
    # The mtmd CLI sends a string with its transport marker. Recreate the
    # original template's two parts and let mtmd insert <|content_image|>
    # when it expands that marker into decoder rows.
    bridge = (
        "{%- if message.role == 'user' and message.content is string "
        f"and message.content[:{len(MARKER)}] == '{MARKER}' -%}}\n"
        "{{- rtok ~ '" + MARKER + "<|end_message|>' -}}\n"
        "{{- rtok ~ '<|content_text|>' ~ message.content["
        + str(len(MARKER)) + ":] ~ '<|end_message|>' -}}\n"
        "{%- elif message.content is string and"
    )
    return template.replace(anchor, bridge, 1)


def capture_baseline(args, image, out, capture, template):
    out.mkdir(parents=True, exist_ok=True)
    for filename in ("prompt.ids", "greedy.ids", "logits.f32", "image.f32", "image.positions",
                     "model.sha256", "golden.json"):
        (out / filename).unlink(missing_ok=True)
    env = dict(os.environ, LD_PRELOAD=str(capture), INKLING_CAPTURE_DIR=str(out))
    command = [
        args.llama / "build/bin/llama-mtmd-cli", "-m", args.model, "--mmproj", args.mmproj,
        "--image", image, "-p", PROMPT, "--jinja", "--chat-template", template, "--no-escape",
        "-t", "4", "-tb", "4", "-ngl", "0", "--no-mmproj-offload", "--no-warmup",
        "-c", "512", "--temp", "0", "-n", "24",
    ]
    guarded(command, out, env, rss_limit_kib=NONFILE_KIB)
    image_positions = positions(out / "image.positions")
    golden = {
        "model_sha256": MODEL_SHA,
        "image": image.name,
        "image_sha256": image_digest(image),
        "prompt": PROMPT,
        "prompt_ids": ids(out / "prompt.ids"),
        "image_start_position": image_positions[0][1],
        "image_rows": len(image_positions),
        "greedy_ids": ids(out / "greedy.ids"),
    }
    (out / "golden.json").write_text(json.dumps(golden, indent=2) + "\n")
    (out / "model.sha256").write_text(MODEL_SHA + "\n")


def positions(path):
    return [tuple(map(int, line.split())) for line in path.read_text().splitlines()]


def cosine(a, b):
    dot = math.fsum(x * y for x, y in zip(a, b))
    norms = math.sqrt(math.fsum(x * x for x in a) * math.fsum(y * y for y in b))
    return dot / norms


def compare(args, image, baseline, out):
    if (baseline / "model.sha256").read_text().strip() != MODEL_SHA:
        raise RuntimeError(f"Stale baseline in {baseline}")
    golden = json.loads((baseline / "golden.json").read_text())
    if golden["image_sha256"] != image_digest(image):
        raise RuntimeError(f"Image file changed since baseline capture: {image}")
    command = [
        args.inkling, "run", "-m", args.model, "--mmproj", args.mmproj, "--image", image,
        "--prompt", PROMPT, "--threads", "4", "-n", "24", "--capture", out,
    ]
    guarded(command, out, rss_limit_kib=NONFILE_KIB)
    reference, actual = (floats(path / "image.f32") for path in (baseline, out))
    if len(actual) != len(reference) or len(actual) % ROWS_WIDTH or not actual:
        raise RuntimeError(f"Embedding shapes differ or are invalid: {len(reference)}, {len(actual)}")
    scores = [
        cosine(reference[i:i + ROWS_WIDTH], actual[i:i + ROWS_WIDTH])
        for i in range(0, len(actual), ROWS_WIDTH)
    ]
    reference_pos = positions(baseline / "image.positions")
    offset, = ids(out / "image-offset")
    positions_match = reference_pos == [(0, offset + i) for i in range(len(scores))]
    prompt_match = ids(baseline / "prompt.ids") == ids(out / "prompt.ids")
    reference_ids, actual_ids = (ids(path / "greedy.ids") for path in (baseline, out))
    prefix = next((i for i, pair in enumerate(zip(reference_ids, actual_ids))
                   if pair[0] != pair[1]), min(len(reference_ids), len(actual_ids)))
    greedy_match = reference_ids == actual_ids and len(actual_ids) == 24
    reference_logits = floats(baseline / "logits.f32")[:200058]
    actual_logits = floats(out / "logits.f32")
    if len(reference_logits) != len(actual_logits) or not actual_logits:
        raise RuntimeError(f"Logit counts differ or are invalid: {len(reference_logits)}, {len(actual_logits)}")
    base_log = (baseline / "stderr.log").read_text()
    native_log = (out / "stderr.log").read_text()
    base_ms = re.search(r"mtmd batch encoding done in (\d+) ms", base_log)
    ink_s = re.search(r"Vision: \d+ rows in ([0-9.]+) s", native_log)
    print(
        f"{image.name}: {len(scores)} rows, min/mean cosine {min(scores):.9f}/"
        f"{math.fsum(scores) / len(scores):.9f}, image offset {offset}, "
        f"positions {'match' if positions_match else 'differ'}, "
        f"prompt IDs {'match' if prompt_match else 'differ'}, "
        f"greedy prefix {prefix}/24 (got {len(actual_ids)}, baseline {len(reference_ids)}), "
        f"first-logit cosine {cosine(reference_logits, actual_logits):.9f}, "
        f"encoder {base_ms[1] if base_ms else '?'} ms baseline / {ink_s[1] if ink_s else '?'} s Inkling",
        flush=True,
    )
    return (all(s > 0.999 for s in scores) and prompt_match and positions_match
            and greedy_match and bool(base_ms) and bool(ink_s))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["baseline", "compare", "all"])
    parser.add_argument("--llama", type=Path, required=True, help="pinned llama.cpp source tree")
    parser.add_argument("--template", type=Path, default=ROOT / "tests/golden/chat_template.jinja",
                        help="original Inkling Jinja template")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--mmproj", type=Path, default=MMPROJ)
    parser.add_argument("--inkling", type=Path, default=ROOT / "target/release/inkling")
    parser.add_argument("--out", type=Path, default=ROOT / "target/m7/gates")
    parser.add_argument("--case", choices=["png", "photo"], action="append")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.llama = args.llama.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    validated = verify_model(args.model)

    if args.phase != "compare":
        capture = args.out / "mtmd-capture.so"
        subprocess.run([
            "c++", "-std=c++17", "-shared", "-fPIC", ROOT / "scripts/mtmd-capture.cpp",
            "-I", args.llama / "include", "-I", args.llama / "ggml/include",
            "-ldl", "-o", capture,
        ], check=True)
        template = cli_template(args.template)

    images = {"png": args.out / "landscape.png", "photo": PHOTO}
    png(images["png"])
    passed = True
    for name in args.case or images:
        image = images[name]
        baseline = args.out / name / "llama"
        if model_identity(args.model) != validated:
            raise RuntimeError("Text model changed after SHA-256 verification")
        if args.phase != "compare":
            capture_baseline(args, image, baseline, capture, template)
        if args.phase != "baseline":
            passed &= compare(args, image, baseline, args.out / name / "inkling")
        if model_identity(args.model) != validated:
            raise RuntimeError("Text model changed during the parity run")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
