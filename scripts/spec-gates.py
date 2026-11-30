#!/usr/bin/env python3
"""Run the speculative-decoding model gates and keep raw results in an explicit scratch directory."""

import argparse
import fcntl
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
MODES = ("off", "ngram", "auto", "ngram-map-k", "ngram-map-k4v", "ngram-mod",
         "ngram-cache", "suffix")
STATIC_MODE = "ngram-cache-static"  # Output label, not a CLI mode.
COMMON = ("--expert-cache-gib", "7", "--prefetch", "-t", "8")
MIN_AVAILABLE = 6_000_000_000
MODEL_LOCK = Path(os.environ.get("INKLING_LOCK", "/tmp/inkling-model.lock"))


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def available_bytes():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is unavailable")


@contextmanager
def admitted(log):
    # Check admission inside the same lock held for the lifetime of the model.
    with MODEL_LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            sample = subprocess.check_output(["vmstat", "-y", "1", "1"], text=True).splitlines()
            values = dict(zip(sample[-2].split(), map(int, sample[-1].split())))
            available = available_bytes()
            if available > MIN_AVAILABLE and values["swpd"] == values["si"] == values["so"] == 0:
                print(f"admission: MemAvailable={available} bytes, swpd=0 si=0 so=0",
                      file=log, flush=True)
                break
            print(f"admission waiting: MemAvailable={available}, "
                  f"swpd={values['swpd']} si={values['si']} so={values['so']}",
                  file=log, flush=True)
            time.sleep(5)
        # The model also inherits the lock if the runner exits before it does.
        yield (lock.fileno(),)


def command(args, subcommand, mode, options=()):
    if mode == STATIC_MODE:
        mode = "ngram-cache"
        options = (*options, "--spec-cache-static", str(args.static_cache))
    return [str(args.inkling), subcommand, "-m", str(args.model), *COMMON,
            "--spec", mode, "--spec-k", str(args.k), *options]


def launch(args, subcommand, mode, options, log):
    with log.open("x") as out, admitted(out) as lock:
        subprocess.run(command(args, subcommand, mode, options), cwd=ROOT, check=True,
                       stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                       pass_fds=lock)


def build_static_cache(args):
    with (args.out / "static-cache-build.log").open("x") as log, admitted(log) as lock:
        subprocess.run([str(args.inkling), "spec-cache", "build", "-m", str(args.model),
                        "-o", str(args.static_cache), "crates/inkling-app/src/spec.rs",
                        "crates/inkling-app/src/spec/draft.rs"],
                       cwd=ROOT, check=True, stdin=subprocess.DEVNULL, stdout=log,
                       stderr=subprocess.STDOUT, pass_fds=lock)


def golden(args):
    cases = read_json(ROOT / "tests/golden/forward.json")
    for case in cases:
        name = case["name"]
        base = None
        for mode in args.modes:
            dest = args.out / "golden" / name / mode
            dest.mkdir(parents=True)
            options = ["--prompt=" + case["prompt"], "-n", "32", "--capture", str(dest)]
            if case["raw"]:
                options.append("--raw")
            launch(args, "run", mode, options, dest / "run.log")
            for field in ("prompt", "greedy"):
                ids = [int(s) for s in (dest / (field + ".ids")).read_text().splitlines()]
                if ids != case[field + "_ids"]:
                    raise RuntimeError(f"{name} {mode}: {field} differs from stored golden ({len(ids)} IDs)")
            digests = [hashlib.sha256((dest / file).read_bytes()).hexdigest()
                       for file in ("logits.f32", "decode.f32")]
            if base is None:
                base = digests
            elif digests != base:
                raise RuntimeError(f"{name} {mode}: target logits differ from off")
            print(f"golden {name} {mode}: 32/32 IDs and all logit bits match", flush=True)


def http(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read().decode()


@contextmanager
def server(args, mode, dest, context=4096):
    dest.mkdir(parents=True, exist_ok=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    options = ["--port", str(port), "--ctx", str(context), "--max-tokens", "1024",
               "--temp", "0", "--state-dir", str(dest / "prefix")]
    with (dest / "server.log").open("x") as log, admitted(log) as lock:
        process = subprocess.Popen(command(args, "serve", mode, options), cwd=ROOT,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   pass_fds=lock)
        try:
            deadline = time.monotonic() + 3600
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"serve exited {process.returncode}; see {log.name}")
                try:
                    http(base, "/health")
                    break
                except urllib.error.URLError:
                    time.sleep(0.25)
            else:
                raise TimeoutError(f"server did not start; see {log.name}")
            yield base
        finally:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def record_agent(args):
    """Record local pi's request bodies, excluding transport headers and local paths."""
    dest = args.out / "record-agent"
    work = dest / "work"
    work.mkdir(parents=True)
    config = dest / "config"
    config.mkdir()
    bodies = []

    # Pi reserves 4096 context tokens when it calculates the output ceiling.
    context = 8192
    with server(args, "off", dest, context) as base:
        class Relay(BaseHTTPRequestHandler):
            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.loads(data)
                request = urllib.request.Request(base + self.path, data,
                                                  {"Content-Type": "application/json"})
                try:
                    upstream = urllib.request.urlopen(request, timeout=600)
                except urllib.error.HTTPError as error:
                    upstream = error
                with upstream:
                    self.send_response(upstream.status)
                    self.send_header("Content-Type", upstream.headers["Content-Type"])
                    self.end_headers()
                    if self.path == "/v1/chat/completions":
                        bodies.append(body)
                        with (dest / "requests.log").open("a") as log:
                            print(f"status={upstream.status}, messages={len(body.get('messages', []))}, "
                                  f"max_tokens={body.get('max_completion_tokens', body.get('max_tokens'))}", file=log)
                    while block := upstream.read1(65536):
                        self.wfile.write(block)
                        self.wfile.flush()

            def log_message(self, *_):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Relay) as relay, ThreadPoolExecutor() as threads:
            endpoint = f"http://127.0.0.1:{relay.server_port}/v1"
            write_json(config / "settings.json", {"cacheWarming": "off"})
            write_json(config / "models.json", {
                "providers": {"inkling-local": {
                    "baseUrl": endpoint, "api": "openai-completions", "apiKey": "local-placeholder",
                    "models": [{"id": "inkling-2-mini", "contextWindow": context, "maxTokens": 768,
                                "samplingParams": {"temperature": 0}, "reasoning": False}],
                }},
            })
            listening = threads.submit(relay.serve_forever)
            try:
                with (dest / "pi.log").open("w") as log:
                    subprocess.run([
                        "pi", "--offline", "--agent-dir", str(config), "--provider", "inkling-local",
                        "--model", "inkling-2-mini", "--thinking", "off", "--no-session",
                        "--no-extensions", "--no-mcp", "--no-skills", "--no-prompt-templates",
                        "--no-context-files", "--mode", "json", "--tools", "write,bash", "--system-prompt",
                        "You are a coding assistant. Work in the current directory. Use relative paths.",
                        "-p", "Write fib.py to print the Fibonacci numbers from 0 through the first "
                        "number greater than 50. Run it with bash, then report the output.",
                    ], cwd=work, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        check=True, timeout=900)
            finally:
                relay.shutdown()
                listening.result()
    expected = ["0", "1", "1", "2", "3", "5", "8", "13", "21", "34", "55"]

    def has_fib_output(message):
        if message["role"] != "tool":
            return False
        numbers = re.findall(r"\d+", str(message.get("content")))
        return any(numbers[i:i + len(expected)] == expected for i in range(len(numbers)))

    final = next((body for body in reversed(bodies) if any(map(has_fib_output, body["messages"]))), None)
    if final is None:
        raise RuntimeError(f"pi did not record the successful bash output; see {dest / 'pi.log'}")
    # Retain only fields consumed by the template. pi's schemas/messages are local and synthetic.
    keep = {key: final[key] for key in ("messages", "tools", "reasoning_effort") if key in final}
    sanitized = json.dumps(keep).replace(str(work), "<workspace>")
    write_json(args.out / "agent.json", json.loads(sanitized))
    print(f"pi recorded {len(bodies)} requests; retained {len(final['messages'])} messages", flush=True)


def workloads(out):
    code = out / "code.txt"
    code.write_text('''def parse_duration(text):
    """Return the number of seconds in a compact duration such as 2h30m."""
    units = {"d": 86400, "h": 3600, "m": 60, "s": 1}
    tokens = re.findall(r"(\\d+)([dhms])", text)
    if "".join(number + unit for number, unit in tokens) != text:
        raise ValueError(f"invalid duration {text!r}")
    return sum(int(number) * units[unit] for number, unit in tokens)

def test_parse_duration():
    assert parse_duration("1d") == 86400
    assert parse_duration("1h") == 3600
    assert parse_duration("1m") == 60
    assert parse_duration("1s") == 1
    assert parse_duration("1d1h") == 90000
    assert parse_duration("1h1m") == 3660
    assert parse_duration("''')
    prose = out / "prose.txt"
    prose.write_text("""The fog arrived before the mail boat. From the kitchen window, Mara watched
it erase the post at the end of the jetty, then the rail, then the empty water
where her brother used to practice rowing. She had been waiting for a letter
from the town for three weeks, but when she saw the boat's lamp through the fog
she felt no relief. She went down to the landing carrying two mugs of tea,
as her brother had done when he was the one waiting and she was the one away.

The boatman tied a line to the nearest cleat and took the tea with both hands.
He put a damp envelope on the bench between them. On the back, in the old
schoolmaster's broad blue script, someone had written""")
    chat = out / "chat.json"
    write_json(chat, {"reasoning_effort": "none", "messages": [
        {"role": "system", "content": "Give concrete examples in clear, conversational language."},
        {"role": "user", "content": "What can a small library do when the internet goes down?"},
        {"role": "assistant", "content": "Keep a paper circulation ledger and post offline research guides."},
        {"role": "user", "content": "Write a detailed shift checklist for the first eight hours. Give a short "
                                      "example for every step and include actions at opening and closing."},
    ]})
    agent = out / "agent.json"
    if not agent.is_file():
        agent = ROOT / "tests/golden/spec-agent.json"
    return (("code", code, False), ("prose", prose, False), ("chat", chat, True),
            ("agent", agent, True))


def parity(args):
    dest = args.out / "parity"
    dest.mkdir()
    stats = []
    for name, prompt, chat in workloads(args.out):
        baseline = None
        for mode in args.modes:
            stem = dest / f"{name}-{mode}"
            ids = stem.with_suffix(".ids")
            log = stem.with_suffix(".log")
            if mode == "off" and args.off_ids:
                tokens = (args.off_ids / ids.name).read_bytes()
                ids.write_bytes(tokens)
            else:
                options = ["--workload", str(prompt), "--generation-ids", str(ids),
                           "-n", "512", "-r", "1"]
                if chat:
                    options.append("--workload-chat")
                launch(args, "bench", mode, options, log)
                tokens = ids.read_bytes()
            if len(tokens.splitlines()) != 512:
                raise RuntimeError(f"{stem.name}: expected 512 generated IDs")
            if baseline is None:
                baseline = tokens
            if tokens != baseline:
                raise RuntimeError(f"{stem.name}: 512-token greedy parity failed")
            if mode != "off":
                match = re.search(r"^Spec .*: (\d+)/(\d+) accepted \([\d.]+%\), "
                                  r"mean [\d.]+ over (\d+) batches$", log.read_text(), re.M)
                if not match:
                    raise RuntimeError(f"{stem.name}: missing acceptance statistics")
                accepted, drafted, batches = map(int, match.groups())
                stats.append({"workload": name, "mode": mode, "accepted": accepted,
                              "drafted": drafted, "batches": batches,
                              "acceptance": accepted / drafted if drafted else None,
                              "mean_accepted": accepted / batches if batches else None})
                write_json(dest / "acceptance.json", stats)
            print(f"parity {name} {mode}: 512/512 IDs match", flush=True)


def streamed(args):
    dest = args.out / "streamed"
    dest.mkdir()
    # More than one full SWA window before drafting and no resident global KV.
    prompt = dest / "prompt.txt"
    prompt.write_text("red green blue\n" * 275)
    baseline = None
    for mode in args.modes:
        ids = dest / f"{mode}.ids"
        log = dest / f"{mode}.log"
        options = ["--workload", str(prompt), "--generation-ids", str(ids), "-n", "32", "-r", "1",
                   "--kv-stream-dir", str(dest / "kv"), "--kv-resident-rows", "0"]
        launch(args, "bench", mode, options, log)
        tokens = ids.read_bytes()
        if baseline is None:
            baseline = tokens
        if len(tokens.splitlines()) != 32 or baseline != tokens:
            raise RuntimeError(f"streamed {mode}: continuation differs from serial exact KV")
        print(f"streamed {mode}: all 32 IDs match", flush=True)


def stable(value):
    if isinstance(value, dict):
        if value.get("type") == "error" or "error" in value:
            raise RuntimeError(f"API generation error: {value}")
        return {key: stable(child) for key, child in value.items() if key not in {"id", "created"}}
    if isinstance(value, list):
        return [stable(child) for child in value]
    return value


def serve(args):
    dest = args.out / "serve"
    prompt = "Print 25 lines exactly as follows, with no heading.\n" + "red green blue\n" * 5
    chat = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 64}
    baseline = {}
    for mode in args.modes:
        folder = dest / mode
        with server(args, mode, folder) as base:
            for api, path, body in (
                ("openai-chat", "/v1/chat/completions", {**chat, "reasoning_effort": "none"}),
                ("anthropic", "/v1/messages", {**chat, "thinking": {"type": "disabled"}}),
                ("openai-raw", "/v1/completions",
                 {"prompt": "red green blue\n" * 10, "temperature": 0, "max_tokens": 64}),
            ):
                for stream in (False, True):
                    label = f"{api}-{'stream' if stream else 'json'}"
                    request = {**body, "stream": stream}
                    if stream and api == "openai-chat":
                        request["stream_options"] = {"include_usage": True}
                    response = http(base, path, request)
                    if stream:
                        frames = [line[6:] for line in response.splitlines() if line.startswith("data: ")]
                        if not frames or (api != "anthropic" and frames[-1] != "[DONE]"):
                            raise RuntimeError(f"{label}: missing SSE terminator")
                        result = [stable(json.loads(frame)) for frame in frames if frame != "[DONE]"]
                        if api == "anthropic" and result[-1]["type"] != "message_stop":
                            raise RuntimeError(f"{label}: missing Anthropic message_stop")
                    else:
                        result = stable(json.loads(response))
                    write_json(folder / f"{label}.json", result)
                    if baseline.setdefault(label, result) != result:
                        raise RuntimeError(f"{mode} {label}: payload differs from off")
                    print(f"serve {mode} {label}: match", flush=True)


def chat(args):
    dest = args.out / "chat"
    dest.mkdir()
    turns = (
        "Write five separate lines, each containing only red green blue.",
        "Repeat the same five lines with exactly the same words.",
        "Repeat the previous answer without any introduction.",
    )
    baseline = None
    for mode in args.modes:
        options = ["--temp", "0", "--effort", "none", "--max-tokens", "64"]
        log = dest / f"{mode}.log"
        transcript = dest / f"{mode}.txt"
        with log.open("x") as err, transcript.open("x") as out, admitted(err) as lock:
            subprocess.run(command(args, "chat", mode, options), cwd=ROOT, check=True,
                           text=True, input="/think off\n" + "\n".join(turns) + "\n/exit\n",
                           stdout=out, stderr=err, pass_fds=lock)
        if len(re.findall(r"^\[\d+ prompt tokens, \d+ reused\]$", log.read_text(), re.M)) != len(turns):
            raise RuntimeError(f"chat {mode}: expected {len(turns)} completed turns")
        result = transcript.read_bytes()
        if baseline is None:
            baseline = result
        if result != baseline:
            raise RuntimeError(f"chat {mode}: transcript differs from off")
        print(f"chat {mode}: {len(turns)} turns match", flush=True)


def sampling(args):
    baseline = None
    for mode in args.modes:
        dest = args.out / "sampling" / mode
        dest.mkdir(parents=True)
        launch(args, "run", mode, [
            "--raw", "--prompt", "red green blue\n" * 20, "-n", "64",
            "--temp", "0.7", "--top-k", "16", "--top-p", "0.95",
            "--repeat-penalty", "1.04", "--seed", "77",
            "--capture", str(dest),
        ], dest / "run.log")
        ids = (dest / "greedy.ids").read_bytes()
        digest = hashlib.sha256((dest / "decode.f32").read_bytes()).digest()
        result = (ids, digest)
        if baseline is None:
            baseline = result
        if len(ids.splitlines()) != 64 or result != baseline:
            raise RuntimeError(f"{mode}: seeded IDs or decode rows differ")
        if mode != "off" and not re.search(r"/[1-9][0-9]* accepted", (dest / "run.log").read_text()):
            raise RuntimeError(f"{mode}: sampling fixture did not exercise speculation")
        print(f"sampling {mode}: all 64 seeded IDs and 63 logit rows match", flush=True)


def controls(args):
    baseline = {}
    tools = [{"type": "function", "function": {
        "name": "choose_color", "description": "Record the requested color.",
        "parameters": {"type": "object", "properties": {"color": {"type": "string"}},
                       "required": ["color"]},
    }}]
    for mode in args.modes:
        dest = args.out / "controls" / mode
        with server(args, mode, dest) as base:
            for label, path, body in (
                ("stop", "/v1/completions", {
                    "prompt": "red green blue\n" * 10, "temperature": 0, "max_tokens": 48,
                    "stop": [" green blue"],
                }),
                ("required", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "Call choose_color with color red."}],
                    "temperature": 0, "max_tokens": 80, "reasoning_effort": "none",
                    "tool_choice": "required", "tools": tools,
                }),
                ("named", "/v1/messages", {
                    "messages": [{"role": "user", "content": "Record the color red."}],
                    "temperature": 0, "max_tokens": 80,
                    "tool_choice": {"type": "tool", "name": "choose_color"},
                    "tools": [{"name": "choose_color", "description": "Record the requested color.",
                               "input_schema": tools[0]["function"]["parameters"]}],
                }),
            ):
                for stream in (False, True):
                    key = label, stream
                    result = http(base, path, {**body, "stream": stream})
                    if stream:
                        frames = [l[6:] for l in result.splitlines() if l.startswith("data: ")]
                        result = [stable(json.loads(l)) for l in frames if l != "[DONE]"]
                        rendered = json.dumps(result)
                        if label == "stop":
                            choices = [item["choices"][0] for item in result if item.get("choices")]
                            text = "".join(choice.get("text", "") for choice in choices)
                            assert text == "red" and choices[-1]["finish_reason"] == "stop"
                        else:
                            assert "choose_color" in rendered
                    else:
                        result = stable(json.loads(result))
                        if label == "stop":
                            choice = result["choices"][0]
                            assert choice["finish_reason"] == "stop" and choice["text"] == "red"
                        elif label == "required":
                            assert result["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "choose_color"
                        else:
                            assert result["content"][0]["name"] == "choose_color"
                    write_json(dest / f"{label}-{stream}.json", result)
                    if baseline.setdefault(key, result) != result:
                        raise RuntimeError(f"{mode}: {key} response differs from off")
                    print(f"controls {mode} {key}: match", flush=True)


def boundary(args):
    prompt = "red green blue\n" * 1023 + "red green"
    baseline = None
    for mode in ("off", "ngram"):
        dest = args.out / "boundary" / mode
        with server(args, mode, dest, context=4352) as base:
            first = stable(json.loads(http(base, "/v1/completions", {
                "prompt": prompt, "temperature": 0, "max_tokens": 8,
            })))
            assert first["usage"]["prompt_tokens"] == 4094
            second = stable(json.loads(http(base, "/v1/completions", {
                "prompt": "red green blue\n" * 1025, "temperature": 0, "max_tokens": 8,
            })))
            assert second["usage"]["prompt_tokens"] == 4100
        log = (dest / "server.log").read_text()
        assert "4100 prompt tokens (4096 reused)" in log
        if mode == "ngram":
            assert re.search(r"/[1-9][0-9]* accepted", log)
        result = [first, second]
        if baseline is None:
            baseline = result
        assert baseline == result
        write_json(dest / "responses.json", result)
        print(f"boundary {mode}: 4094 -> 4100 tokens, 4096 restored", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    gates = {"golden": golden, "record-agent": record_agent, "parity": parity, "decode": parity,
             "serve": serve, "chat": chat, "streamed": streamed, "sampling": sampling,
             "controls": controls, "boundary": boundary}
    parser.add_argument("gate", choices=gates)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inkling", type=Path, default=ROOT / "target/release/inkling")
    parser.add_argument("--model", type=Path,
                        default=Path.home() / "Downloads" / "Inkling-2-Mini-UD-Q4_K_XL.les.gguf")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES,
                        help="SPEC modes to check; an off baseline is always included")
    parser.add_argument("--off-ids", type=Path,
                        help="parity baseline directory containing <workload>-off.ids")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--static-cache", type=Path,
                       help="also check ngram-cache using this existing static cache")
    cache.add_argument("--build-static-cache", action="store_true",
                       help="build a small cache under --out and check ngram-cache with it")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.inkling = args.inkling.resolve()
    args.model = args.model.resolve()
    args.modes = ("off", *(mode for mode in dict.fromkeys(args.modes) if mode != "off"))
    if (args.static_cache or args.build_static_cache) and "ngram-cache" not in args.modes:
        parser.error("a static cache requires ngram-cache in --modes")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.build_static_cache:
        args.static_cache = args.out / "spec-static.json"
        build_static_cache(args)
    if args.static_cache:
        args.static_cache = args.static_cache.resolve(strict=True)
        args.modes = (*args.modes, STATIC_MODE)
    gates[args.gate](args)


if __name__ == "__main__":
    main()
