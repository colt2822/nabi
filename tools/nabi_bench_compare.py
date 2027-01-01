#!/usr/bin/env python3
r"""Compare streaming NaBi, Ollama and llama.cpp servers with the same greedy chat request.

    python3 tools/nabi_bench_compare.py --mock --out example
    python3 tools/nabi_bench_compare.py --nabi-model qwen3-14b --ollama-model qwen3:14b \
        --llama-url http://127.0.0.1:8080 --llama-model qwen3-14b --gpu 0 --out run

Use --gpu on the inference host. The JSON includes the prompt, never API keys or response text.
"""
import argparse
import csv
import datetime
import hashlib
import http.client
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

PROMPT = "Explain step by step how a refrigerator moves heat from a cold place to a warm one."


@dataclass(frozen=True)
class Target:
    name: str
    url: str
    model: str
    key_env: str

    def request(self, args):
        messages = [{"role": "user", "content": args.prompt}]
        body = dict(model=self.model, messages=messages, stream=True)
        if self.name == "Ollama":
            body.update(think=False, options=dict(temperature=0, seed=args.seed, num_predict=args.max_tokens))
        else:
            body.update(temperature=0, seed=args.seed, max_tokens=args.max_tokens,
                        chat_template_kwargs={"enable_thinking": False}, stream_options={"include_usage": True})
            if self.name == "NaBi":  # every run has the same prompt, and its prefill is part of what is measured
                body["cache_prompt"] = False
        return body


def endpoint(url, ollama=False):
    parts = urllib.parse.urlsplit(url)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
            or parts.query or parts.fragment or parts.port == 0):
        raise ValueError("expected an http(s) base URL without credentials, query or fragment")
    suffix = "/api/chat" if ollama else "/v1/chat/completions"
    url = url.rstrip("/")
    if url.endswith(suffix):
        return url
    return url.removesuffix("/api" if ollama else "/v1") + suffix


def targets(args):
    model = args.nabi_model
    result = [Target("NaBi", endpoint(args.nabi_url), model, "NABI_API_KEY")]
    if args.prokv_url:
        restored = endpoint(args.prokv_url)
        if restored == result[0].url:
            raise ValueError("--prokv-url must point to a separate restore server")
        result.append(Target("NaBi PRO-KV", restored, model, "NABI_PROKV_API_KEY"))
    if args.ollama_url or args.ollama_model or args.mock or args.only == "ollama":
        result.append(Target("Ollama", endpoint(args.ollama_url or "http://127.0.0.1:11434", True),
                             args.ollama_model or model, "OLLAMA_API_KEY"))
    if args.llama_url or args.llama_model or args.mock or args.only == "llama.cpp":
        result.append(Target("llama.cpp", endpoint(args.llama_url or "http://127.0.0.1:8080"),
                             args.llama_model or model, "LLAMA_CPP_API_KEY"))
    return [s for s in result if args.only is None or s.name.lower() == args.only]


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def median(values):
    usable = [v for v in values if v is not None]
    return statistics.median(usable) if usable else None


def read_stream(lines, ollama, start, clock=time.monotonic):
    """Time only nonempty text/reasoning. Chunk counts are not token counts."""
    first = last = tokens = predicted = prompt_tokens = cached = reason = model = None
    digest = hashlib.sha256()
    for raw in lines:
        now = clock()
        line = raw.decode("utf-8").strip()
        if not line or line.startswith(":"):
            continue
        if not ollama:
            if not line.startswith("data:"):
                continue
            line = line[5:].strip()
            if line == "[DONE]":
                break
        event = json.loads(line)
        if "error" in event:
            raise ValueError("server reported an error in the stream")
        model = event.get("model") or model
        if ollama:
            delta = event.get("message", {})
            reason = event.get("done_reason") or reason
            tokens = event.get("eval_count", tokens)
            prompt_tokens = event.get("prompt_eval_count", prompt_tokens)
        else:
            choice = (event.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            reason = choice.get("finish_reason") or reason
            usage = event.get("usage") or {}
            timings = event.get("timings") or {}
            tokens = usage.get("completion_tokens", tokens)
            predicted = timings.get("predicted_n", predicted)
            prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", cached)
        for key in ("thinking", "reasoning_content", "reasoning", "content"):
            text = delta.get(key)
            if text:
                if first is None:
                    first = now
                last = now
                digest.update(text.encode("utf-8"))
        if ollama and event.get("done") is True:
            break
    else:
        raise ValueError("truncated stream (missing done=true or [DONE])")
    if first is None:
        raise ValueError("no generated text received")
    if tokens is None:  # llama.cpp may send cumulative timings instead of usage
        tokens = predicted
    if type(tokens) is not int or tokens < 1:
        raise ValueError("missing or invalid completion token count (enable streaming usage)")
    for count in (prompt_tokens, cached):
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("invalid prompt or cached token count")
    seconds = last - first
    return dict(model=model, prompt_tokens=prompt_tokens, cached_tokens=cached, completion_tokens=tokens,
                finish_reason=reason, output_sha256=digest.hexdigest(), ttft_ms=(first - start) * 1000,
                decode_ms=seconds * 1000, elapsed_ms=(now - start) * 1000,
                tok_s=(tokens - 1) / seconds if tokens > 1 and seconds > 0 else None)


def smi_value(text):
    try:
        x = float(text)
    except ValueError:
        return None
    return x if math.isfinite(x) and x >= 0 else None


class GpuMeter:
    """One physical GPU. Timestamp each query at completion and retain only in-request samples."""
    def __init__(self, gpu, interval):
        self.gpu, self.interval = gpu, interval
        self.samples, self.device, self.error = [], None, None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def poll(self):
        command = ["nvidia-smi", f"--id={self.gpu}", "--query-gpu=index,uuid,name,driver_version,memory.used,power.draw",
                   "--format=csv,noheader,nounits"]
        while not self.done.is_set():
            try:
                output = subprocess.run(command, timeout=3, check=True, capture_output=True, text=True)
            except (OSError, subprocess.SubprocessError) as exc:
                self.error = f"nvidia-smi unavailable ({type(exc).__name__})"
                return
            at = time.monotonic()
            for row in csv.reader(output.stdout.splitlines(), skipinitialspace=True):
                if len(row) != 6:
                    continue
                index, uuid, name, driver, memory, watts = (x.strip() for x in row)
                if self.gpu not in (index, uuid):
                    continue
                self.device = dict(index=index, uuid=uuid, name=name, driver=driver)
                self.samples.append((at, smi_value(memory), smi_value(watts)))
            self.done.wait(self.interval)

    def __enter__(self):
        if self.gpu is not None:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        if self.gpu is not None:
            self.thread.join()

    def report(self, run, start):
        samples = [dict(ms=(at - start) * 1000, vram_mib=mem, watts=w) for at, mem, w in self.samples
                   if 0 <= (at - start) * 1000 <= run["elapsed_ms"]]
        first = run["ttft_ms"]
        watts = [s["watts"] for s in samples if s["watts"] and first <= s["ms"] <= first + run["decode_ms"]]
        mean = statistics.fmean(watts) if watts else None
        run.update(gpu=self.device, samples=samples, power_samples=len(watts), watts=mean,
                   vram_mib=max((s["vram_mib"] for s in samples if s["vram_mib"] is not None), default=None),
                   tok_s_per_w=run["tok_s"] / mean if mean and run["tok_s"] else None)
        if self.gpu is not None and not watts:
            run["power_note"] = self.error or "No valid power sample during decode"


def measure(target, args, warmup=False):
    url = urllib.parse.urlsplit(target.url)
    connect = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = connect(url.hostname, url.port, timeout=args.timeout)
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(target.key_env)
    if key:
        if not key.isascii() or not key.isprintable():
            raise ValueError(f"invalid bearer token in {target.key_env}")
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps(target.request(args)).encode()
    try:
        with GpuMeter(None if warmup else args.gpu, args.sample_ms / 1000) as meter:
            start = time.monotonic()
            conn.request("POST", url.path, body, headers)
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                run = read_stream(response, target.name == "Ollama", start)
        meter.report(run, start)
        return run
    except (http.client.HTTPException, OSError, ValueError, AttributeError, TypeError, LookupError) as exc:
        raise ValueError(f"{target.name} request failed: {exc}") from exc
    finally:
        conn.close()


def fixture(target, args):
    """Identical artificial timings on all backends. No network, clocks or GPU commands."""
    n = min(args.max_tokens, 8)
    ollama = target.name == "Ollama"
    lines = []
    for i in range(n):
        delta = {"content": str(i)}
        obj = {"message": delta, "done": False} if ollama else {"choices": [{"delta": delta}]}
        lines.append((("" if ollama else "data: ") + json.dumps(obj)).encode())
    if ollama:
        lines.append(json.dumps(dict(done=True, eval_count=n, prompt_eval_count=10, done_reason="stop")).encode())
    else:
        usage = dict(completion_tokens=n, prompt_tokens=10, prompt_tokens_details={"cached_tokens": 0})
        lines.extend([b'data: {"choices":[{"finish_reason":"stop"}]}',
                      b"data: " + json.dumps({"usage": usage}).encode(), b"data: [DONE]"])
    stamps = iter((i + 1) / 100 for i in range(len(lines)))
    run = read_stream(lines, ollama, 0, stamps.__next__)
    GpuMeter(None, 0).report(run, 0)
    return run


def prokv_receipt(path):
    """Read the CPU long-context and CUDA PRO-KV benchmark formats, never ordinary Q4 rows."""
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list) or data.get("accepted") is False:
        raise ValueError(f"{path}: expected a successful PRO-KV benchmark with rows")
    rows = []
    for row in data["rows"]:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: invalid PRO-KV row")
        if row.get("kv") == "q4-pro":
            quant, cold = row["kv"], row.get("prefill_s")
        elif row.get("quant") in ("q4", "q8") and "cold_median_s" in row:
            quant, cold = row["quant"], row["cold_median_s"]
        else:
            continue
        n = row.get("tokens")
        if row.get("bit_exact") is not True or type(n) is not int or n <= 0 or not positive(cold):
            raise ValueError(f"{path}: expected bit-exact restore, token count and positive prefill time")
        result = dict(quant=quant, tokens=n, prefill_s=cold, model_sha256=row.get("model_sha256", data.get("model_sha256")))
        for kind in ("first", "disk", "ram"):
            times = row.get(kind + "_s")
            if times is None:
                continue
            times = times if isinstance(times, list) else [times]
            if not times or not all(positive(x) for x in times):
                raise ValueError(f"{path}: invalid {kind} restore time")
            seconds = statistics.median(times)
            result[kind + "_s"] = seconds
            result[kind + "_speedup"] = cold / seconds
        if "disk_s" not in result and "ram_s" not in result:
            raise ValueError(f"{path}: no disk or RAM restore times")
        rows.append(result)
    if not rows:
        raise ValueError(f"{path}: no PRO-KV timings")
    gpu = data.get("gpu")
    hardware = gpu.get("name") if isinstance(gpu, dict) else gpu
    return dict(filename=path.name, sha256=hashlib.sha256(raw).hexdigest(), model=data.get("model"),
                hardware=hardware or data.get("cpu"), rows=rows)


def summarize(runs):
    keys = ("prompt_tokens", "cached_tokens", "completion_tokens", "tok_s", "ttft_ms", "watts", "tok_s_per_w")
    summary = {key: median(r[key] for r in runs) for key in keys}
    summary["vram_mib"] = max((r["vram_mib"] for r in runs if r["vram_mib"] is not None), default=None)
    summary["power_samples"] = sum(r["power_samples"] for r in runs)
    return summary


def prokv_ttft(baseline, restored):
    """An explicit restore endpoint is required. A repeated prompt alone proves nothing."""
    for cold, hit in zip(baseline["runs"], restored["runs"], strict=True):
        n = cold["prompt_tokens"]
        if (type(n) is not int or n != hit["prompt_tokens"] or cold["cached_tokens"] != 0 or not cold["model"]
                or type(hit["cached_tokens"]) is not int or not 0 < hit["cached_tokens"] <= n
                or cold["model"] != hit["model"] or cold["output_sha256"] != hit["output_sha256"]):
            raise ValueError("PRO-KV requires the same model, prompt length and reply, zero cached tokens on NaBi "
                             "and a reported cache hit on the declared PRO-KV server")
    if not positive(restored["summary"]["ttft_ms"]):
        raise ValueError("cannot compute PRO-KV speedup with zero TTFT")
    return baseline["summary"]["ttft_ms"] / restored["summary"]["ttft_ms"]


def compare(args):
    servers = targets(args)
    results = [dict(name=s.name, url=None if args.mock else s.url, request=s.request(args), runs=[]) for s in servers]
    if not args.mock:
        for _ in range(args.warmup):
            for server in servers:
                measure(server, args, warmup=True)
    # Rotate which backend runs first to spread order effects across repeated trials.
    order = []
    for i in range(args.runs):
        row = []
        for j in range(len(servers)):
            k = (i + j) % len(servers)
            server = servers[k]
            row.append(server.name)
            results[k]["runs"].append(fixture(server, args) if args.mock else measure(server, args))
        order.append(row)
    for result in results:
        result["summary"] = summarize(result["runs"])
    speedup = prokv_ttft(*results[:2]) if args.prokv_url else None
    created = None if args.mock else datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    return dict(schema_version=1, mock=args.mock, created_utc=created,
                client_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                prompt_sha256=hashlib.sha256(args.prompt.encode()).hexdigest(), max_tokens=args.max_tokens,
                temperature=0, seed=args.seed, warmup=0 if args.mock else args.warmup, runs=args.runs, order=order,
                gpu=args.gpu, sample_ms=args.sample_ms, results=results, prokv_ttft_speedup=speedup)


def merge(paths):
    """Compare isolated server runs when only one set of weights fits on the board."""
    settings = ("client_sha256", "prompt_sha256", "max_tokens", "temperature", "seed", "warmup", "runs",
                "gpu", "sample_ms")
    order = ("NaBi", "Ollama", "llama.cpp")
    common, results, devices = {}, {}, set()
    for path in paths:
        raw = path.read_bytes()
        try:
            data = json.loads(raw)
            if (data["schema_version"] != 1 or data["mock"] or len(data["results"]) != 1
                    or data["prokv"] or data["prokv_ttft_speedup"] is not None):
                raise ValueError("expected one live server per input, without attached PRO-KV results")
            item = data["results"][0]
            name = item["name"]
            if name not in order or name in results:
                raise ValueError("expected different servers")
            current = {k: data[k] for k in settings}
            if common:
                for key in settings:
                    if common[key] != current[key]:
                        raise ValueError(f"mismatched {key}")
            common = current
            prompt = item["request"]["messages"][0]["content"]
            if hashlib.sha256(prompt.encode()).hexdigest() != data["prompt_sha256"] or len(item["runs"]) != data["runs"]:
                raise ValueError("prompt or run count does not match the receipt")
            devices.update(r["gpu"]["uuid"] for r in item["runs"] if r["gpu"])
            if len(devices) > 1:
                raise ValueError("different physical GPUs")
            item["summary"] = summarize(item["runs"])
            item["source"] = dict(sha256=hashlib.sha256(raw).hexdigest(), created_utc=data["created_utc"])
            results[name] = item
        except (KeyError, AttributeError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"{path}: invalid comparison input ({exc})") from exc
    if "NaBi" not in results or len(results) < 2:
        raise ValueError("--merge needs a NaBi receipt and at least one peer")
    return dict(**common, schema_version=1, mock=False, created_utc=None, order=None,
                results=[results[k] for k in order if k in results], prokv_ttft_speedup=None)


def cell(text):
    return " ".join(str(text).split()).replace("|", r"\|").replace("<", "&lt;").replace(">", "&gt;")


def fmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def markdown(report):
    lines = ["# NaBi benchmark comparison", ""]
    if report["mock"]:
        lines += ["**MOCK** · Synthetic streams and timings. No server, GPU or model was measured.", ""]
    elif report["order"] is None:
        lines += ["**Separate server runs** · Source file hashes and timestamps are in the JSON receipt.", ""]
    else:
        lines += [f"Recorded {report['created_utc']}", ""]
    lines += [f"Greedy chat · seed {report['seed']} · max tokens {report['max_tokens']} · "
              f"warmups per server {report['warmup']} · measured runs per server {report['runs']}",
              "", f"Prompt SHA-256 `{report['prompt_sha256']}`", "",
              "| Server | Model | Prompt / cached / output tokens | tok/s | TTFT (ms) | Peak VRAM (MiB) | Watts | tok/s/W | Power samples |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for result in report["results"]:
        s = result["summary"]
        counts = " / ".join("—" if s[k] is None else f"{s[k]:g}" for k in
                            ("prompt_tokens", "cached_tokens", "completion_tokens"))
        lines.append(f"| {result['name']} | {cell(result['request']['model'])} | {counts} | {fmt(s['tok_s'])} | "
                     f"{fmt(s['ttft_ms'])} | {fmt(s['vram_mib'], 0)} | {fmt(s['watts'])} | "
                     f"{fmt(s['tok_s_per_w'], 4)} | {s['power_samples']} |")
    runs = [run for result in report["results"] for run in result["runs"]]
    if len({r["prompt_tokens"] for r in runs}) > 1 or any(r["cached_tokens"] for r in runs):
        lines += ["", "**Check prompt lengths and cache reuse before comparing TTFT.** "
                  "Tokenizers, chat templates and cache policies can differ across servers."]
    lines += ["", "TTFT ends at the first text or reasoning chunk. Decode uses (completion tokens − 1) "
              "divided by seconds from the first to last such chunk. Rates need at least two chunks.",
              "", "Values are medians across measured runs except peak VRAM and total sample count. "
              "Watts are averaged during each decode. Efficiency uses that run’s power. "
              "A dash means unavailable."]
    if report["gpu"] is not None:
        device = next((f" ({cell(r['gpu']['name'])})" for r in runs if r["gpu"]), "")
        lines += ["", f"Local `nvidia-smi` GPU {cell(report['gpu'])}{device}, {report['sample_ms']} ms between queries. "
                  "VRAM and power cover the entire board, including other processes."]
        for note in sorted({r["power_note"] for r in runs if "power_note" in r}):
            lines.append(f"- {note}.")
    lines += ["", "## PRO-KV speedup", ""]
    if report["prokv_ttft_speedup"] is not None:
        lines += [f"Median client TTFT speedup **{fmt(report['prokv_ttft_speedup'])}×** for the declared "
                  "PRO-KV server versus uncached NaBi. Both servers reported their cached token counts.", ""]
    if not report["prokv"] and report["prokv_ttft_speedup"] is None:
        lines += ["Unavailable. No dedicated restore endpoint or PRO-KV timing file was supplied.", ""]
    for source in report["prokv"]:
        lines += [f"Separate measurements from {cell(source['filename'])} · {cell(source['model'])} · "
                  f"{cell(source['hardware'])}", "", f"Source SHA-256 `{source['sha256']}`", "",
                  "Each factor divides cold prefill time by the corresponding bit-exact restore time. "
                  "These timings exclude model open and are separate from HTTP TTFT.", "",
                  "| KV | Tokens | Prefill (s) | First restore (×) | Disk (×) | RAM (×) |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in source["rows"]:
            lines.append(f"| {row['quant']} | {row['tokens']} | {fmt(row['prefill_s'], 3)} | "
                         f"{fmt(row.get('first_speedup'))} | {fmt(row.get('disk_speedup'))} | "
                         f"{fmt(row.get('ram_speedup'))} |")
        lines.append("")
    return "\n".join(lines)



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nabi-url", default="http://127.0.0.1:8081", help="NaBi base URL (default %(default)s)")
    parser.add_argument("--nabi-model", default="qwen3-14b")
    parser.add_argument("--ollama-url", help="add Ollama /api/chat at this base URL")
    parser.add_argument("--ollama-model", help="Ollama tag (enables Ollama on port 11434 if no URL)")
    parser.add_argument("--llama-url", "--llama-cpp-url", help="add llama.cpp /v1/chat/completions at this base URL")
    parser.add_argument("--llama-model", "--llama-cpp-model", help="llama.cpp alias (enables port 8080 if no URL)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prokv-url", help="dedicated NaBi server restoring a matching PRO-KV prefix")
    mode.add_argument("--only", choices=("nabi", "ollama", "llama.cpp"), help="measure a single server")
    mode.add_argument("--merge", nargs="+", type=Path, metavar="JSON", help="combine matching --only receipts offline")
    mode.add_argument("--mock", action="store_true", help="deterministic offline streams for all three servers")
    parser.add_argument("--prokv-json", action="append", default=[], type=Path, metavar="FILE",
                        help="include a separate PRO-KV long-context or CUDA timing receipt (repeatable)")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--prompt", default=PROMPT)
    prompt.add_argument("--prompt-file", type=Path, help="UTF-8 text, included in the JSON receipt")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", "--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1, help="unmeasured requests per server")
    parser.add_argument("--timeout", type=float, default=300, help="HTTP socket timeout in seconds")
    parser.add_argument("--gpu", help="local physical nvidia-smi index or full UUID for all servers (default off)")
    parser.add_argument("--sample-ms", type=int, default=100, help="wait between nvidia-smi queries")
    parser.add_argument("--out", "--out-prefix", default="nabi-bench-compare", help="output file stem, without .json or .md")
    parser.add_argument("--json", type=Path, help="override JSON path")
    parser.add_argument("--markdown", "--md", type=Path, help="override Markdown path")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.warmup < 0 or args.max_tokens < 1 or args.sample_ms < 1 or not positive(args.timeout):
        parser.error("runs, max-tokens, sample-ms and timeout must be positive, warmup nonnegative")
    if not 0 <= args.seed < 2**31:
        parser.error("seed must be in [0, 2147483647]")
    if args.gpu is not None and not re.fullmatch(r"[0-9]+|GPU-[a-fA-F0-9-]+", args.gpu):
        parser.error("--gpu must be a physical index or GPU UUID")
    if args.mock and args.gpu is not None:
        parser.error("--mock is offline and cannot use --gpu")
    if args.merge and (args.gpu is not None or args.prompt_file):
        parser.error("--merge reads the measurement settings from the supplied JSON files")
    json_path = args.json or Path(args.out + ".json")
    md_path = args.markdown or Path(args.out + ".md")
    inputs = {p.resolve() for p in [*args.prokv_json, *(args.merge or []), args.prompt_file] if p}
    outputs = {json_path.resolve(), md_path.resolve()}
    if len(outputs) != 2 or inputs & outputs:
        parser.error("use distinct paths for inputs, JSON and Markdown")
    try:
        if args.prompt_file:
            args.prompt = args.prompt_file.read_text(encoding="utf-8")
        if not args.prompt.strip():
            parser.error("prompt must not be empty")
        imports = [prokv_receipt(path) for path in args.prokv_json]
        report = merge(args.merge) if args.merge else compare(args)
        report["prokv"] = imports
        data = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        for path, content in ((json_path, data), (md_path, markdown(report))):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
