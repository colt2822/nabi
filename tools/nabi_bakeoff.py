#!/usr/bin/env python3
"""Run Qwen4 serially on one GPU, with identical token IDs across all packs.

    python3 tools/nabi_bakeoff.py --mock --out /tmp/smoke
    python3 tools/nabi_bakeoff.py --root /workspace/q4 --prepare-data --dry-run
    python3 tools/nabi_bakeoff.py --root /workspace/q4 --gpu 0 --out /workspace/result

See docs/BAKEOFF.md for pinned downloads, the engine builds and isolated HumanEval grading.
"""
import argparse
import csv
import datetime
import importlib.metadata
import json
import os
import platform
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
from array import array
from dataclasses import dataclass
from pathlib import Path

import nabi_bakeoff_data as data
import nabi_humaneval as he
from nabi_bakeoff_engines import ADAPTERS, EOS
from nabi_bench_compare import GpuMeter
from nabi_ux import QWEN4_BIN, detect_cpu

WORKER = Path(__file__).with_name("nabi_bakeoff_engines.py")
LADDER = (4096, 65536, 262144, 524288)
SCHEMA = "nabi-bakeoff-v1"


def context(value):
    m = re.fullmatch(r"(\d+)([Kk]?)", value)
    n = int(m[1]) * (1024 if m[2] else 1) if m else 0
    if n < 4096 or n > 524288 or n % 1024:
        raise argparse.ArgumentTypeError("use a multiple of 1024 from 4K to 512K")
    return n


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("bakeoff-data"), help="directory for the corpus, tasks and packs")
    p.add_argument("--out", type=Path, default=Path("bakeoff"), help="prefix for .json and .md")
    p.add_argument("--manifest", type=Path, default=data.MODELS, help="pack list and required SHA-256 pins")
    p.add_argument("--only", choices=ADAPTERS, help="run just this engine")
    p.add_argument("--prepare-data", action="store_true", help="download and tokenize pinned public inputs (~20 MB)")
    p.add_argument("--fetch-models", action="store_true", help="download selected packs (all four total ~112 GB)")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="offline fixture, no packages, GPU, timings or scores")
    mode.add_argument("--dry-run", action="store_true", help="build real prompts and receipts without weights or a GPU")
    mode.add_argument("--grade", type=Path, metavar="JSON", help="grade a generation receipt offline, requires --allow-code")
    p.add_argument("--gpu", help="physical index or GPU UUID, defaults to first visible GPU")
    p.add_argument("--nabi-engine", type=Path, default=QWEN4_BIN)
    p.add_argument("--llama-server", default="llama-server", help="path to a CUDA build or name on PATH")
    p.add_argument("--suite", choices=("all", "ladder", "humaneval"), default="all")
    p.add_argument("--contexts", type=context, nargs="+", default=LADDER, help="total windows (default 4K 64K 256K 512K)")
    p.add_argument("--tokens", type=int, default=512, help="tokens reserved for output on every speed rung")
    p.add_argument("--runs", type=int, help="speed repetitions (default 3 through 64K and 1 above)")
    p.add_argument("--no-warmup", action="store_true", help="omit the untimed 128 + 16 token warmup")
    p.add_argument("--no-hybrid", action="store_true", help="omit the separate NaBi hybrid speed rows")
    p.add_argument("--split-on-oom", action="store_true", help="time llama.cpp auto-fit separately after a GPU OOM")
    p.add_argument("--needles", action="store_true", help="also check three codes at the largest selected window")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=int, default=3600, help="seconds per pack and context including model load")
    p.add_argument("--ids", type=Path, help="alternative little-endian uint32 Qwen4 token stream")
    p.add_argument("--tokenizer", type=Path, help="path to the pinned tokenizer.json")
    p.add_argument("--humaneval", type=Path, help="OpenAI HumanEval.jsonl[.gz]")
    p.add_argument("--he-limit", type=int, default=164, help="use the first N HumanEval tasks for a smoke test")
    p.add_argument("--allow-code", action="store_true", help="execute answers in bubblewrap on a disposable Linux host")
    a = p.parse_args(argv)
    if sys.byteorder != "little" or array("I").itemsize != 4:
        p.error("the runner requires little-endian uint32")
    if list(a.contexts) != sorted(set(a.contexts)) or not 2 <= a.tokens <= min(a.contexts) - 256:
        p.error("use increasing, unique contexts and at least 2 output tokens, leaving 256 prompt tokens")
    if not 1 <= a.he_limit <= 164 or a.timeout <= 0 or (a.runs is not None and a.runs < 1) or not 0 <= a.seed < 2**31:
        p.error("check --he-limit (1..164), --timeout, --runs and --seed (0..2147483647)")
    if a.mock and (a.prepare_data or a.fetch_models or a.ids or a.tokenizer or a.humaneval):
        p.error("--mock only uses its built-in fixtures")
    if a.allow_code and (a.mock or a.dry_run or a.suite == "ladder"):
        p.error("--allow-code needs real HumanEval answers")
    if a.grade and (not a.allow_code or a.fetch_models):
        p.error("offline --grade requires --allow-code and no model download")
    if a.grade and a.grade.resolve() in (Path(str(a.out) + ext).resolve() for ext in (".json", ".md")):
        p.error("use --out with a new name to preserve the generation receipt")
    if a.dry_run and a.fetch_models:
        p.error("--dry-run does not fetch weights")
    if a.needles and a.suite == "humaneval":
        p.error("--needles needs a context ladder")
    a.root = a.root.absolute()
    a.humaneval = a.humaneval or a.root / "HumanEval.jsonl.gz"
    a.tokenizer = a.tokenizer or a.root / "tokenizer.json"
    return a


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def software():
    versions = {p: version(p) for p in ("numpy", "tokenizers", "pyarrow", "exllamav3", "torch")}
    versions["python"] = platform.python_version()
    if versions["exllamav3"]:
        # A VCS install records the resolved commit. Do not copy URLs or local paths.
        origin = importlib.metadata.distribution("exllamav3").read_text("direct_url.json")
        if origin:
            versions["exllamav3_commit"] = json.loads(origin).get("vcs_info", {}).get("commit_id")
    return versions


def revision():
    try:
        return subprocess.check_output(["git", "-C", str(WORKER.parent), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def device(gpu):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpu = gpu or (visible.split(",")[0] if visible is not None else "0")
    if not re.fullmatch(r"\d+|GPU-[0-9a-fA-F-]+", gpu):
        raise ValueError("specify a visible NVIDIA GPU by physical index or UUID")
    fields = ("index", "uuid", "name", "driver_version", "memory.total", "clocks.max.sm", "power.limit")
    command = ["nvidia-smi", "--id=" + gpu, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]
    try:
        output = subprocess.check_output(command, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as e:
        raise ValueError("live runs require an NVIDIA GPU visible to nvidia-smi. Check --gpu or use --dry-run.") from e
    row, = csv.reader(output.splitlines(), skipinitialspace=True)
    card = dict(zip(fields, row, strict=True))
    if visible is not None and not any(v == card["index"] or v.startswith("GPU-") and card["uuid"].startswith(v)
                                       for v in visible.split(",")):
        raise ValueError("selected GPU is outside CUDA_VISIBLE_DEVICES")
    return card


@dataclass
class Workload:
    suite: str
    ctx: int
    prompts: list
    tokens: int
    repeats: int = 1
    tasks: list | None = None
    needles: dict | None = None

    def describe(self):
        rows = []
        for i, ids in enumerate(self.prompts):
            p = dict(prompt_tokens=len(ids), prompt_sha256=data.sha(array("I", ids).tobytes()))
            if self.tasks:
                p["task_id"] = self.tasks[i]["task_id"]
            rows.append(p)
        return dict(suite=self.suite, context=self.ctx, max_tokens=self.tokens, repeats=self.repeats, prompts=rows)


def workloads(a, report):
    tok = None
    inputs = report["inputs"]
    if not a.mock:
        paths = []
        if a.suite != "ladder" or a.needles:
            paths.append(a.tokenizer)
        if a.suite != "ladder":
            paths.append(a.humaneval)
        if a.suite != "humaneval":
            paths.append(a.ids or a.root / "wikitext.u32")
        for path in paths:
            if not path.is_file():
                raise ValueError(f"missing input {path}. Check --root or use --prepare-data for pinned inputs.")
    if not a.mock and (a.suite != "ladder" or a.needles):
        from tokenizers import Tokenizer
        inputs["tokenizer_sha256"] = data.digest(a.tokenizer, data.TOKENIZER)
        tok = Tokenizer.from_file(str(a.tokenizer))
        tok.no_padding()
        tok.no_truncation()
    cases = []
    if a.suite != "humaneval":
        n = max(a.contexts) - a.tokens
        if a.mock:
            rng = random.Random(a.seed)
            stream = array("I", (rng.randrange(100000) for _ in range(n)))
        else:
            inputs["corpus"] = "custom" if a.ids else "WikiText-2 raw train"
            inputs["ids_sha256"], stream = data.load_ids(a.ids or a.root / "wikitext.u32", n,
                                                         None if a.ids else data.WIKI_IDS)
        for ctx in a.contexts:
            ids = stream[:ctx - a.tokens].tolist()
            cases.append(Workload("ladder", ctx, [ids], a.tokens, a.runs or (3 if ctx <= 65536 else 1)))
        if a.needles:
            if a.mock:
                ids, codes, positions = stream.tolist(), {}, {}
            else:
                import numpy as np
                from qwen4_run import needle_prompt
                ids, codes, positions = needle_prompt(tok, np.asarray(stream), n, [0.1, 0.5, 0.9], a.seed)
            inputs["needle_positions"] = positions
            inputs["needle_codes"] = codes
            cases.append(Workload("needles", max(a.contexts), [ids], a.tokens, needles=codes))
    if a.suite != "ladder":
        if a.mock:
            tasks = [dict(task_id=f"fixture/{i}") for i in range(min(2, a.he_limit))]
            prompts = [[101, i, 102] for i in range(len(tasks))]
        else:
            tasks, prompts = data.humaneval_prompts(tok, a.humaneval, a.he_limit)
            inputs["humaneval_sha256"] = he.DATASET
        cases.append(Workload("humaneval", he.CONTEXT, prompts, he.LIMIT, tasks=tasks))
    return tok, cases


def lanes(a, models, report):
    out = []
    for m in models:
        engine = m["engine"]
        lane = dict(id=m["id"], engine=engine, kv=m["kv"], mode="plain")
        if report["mode"] == "live":
            print(f"Checking {m['id']}...", file=sys.stderr, flush=True)
            data.verify_pack(a.root, m)
            folder = a.root / m["directory"]
            lane["weights"] = str(folder / m.get("weights", ""))
            if engine == "nabi":
                lane.update(binary=str(a.nabi_engine.absolute()), ngram=str(folder / m["ngram"]))
            if engine == "llama.cpp":
                exe = shutil.which(a.llama_server)
                if not exe:
                    raise ValueError("llama-server not found, use --llama-server")
                lane["binary"] = str(Path(exe).absolute())
            if "binary" in lane:
                report["binaries"][engine] = data.digest(Path(lane["binary"]))
        out.append(lane)
        if engine == "nabi" and not a.no_hybrid:
            out.append(dict(lane, mode="hybrid"))
    return out


def worker_status(log):
    oom = re.search(r"out of memory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|failed to allocate|"
                    r"torch\.OutOfMemoryError|std::bad_alloc", log, re.I)
    if oom:
        return "oom", "memory allocation failed"
    last = next((s.strip() for s in reversed(log.splitlines()) if s.strip()), "worker exited")
    return "error", last[:300]


def telemetry(meter, sample):
    """Apply the streaming client's board sampler to the worker's monotonic timestamps."""
    start, end = sample.pop("begin"), sample.pop("end")
    elapsed = (end - start) * 1000
    decode = sample["decode_s"]
    run = dict(elapsed_ms=elapsed, decode_ms=decode * 1000, ttft_ms=elapsed - decode * 1000,
               tok_s=(sample["tokens"] - 1) / decode if decode else None)
    meter.report(run, start)
    sample.update(elapsed_ms=elapsed, board_samples=len(run["samples"]), power_samples=run["power_samples"],
                  watts=run["watts"], vram_mib=run["vram_mib"], tok_s_per_w=run["tok_s_per_w"])
    if "power_note" in run:
        sample["power_note"] = run["power_note"]


def measure(lane, case, a, uuid):
    """One process group per cell. A CUDA failure cannot poison the next pack or rung."""
    job = dict(lane=lane, ctx=case.ctx, prompts=case.prompts, tokens=case.tokens, fixed=case.suite == "ladder",
               repeats=case.repeats, seed=a.seed, warmup=not a.no_warmup)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    with tempfile.TemporaryDirectory(prefix="nabi-bakeoff-") as tmp, tempfile.TemporaryFile() as log:
        args, output = Path(tmp) / "job.json", Path(tmp) / "output.json"
        args.write_text(json.dumps(job))
        with GpuMeter(uuid, 0.1) as meter:
            proc = subprocess.Popen([sys.executable, "-B", WORKER, args, output], start_new_session=True,
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            try:
                proc.wait(a.timeout)
            except subprocess.TimeoutExpired:
                return dict(status="timeout", error=f"exceeded {a.timeout}s")
            finally:
                # Also clean up a llama-server or NaBi child orphaned by a crashed worker.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        if proc.returncode:
            log.seek(max(0, log.tell() - 65536))
            status, error = worker_status(log.read().decode(errors="replace"))
            return dict(status=status, error=error, returncode=proc.returncode)
        result = json.loads(output.read_text())
    if meter.device and meter.device["uuid"] != uuid:
        raise ValueError("GPU UUID changed during the run")
    for r in result["samples"]:
        telemetry(meter, r)
    result["status"] = "ok"
    return result


def score(row, tasks):
    if not tasks or len(row["samples"]) != len(tasks) or row["total"] != len(tasks):
        raise ValueError("incomplete HumanEval answers")
    for r, task in zip(row["samples"], tasks, strict=True):
        if (r["task_id"] != task["task_id"] or not isinstance(r["answer"], str)
                or data.sha(r["answer"].encode()) != r["answer_sha256"]):
            raise ValueError("HumanEval answer digest or task order mismatch")
    for r, task in zip(row["samples"], tasks, strict=True):
        r["verdict"] = he.grade(task, r["answer"])
    passed = sum(r["verdict"] == "pass" for r in row["samples"])
    row.update(passed=passed, pass_at_1=passed / len(tasks))


def summarize(row, case, prompts, tok):
    samples = row["samples"]
    if len(samples) != case.repeats * len(prompts):
        raise ValueError("missing benchmark samples")
    for i, r in enumerate(samples):
        ids = r.pop("ids")
        r.update(prompts[i // case.repeats])
        r["output_sha256"] = data.sha(array("I", ids).tobytes())
        if case.suite == "ladder":
            r["prefill_tok_s"] = r["prompt_tokens"] / r["prefill_s"]
            r["decode_tok_s"] = (r["tokens"] - 1) / r["decode_s"]
            r["distinct_8grams"] = (len(set(zip(*(ids[k:] for k in range(8)), strict=False))) / (len(ids) - 7)
                                    if len(ids) >= 8 else None)
        else:
            text = tok.decode(ids, skip_special_tokens=True)
            r.update(answer=text, answer_sha256=data.sha(text.encode()),
                     stopped=ids[-1] in EOS or r.get("stop") == "eos")
    row["peak_mib"] = max((s["vram_mib"] for s in samples if s["vram_mib"] is not None), default=None)
    if case.suite == "humaneval":
        row.update(total=len(samples), truncated=sum(not r["stopped"] for r in samples))
    elif case.suite == "needles":
        from qwen4_run import recalled
        row["recalled"] = recalled(samples[0]["answer"], case.needles)
    else:
        for key in ("prefill_tok_s", "decode_tok_s", "watts"):
            vals = [s[key] for s in samples if s[key] is not None]
            row[key] = statistics.median(vals) if vals else None


def run_cell(a, report, lane, case, inputs, tok):
    row = dict(pack=lane["id"], engine=lane["engine"], mode=lane["mode"], kv=lane["kv"], suite=case.suite,
               context=case.ctx, repeats=case.repeats)
    if case.suite != "humaneval":
        row.update(inputs[0])
    else:
        row.update(total=len(inputs))
    if a.dry_run or a.mock:
        row.update(status="mock" if a.mock else "planned", samples=inputs)
        return row
    print(f"{row['pack']} {row['mode']} {case.suite} {case.ctx // 1024}K", file=sys.stderr, flush=True)
    row["started_utc"] = utc()
    row.update(measure(lane, case, a, report["gpu"]["uuid"]))
    if row["status"] == "ok":
        summarize(row, case, inputs, tok)
        if case.suite == "ladder" and lane["mode"] == "hybrid":
            plain = next(r for r in report["rows"] if r["pack"] == lane["id"] and r["mode"] == "plain"
                         and r["context"] == case.ctx and r["suite"] == case.suite)
            if plain["status"] == "ok":
                row["matches_plain"] = [s["output_sha256"] for s in plain["samples"]] == [
                    s["output_sha256"] for s in row["samples"]]
    return row


def markdown(report):
    def fmt(value):
        return "—" if value is None else f"{value:,.1f}"

    def clean(value):
        return " ".join(str(value).split()).replace("|", r"\|")

    def status(row):
        if row["status"] == "oom":
            return "OOM"
        return "token mismatch" if row.get("matches_plain") is False else row["status"]

    mode = {"mock": "OFFLINE MOCK · no measurements", "plan": "DRY RUN · no measurements", "live": "Single GPU"}
    lines = ["# Qwen4-35B-A3B bake-off", "", f"**{mode[report['mode']]} · {report['status']}**", ""]
    card = report.get("gpu")
    if card:
        lines += [f"{card['name']} ({card['memory.total']} MiB), driver {card['driver_version']}, "
                  f"{report['host']['ram_total_gb']} GB host RAM. Started {report['started_utc']}.", ""]
    if "error" in report:
        lines += ["**Run error** " + clean(report["error"]), ""]
    controls = report["controls"]
    ladder = [r for r in report["rows"] if r["suite"] == "ladder"]
    if ladder:
        lines += ["## Context ladder", "", f"Greedy, {controls['tokens']} output tokens, fresh KV. Median tokens/s. "
                  "Peak MiB and mean decode watts are board samples. A dash means unavailable.", "",
                  "| Pack | Mode | KV | Window | Prompt | Runs | Prefill | Decode | MiB | W | Status |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in ladder:
            lines.append(f"| {clean(r['pack'])} | {r['mode']} | {r['kv']} | {r['context'] // 1024}K | "
                         f"{r['prompt_tokens']:,} | {r['repeats']} | {fmt(r.get('prefill_tok_s'))} | "
                         f"{fmt(r.get('decode_tok_s'))} | {fmt(r.get('peak_mib'))} | {fmt(r.get('watts'))} | {status(r)} |")
        lines += ["", "NaBi prewarms the n-gram table. Hybrid draft speed depends on repetition. "
                  "Split rows allow CPU offload.", ""]
    quality = [r for r in report["rows"] if r["suite"] == "humaneval"]
    if quality:
        lines += ["## HumanEval", "", "One greedy attempt, thinking off, 4,096 positions and up to 2,048 new tokens. "
                  "Subsets are smoke tests.", "", "| Pack | KV | Passed | pass@1 | At limit | Status |",
                  "|---|---|---:|---:|---:|---|"]
        for r in quality:
            ratio = f"{r['pass_at_1']:.1%}" if "pass_at_1" in r else "—"
            state = "ungraded" if r["status"] == "ok" and "passed" not in r else status(r)
            lines.append(f"| {clean(r['pack'])} | {r['kv']} | {r.get('passed', '—')}/{r['total']} | "
                         f"{ratio} | {r.get('truncated', '—')} | {state} |")
        lines.append("")
    for r in report["rows"]:
        if r["suite"] == "needles":
            result = f"{sum(r['recalled'].values())}/3" if "recalled" in r else status(r)
            lines.append(f"- {clean(r['pack'])} retrieval at {r['context'] // 1024}K · {result}")
        if "error" in r and r["status"] != "oom":
            lines.append(f"- {clean(r['pack'])}, {r['mode']}, {r['suite']} {r['context'] // 1024}K · {clean(r['error'])}")
    lines += ["", "The JSON receipt contains prompt fingerprints, settings and per-run results. "
              "Only live runs verify packs. Cache sizes include the reply.", ""]
    return "\n".join(lines)


def save(out, report):
    """Refresh both files after each cell, even when the next model does not fit."""
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, text in ((".json", json.dumps(report, indent=2, allow_nan=False) + "\n"), (".md", markdown(report))):
        f = tempfile.NamedTemporaryFile("w", dir=out.parent, encoding="utf-8", delete=False)
        try:
            with f:
                f.write(text)
            os.replace(f.name, str(out) + ext)
        finally:
            Path(f.name).unlink(missing_ok=True)


def grade_rows(report, tasks):
    rows = [r for r in report["rows"] if r["suite"] == "humaneval" and r["status"] == "ok"]
    if not rows:
        raise ValueError("no complete HumanEval answers to grade")
    workload, = [w for w in report["workloads"] if w["suite"] == "humaneval"]
    if (workload["context"] != he.CONTEXT or workload["max_tokens"] != he.LIMIT or workload["repeats"] != 1
            or len(workload["prompts"]) != len(tasks)):
        raise ValueError("unexpected HumanEval protocol")
    for row in rows:
        for sample, meta in zip(row["samples"], workload["prompts"], strict=True):
            if any(sample[k] != meta[k] for k in ("prompt_tokens", "prompt_sha256", "task_id")):
                raise ValueError("HumanEval prompts differ from the generation plan")
        score(row, tasks)
    report.update(graded_utc=utc(), grader_sha256=data.digest(Path(he.__file__)))


def grade_receipt(a):
    source = a.grade.read_bytes()
    report = json.loads(source)
    if (report["schema"] != SCHEMA or report["mode"] != "live" or report["verified"] is not True
            or report["inputs"]["humaneval_sha256"] != he.DATASET):
        raise ValueError("expected a live HumanEval generation receipt")
    limit = report["controls"]["he_limit"]
    if type(limit) is not int or not 1 <= limit <= 164:
        raise ValueError("invalid task count in HumanEval generation receipt")
    tasks = he.load(a.humaneval)[:limit]
    he.check_sandbox()
    grade_rows(report, tasks)
    report["generation_sha256"] = data.sha(source)
    save(a.out, report)


def benchmark(a, models, report):
    live = report["mode"] == "live"
    tok, cases = workloads(a, report)
    report["workloads"] = [c.describe() for c in cases]
    if live:
        sources = ("nabi_bakeoff.py", "nabi_bakeoff_data.py", "nabi_bakeoff_engines.py", "nabi_humaneval.py",
                   "qwen4_run.py", "nabi_bench_compare.py")
        report.update(host=detect_cpu(), gpu=device(a.gpu), started_utc=utc(), git_head=revision(), versions=software(),
                      source_sha256={s: data.digest(WORKER.with_name(s)) for s in sources})
        if a.allow_code:
            he.check_sandbox()
        if a.fetch_models:
            data.fetch_models(a.root, models)
    selected = lanes(a, models, report)
    report["verified"] = live
    for lane in selected:
        for case, meta in zip(cases, report["workloads"], strict=True):
            if lane["mode"] == "hybrid" and case.suite != "ladder":
                continue
            row = run_cell(a, report, lane, case, meta["prompts"], tok)
            report["rows"].append(row)
            if live:
                save(a.out, report)
            if (row["status"] == "oom" and a.split_on_oom and lane["engine"] == "llama.cpp"
                    and case.suite == "ladder"):
                split = run_cell(a, report, dict(lane, mode="split"), case, meta["prompts"], tok)
                report["rows"].append(split)
                save(a.out, report)
    failed = any(r["status"] in ("error", "timeout") or r.get("matches_plain") is False for r in report["rows"])
    if live:
        failed |= not any(r["status"] == "ok" for r in report["rows"])
        report["finished_utc"] = utc()
        if a.allow_code:
            # Every generated answer is already on disk before a grader can fail.
            grade_rows(report, next(c.tasks for c in cases if c.suite == "humaneval"))
    report["status"] = "incomplete" if failed else "complete"
    return int(failed)


def main(argv=None):
    a = parse_args(argv)
    mode = "mock" if a.mock else "plan" if a.dry_run else "live"
    report = dict(schema=SCHEMA, mode=mode, status="running", verified=False, rows=[], inputs={}, binaries={},
                  controls=dict(seed=a.seed, tokens=a.tokens, contexts=a.contexts, suite=a.suite, he_limit=a.he_limit,
                                temperature=0, thinking=False, cache_prompt=False, warmup=not a.no_warmup,
                                runs=a.runs, prewarm_ngram=True, hybrid=not a.no_hybrid,
                                split_on_oom=a.split_on_oom, timeout_s=a.timeout,
                                sample_interval_ms=100, allow_code=a.allow_code))
    try:
        if a.prepare_data:
            data.prepare_data(a.root)
        if a.grade:
            grade_receipt(a)
            print(f"Wrote {a.out}.md and {a.out}.json", file=sys.stderr)
            return 0
        models = data.packs(a.manifest, a.only)
        report.update(packs=models, manifest_sha256=data.digest(a.manifest))
        code = benchmark(a, models, report)
    except (OSError, ImportError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as e:
        print(f"bake-off: {e}", file=sys.stderr)
        if a.grade:
            return 1
        report.update(status="failed", error=str(e))
        code = 1
    except KeyboardInterrupt:
        if a.grade:
            return 130
        report["status"], code = "interrupted", 130
    try:
        save(a.out, report)
    except OSError as e:
        print(f"bake-off: cannot write receipts: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {a.out}.md and {a.out}.json", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
