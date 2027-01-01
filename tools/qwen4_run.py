#!/usr/bin/env python3
"""Front end and checks of build/nabi_qwen4_cuda (src/nabi_qwen4_cuda.cu).

    qwen4_run.py chat   ENGINE.. --tokenizer tokenizer.json --prompt "..." [--think] [--spec hybrid]
    qwen4_run.py probes ENGINE.. --tokenizer tokenizer.json --out probes.json [--allow-code]
    qwen4_run.py check  ENGINE.. --work DIR --out check.json
    qwen4_run.py speed  ENGINE.. --ids test.u32 --out speed.json
    qwen4_run.py needle ENGINE.. --tokenizer tokenizer.json --ids test.u32 --contexts 4096 524288 --out needle.json
    qwen4_run.py project --from speed.json               what the measured passes would take on an RTX 4090 and 5090
    qwen4_run.py bits   ENGINE.. --ids test.u32          passes of 1 to 4 tokens with rejected drafts, with and without graphs
    qwen4_run.py session ENGINE.. --ids test.u32         conversations of a server: continued and rewound against read afresh

--spec: off, mtp (a token of the draft layer per pass), ngram (up to 3 tokens copied from the text), hybrid (both, up to 3).

ENGINE..: --engine PROGRAM --nabi FILE --ngram FILE [--prewarm-ngram] [--rows FILE] [--max-seq N] [--kv pro-q4|pro-q8|fp32]
          [--prefill-chunk N] [--prefill-math gemm|full|int] [--device N]

The card is the first one of CUDA_VISIBLE_DEVICES, or --device N, which replaces that variable. Numbers are those of nvidia-smi.
With neither it is card 0.

By default the runner uses a 524,288-position centered Q4 KV cache with INT8
index keys. --kv pro-q8 stores keys and values with 8 bits in 1.9 times the memory. --kv fp32 keeps the original reference path (default 8,192).
Use --ngram MODEL.ngram_q4 --prewarm-ngram to warm the INT4 sidecar and token embeddings before the first prompt.
--rows supplies gathered BF16 values and requires a BF16 sidecar.

The optional check command consumes existing trace and logit fixtures. The
probes command skips generated Python code unless --allow-code is explicit.
Run code probes only in a disposable, isolated environment.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nabi_qwen4 import find_cublas  # noqa: E402

VOCAB = 248320
SPEC = {"off": 0, "mtp": 1, "ngram": 2, "hybrid": 3}


class Engine:
    def __init__(self, a, rows=True):
        cmd = [a.engine, "--nabi", a.nabi, "--ngram", a.ngram, "--kv", getattr(a, "kv", "pro-q4"), "--flow", str(getattr(a, "flow", 1))]
        if a.max_seq is not None:
            cmd.extend(["--max-seq", str(a.max_seq)])
        if a.rows and rows:
            cmd.extend(["--rows", a.rows])
        if getattr(a, "keep_cached", False):
            cmd.extend(["--keep-cached", "1"])
        if getattr(a, "prewarm_ngram", False):
            cmd += ["--prewarm-ngram", "1"]
        if getattr(a, "prefill_chunk", None) is not None:
            cmd += ["--prefill-chunk", str(a.prefill_chunk)]
        if getattr(a, "prefill_math", None):
            cmd += ["--prefill-math", a.prefill_math]
        env = os.environ.copy()
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if "NABI_CUBLAS" not in env and (cublas := find_cublas()):
            env["NABI_CUBLAS"] = cublas
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.work = tempfile.TemporaryDirectory(prefix="qwen4-")
        self.tmp = Path(self.work.name) / "prompt.u32"
        self.info = self.read()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise SystemExit(f"the engine stopped with code {self.p.wait()}")
        return json.loads(line.replace("nan", "NaN").replace("inf", "Infinity"))

    def __call__(self, *words):
        self.p.stdin.write(" ".join(map(str, words)) + "\n")
        self.p.stdin.flush()
        return self.read()

    def generate(self, ids, n, graph=1, spec=0, bench=False, *, mtp=None):
        if mtp is not None:  # legacy callers with mtp=0 or mtp=1
            spec = mtp
        np.array(ids, "<u4").tofile(self.tmp)
        return self("bench" if bench else "gen", n, int(graph), int(spec), self.tmp)

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        self.p.stdout.close()
        self.work.cleanup()


def chat_ids(tok, prompt, think=False):
    """The chat template of the checkpoint for one user turn; effort "off" closes the thinking block at once."""
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>" + ("" if think else "</think>")
    return tok.encode(text, add_special_tokens=False).ids


def tokenizer(a):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(a.tokenizer)


# ============================================================================ probes

def last_number(s):
    n = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return float(n[-1]) if n else None


def number(want):
    return lambda s: last_number(s) == want


def has(*words):
    return lambda s: all(re.search(rf"\b{w}\b", s, re.I) for w in words)


def code(name, *cases):
    """Runs the function in a separate interpreter without the user's environment."""
    def judge(s):
        m = re.search(r"```(?:python)?\n(.*?)```", s, re.S)
        src = (m[1] if m else s) + "\n" + "\n".join(f"assert {name}(*{args!r}) == {want!r}" for args, want in cases)
        try:
            return subprocess.run([sys.executable, "-I", "-c", src], capture_output=True, timeout=10, env={}).returncode == 0
        except subprocess.TimeoutExpired:
            return False
    return judge


# (name, prompt, judge). The judges were fixed before the first run.
PROBES = [
    ("capital", "What is the capital of France? Answer with the city name only.", has("Paris")),
    ("capital-au", "What is the capital of Australia? Answer with the city name only.", has("Canberra")),
    ("planet", "Which planet is the largest in the solar system? One word.", has("Jupiter")),
    ("element", "Which chemical element has the symbol Fe? One word.", has("Iron")),
    ("author", "Who wrote the play Hamlet? Answer with the name only.", has("Shakespeare")),
    ("year", "In which year did the first humans land on the Moon? Answer with the year only.", number(1969)),
    ("add", "What is 17 + 25? Answer with the number only.", number(42)),
    ("multiply", "What is 23 * 19? Answer with the number only.", number(437)),
    ("percent", "What is 15% of 240? Answer with the number only.", number(36)),
    ("word-problem", "A shop sells pens at 3 for $2. How many dollars do 18 pens cost? Think briefly, then end with the number.", number(12)),
    ("speed", "A train travels 180 km in 2.5 hours. What is its average speed in km/h? End with the number.", number(72)),
    ("apples", "Tom has 5 apples. He eats 2 and buys 4 more, then gives half of them to a friend. How many does he have left? "
               "Explain in one sentence and end with the number.", number(3.5)),
    ("logic", "All bloops are razzies and all razzies are lazzies. Are all bloops lazzies? Answer yes or no.", has("yes")),
    ("syllogism", "If it rains, the street is wet. The street is not wet. Did it rain? Answer yes or no.", has("no")),
    ("order", "Sort these numbers in ascending order, separated by commas: 9, 2, 14, 7.", lambda s: re.sub(r"\s", "", s).rstrip(".").endswith("2,7,9,14")),
    ("reverse", "Write the word 'stone' backwards. Answer with the result only.", has("enots")),
    ("translate", "Translate to German: 'The house is red.' Answer with the translation only.", has("Haus", "rot")),
    ("json", 'Return only JSON with the keys "name" and "age" for Ada, who is 36.',
     lambda s: (lambda m: bool(m) and json.loads(m[0]) in ({"name": "Ada", "age": 36}, {"name": "Ada", "age": "36"}))(re.search(r"\{.*?\}", s, re.S))),
    ("code-prime", "Write a Python function is_prime(n) that returns True if n is prime. Only the code.",
     code("is_prime", ((1,), False), ((2,), True), ((9,), False), ((97,), True), ((0,), False))),
    ("code-fib", "Write a Python function fib(n) that returns the n-th Fibonacci number with fib(0) = 0 and fib(1) = 1. Only the code.",
     code("fib", ((0,), 0), ((1,), 1), ((10,), 55), ((30,), 832040))),
    ("code-palindrome", "Write a Python function pal(s) that returns True if the string s is a palindrome, ignoring case and spaces. Only the code.",
     code("pal", (("A man a plan a canal Panama",), True), (("abc",), False), (("",), True))),
]


def safely(judge, text):
    try:
        return bool(judge(text))
    except (ValueError, TypeError):
        return False


def probes_command(a):
    tok, e, out = tokenizer(a), Engine(a), []
    for name, prompt, judge in PROBES:
        if name.startswith("code-") and not a.allow_code:
            print("skip ", name, "(generated Python execution disabled)")
            continue
        r = e.generate(chat_ids(tok, prompt), a.tokens, spec=SPEC[a.spec])
        text = tok.decode(r["ids"], skip_special_tokens=True).strip()
        out.append(dict(name=name, prompt=prompt, answer=text, correct=safely(judge, text), stopped=r["ids"][-1] in (248044, 248046),
                        tokens=r["tokens"], tok_s=r["tok_s"], tok_s_without_ngram=r["tok_s_without_ngram"], ids=r["ids"],
                        wall_tok_s=r["wall_tok_s"], wall_decode_s=r["wall_decode_s"], ngram_s=r["ngram_s"]))
        print(("ok   " if out[-1]["correct"] else "WRONG"), name, "|", repr(text[:150]), f"| {r['wall_tok_s']} wall tok/s, {r['ngram_s']:.6f}s n-gram", flush=True)
    e.close()
    right = sum(p["correct"] for p in out)
    print(f"{right} of {len(out)} correct")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(engine=e.info, spec=a.spec, correct=right, of=len(out), probes=out), indent=1))


def chat_command(a):
    tok, e = tokenizer(a), Engine(a)
    r = e.generate(chat_ids(tok, a.prompt, a.think), a.tokens, spec=SPEC[a.spec])
    print(tok.decode(r.pop("ids"), skip_special_tokens=True))
    print(json.dumps(r), file=sys.stderr)
    e.close()


# ============================================================================ speed

def speed_command(a):
    """Decode from WikiText prefixes. Report wall time, including n-gram reads and any graph capture."""
    if a.tokens < 2 or a.repeats < 0:
        raise SystemExit("speed needs at least two tokens and a nonnegative repeat count")
    ids, e, out = np.fromfile(a.ids, "<u4"), Engine(a), []
    cases = [("graph" if mode == "off" else "graph+" + mode, 1, SPEC[mode]) for mode in a.spec or SPEC]
    if not a.spec:
        cases = [("eager", 0, 0), ("eager+mtp", 0, 1)] + cases
    for at, context in enumerate(a.contexts):
        if not len(ids) or context < 1 or context + a.tokens - 1 > e.info["max_seq"]:
            e.close()
            raise SystemExit("speed needs nonempty input and room for the prompt and decode in --max-seq")
        # A short corpus must never silently turn a 512K run into a shorter one.
        prompt = ids[(40000 * at + np.arange(context)) % len(ids)]
        same = set()
        for label, graph, spec in cases:
            for again in range(a.repeats + 1):
                r = e.generate(prompt, a.tokens, graph, spec, bench=True)
                same.add(tuple(r.pop("ids")))
                r.update(case=label, context=context, offset=40000 * at, run=again)
                out.append(r)
            runs = out[-1 - a.repeats:]
            runs[-1]["card_mib"] = card_memory(e.p.pid)
            print(f"{context:6} {label:10}", ", ".join(f"{v['wall_tok_s']:.2f}" for v in runs),
                  f"wall tok/s | n-gram {r['ngram_s']:.6f} s | pass {r['median_pass_ms']:.2f} ms | accepted {r['accepted']}/{r['drafted']} in {r['passes']} passes", flush=True)
        print(f"{context:6} all runs gave the same tokens: {len(same) == 1}")
        out.append(dict(context=context, identical_tokens=len(same) == 1))
        if a.spec:
            continue
        part, passes = e.tmp.with_suffix(".part"), {}
        end = min(context + 96, e.info["max_seq"])
        ids[(40000 * at + np.arange(end)) % len(ids)].tofile(part)
        for k in (1, 2, 3, 4):
            for _ in range(2):                      # the first run reads n-gram rows
                passes[k] = e("force", part, context, 1, k)["median_ms"]
        part.unlink()
        print(f"{context:6} passes of 1 to 4 tokens: " + ", ".join(f"{v:.2f}" for v in passes.values()) + " ms", flush=True)
        out.append(dict(context=context, pass_ms=passes))
    e.close()
    if a.out:
        Path(a.out).write_text(json.dumps(dict(engine=e.info, runs=out), indent=1))


def pass_bytes(k, context, expert=1.18e6, kv="fp32"):
    """What a decode pass of k tokens reads, and for the DeltaNet states also writes. `expert`: mean size of a routed expert;
    0.88e6 if all were cold, 1.28e6 if all were hot."""
    panel = 13 / 32                                 # bytes per weight at 3.25 bits
    once = 81 * 2 * 256 * 8192 * 2 + 80 * 4 * 8192 * 2                      # hyper-connections
    once += (30 * (12288 * 2048 + 2048 * 4096) + 10 * (9216 * 2048 + 2048 * 4096)) * panel + (30 * 64 + 10 * 640) * 2048 * 2
    once += 30 * 2 * 32 * 128 * 128 * 4 + VOCAB * 2048 * 34 / 32 + (8192 + 2048) * 2048 * 2     # states, head, n-gram layer
    # Two 512-element rows per position, with an FP16 scale per 32 codes in PRO-KV.
    row_pair = 2 * 512 * {"pro-q4": 0.5 + 2 / 32, "pro-q8": 1 + 2 / 32}.get(kv, 4)
    each = 40 * (257 * 2048 * 2 + 9 * expert) + 10 * min(context, 2048) * row_pair
    if context // 4 > 512:
        # The PRO-KV index shares a load across 2 or 4 queries when possible.
        groups = 1 if kv == "fp32" else (4 if k % 4 == 0 else 2 if k % 2 == 0 else 1)
        each += 10 * (context // 4) * (512 if kv == "fp32" else 136) / groups
    return once + k * each


def project_command(a):
    """Estimate from P40 timings using the original bandwidth and residual time assumptions."""
    read_gbs = {"RTX 4090": 929.0, "RTX 5090": 1650.0}
    residual = {"RTX 4090": (0.70, 0.45, 0.35), "RTX 5090": (0.70, 0.42, 0.30)}
    source = json.loads(Path(a.source).read_text())
    runs, p40 = source["runs"], a.plain_read
    kv = source.get("engine", {}).get("kv", "fp32")
    if not any("pass_ms" in r for r in runs):
        raise SystemExit("project needs a full speed run without the --spec filter")
    draft_bytes = 0.21e9                            # a layer, the products before it, the 2.25-bit head
    print(f"{'card':10}{'context':>8}  {'one token per pass':>22}  {'hybrid drafts':>22}   tokens/s: low / middle / high")
    for card in ("Tesla P40", "RTX 4090", "RTX 5090"):
        read, rests = (p40, (1, 1, 1)) if card == "Tesla P40" else (read_gbs[card], residual[card])
        # a speed run starts with the first case of a context; its pass times come last
        case = None
        for r in runs:
            if r.get("case") == "graph+hybrid":
                case = r
            if "pass_ms" not in r:
                continue
            at = lambda ms, size, rest: size / read / 1e6 + max(ms - size / p40 / 1e6, 0) * rest
            plain, hybrid = [], []
            for rest in rests:
                t = {int(k): at(v, pass_bytes(int(k), r["context"], kv=kv), rest) for k, v in r["pass_ms"].items()}
                n = case["draft_ms_per_pass"] / a.draft_ms                          # draft launches per pass
                total = sum(c * t[k + 1] for k, c in enumerate(case["pass_sizes"])) + case["passes"] * n * at(a.draft_ms, draft_bytes, rest)
                plain.append(1e3 / t[1])
                hybrid.append((case["tokens"] - 1) * 1e3 / total)
            show = lambda v: " / ".join(f"{x:.0f}" for x in (v[:1] if card == "Tesla P40" else v))
            print(f"{card:10}{r['context']:8}  {show(plain):>22}  {show(hybrid):>22}")


def bits_command(a):
    """Every way to feed the same tokens gives the same logits, bit for bit. Run it with --flow 0 and 1."""
    import hashlib
    ids, e, bad = np.fromfile(a.ids, "<u4"), Engine(a), 0
    out = e.tmp.with_suffix(".bits")
    for at, context in enumerate(a.contexts):
        part, seen = e.tmp.with_suffix(".part"), {}
        if not len(ids) or context < 1 or a.tokens < 1 or context + a.tokens > e.info["max_seq"]:
            e.close()
            raise SystemExit("bits needs nonempty input and room for the prompt and forced tokens in --max-seq")
        ids[(40000 * at + np.arange(context + a.tokens)) % len(ids)].tofile(part)
        for k in (1, 2, 3, 4):
            for graph in (0, 1):
                e("force", part, context, graph, k, out)
                seen[k, graph] = hashlib.sha256(out.read_bytes()).hexdigest()
        same = len(set(seen.values())) == 1
        bad += not same
        print(f"{context:6} {a.tokens} x {VOCAB} logits, passes of 1 to 4 tokens, eager and graph: {'identical ' + seen[1, 0][:16] if same else seen}", flush=True)
        part.unlink()
    out.unlink(missing_ok=True)
    e.close()
    raise SystemExit(bool(bad))


def session_command(a):
    """What tools/nabi_serve.py relies on: a prompt that goes on from an earlier one, or from a mark inside it, ends with the logits
    of the same prompt read afresh. Bit for bit with passes of 32, the default here; with --prefill-chunk the size of a chunk matters."""
    if a.prefill_chunk is None:
        a.prefill_chunk = 0
    ids, e, bad = np.fromfile(a.ids, "<u4"), Engine(a), 0
    row, take = e.tmp.with_suffix(".row"), lambda at, n: ids[(at + np.arange(n)) % len(ids)]

    def read(tokens, *cuts):
        tokens.tofile(e.tmp)
        cached = e("open", e.tmp, row, *cuts)["cached"]
        return cached, np.fromfile(row, "<f4")

    def afresh(tokens):
        e("forget")
        return read(tokens)[1]
    for context in a.contexts:
        if context < 32 or context + 200 > e.info["max_seq"]:
            e.close()
            raise SystemExit("session needs contexts from 32 up, and room for 200 more tokens in --max-seq")
        first, mark = take(0, context), context - 7     # not at the end of a group of four
        e("forget")
        read(first, 16, mark)
        for t in take(context, 9):
            e("next", t, "-")
        longer, other = take(0, context + 9 + 50), np.concatenate([first[:mark], take(70000, 61)])
        other[mark] = (longer[mark] + 1) % 200000
        early = np.concatenate([first[:16], take(90000, 40)])
        early[16] = (longer[16] + 1) % 200000
        runs = {}
        for name, tokens, expect in (("continued", longer, context + 9), ("rewound", other, mark), ("first mark", early, 16)):
            cached, got = read(tokens)
            runs[name] = cached, got, tokens, expect
        for name, (cached, got, tokens, expect) in runs.items():
            want = afresh(tokens)
            same, top = bool((got.view("<u4") == want.view("<u4")).all()), int(got.argmax()) == int(want.argmax())
            good = cached == expect and (same or a.prefill_chunk > 32)
            bad += not good
            print(f"{context:6} {name:10} {'ok   ' if good else 'WRONG'} reused {cached} of {len(tokens)}, expected {expect} | "
                  f"{'identical logits' if same else f'largest difference {np.abs(got - want).max():.4f}, top token ' + ('same' if top else 'differs')}", flush=True)
    row.unlink(missing_ok=True)
    e.close()
    raise SystemExit(bool(bad))


# ============================================================================ needles

CITIES = ("Lisbon", "Nairobi", "Oslo", "Quito", "Hanoi")


def needle_prompt(tok, ids, length, depths, seed):
    """A chat turn of exactly `length` tokens: WikiText with a sentence hidden at every depth, then a question about all
    of them. Returns the tokens, {city: code} and {city: position}."""
    codes = np.random.default_rng([seed, length]).choice(np.arange(1000000, 10000000), len(depths), replace=False)
    want = {c: str(n) for c, n in zip(CITIES, codes)}
    encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    first = encode("<|im_start|>user\nRead the text below. A question about it follows at the end.\n\n")
    needles = [encode(f"\n\nThe secret access code for {c} is {n}.\n\n") for c, n in want.items()]
    last = encode(f"\n\nThe text above contains secret access codes for {', '.join(want)}. List each city with its code, one per line, "
                  "and nothing else.<|im_end|>\n<|im_start|>assistant\n<think></think>")
    room = length - len(first) - len(last) - sum(map(len, needles))
    if room < len(depths) or not len(ids):
        raise SystemExit(f"no room for the needles in {length} tokens")
    text = ids[np.arange(room) % len(ids)].tolist()
    out, at, where = list(first), 0, {}
    for city, needle, depth in zip(want, needles, depths):
        cut = int(room * depth)
        out += text[at:cut]
        where[city], at = len(out), cut
        out += needle
    out += text[at:] + last
    assert len(out) == length
    return out, want, where


def recalled(text, want):
    """A code counts only on the line of its own city."""
    return {c: any(c in line and n in re.sub(r"[,\s]", "", line) for line in text.splitlines()) for c, n in want.items()}


def card_memory(pid):
    """MiB of one process, as the driver sees them, or None if nvidia-smi cannot tell."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(rf"^{pid}, *(\d+)$", r.stdout, re.M)
    return int(m[1]) if m else None


def needle_command(a):
    """An engine per context with just that capacity: memory, one prefill, recall, and the speed of the same decode."""
    if a.max_seq is not None or sorted(a.depths) != a.depths or not 0 < len(a.depths) <= len(CITIES):
        raise SystemExit("needle: capacities come from --contexts; --depths must rise, up to five")
    tok, ids, runs, capacities = tokenizer(a), np.fromfile(a.ids, "<u4"), [], a.contexts
    for capacity in capacities:
        a.max_seq = capacity
        prompt, want, where = needle_prompt(tok, ids, capacity - a.tokens, a.depths, a.seed)
        e = Engine(a)
        for mode in a.spec or [("off", "mtp")[v] for v in a.mtp]:
            r = e.generate(prompt, a.tokens, graph=a.graph, spec=SPEC[mode], bench=True)
            text = tok.decode(r["ids"], skip_special_tokens=False).split("<|im_end|>")[0].strip()
            found = recalled(text, want)
            runs.append(dict(capacity=capacity, engine=e.info, card_mib=card_memory(e.p.pid), positions=where, codes=want, answer=text, recalled=found, **r))
            print(f"{capacity:7} spec {mode} | card {runs[-1]['card_mib']} MiB | prefill {r['prefill_s']:.0f} s, {r['prompt'] / r['prefill_s']:.0f} tok/s | decode {r['tok_s']} tok/s, "
                  f"{r['tok_s_without_ngram']} without n-gram reads, pass {r['median_pass_ms']} ms | recalled {sum(found.values())}/{len(found)} | {text!r}", flush=True)
            if a.out:
                Path(a.out).write_text(json.dumps(runs, indent=1))
        e.close()


# ============================================================================ reference

def check_command(a):
    work, e, out = Path(a.work), Engine(a), {}

    def rel(x, y):
        return float(np.sqrt(((x - y) ** 2).sum(dtype=np.float64) / (y ** 2).sum(dtype=np.float64)))

    e("trace", work / "trace.u32", work / "trace.engine.f32")
    x, y = (np.fromfile(work / f"trace.{k}.f32", "<f4").reshape(41, -1, 8192) for k in ("engine", "nabi"))
    out["relative_error_after_layer"] = [round(rel(p, q), 6) for p, q in zip(x, y)]
    out["cold_experts"] = e("cold")
    passes = {}
    for k in a.passes:
        e("logits", work / "dump.u32", k, work / f"logits.engine.{k}.f32")
        passes[k] = np.fromfile(work / f"logits.engine.{k}.f32", "<f4").reshape(-1, VOCAB)
    base = passes[a.passes[0]]
    out["logits_equal_for_passes_of"] = {k: bool((v.view("<u4") == base.view("<u4")).all()) for k, v in passes.items()}

    def logp(z):
        z = z.astype(np.float64)
        z -= z.max(-1, keepdims=True)
        return z - np.log(np.exp(z).sum(-1, keepdims=True))

    for k in ("nabi", "stock"):
        path = work / f"logits.{k}.f32"
        if path.exists():
            p, q = logp(np.fromfile(path, "<f4").reshape(-1, VOCAB)), logp(base)
            out[f"against_{k}"] = dict(tokens=len(q), kl=float((np.exp(p) * (p - q)).sum(-1).mean()), kl_worst=float((np.exp(p) * (p - q)).sum(-1).max()),
                                       top1_agreement=float((p.argmax(-1) == q.argmax(-1)).mean()))
    e.close()
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(engine=e.info, **out), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    cs = {n: sub.add_parser(n) for n in ("chat", "probes", "check", "speed", "needle", "bits", "session", "project")}
    for n in ("chat", "probes", "check", "speed", "needle", "bits", "session"):
        q = cs[n]
        for o in ("--engine", "--nabi", "--ngram"):
            q.add_argument(o, required=True)
        q.add_argument("--rows")
        q.add_argument("--keep-cached", action="store_true", help="keep model pages cached on the host for repeated runs")
        q.add_argument("--prewarm-ngram", action="store_true", help="fault the sidecar and host token embeddings into RAM on load")
        q.add_argument("--max-seq", type=int, help="capacity including decode (default 524288, or 8192 with --kv fp32)")
        q.add_argument("--kv", choices=("pro-q4", "pro-q8", "fp32"), default="pro-q4")
        q.add_argument("--flow", type=int, choices=(0, 1), default=1, help="0: a launch per role of the fused kernels")
        q.add_argument("--prefill-chunk", type=int, help="prompt tokens per pass, a multiple of 32 up to 2048; 0: passes of 32, the bits of decoding")
        q.add_argument("--prefill-math", choices=("gemm", "full", "int"), help="dense projections of a chunk: cuBLAS with binary16, or the INT8 kernels of "
                       "decoding. full and int also keep what binary16 rounds away, which costs speed and brings no logits closer")
        q.add_argument("--out")
    for n in ("chat", "probes", "check", "speed", "needle", "bits", "session"):
        cs[n].add_argument("--device", help="card, as nvidia-smi numbers them (default: CUDA_VISIBLE_DEVICES)")
    for n in ("chat", "probes"):
        cs[n].add_argument("--tokenizer", required=True)
        modes = cs[n].add_mutually_exclusive_group()
        modes.add_argument("--spec", choices=SPEC, help="draft mode (default: hybrid)")
        modes.add_argument("--mtp", nargs="?", const="1", choices=("0", "1"),
                           help="legacy shorthand for --spec mtp (0 selects --spec off)")
        cs[n].add_argument("--tokens", type=int, default=256)
    cs["probes"].add_argument("--allow-code", action="store_true",
                              help="execute model-generated Python as your user. Use only in an isolated sandbox.")
    cs["chat"].add_argument("--prompt", required=True)
    cs["chat"].add_argument("--think", action="store_true")
    cs["speed"].add_argument("--ids", required=True)
    cs["speed"].add_argument("--contexts", type=int, nargs="*", default=[64, 2048, 7936])
    cs["speed"].add_argument("--tokens", type=int, default=128)
    cs["speed"].add_argument("--repeats", type=int, default=3)
    cs["speed"].add_argument("--spec", choices=SPEC, nargs="+", help="time just these graph modes, skipping the separate pass study")
    cs["bits"].add_argument("--ids", required=True)
    cs["bits"].add_argument("--contexts", type=int, nargs="*", default=[64, 2040])
    cs["bits"].add_argument("--tokens", type=int, default=48)
    cs["session"].add_argument("--ids", required=True)
    cs["session"].add_argument("--contexts", type=int, nargs="*", default=[64, 2040, 9000])
    cs["project"].add_argument("--from", dest="source", required=True)
    cs["project"].add_argument("--plain-read", type=float, default=252, help="GB/s of plain reads on the P40")
    cs["project"].add_argument("--draft-ms", type=float, default=1.4, help="measured time of one draft")
    n = cs["needle"]
    n.add_argument("--tokenizer", required=True)
    n.add_argument("--ids", required=True)
    n.add_argument("--contexts", type=int, nargs="+", default=[4096, 65536, 262144, 524288], help="capacities, decode included")
    n.add_argument("--depths", type=float, nargs="+", default=[0.05, 0.5, 0.95])
    n.add_argument("--tokens", type=int, default=128)
    modes = n.add_mutually_exclusive_group()
    modes.add_argument("--mtp", type=int, nargs="+", choices=(0, 1), default=[0])
    modes.add_argument("--spec", nargs="+", choices=SPEC)
    n.add_argument("--graph", type=int, choices=(0, 1), default=1)
    n.add_argument("--seed", type=int, default=7)
    cs["check"].add_argument("--work", required=True, help="directory of existing reference trace and logit fixtures")
    cs["check"].add_argument("--passes", type=int, nargs="*", default=[32, 1, 3, 13])
    a = p.parse_args()
    if getattr(a, "device", None) is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.device       # the engine inherits it
    if a.cmd in ("chat", "probes"):
        if a.mtp is not None:
            a.spec = "mtp" if a.mtp == "1" else "off"
        elif a.spec is None:
            a.spec = "hybrid"
    {"chat": chat_command, "probes": probes_command, "check": check_command, "speed": speed_command, "needle": needle_command, "bits": bits_command, "session": session_command, "project": project_command}[a.cmd](a)


if __name__ == "__main__":
    main()
