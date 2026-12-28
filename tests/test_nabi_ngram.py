"""Prompt-lookup matcher, exact verifier and lookup latency (include/nabi_ngram.h).

    python3 -m unittest tests/test_nabi_ngram.py
    python3 tests/test_nabi_ngram.py --report      (latency and tokens per target pass)

Standard library and a C compiler only.
"""
import ctypes as C
import functools
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/nabi_ngram.c"
M64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
FIELDS = ("capacity", "min_match", "index_match", "max_match", "max_draft", "max_probes")
SAMPLER = C.CFUNCTYPE(C.c_int32, C.c_void_p, C.c_size_t)

# Percentiles of single lookups in ns. Per context: caches as they are, then after touching 16 MB,
# as a target pass would.
BENCH = r"""
#define _POSIX_C_SOURCE 200809L
#include "nabi_ngram.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define TOKENS 131072
#define SAMPLES 2000
#define JUNK (16u << 20)
static uint64_t now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}
static int cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
static uint32_t rnd(void) {
    static uint64_t s = 1;
    s = s * 6364136223846793005u + 1442695040888963407u;
    return (uint32_t)(s >> 33);
}
int main(void) {
    static uint64_t ns[SAMPLES];
    static int32_t text[TOKENS + SAMPLES];
    volatile unsigned char *junk = calloc(JUNK, 1);
    const char *names[] = {"no_match", "repetitive", "adversarial"};
    if (!junk) return 1;
    printf("{");
    for (int kind = 0; kind < 3; kind++) {
        for (int i = 0; i < TOKENS + SAMPLES; i++)
            text[i] = kind == 0 ? i                             /* every token new */
                    : kind == 1 ? (i < 4096 ? (int32_t)(rnd() % 50000) : text[i - 4096 + rnd() % 64 / 63])
                    : i % 63 ? 7 : (int32_t)(rnd() % 50000);    /* long partial matches everywhere */
        for (int cold = 0; cold < 2; cold++) {
            nabi_ngram_config c = {.capacity = TOKENS + SAMPLES};
            nabi_ngram *ng = nabi_ngram_new(&c);
            int32_t draft[16];
            uint64_t start = now();
            if (!ng || nabi_ngram_append(ng, text, TOKENS)) return 1;
            uint64_t build = now() - start;
            const int n = cold ? SAMPLES / 10 : SAMPLES;
            for (int i = 0; i < n; i++) {
                if (cold) for (size_t j = 0; j < JUNK; j += 64) junk[j]++;
                if (nabi_ngram_append(ng, text + TOKENS + i, 1)) return 1;
                start = now();
                nabi_ngram_draft(ng, draft, 16, NULL);
                ns[i] = now() - start;
            }
            qsort(ns, (size_t)n, sizeof *ns, cmp);
            printf("%s\"%s_%s\": {\"p50\": %llu, \"p95\": %llu, \"p99\": %llu, \"append\": %.1f}",
                   kind || cold ? ", " : "", names[kind], cold ? "cold" : "warm",
                   (unsigned long long)ns[n / 2], (unsigned long long)ns[n * 95 / 100],
                   (unsigned long long)ns[n * 99 / 100], (double)build / TOKENS);
            nabi_ngram_free(ng);
        }
    }
    printf("}\n");
    free((void *)junk);
    return 0;
}
"""


class Config(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in FIELDS]


class Match(C.Structure):
    _fields_ = [("source", C.c_uint32), ("match", C.c_uint32)]


class Rng(C.Structure):
    _fields_ = [("state", C.c_uint64)]


def compile_c(*args):
    subprocess.run([os.environ.get("CC", "gcc"), "-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                    f"-I{ROOT}/include", *map(str, args)], check=True)


def load(directory):
    path = Path(directory) / "libnabi_ngram.so"
    compile_c("-O3", "-fsanitize=undefined", "-fno-sanitize-recover=all", "-fPIC", "-shared", SOURCE, "-o", path)
    lib = C.CDLL(str(path))
    for name, result, *args in (
            ("new", C.c_void_p, C.c_void_p), ("free", None, C.c_void_p),
            ("bytes", C.c_size_t, C.c_void_p), ("size", C.c_size_t, C.c_void_p),
            ("append", C.c_int, C.c_void_p, C.c_void_p, C.c_size_t),
            ("truncate", None, C.c_void_p, C.c_size_t),
            ("draft", C.c_size_t, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p),
            ("feedback", None, C.c_void_p, C.c_size_t, C.c_size_t),
            ("step", C.c_int32, C.c_void_p, C.c_void_p, C.c_size_t, C.c_int32),
            ("verify", C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t, C.c_void_p),
            ("verify_sampled", C.c_int, SAMPLER, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p)):
        f = getattr(lib, f"nabi_ngram_{name}")
        f.restype, f.argtypes = result, args
    return lib


def i32(values):
    return (C.c_int32 * max(1, len(values)))(*values)


def u32(values):
    return (C.c_uint32 * max(1, len(values)))(*values)


class Ngram:
    def __init__(self, lib, **config):
        self.lib, self.h = lib, lib.nabi_ngram_new(C.byref(Config(**config)))
        if not self.h:
            raise ValueError(config)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.nabi_ngram_free(self.h)

    def __len__(self):
        return self.lib.nabi_ngram_size(self.h)

    def append(self, tokens):
        return self.lib.nabi_ngram_append(self.h, i32(tokens), len(tokens))

    def truncate(self, n):
        self.lib.nabi_ngram_truncate(self.h, n)

    def feedback(self, drafted, accepted):
        self.lib.nabi_ngram_feedback(self.h, drafted, accepted)

    def draft(self, room=1 << 20):
        out, match = (C.c_int32 * 4096)(), Match()
        n = self.lib.nabi_ngram_draft(self.h, out, min(room, 4096), C.byref(match))
        return out[:n], match.source, match.match


def reference(tokens, low, high, room):
    """Longest suffix match (capped at high), then the most recent, by definition."""
    best = source = 0
    for p in range(len(tokens) - 1, 0, -1):
        m = 0
        while m < min(p, high) and tokens[p - 1 - m] == tokens[-1 - m]:
            m += 1
        if m >= low and m > best:
            best, source = m, p
    if not best:
        return [], 0, 0
    ext = list(tokens)
    for i in range(room):
        ext.append(ext[source + i])
    return ext[len(tokens):], source, best


def unmix(z):
    """Inverse of the splitmix64 output function."""
    def unshift(v, s):
        x = v
        for _ in range(64 // s + 1):
            x = v ^ (x >> s)
        return x
    z = unshift(z, 31) * pow(0x94D049BB133111EB, -1, 1 << 64) & M64
    z = unshift(z, 27) * pow(0xBF58476D1CE4E5B9, -1, 1 << 64) & M64
    return unshift(z, 30)


def rng_yielding(word):
    return Rng((unmix(word) - GOLDEN) & M64)


@functools.lru_cache(maxsize=None)
def weights(a, b):
    r = random.Random(100 * a + b)
    w = [r.randrange(9) for _ in range(3)]
    return w if sum(w) else [1] * 3


def model(context):
    """Weights over 3 tokens that depend on the last two; some are zero."""
    return weights(*context[-2:])


def tokenize(text, table):
    return [table.setdefault(t, len(table)) for t in re.findall(r"\w+|\s+|[^\w\s]", text)]


def workloads():
    """(prompt, reply) texts. Real edits of this repository's own source, and JSON records."""
    code = SOURCE.read_text()
    renamed = code.replace("probes", "budget").replace("ng->size", "ng->count")
    rows = [{"id": i, "name": f"sensor-{i % 7}", "enabled": i % 3 == 0, "limits": {"low": i, "high": i + 40}}
            for i in range(60)]
    patched = [dict(r, enabled=True) for r in rows]
    noise = random.Random(5)
    return {"code edit": ("Rename probes to budget.\n" + code, renamed),
            "JSON edit": ("Enable every sensor.\n" + json.dumps(rows, indent=1), json.dumps(patched, indent=1)),
            "JSON, empty prompt": ("List the sensors.\n", json.dumps(rows, indent=1)),
            "random words": ("Go.\n", " ".join(f"w{noise.randrange(5000)}" for _ in range(800)))}


def passes(lib, prompt, reply):
    """Target passes to emit reply when the target is deterministic; checks the output."""
    table = {}
    prompt, reply = tokenize(prompt, table), tokenize(reply, table)
    done, count = [reply[0]], 1
    with Ngram(lib, capacity=len(prompt) + len(reply)) as ng:
        assert ng.append(prompt + done) == 0
        while len(done) < len(reply):
            draft = ng.draft(len(reply) - len(done) - 1)[0]
            at, out = len(done), (C.c_int32 * (len(draft) + 1))()
            k = lib.nabi_ngram_verify_sampled(SAMPLER(lambda _, i: reply[at + i]), None, i32(draft), len(draft), out)
            assert ng.append(out[:k]) == 0
            ng.feedback(len(draft), k - 1)
            done += out[:k]
            count += 1
    assert done == reply
    return len(reply), count


def bench(directory, runs=3):
    c, exe = Path(directory) / "bench.c", Path(directory) / "bench"
    c.write_text(BENCH)
    compile_c("-O3", c, SOURCE, "-o", exe)
    results = [json.loads(subprocess.run([exe], check=True, capture_output=True).stdout) for _ in range(runs)]
    return {case: {k: min(r[case][k] for r in results) for k in results[0][case]} for case in results[0]}


def setUpModule():
    Base.tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(Base.tmp.cleanup)
    Base.lib = load(Base.tmp.name)


class Base(unittest.TestCase):
    """Holds the library that setUpModule() builds once."""


class Matcher(Base):
    def test_equals_exhaustive_search(self):
        rng = random.Random(1)
        for trial in range(60):
            low, high = rng.choice([(1, 8), (2, 16), (3, 13), (4, 4)])
            vocab, tokens = rng.choice([1, 2, 4, 30]), []
            with Ngram(self.lib, capacity=160, min_match=low, index_match=high, max_match=high + 5,
                       max_draft=12, max_probes=1 << 20) as ng:
                while len(tokens) < 150:
                    if tokens and rng.random() < 0.15:
                        del tokens[rng.randrange(len(tokens)):]
                        ng.truncate(len(tokens))
                    new = [rng.randrange(vocab) for _ in range(rng.randrange(1, 6))]
                    self.assertEqual(ng.append(new), 0)
                    tokens += new
                    self.assertEqual(ng.draft(), reference(tokens, low, high + 5, 12), (trial, tokens))

    def test_truncate_equals_never_added(self):
        rng = random.Random(2)
        text = [rng.randrange(3) for _ in range(400)]
        with Ngram(self.lib, capacity=1000, max_probes=3) as a, Ngram(self.lib, capacity=1000, max_probes=3) as b:
            a.append(text[:200] + [rng.randrange(3) for _ in range(700)])
            a.truncate(200)
            a.truncate(500)  # beyond the end: no effect
            b.append(text[:200])
            for t in text[200:]:
                a.append([t]), b.append([t])
                self.assertEqual(a.draft(), b.draft())  # few probes, so slot contents matter too
            a.truncate(0)
            self.assertEqual((len(a), a.draft()), (0, ([], 0, 0)))

    def test_copy_continues_into_itself(self):
        with Ngram(self.lib, capacity=64) as ng:
            ng.append([5, 1, 2, 3, 1, 2, 3])
            self.assertEqual(ng.draft(8), ([1, 2, 3, 1, 2, 3, 1, 2], 4, 3))
            self.assertEqual(ng.draft(2)[0], [1, 2])
            self.assertEqual(ng.draft(0), ([], 4, 3))

    def test_prefers_long_then_recent(self):
        with Ngram(self.lib, capacity=64) as ng:
            ng.append([1, 2, 3, 70, 9, 2, 3, 80, 9, 2, 3, 81, 1, 2, 3])
            self.assertEqual(ng.draft(1), ([70], 3, 3))
            ng.append([90, 2, 3])
            self.assertEqual(ng.draft(1), ([90], 15, 2))

    def test_window(self):
        with Ngram(self.lib, capacity=64, max_draft=12) as ng:
            ng.append([1] * 40)
            sizes = []
            for accepted in (0, None, None, None, None, None, 4):
                n = len(ng.draft()[0])
                sizes.append(n)
                ng.feedback(n, n if accepted is None else accepted)
            ng.feedback(0, 0)
            self.assertEqual(sizes + [len(ng.draft()[0])], [12, 1, 2, 4, 8, 12, 12, 5])

    def test_limits(self):
        for bad in (dict(capacity=0), dict(capacity=(1 << 30) + 1), dict(capacity=8, min_match=9, index_match=8),
                    dict(capacity=8, index_match=8, max_match=7), dict(capacity=8, min_match=1, index_match=256)):
            with self.assertRaises(ValueError):
                Ngram(self.lib, **bad)
        self.assertIsNone(self.lib.nabi_ngram_new(None))
        self.lib.nabi_ngram_free(None)
        with Ngram(self.lib, capacity=5) as ng:
            self.assertEqual(ng.append([1, 2, 1]), 0)
            self.assertEqual(ng.append([2, 1, 2]), -1)
            self.assertEqual(ng.append([2, -1]), -1)
            self.assertEqual(len(ng), 3)
            self.assertEqual(ng.append([2, 0x7FFFFFFF]), 0)
            self.assertEqual(len(ng), 5)
        with Ngram(self.lib, capacity=1) as ng:
            self.assertEqual((ng.append([4]), ng.draft()), (0, ([], 0, 0)))
        with Ngram(self.lib, capacity=1 << 17) as ng:
            self.assertLess(self.lib.nabi_ngram_bytes(ng.h), 5 << 20)


class Verifier(Base):
    def test_step_is_exact(self):
        """Drive every equally likely draw: token v must come out exactly w[v] times."""
        r = random.Random(3)
        cases = [[1], [0, 5, 0], [3, 0, 7, 1], [1000, 1, 1]] + [[r.randrange(40) for _ in range(9)] for _ in range(8)]
        for w in cases:
            total = sum(w)
            for draft in range(-1, len(w)):
                counts = Counter()
                for u in range(total):
                    rng = rng_yielding(total + u)  # u modulo total, and never redrawn
                    counts[self.lib.nabi_ngram_step(C.byref(rng), u32(w), len(w), draft)] += 1
                self.assertEqual(counts, Counter({v: n for v, n in enumerate(w) if n}), (w, draft))

    def test_biased_words_are_redrawn(self):
        w = [1, 1, 1]  # 2^64 mod 3 = 1, so the word 0 must be skipped
        rng = rng_yielding(0)
        start = rng.state
        self.lib.nabi_ngram_step(C.byref(rng), u32(w), 3, -1)
        self.assertEqual(rng.state, (start + 2 * GOLDEN) & M64)

    def test_totals_beyond_32_bits(self):
        w, big = u32([0xFFFFFFFF] * 3), 0xFFFFFFFF
        for u, plain, drafted in ((0, 0, 1), (big, 1, 0), (2 * big, 2, 2), (3 * big - 1, 2, 2)):
            for draft, want in ((-1, plain), (1, drafted)):
                self.assertEqual(self.lib.nabi_ngram_step(C.byref(rng_yielding(3 * big + u)), w, 3, draft), want)

    def test_errors_leave_rng_alone(self):
        def verify(rows, draft, vocab=3):
            rng, out = Rng(77), (C.c_int32 * 8)()
            rc = self.lib.nabi_ngram_verify(C.byref(rng), u32(sum(rows, [])), i32(draft), len(draft), vocab, out)
            return rc, rng.state == 77
        sure = [0, 1, 0]
        self.assertEqual(verify([sure, [0, 0, 0]], [1]), (-1, True))
        self.assertEqual(verify([sure, sure], [3]), (-1, True))
        self.assertEqual(verify([sure, sure], [-1]), (-1, True))
        self.assertEqual(verify([[]], [], 0), (-1, True))
        self.assertEqual(verify([sure, sure], [1]), (2, False))
        self.assertEqual(verify([sure, [0, 0, 0]], [2]), (1, False))  # later rows are not read

        out = (C.c_int32 * 2)()
        self.assertEqual(self.lib.nabi_ngram_verify_sampled(SAMPLER(lambda _, i: -1 if i else 4), None,
                                                            i32([4]), 1, out), -1)

    def generate(self, seed, prompt, n, coupled):
        """n tokens by speculative cycles; returns (tokens, accepted drafts)."""
        ctx, end, accepted = list(prompt), len(prompt) + n, 0
        rng = Rng(seed)
        with Ngram(self.lib, capacity=end + 8, min_match=1, max_draft=4) as ng:
            ng.append(ctx)
            while len(ctx) < end:
                draft = ng.draft()[0]
                rows = [model(ctx + draft[:i]) for i in range(len(draft) + 1)]
                out = (C.c_int32 * len(rows))()
                if coupled:
                    k = self.lib.nabi_ngram_verify_sampled(
                        SAMPLER(lambda _, i: self.lib.nabi_ngram_step(C.byref(rng), u32(rows[i]), 3, -1)),
                        None, i32(draft), len(draft), out)
                else:
                    k = self.lib.nabi_ngram_verify(C.byref(rng), u32(sum(rows, [])), i32(draft), len(draft), 3, out)
                accepted += k - 1
                ctx += out[:k]
                ng.append(out[:min(k, end + 8 - len(ng))])
                ng.feedback(len(draft), k - 1)
        return ctx[len(prompt):end], accepted

    def test_sampled_verifier_reproduces_plain_decoding(self):
        for seed in range(40):
            rng, ctx = Rng(seed), [0, 1, 2, 0, 1]
            for _ in range(60):
                ctx.append(self.lib.nabi_ngram_step(C.byref(rng), u32(model(ctx)), 3, -1))
            tokens, accepted = self.generate(seed, [0, 1, 2, 0, 1], 60, True)
            self.assertEqual(tokens, ctx[5:])
            self.assertGreater(accepted, 5)

    def test_rejection_verifier_keeps_the_joint_law(self):
        """Chi-square of whole 3-token replies against their exact probabilities. Fixed seeds."""
        prompt, runs = [0, 1, 2, 0, 1], 12000
        law = {(): 1.0}
        for _ in range(3):
            law = {s + (v,): m * w / sum(row) for s, m in law.items()
                   for row in [model(prompt + list(s))] for v, w in enumerate(row) if w}
        counts, accepted = Counter(), 0
        for seed in range(runs):
            tokens, a = self.generate(seed * 0x1234567, prompt, 3, False)
            counts[tuple(tokens)] += 1
            accepted += a
        self.assertLessEqual(set(counts), set(law))
        self.assertGreater(accepted, runs // 5)
        self.assertGreater(len(law), 8)
        chi2 = sum((counts[s] - runs * m) ** 2 / (runs * m) for s, m in law.items())
        dof = len(law) - 1
        self.assertLess(chi2, dof + 4 * (2 * dof) ** 0.5)


class Speed(Base):
    def test_tokens_per_pass(self):
        got = {}
        for name, (prompt, reply) in workloads().items():
            tokens, count = passes(self.lib, prompt, reply)
            got[name] = tokens / count
        self.assertGreater(got["code edit"], 5)
        self.assertGreater(got["JSON edit"], 5)
        self.assertGreater(got["JSON, empty prompt"], 2)
        self.assertGreaterEqual(got["random words"], 1)

    def test_lookup_below_5_us(self):
        """128K-token context. Medians, so that other load on the machine does not decide."""
        for case, r in bench(self.tmp.name).items():
            self.assertLess(r["p50"], 5000, case)

    def test_address_sanitizer(self):
        c, exe = Path(self.tmp.name) / "asan.c", Path(self.tmp.name) / "asan"
        c.write_text(BENCH.replace("131072", "3000").replace("16u << 20", "1u << 12"))
        compile_c("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", c, SOURCE, "-o", exe)
        subprocess.run([exe], check=True, capture_output=True)


def report():
    with tempfile.TemporaryDirectory() as d:
        lib = load(d)
        for case, r in bench(d).items():
            print(f"{case:18} p50 {r['p50']:5} ns   p95 {r['p95']:5} ns   p99 {r['p99']:5} ns   "
                  f"append {r['append']:.0f} ns/token")
        for name, (prompt, reply) in workloads().items():
            tokens, count = passes(lib, prompt, reply)
            print(f"{name:18} {tokens} tokens in {count} passes: {tokens / count:.2f} per pass")


if __name__ == "__main__":
    report() if "--report" in sys.argv else unittest.main()
