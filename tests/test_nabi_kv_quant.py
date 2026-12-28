"""src/nabi_kv_quant.c: page format, error bounds, AVX2 against portable code, memory plan.

    /usr/bin/python3 -m unittest tests/test_nabi_kv_quant.py
    /usr/bin/python3 tests/test_nabi_kv_quant.py --bench     (single-thread CPU time)

Data is synthetic: these tests show that the arithmetic is right, not what 4-bit keys and values do to
the output of a real model. Standard library only.
"""
import ctypes as C
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/nabi_kv_quant.c"
CC = os.environ.get("CC", "gcc")
FLAGS = ["-std=c11", "-O3", "-Wall", "-Wextra", "-Wpedantic", "-Werror", f"-I{ROOT}/include"]
BUILDS = {
    "simd": [],
    "portable": ["-DNABI_NO_SIMD"],
    "native": ["-march=native"],
    "ubsan": ["-fsanitize=undefined", "-fsanitize-undefined-trap-on-error"],
    "ubsan-portable": ["-DNABI_NO_SIMD", "-fsanitize=undefined", "-fsanitize-undefined-trap-on-error"],
}
Q4, Q8 = 4, 8
TOKENS, BLOCK, MAX_DIM = 16, 64, 512
F32_EPS = 2.0 ** -23
GUARD = 64


class Query(C.Structure):
    _fields_ = [("code", C.c_int16 * MAX_DIM), ("step", C.c_float * (MAX_DIM // BLOCK)),
                ("sum", C.c_float * (MAX_DIM // BLOCK)), ("dim", C.c_uint32), ("format", C.c_int)]


class Shape(C.Structure):
    _fields_ = [(n, C.c_uint32) for n in ("layers", "kv_heads", "head_dim")] + [("key", C.c_int), ("value", C.c_int)]


class Plan(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in ("key_page", "value_page", "frame", "frames", "tokens", "bytes")]


def floats(x):
    return (C.c_float * len(x))(*x)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def softmax(x):
    top = max(x)
    e = [math.exp(v - top) for v in x]
    return [v / sum(e) for v in e]


def load(path):
    lib = C.CDLL(str(path))
    p, size, fp = C.c_void_p, C.c_size_t, C.POINTER(C.c_float)
    for name, res, args in (
            ("page_bytes", size, [C.c_int, size]),
            ("store", C.c_int, [C.c_int, size, p, size, fp]),
            ("load", C.c_int, [C.c_int, size, p, size, fp]),
            ("query_init", C.c_int, [C.POINTER(Query), C.c_int, size, fp]),
            ("score", C.c_int, [C.POINTER(Query), p, size, C.c_float, fp]),
            ("accumulate", C.c_int, [C.c_int, size, p, size, fp, fp]),
            ("make_plan", C.c_int, [C.POINTER(Shape), C.c_uint64, C.POINTER(Plan)]),
            ("offset", C.c_uint64, [C.POINTER(Shape), C.POINTER(Plan), C.c_uint32, C.c_int, C.c_uint32])):
        f = getattr(lib, "nabi_kvq_" + name)
        f.restype, f.argtypes = res, args
    return lib


def setUpModule():
    global TMP, LIBS, LIB
    TMP = tempfile.TemporaryDirectory()
    LIBS = {}
    for name, extra in BUILDS.items():
        out = Path(TMP.name) / f"{name}.so"
        r = subprocess.run([CC, *FLAGS, *extra, "-shared", "-fPIC", str(SRC), "-o", str(out)],
                           capture_output=True, text=True)
        if r.returncode or r.stderr:
            raise AssertionError(f"build {name}:\n{r.stderr}")
        LIBS[name] = load(out)
    LIB = LIBS["simd"]


def tearDownModule():
    TMP.cleanup()


def vectors(rng, dim, n=TOKENS, offset=0.0, spread=1.0):
    """Gaussian vectors with a few channels far from zero, as keys of real models have."""
    shift = [offset + (rng.choice((-12, 12)) if rng.random() < 0.03 else 0) for _ in range(dim)]
    return [[f32(s + rng.gauss(0, spread)) for s in shift] for _ in range(n)]


class Page:
    def __init__(self, lib, fmt, dim, rows=()):
        self.lib, self.fmt, self.dim, self.n = lib, fmt, dim, 0
        self.size = lib.nabi_kvq_page_bytes(fmt, dim)
        self.buf = (C.c_uint8 * (self.size + 2 * GUARD)).from_buffer_copy(b"\xa5" * (self.size + 2 * GUARD))
        self.ptr = C.addressof(self.buf) + GUARD
        for x in rows:
            self.append(x)

    def append(self, x):
        assert self.lib.nabi_kvq_store(self.fmt, self.dim, self.ptr, self.n, floats(x)) == 0
        self.n += 1

    @property
    def data(self):
        return bytes(self.buf)[GUARD:-GUARD]

    def params(self, t):
        """[(step, lo)] of the blocks of token t, read as the header documents them."""
        nb = self.dim // BLOCK
        h = struct.unpack(f"<{2 * nb * TOKENS}e", self.data[:4 * nb * TOKENS])
        return [(h[b * TOKENS + t], h[(nb + b) * TOKENS + t]) for b in range(nb)]

    def codes(self, t):
        nb, row = self.dim // BLOCK, self.dim * self.fmt // 8
        raw = self.data[4 * nb * TOKENS + t * row:][:row]
        if self.fmt == Q8:
            return list(raw)
        return [c for b in range(nb) for half in (raw[32 * b:32 * b + 32],)
                for c in [v & 15 for v in half] + [v >> 4 for v in half]]

    def row(self, t):
        out = (C.c_float * self.dim)()
        assert self.lib.nabi_kvq_load(self.fmt, self.dim, self.ptr, t, out) == 0
        return list(out)

    def score(self, query, n=None, factor=1.0):
        q, out = Query(), floats([-77.0] * (TOKENS + 1))
        assert self.lib.nabi_kvq_query_init(q, self.fmt, self.dim, floats(query)) == 0
        assert self.lib.nabi_kvq_score(q, self.ptr, self.n if n is None else n, factor, out) == 0
        return list(out)

    def accumulate(self, weights, start=0.0):
        out = floats([start] * self.dim + [-77.0])
        assert self.lib.nabi_kvq_accumulate(self.fmt, self.dim, self.ptr, len(weights), floats(weights), out) == 0
        return list(out)


class FormatTest(unittest.TestCase):
    def test_sizes(self):
        size = LIB.nabi_kvq_page_bytes
        self.assertEqual((size(Q4, 128), size(Q8, 128)), (1152, 2176))
        for dim in range(64, MAX_DIM + 1, 64):
            self.assertEqual(size(Q4, dim) * 8, 4.5 * 16 * dim)
            self.assertEqual(size(Q8, dim) * 8, 8.5 * 16 * dim)
            self.assertEqual(size(Q4, dim) % 64, 0)
        for fmt, dim in ((Q4, 0), (Q4, 32), (Q8, 100), (Q4, 576), (5, 128), (0, 128)):
            self.assertEqual(size(fmt, dim), 0)

    def test_layout_and_error_bound(self):
        rng = random.Random(1)
        cases = [vectors(rng, 128, 4, off, s) for off, s in ((0, 1), (50, 0.01), (-3000, 5), (0, 1e-6), (0, 9000))]
        cases.append([[0.0] * 128, [-0.0] * 128, [f32(0.1)] * 128, [f32(-1e-9)] * 128])
        cases.append([[65504.0, -65504.0] * 64, [65504.0] * 128, [-65504.0] * 128, [1e-40] * 127 + [3.0]])
        for fmt in (Q4, Q8):
            for rows in cases:
                page = Page(LIB, fmt, 128, rows)
                for t, x in enumerate(rows):
                    params, codes, y = page.params(t), page.codes(t), page.row(t)
                    for i, v in enumerate(x):
                        step, lo = params[i // BLOCK]
                        self.assertLessEqual(lo, v)
                        self.assertEqual(y[i], f32(lo + f32(step * codes[i])))
                        slack = 4 * F32_EPS * max(abs(lo), abs(v), step)
                        self.assertLessEqual(abs(y[i] - v), step / 2 + slack)

    def test_steps_are_tight(self):
        """The step is the block's range over the number of levels, up to binary16 rounding."""
        for fmt, top in ((Q4, 15), (Q8, 255)):
            x = vectors(random.Random(2), 128, 1)[0]
            page = Page(LIB, fmt, 128, [x])
            for b, (step, lo) in enumerate(page.params(0)):
                block = x[b * BLOCK:][:BLOCK]
                exact = (max(block) - min(block)) / top
                self.assertTrue(exact * (1 - 1e-6) <= step <= exact * 1.01 + abs(lo) * 2 ** -9 / top)
                self.assertEqual(max(page.codes(0)[b * BLOCK:][:BLOCK]), top)

    def test_slots_are_independent(self):
        rows = vectors(random.Random(3), 192)
        for fmt in (Q4, Q8):
            full = Page(LIB, fmt, 192, rows)
            shuffled = Page(LIB, fmt, 192)
            for t in random.Random(4).sample(range(TOKENS), TOKENS):
                shuffled.n = t
                shuffled.append(rows[t])
            self.assertEqual(full.data, shuffled.data)
            for page in (full, shuffled):
                raw = bytes(page.buf)
                self.assertEqual(raw[:GUARD] + raw[-GUARD:], b"\xa5" * 2 * GUARD)

    def test_rejected_input(self):
        page = Page(LIB, Q4, 128, vectors(random.Random(5), 128))
        before, good = page.data, floats([1.0] * 128)
        for bad in (math.nan, math.inf, -math.inf, 65505.0, -7e4):
            for at in (0, 127):
                x = [0.0] * 128
                x[at] = bad
                self.assertEqual(LIB.nabi_kvq_store(Q4, 128, page.ptr, 0, floats(x)), -1)
        self.assertEqual(LIB.nabi_kvq_store(Q4, 128, page.ptr, 16, good), -1)
        self.assertEqual(LIB.nabi_kvq_store(Q4, 100, page.ptr, 0, good), -1)
        self.assertEqual(LIB.nabi_kvq_load(Q4, 128, page.ptr, 16, good), -1)
        self.assertEqual(page.data, before)
        q = Query()
        self.assertEqual(LIB.nabi_kvq_query_init(q, Q4, 128, floats([math.nan] * 128)), -1)
        self.assertEqual(LIB.nabi_kvq_query_init(q, Q4, 128, floats([2e30] * 128)), -1)
        self.assertEqual(LIB.nabi_kvq_query_init(q, 5, 128, good), -1)
        self.assertEqual(LIB.nabi_kvq_query_init(q, Q4, 128, good), 0)
        self.assertEqual(LIB.nabi_kvq_score(q, page.ptr, 17, 1.0, good), -1)
        self.assertEqual(LIB.nabi_kvq_accumulate(Q4, 128, page.ptr, 17, good, good), -1)


class KernelTest(unittest.TestCase):
    def test_score_is_the_dot_product_with_the_stored_keys(self):
        rng = random.Random(6)
        for fmt, levels in ((Q4, 127), (Q8, 32767)):
            for dim in (64, 128, 512):
                page = Page(LIB, fmt, dim, vectors(rng, dim))
                query = vectors(rng, dim, 1)[0]
                score = page.score(query, factor=0.5)
                for t in range(TOKENS):
                    y, params = page.row(t), page.params(t)
                    # the query is off by at most half its step in each channel, times step * code
                    bound = 0
                    for b, (step, _) in enumerate(params):
                        qstep = max(map(abs, query[b * BLOCK:][:BLOCK])) / levels
                        bound += qstep / 2 * step * sum(page.codes(t)[b * BLOCK:][:BLOCK])
                    slack = 1e-5 * math.fsum(abs(a * b) for a, b in zip(query, y))
                    self.assertLessEqual(abs(2 * score[t] - dot(query, y)), bound + slack)

    def test_largest_codes_do_not_overflow(self):
        for name, lib in LIBS.items():
            for fmt in (Q4, Q8):
                for sign in (1, -1):
                    # lo = 0 and every other channel at the largest code
                    page = Page(lib, fmt, 512, [[0.0] + [30000.0] * 511] * TOKENS)
                    score = page.score([sign * 3.0] * 512)
                    for s in score[:TOKENS]:
                        self.assertAlmostEqual(s / (sign * 3.0 * 30000 * 511), 1, delta=2e-3, msg=(name, fmt))

    def test_accumulate(self):
        rng = random.Random(7)
        for fmt in (Q4, Q8):
            for n in (0, 1, 7, 16):
                page = Page(LIB, fmt, 192, vectors(rng, 192))
                w = [f32(rng.random() / 16) for _ in range(n)]
                rows = [page.row(t) for t in range(n)]
                out = page.accumulate(w, 0.25)
                for i in range(192):
                    self.assertAlmostEqual(out[i], 0.25 + dot(w, [r[i] for r in rows]), delta=2e-5)
                self.assertEqual(out[192], -77.0)

    def test_partial_page(self):
        """Slots that were never written are not used, whatever they contain."""
        rng = random.Random(8)
        rows, query = vectors(rng, 128), vectors(rng, 128, 1)[0]
        for lib in LIBS.values():
            for fmt in (Q4, Q8):
                full = Page(lib, fmt, 128, rows).score(query)
                for n in range(TOKENS + 1):
                    page = Page(lib, fmt, 128, rows[:n])
                    got = page.score(query)
                    self.assertEqual(got[:n], full[:n])
                    self.assertEqual(got[n:], [-77.0] * (TOKENS + 1 - n))

    def test_builds_agree_bit_for_bit(self):
        rng = random.Random(9)
        for fmt in (Q4, Q8):
            for dim, offset, spread in ((64, 0, 1), (128, 3, 0.1), (128, 0, 1e-6), (512, -100, 500)):
                rows, query = vectors(rng, dim, 16, offset, spread), vectors(rng, dim, 1)[0]
                w = [rng.random() for _ in range(13)]
                seen = {}
                for name, lib in LIBS.items():
                    page = Page(lib, fmt, dim, rows)
                    seen[name] = (page.data, struct.pack("17f", *page.score(query, 13, 0.0884)),
                                  struct.pack(f"{dim + 1}f", *page.accumulate(w)))
                for name, got in seen.items():
                    self.assertEqual(got, seen["portable"], (name, fmt, dim))

    def test_zero_and_tiny_queries(self):
        page = Page(LIB, Q4, 128, vectors(random.Random(10), 128))
        self.assertEqual(page.score([0.0] * 128)[:16], [0.0] * 16)
        self.assertTrue(all(abs(s) < 1e-30 for s in page.score([1e-38] * 128)[:16]))

    def test_attention_error(self):
        """A whole attention head over 256 tokens against exact arithmetic on the original vectors."""
        rng = random.Random(11)
        dim, n, factor = 128, 256, 128 ** -0.5
        keys, values = vectors(rng, dim, n), vectors(rng, dim, n)
        query = [f32(a + rng.gauss(0, 0.5)) for a in keys[100]]
        p = softmax([factor * dot(query, k) for k in keys])
        want = [dot(p, [v[i] for v in values]) for i in range(dim)]
        error = {}
        for fmt in (Q4, Q8):
            score, out = [], [0.0] * dim
            pages = [Page(LIB, fmt, dim, keys[i:i + TOKENS]) for i in range(0, n, TOKENS)]
            for page in pages:
                score += page.score(query, factor=factor)[:TOKENS]
            w = softmax(score)
            for i in range(0, n, TOKENS):
                part = Page(LIB, fmt, dim, values[i:i + TOKENS]).accumulate(w[i:i + TOKENS])
                out = [a + b for a, b in zip(out, part)]
            error[fmt] = math.sqrt(dot(*[[a - b for a, b in zip(out, want)]] * 2) / dot(want, want))
        # Over seeds: Q4 0.10 to 0.16, Q8 0.005 to 0.012, as rounding errors of step / sqrt(12) predict.
        self.assertLess(error[Q4], 0.2)
        self.assertLess(error[Q8], 0.02)
        self.assertLess(error[Q8], error[Q4] / 5)


class PlanTest(unittest.TestCase):
    BUDGET = 240_000_000
    F16_TOKEN = 40 * 2 * 8 * 128 * 2  # Qwen3-14B: layers, K and V, KV heads, head_dim, bytes

    def plan(self, key, value, budget=BUDGET):
        shape, plan = Shape(40, 8, 128, key, value), Plan()
        self.assertEqual(LIB.nabi_kvq_make_plan(shape, budget, plan), 0)
        return shape, plan

    def test_resident_tokens_in_240_mb(self):
        self.assertEqual(self.BUDGET // (64 * self.F16_TOKEN) * 64, 1408)  # nabi_run.h, 64-token F16 pages
        tokens = {f: self.plan(*f)[1].tokens for f in ((Q4, Q4), (Q8, Q4), (Q8, Q8))}
        self.assertEqual(tokens, {(Q4, Q4): 5200, (Q8, Q4): 3600, (Q8, Q8): 2752})
        plan = self.plan(Q4, Q4)[1]
        self.assertLessEqual(plan.bytes, self.BUDGET)
        self.assertGreater(TOKENS * self.F16_TOKEN / plan.frame, 3.5)
        self.assertGreater(plan.tokens / 1408, 3.5)

    def test_offsets_tile_the_frame(self):
        shape, plan = self.plan(Q8, Q4)
        end = 0
        for layer in range(40):
            for value in (0, 1):
                for head in range(8):
                    self.assertEqual(LIB.nabi_kvq_offset(shape, plan, layer, value, head), end)
                    end += plan.value_page if value else plan.key_page
        self.assertEqual(end, plan.frame)

    def test_limits(self):
        self.assertEqual(self.plan(Q4, Q4, 0)[1].tokens, 0)
        frame = self.plan(Q4, Q4)[1].frame
        self.assertEqual(self.plan(Q4, Q4, frame - 1)[1].frames, 0)
        self.assertEqual(self.plan(Q4, Q4, frame)[1].frames, 1)
        for bad in ((0, 8, 128, Q4, Q4), (40, 0, 128, Q4, Q4), (40, 8, 100, Q4, Q4), (40, 8, 128, 3, Q4)):
            self.assertEqual(LIB.nabi_kvq_make_plan(Shape(*bad), 1 << 30, Plan()), -1)


BENCH = r"""
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "nabi_kv_quant.h"
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return (double)t.tv_sec * 1e9 + (double)t.tv_nsec;
}
int main(void) {
    enum { D = 128, PAGES = 320 }; /* 5120 tokens of one head */
    static float x[D], score[16], out[D];
    for (int f = 4; f <= 8; f += 4) {
        const nabi_kvq_format fmt = (nabi_kvq_format)f;
        const size_t size = nabi_kvq_page_bytes(fmt, D);
        char *mem = aligned_alloc(64, PAGES * size);
        double best[3] = {1e30, 1e30, 1e30}, sink = 0;
        nabi_kvq_query q;
        if (!mem) return 1;
        for (int rep = 0; rep < 200; rep++) {
            double t[4];
            for (int i = 0; i < D; i++) x[i] = (float)rand() / (float)RAND_MAX - 0.5f;
            t[0] = now();
            for (int p = 0; p < PAGES * 16; p++) nabi_kvq_store(fmt, D, mem + p / 16 * (long)size, p % 16, x);
            nabi_kvq_query_init(&q, fmt, D, x);
            t[1] = now();
            for (int p = 0; p < PAGES; p++) nabi_kvq_score(&q, mem + p * (long)size, 16, 0.1f, score), sink += score[3];
            t[2] = now();
            for (int p = 0; p < PAGES; p++) nabi_kvq_accumulate(fmt, D, mem + p * (long)size, 16, score, out);
            t[3] = now();
            sink += out[5];
            for (int i = 0; i < 3; i++) if (t[i + 1] - t[i] < best[i]) best[i] = t[i + 1] - t[i];
        }
        printf("Q%d_0  ns per 128-channel vector: store %.1f  score %.2f  accumulate %.2f%s\n", f,
               best[0] / (PAGES * 16), best[1] / (PAGES * 16), best[2] / (PAGES * 16), sink == 0.123 ? "!" : "");
        free(mem);
    }
    return 0;
}
"""


def bench():
    with tempfile.TemporaryDirectory() as tmp:
        main = Path(tmp) / "bench.c"
        main.write_text(BENCH)
        for name in ("simd", "portable"):
            exe = Path(tmp) / name
            subprocess.run([CC, *FLAGS, *BUILDS[name], str(main), str(SRC), "-o", str(exe)], check=True)
            print(name, flush=True)
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    bench() if "--bench" in sys.argv else unittest.main()
