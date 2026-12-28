"""Sampler and logit processors against a naive Python model (include/nabi_sample.h).

    /usr/bin/python3 -m unittest tests/test_nabi_sample.py
    /usr/bin/python3 tests/test_nabi_sample.py --report      (latency at a 151936-token vocabulary)

Standard library and a C compiler only.
"""
import ctypes as C
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/nabi_sample.c"
M64 = (1 << 64) - 1
INF, NAN = math.inf, math.nan
E_NAN, E_INF, E_EMPTY, E_INVALID = -1, -2, -3, -4
GUARD = 64


class Config(C.Structure):
    _fields_ = [("vocab", C.c_uint32), ("top_k", C.c_uint32), ("temperature", C.c_float),
                ("top_p", C.c_float), ("min_p", C.c_float), ("penalty_window", C.c_uint32),
                ("repeat_penalty", C.c_float), ("frequency_penalty", C.c_float),
                ("presence_penalty", C.c_float), ("mirostat", C.c_uint32),
                ("mirostat_tau", C.c_float), ("mirostat_eta", C.c_float),
                ("reject_neg_inf", C.c_uint32), ("seed", C.c_uint64)]


class Rng(C.Structure):
    _fields_ = [("s", C.c_uint64 * 4)]


def cc(*args):
    subprocess.run([os.environ.get("CC", "gcc"), "-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
                    f"-I{ROOT / 'include'}", *map(str, args), "-lm"], check=True)


def bind(path):
    lib = C.CDLL(str(path))
    for name, result, *args in (
            ("rng_seed", None, C.POINTER(Rng), C.c_uint64),
            ("rng_next", C.c_uint64, C.POINTER(Rng)),
            ("defaults", Config, C.c_uint32),
            ("bytes", C.c_size_t, C.POINTER(Config)),
            ("init", C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(Config)),
            ("reset", None, C.c_void_p, C.c_uint64),
            ("accept", C.c_int, C.c_void_p, C.c_uint32),
            ("probs", C.c_int32, C.c_void_p, C.c_void_p, C.c_void_p),
            ("bad_token", C.c_uint32, C.c_void_p),
            ("mu", C.c_double, C.c_void_p)):
        f = getattr(lib, "nabi_sample_" + name)
        f.restype, f.argtypes = result, args
    lib.nabi_sample.restype, lib.nabi_sample.argtypes = C.c_int32, [C.c_void_p, C.c_void_p]
    return lib


def setUpModule():
    global LIB, TMP
    TMP = tempfile.TemporaryDirectory()
    path = Path(TMP.name) / "sample.so"
    cc("-O3", "-fsanitize=undefined", "-fno-sanitize-recover=all", "-fPIC", "-shared", SOURCE, "-o", path)
    LIB = bind(path)


def tearDownModule():
    TMP.cleanup()


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def floats(values):
    return (C.c_float * len(values))(*values)


def config(vocab, /, **fields):
    c = LIB.nabi_sample_defaults(vocab)
    for k, v in fields.items():
        setattr(c, k, v)
    return c


class Sampler:
    """The C sampler in exactly the memory it asked for, with a guard after it."""

    def __init__(self, vocab, **fields):
        self.c = config(vocab, **fields)
        self.bytes = LIB.nabi_sample_bytes(self.c)
        assert self.bytes, "invalid config"
        self.memory = (C.c_uint64 * ((self.bytes + GUARD) // 8 + 1))()
        C.memset(self.memory, 0xA5, C.sizeof(self.memory))
        self.s = LIB.nabi_sample_init(self.memory, self.bytes, self.c)
        assert self.s

    def accept(self, *tokens):
        for t in tokens:
            assert LIB.nabi_sample_accept(self.s, t) == 0

    def sample(self, logits):
        return LIB.nabi_sample(self.s, logits if isinstance(logits, C.Array) else floats(logits))

    def probs(self, logits):
        out = (C.c_float * self.c.vocab)()
        rc = LIB.nabi_sample_probs(self.s, floats(logits), out)
        return rc if rc < 0 else list(out)

    def state(self):
        return bytes(C.string_at(self.memory, self.bytes))

    def guard_ok(self):
        return set(C.string_at(C.addressof(self.memory) + self.bytes, GUARD)) == {0xA5}


class PyRng:
    def __init__(self, seed):
        self.s = []
        for _ in range(4):
            seed = (seed + 0x9E3779B97F4A7C15) & M64
            z = (seed ^ seed >> 30) * 0xBF58476D1CE4E5B9 & M64
            z = (z ^ z >> 27) * 0x94D049BB133111EB & M64
            self.s.append(z ^ z >> 31)

    def next(self):
        rotl = lambda x, k: (x << k | x >> (64 - k)) & M64
        s = self.s
        result = rotl(s[1] * 5 & M64, 7) * 9 & M64
        t = s[1] << 17 & M64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 45)
        return result


def model(c, logits, history=(), mu=None):
    """The documented pipeline, written the slow and obvious way. Returns {token: probability}."""
    counts = Counter(history[-c.penalty_window:] if c.penalty_window else ())
    seen = {}
    for i, l in enumerate(logits):
        if l == -INF:
            continue
        if counts[i]:
            l = l / c.repeat_penalty if l > 0 else l * c.repeat_penalty
            l -= counts[i] * c.frequency_penalty + c.presence_penalty
        seen[i] = l
    order = sorted(seen, key=lambda i: (-seen[i], i))
    if c.temperature == 0:
        return {order[0]: 1.0}
    if c.top_k:
        order = order[:c.top_k]
    w = {i: math.exp((seen[i] - seen[order[0]]) / c.temperature) for i in order}
    total = math.fsum(w.values())
    if c.mirostat:
        order = [i for i in order if w[i] > 0 and -math.log2(w[i] / total) <= mu] or order[:1]
    else:
        keep, mass = [], 0
        for i in order:
            if keep and mass >= c.top_p * total:
                break
            mass += w[i]
            keep.append(i)
        order = [i for i in keep if w[i] >= c.min_p] if c.top_p < 1 else [i for i in order if w[i] >= c.min_p]
    total = math.fsum(w[i] for i in order)
    return {i: w[i] / total for i in order}


class TestRng(unittest.TestCase):
    def test_published_vector(self):
        r = Rng((1, 2, 3, 4))
        self.assertEqual([LIB.nabi_sample_rng_next(r) for _ in range(4)],
                         [11520, 0, 1509978240, 1215971899390074240])

    def test_seeding(self):
        r = Rng()
        LIB.nabi_sample_rng_seed(r, 1234567)
        self.assertEqual(r.s[0], 6457827717110365317)  # splitmix64 reference output
        for seed in (0, 1, 1234567, M64):
            LIB.nabi_sample_rng_seed(r, seed)
            p = PyRng(seed)
            self.assertEqual([LIB.nabi_sample_rng_next(r) for _ in range(1000)], [p.next() for _ in range(1000)])


class TestDistribution(unittest.TestCase):
    def check(self, s, logits, history=(), mu=None):
        got = s.probs(logits)
        want = model(s.c, logits, history, mu)
        self.assertIsInstance(got, list, got)
        for i, p in enumerate(got):
            self.assertAlmostEqual(p, want.get(i, 0), delta=1e-6)
            self.assertEqual(p > 0, f32(want.get(i, 0)) > 0, (i, p, want.get(i)))
        self.assertTrue(s.guard_ok())

    def test_random_configs_match_the_model(self):
        r = random.Random(1)
        for _ in range(3000):
            vocab = r.choice((1, 2, 3, 7, 40, 200))
            on = lambda value, off: value if r.random() < 0.5 else off
            penalties = r.random() < 0.5
            s = Sampler(vocab, temperature=r.choice((0, 0.3, 1, 1, 2.5)), top_k=on(r.randint(1, vocab + 2), 0),
                        top_p=on(r.random(), 1), min_p=on(r.random() ** 3, 0),
                        penalty_window=r.randint(1, 12) if penalties else 0,
                        repeat_penalty=on(r.uniform(0.5, 2), 1) if penalties else 1,
                        frequency_penalty=on(r.uniform(-1, 1), 0) if penalties else 0,
                        presence_penalty=on(r.uniform(-1, 1), 0) if penalties else 0)
            logits = [f32(r.gauss(0, 3)) for _ in range(vocab)]
            for i in range(vocab):
                if r.random() < 0.1:
                    logits[i] = -INF
            logits[r.randrange(vocab)] = 1.0
            history = [r.randrange(vocab) for _ in range(r.randint(0, 30))]
            s.accept(*history)
            self.check(s, logits, history)

    def test_top_p_sees_mass_that_min_p_drops(self):
        # 1 + 0.3 + 1000 * 0.001 = 2.3: the second token is inside top_p only because of the tail.
        logits = [0, math.log(0.3)] + [math.log(0.001)] * 1000
        for top_p in (0.43, 0.44, 0.5, 0.56, 0.9):
            self.check(Sampler(1002, top_p=top_p, min_p=0.01), logits)

    def test_ties_go_to_the_lowest_ids(self):
        logits = [0, 1, 1, 1, 1, 0]
        self.assertEqual(Sampler(6, temperature=0).sample(logits), 1)
        self.assertEqual(Sampler(6, top_k=2).probs(logits), [0, .5, .5, 0, 0, 0])
        self.assertEqual(Sampler(6, top_p=0).probs(logits), [0, 1, 0, 0, 0, 0])
        self.assertEqual(Sampler(6, min_p=1).probs(logits), [0, .25, .25, .25, .25, 0])

    def test_penalties_by_hand(self):
        s = Sampler(4, penalty_window=3, repeat_penalty=2, frequency_penalty=0.5, presence_penalty=0.25,
                    temperature=1)
        s.accept(3, 0, 1, 1)  # the 3 has left the window
        x = [2 / 2 - 0.75, -1 * 2 - 1.25, 0, 0]
        z = sum(map(math.exp, x))
        for got, v in zip(s.probs([2, -1, 0, 0]), x):
            self.assertAlmostEqual(got, math.exp(v) / z, places=6)

    def test_extreme_finite_logits(self):
        big = f32(3.4028234e38)
        for t in (1e-45, 1, 3e38):
            s = Sampler(3, temperature=t, penalty_window=4, repeat_penalty=1e30, frequency_penalty=-big)
            s.accept(1, 1, 2)
            p = s.probs([big, -big, 1e-45])
            self.assertAlmostEqual(sum(p), 1, places=6)
            self.assertGreaterEqual(s.sample([big, -big, 1e-45]), 0)

    def test_mirostat(self):
        r = random.Random(2)
        for _ in range(200):
            vocab = r.choice((1, 5, 300))
            s = Sampler(vocab, mirostat=2, mirostat_tau=r.uniform(0.1, 4), mirostat_eta=r.uniform(0.05, 1),
                        temperature=r.uniform(0.5, 2), seed=r.getrandbits(64))
            mu = 2 * s.c.mirostat_tau
            for _ in range(10):
                logits = [f32(r.gauss(0, 2)) for _ in range(vocab)]
                self.assertAlmostEqual(LIB.nabi_sample_mu(s.s), mu, places=9)
                self.check(s, logits, mu=mu)
                p = model(s.c, logits, mu=mu)
                t = s.sample(logits)
                mu -= s.c.mirostat_eta * (-math.log2(p[t]) - s.c.mirostat_tau)

    def test_mirostat_reaches_its_target(self):
        r = random.Random(3)
        logits = [f32(r.gauss(0, 1.5)) for _ in range(2000)]
        s = Sampler(2000, mirostat=2, mirostat_tau=4, mirostat_eta=0.1, seed=5)
        surprise = []
        for _ in range(3000):
            before = LIB.nabi_sample_mu(s.s)
            self.assertGreaterEqual(s.sample(logits), 0)
            surprise.append((before - LIB.nabi_sample_mu(s.s)) / s.c.mirostat_eta + 4)
        self.assertAlmostEqual(sum(surprise[500:]) / 2500, 4, delta=0.1)


class TestSampling(unittest.TestCase):
    def test_frequencies(self):
        r = random.Random(4)
        logits = [f32(r.gauss(0, 1)) for _ in range(12)]
        logits[5] = -INF
        n = 100000
        for fields in ({}, {"top_k": 5}, {"top_p": 0.8}, {"min_p": 0.2, "temperature": 0.7}):
            s = Sampler(12, seed=9, **fields)
            p, row = model(s.c, logits), floats(logits)
            seen = Counter(s.sample(row) for _ in range(n))
            self.assertLessEqual(set(seen), set(p))
            chi2 = sum((seen[i] - n * q) ** 2 / (n * q) for i, q in p.items())
            self.assertLess(chi2, 40, fields)  # at most 10 degrees of freedom: p < 2e-5

    def test_deterministic_and_reset(self):
        logits = floats([0.0] * 50)
        fields = dict(seed=7, penalty_window=8, presence_penalty=0.5)

        def run(s):
            out = []
            for _ in range(200):
                out.append(s.sample(logits))
                s.accept(out[-1])
            return out
        s = Sampler(50, **fields)
        first = run(s)
        self.assertEqual(run(Sampler(50, **fields)), first)
        self.assertNotEqual(run(s), first)
        LIB.nabi_sample_reset(s.s, 7)
        self.assertEqual(run(s), first)
        LIB.nabi_sample_reset(s.s, 8)
        self.assertNotEqual(run(s), first)

    def test_one_word_per_token(self):
        s, p = Sampler(8, seed=3), PyRng(3)
        logits = floats([0.0] * 8)  # equal weights: the top three bits choose
        words = [p.next() >> 61 for _ in range(200)]
        self.assertEqual([s.sample(logits) for _ in range(200)], [7 - w for w in words])

    def test_probs_changes_nothing(self):
        logits = [0.5, 1, 0, -INF]
        a, b = Sampler(4, mirostat=2, seed=1), Sampler(4, mirostat=2, seed=1)
        for _ in range(50):
            a.probs(logits)
            self.assertEqual(a.sample(logits), b.sample(logits))


class TestRejection(unittest.TestCase):
    CONFIGS = ({}, {"temperature": 0}, {"top_k": 3}, {"top_p": 0.5}, {"min_p": 0.1}, {"mirostat": 2},
               {"penalty_window": 4, "repeat_penalty": 1.2})

    def test_bad_logits(self):
        negative_nan = struct.unpack("f", b"\x01\x00\xc0\xff")[0]
        for fields in self.CONFIGS:
            for strict in (0, 1):
                s = Sampler(20, reject_neg_inf=strict, **fields)
                s.accept(3, 3)
                clean = Sampler(20, reject_neg_inf=strict, **fields)
                clean.accept(3, 3)
                for at in (0, 3, 19):
                    for bad, code in ((NAN, E_NAN), (negative_nan, E_NAN), (INF, E_INF), (-INF, E_INF)):
                        logits = [float(i % 5) for i in range(20)]
                        logits[at] = bad
                        if bad == -INF and not strict:
                            self.assertEqual(s.probs(logits)[at], 0)
                            continue
                        self.assertEqual(s.sample(logits), code)
                        self.assertEqual(LIB.nabi_sample_bad_token(s.s), at)
                        self.assertEqual(s.probs(logits), code)
                good = [float(i % 5) for i in range(20)]  # rng, mu and history survived the errors
                self.assertEqual([s.sample(good) for _ in range(20)], [clean.sample(good) for _ in range(20)])
                self.assertEqual(LIB.nabi_sample_mu(s.s), LIB.nabi_sample_mu(clean.s))

    def test_all_excluded(self):
        for fields in self.CONFIGS:
            s = Sampler(5, **fields)
            self.assertEqual(s.sample([-INF] * 5), E_EMPTY)
            self.assertEqual(s.probs([-INF] * 5), E_EMPTY)
            self.assertEqual(s.sample([-INF] * 4 + [-3e38]), 4)

    def test_fast_math_keeps_the_checks(self):
        path = Path(TMP.name) / "fast.so"
        cc("-O3", "-ffast-math", "-fPIC", "-shared", SOURCE, "-o", path)
        lib = bind(path)
        c = config(3)
        memory = (C.c_uint64 * (lib.nabi_sample_bytes(c) // 8 + 1))()
        s = lib.nabi_sample_init(memory, C.sizeof(memory), c)
        for bad, code in ((NAN, E_NAN), (INF, E_INF)):
            self.assertEqual(lib.nabi_sample(s, floats([0, bad, 0])), code)
        c.temperature = NAN
        self.assertEqual(lib.nabi_sample_bytes(c), 0)

    def test_bad_configs(self):
        names = ("temperature", "top_p", "min_p", "repeat_penalty", "frequency_penalty", "presence_penalty",
                 "mirostat_tau", "mirostat_eta")
        bad = [{n: v, "penalty_window": 4} for n in names for v in (NAN, INF, -INF)]
        bad += [{"temperature": -1}, {"top_p": -0.1}, {"top_p": 1.1}, {"min_p": -0.1}, {"min_p": 1.1},
                {"repeat_penalty": 0, "penalty_window": 4}, {"repeat_penalty": 1.1}, {"presence_penalty": 1},
                {"penalty_window": 2 ** 30 + 1}, {"mirostat": 1}, {"mirostat": 2, "top_k": 4},
                {"mirostat": 2, "top_p": 0.9}, {"mirostat": 2, "min_p": 0.1}, {"mirostat": 2, "temperature": 0},
                {"mirostat": 2, "mirostat_tau": 0}, {"mirostat": 2, "mirostat_eta": 0}, {"vocab": 0},
                {"vocab": 2 ** 31}]
        memory = (C.c_uint64 * 1000)()
        for fields in bad:
            c = config(10, **fields)
            self.assertEqual(LIB.nabi_sample_bytes(c), 0, fields)
            self.assertIsNone(LIB.nabi_sample_init(memory, 8000, c), fields)

    def test_bad_arguments(self):
        c = config(10)
        n = LIB.nabi_sample_bytes(c)
        memory = (C.c_uint64 * (n // 8 + 2))()
        self.assertIsNone(LIB.nabi_sample_init(memory, n - 1, c))
        self.assertIsNone(LIB.nabi_sample_init(None, n, c))
        self.assertIsNone(LIB.nabi_sample_init(C.addressof(memory) + 4, n, c))
        self.assertEqual(LIB.nabi_sample_bytes(None), 0)
        s = Sampler(10, penalty_window=2, presence_penalty=1)
        self.assertEqual(LIB.nabi_sample_accept(s.s, 10), E_INVALID)
        self.assertEqual(LIB.nabi_sample_accept(None, 0), E_INVALID)
        self.assertEqual(LIB.nabi_sample(s.s, None), E_INVALID)
        self.assertEqual(LIB.nabi_sample(None, floats([0] * 10)), E_INVALID)
        self.assertEqual(LIB.nabi_sample_probs(s.s, floats([0] * 10), None), E_INVALID)


class TestBuild(unittest.TestCase):
    def test_clean_build_without_allocator(self):
        obj = Path(TMP.name) / "sample.o"
        cc("-O3", "-c", SOURCE, "-o", obj)
        out = subprocess.run(["nm", "-u", str(obj)], check=True, capture_output=True, text=True).stdout
        used = {line.split()[-1].split("@")[0] for line in out.splitlines() if line.strip()}
        self.assertLessEqual(used, {"exp", "exp2", "log2", "memset", "memcpy", "__stack_chk_fail"})

    def test_address_sanitizer(self):
        main = Path(TMP.name) / "asan.c"
        main.write_text(r"""
#include "nabi_sample.h"
#include <stdlib.h>
int main(void) {
    for (uint32_t k = 0; k < 256; k++) {
        const uint32_t vocab = 1 + k * 7 % 90;
        nabi_sample_config c = nabi_sample_defaults(vocab);
        c.seed = k;
        if (k & 1) c.penalty_window = 1 + k % 9, c.repeat_penalty = 1.3f, c.frequency_penalty = 0.1f;
        if (k & 128) c.mirostat = 2;
        else {
            if (k & 2) c.top_k = 1 + k % 50;
            if (k & 4) c.top_p = 0.7f;
            if (k & 8) c.min_p = 0.05f;
            if (k & 16) c.temperature = 0;
        }
        const size_t n = nabi_sample_bytes(&c);
        void *memory = malloc(n);
        float *logits = malloc(vocab * sizeof *logits), *probs = malloc(vocab * sizeof *probs);
        nabi_sampler *s = nabi_sample_init(memory, n, &c);
        if (!s || !logits || !probs) return 1;
        for (uint32_t i = 0; i < 100; i++) {
            for (uint32_t v = 0; v < vocab; v++) logits[v] = (float)((v * 37 + i * 11) % 23) * 0.3f;
            if (nabi_sample_probs(s, logits, probs) < 1) return 2;
            const int32_t t = nabi_sample(s, logits);
            if (t < 0 || (uint32_t)t >= vocab || !(probs[t] > 0) || nabi_sample_accept(s, (uint32_t)t)) return 3;
        }
        free(memory), free(logits), free(probs);
    }
    return 0;
}
""")
        exe = Path(TMP.name) / "asan"
        cc("-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", main, SOURCE, "-o", exe)
        subprocess.run([str(exe)], check=True)


def report():
    global LIB
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sample.so"
        cc("-O3", "-fPIC", "-shared", SOURCE, "-o", path)
        LIB = bind(path)
        r = random.Random(0)
        vocab = 151936
        logits = floats([r.gauss(0, 2.5) for _ in range(vocab)])
        for fields in ({"temperature": 0}, {"top_k": 40}, {"top_k": 40, "top_p": 0.95}, {}, {"min_p": 0.05},
                       {"top_p": 0.95}, {"mirostat": 2}, {"top_k": 40, "penalty_window": 64, "repeat_penalty": 1.1}):
            s = Sampler(vocab, **fields)
            ns = []
            for _ in range(100):
                t = time.perf_counter_ns()
                s.sample(logits)
                ns.append(time.perf_counter_ns() - t)
            print(f"{sorted(ns)[50] / 1000:9.1f} us  {s.bytes:8d} bytes  {fields or 'temperature 1'}")


if __name__ == "__main__":
    if "--report" in sys.argv:
        report()
    else:
        unittest.main()
