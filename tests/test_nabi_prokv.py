"""PRO-KV arithmetic, calibration, and vault round trips on a miniature v4 model.

    make test_nabi_prokv.run

The synthetic embeddings have a common offset so the accuracy check can measure how
much centering recovers. No external model, Python packages or GPU are needed.
"""
import ctypes as C
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_run as nr
import test_nabi_moe as moe
import test_nabi_kv_quant as kvq

DIM, WINDOW, PRO = 128, 16, 0x100
DIMS = moe.moe_dims(5, 2, 128)
LAYERS, HEADS, VOCAB = DIMS["n_layers"], DIMS["kv_heads"], DIMS["vocab"]
QUANT = {"q8": nr.Q8_0, "q4": nr.Q4_0}
ROW = {"q8": 136, "q4": 72}
IDS = [(i * i * 7 + i * 13 + i // 9) % VOCAB for i in range(160)]
EDGES = (1, 15, 16, 17, 63, 64, 65, 100)  # around the window, the vault page and the CPU page
fp = C.POINTER(C.c_float)


def half(x):
    return struct.unpack("e", struct.pack("e", x))[0]


def log_softmax(x):
    top = max(x)
    total = math.log(math.fsum(math.exp(v - top) for v in x)) + top
    return [v - total for v in x]


def kl(want, got):
    p, q = log_softmax(want), log_softmax(got)
    return math.fsum(math.exp(a) * (a - b) for a, b in zip(p, q))


def rms(x):
    return math.sqrt(math.fsum(v * v for v in x) / len(x))


def sha(data):
    """data with its CRC made right again"""
    return bytes(data[:-4]) + struct.pack("<I", zlib.crc32(data[:-4]))


class Kernel(unittest.TestCase):
    """The arithmetic of nabi_kv_quant.c on synthetic keys."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.libs = {}
        for name, flags in kvq.BUILDS.items():
            out = Path(tmp.name) / f"{name}.so"
            subprocess.run([kvq.CC, *kvq.FLAGS, *flags, "-fPIC", "-shared", str(kvq.SRC), "-o", str(out), "-lm"], check=True)
            lib = cls.libs[name] = kvq.load(out)
            c = C.CDLL(str(out))
            for f, res, args in (("turn", None, [C.c_size_t, C.c_size_t, fp, fp]),
                                 ("rotate", None, [C.c_size_t, fp, fp]),
                                 ("mean_fit", C.c_int, [C.c_size_t, C.c_size_t, C.POINTER(C.c_uint16), C.c_size_t, fp]),
                                 ("mean_remove", None, [C.c_size_t, fp, fp]),
                                 ("mean_probe", None, [C.c_size_t, fp, fp, fp]),
                                 ("mean_score", C.c_float, [C.c_size_t, fp, fp])):
                fn = getattr(c, "nabi_kvq_" + f)
                fn.restype, fn.argtypes = res, args
                setattr(lib, "pro_" + f, fn)
            lib.raw = c
        cls.inv = kvq.floats([1e6 ** (-2 * i / DIM) for i in range(DIM // 2)])

    def turn(self, lib, pos, dim=DIM):
        t = (C.c_float * dim)()
        lib.pro_turn(dim, pos, self.inv, t)
        return t

    def fit(self, lib, keys):
        bits = b"".join(struct.pack(f"<{DIM}e", *k) for k in keys)
        mean = (C.c_float * DIM)()
        self.assertEqual(lib.pro_mean_fit(DIM, len(keys), (C.c_uint16 * (DIM * len(keys))).from_buffer_copy(bits), DIM, mean), 0)
        return mean

    def test_mean_and_identity(self):
        rng = random.Random(1)
        lib = self.libs["simd"]
        keys = [[half(rng.gauss(2, 1)) for _ in range(DIM)] for _ in range(WINDOW)]
        mean = self.fit(lib, keys)
        for i in range(DIM):
            self.assertAlmostEqual(mean[i], math.fsum(k[i] for k in keys) / WINDOW, places=5)
        self.assertEqual(lib.pro_mean_fit(DIM, 0, (C.c_uint16 * DIM)(), DIM, mean), -1)
        self.assertEqual(lib.pro_mean_fit(DIM, 1, (C.c_uint16 * DIM)(*[0x7c00] * DIM), DIM, mean), -1)
        mean = self.fit(lib, keys)
        for pos in (0, 1, 777, 40959):  # <q, R k> = <q, R (k - mean)> + <q, R mean>
            turn, key = self.turn(lib, pos), [rng.gauss(2, 1) for _ in range(DIM)]
            query, probe = kvq.floats([rng.gauss(0, 1) for _ in range(DIM)]), (C.c_float * DIM)()
            whole, rest = kvq.floats(key), kvq.floats(key)
            lib.pro_rotate(DIM, turn, whole)
            lib.pro_mean_remove(DIM, mean, rest)
            lib.pro_rotate(DIM, turn, rest)
            lib.pro_mean_probe(DIM, mean, query, probe)
            self.assertAlmostEqual(kvq.dot(query, rest) + lib.pro_mean_score(DIM, probe, turn),
                                   kvq.dot(query, whole), delta=2e-4)

    def test_builds_agree_bit_for_bit(self):
        rng = random.Random(2)
        for dim in (64, 128, 100, 512):
            mean, query, turn = (kvq.floats([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(3))
            seen = set()
            for lib in self.libs.values():
                probe = (C.c_float * dim)()
                lib.pro_mean_probe(dim, mean, query, probe)
                seen.add(bytes(probe) + struct.pack("f", lib.pro_mean_score(dim, probe, turn)))
            self.assertEqual(len(seen), 1)

    def errors(self, offset, fmt):
        """RMS error of the attention logits and mean KL of the weights, plain and centered: 96 keys with a
        common offset of `offset` standard deviations, in the page format of nabi_kv_quant.c."""
        rng, lib, n = random.Random(3), self.libs["simd"], 96
        common = [rng.gauss(0, offset) for _ in range(DIM)]
        keys = [[half(c + rng.gauss(0, 1)) for c in common] for _ in range(n)]
        mean = self.fit(lib, keys[:WINDOW])
        turns = [self.turn(lib, t) for t in range(n)]
        bytes_ = lib.raw.nabi_kvq_page_bytes(fmt, DIM)
        pages = {pro: [(C.c_uint8 * bytes_)() for _ in range(n // 16)] for pro in (0, 1)}
        exact = []
        for t, key in enumerate(keys):
            for pro in (0, 1):
                x = kvq.floats(key)
                if pro:
                    lib.pro_mean_remove(DIM, mean, x)
                lib.pro_rotate(DIM, turns[t], x)
                self.assertEqual(lib.raw.nabi_kvq_store(fmt, C.c_size_t(DIM), pages[pro][t // 16], C.c_size_t(t % 16), x), 0)
                if not pro:
                    exact.append(list(x))
        lib.raw.nabi_kvq_score.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_float, fp]
        error, divergence, factor = {0: [], 1: []}, {0: [], 1: []}, 1 / math.sqrt(DIM)
        for _ in range(24):
            query, probe, q = kvq.floats([rng.gauss(0, 1) for _ in range(DIM)]), (C.c_float * DIM)(), kvq.Query()
            self.assertEqual(lib.raw.nabi_kvq_query_init(C.byref(q), fmt, C.c_size_t(DIM), query), 0)
            lib.pro_mean_probe(DIM, mean, query, probe)
            want = [kvq.dot(query, k) * factor for k in exact]
            for pro in (0, 1):
                got = []
                for page in pages[pro]:
                    s = (C.c_float * 16)()
                    self.assertEqual(lib.raw.nabi_kvq_score(C.byref(q), page, 16, factor, s), 0)
                    got += s
                if pro:
                    got = [g + factor * lib.pro_mean_score(DIM, probe, t) for g, t in zip(got, turns)]
                error[pro] += [a - b for a, b in zip(got, want)]
                divergence[pro].append(kl(want, got))
        return [rms(error[p]) for p in (0, 1)], [math.fsum(divergence[p]) / 24 for p in (0, 1)]

    def test_accuracy_with_a_common_offset(self):
        for name, fmt in (("q4", kvq.Q4), ("q8", kvq.Q8)):
            with self.subTest(format=name):
                (plain, pro), (kl_plain, kl_pro) = self.errors(3, fmt)
                self.assertLess(pro, plain / 2)       # measured: about 1/3
                self.assertLess(kl_pro, kl_plain / 4)  # KL grows with the square of the error

    def test_harmless_without_an_offset(self):
        (plain, pro), _ = self.errors(0, kvq.Q4)
        self.assertLess(pro, plain * 1.1)


class ProKv(unittest.TestCase):
    """The CPU engine and its vaults."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.d = Path(tmp.name)
        cls.model = moe.write_model(cls.d / "tiny.nabi", DIMS, moe.make_tensors(DIMS))
        # Every token embedding is one common vector plus a part of its own, so that keys have a mean.
        rng = random.Random(5)
        blocks = DIMS["hidden"] // 32
        common = [rng.randint(-90, 90) for _ in range(blocks * 32)]
        cls.embed = cls.d / "embed.bin"
        cls.embed.write_bytes(b"".join(
            struct.pack("<e32b", 0.001, *(c + rng.randint(-30, 30) for c in common[b * 32:b * 32 + 32]))
            for _ in range(VOCAB) for b in range(blocks)))

    def engine(self, quant="q4", pro=True, **kw):
        kw.setdefault("threads", 1)
        return nr.Engine(self.model, self.embed, kv_dtype=QUANT.get(quant, nr.F16), kv_budget=8_000_000, pro_kv=pro, **kw)

    def feed(self, e, ids):
        for t in ids:
            self.assertIsNotNone(e.step(t))
        return e

    def after(self, e, ids=(17, 5, 90)):
        return [bytes(e.step(t)) for t in ids]

    def snapshot(self, e, name="snapshot"):
        path = self.d / f"{name}.nabi_kv"
        e.vault_save(path)
        return path.read_bytes()

    # ---- accuracy

    def stored_keys(self, data, quant, n):
        """The n keys of layer 0 after RoPE, [n][heads][dim], from the bytes of a vault alone. They depend on
        the tokens only, not on what quantization does to earlier layers or to the values."""
        code = struct.unpack_from("<I", data, 104)[0]
        at = 144 + 16 * ((n + 15) // 16) + HEADS * DIM * 4 + 4 * n
        mean = [0.0] * (HEADS * DIM)
        if code & PRO:
            rows = struct.unpack_from("<4I", data, at)[1]
            mean = struct.unpack_from(f"<{HEADS * DIM}f", data, at + 16)
            at += 16 + LAYERS * HEADS * DIM * (4 + 2 * rows)
        row, keys = ROW.get(quant, 256), []
        for t in range(n):
            keys.append([])
            for h in range(HEADS):
                block = at + t // 16 * 16 * LAYERS * 2 * HEADS * row + h * 16 * row
                if quant == "fp16":
                    x = struct.unpack_from(f"<{DIM}e", data, block + t % 16 * 256)
                else:
                    width = row - 8
                    raw = data[block + t % 16 * width:][:width]
                    scale = struct.unpack_from("<4e", data, block + 16 * width + t % 16 * 8)
                    codes = (struct.unpack(f"{DIM}b", raw) if quant == "q8" else
                             [((v & 15) ^ 8) - 8 for byte in raw for v in (byte, byte >> 4)])
                    x = [c * scale[i // 32] for i, c in enumerate(codes)]
                m, out = mean[h * DIM:][:DIM], list(x)
                for i in range(DIM // 2):
                    angle = t * 1e6 ** (-2 * i / DIM)
                    c, s, lo, hi = math.cos(angle), math.sin(angle), m[i], m[i + DIM // 2]
                    out[i] += lo * c - hi * s
                    out[i + DIM // 2] += hi * c + lo * s
                keys[-1].append(out)
        return keys

    def test_saved_keys_are_more_accurate(self):
        rng = random.Random(6)
        for quant in QUANT:
            error = {False: [], True: []}
            for _ in range(3):
                ids = [rng.randrange(VOCAB) for _ in range(64)]
                with self.engine("fp16", False) as e:
                    want = self.stored_keys(self.snapshot(self.feed(e, ids)), "fp16", 64)
                for pro in error:
                    with self.engine(quant, pro) as e:
                        got = self.stored_keys(self.snapshot(self.feed(e, ids)), quant, 64)
                    error[pro] += [x - y for a, b in zip(want, got) for p, q in zip(a, b) for x, y in zip(p, q)]
            with self.subTest(quant=quant):
                plain, pro = rms(error[False]), rms(error[True])
                self.assertLess(pro, plain * 0.5)

    def test_formats(self):
        with self.assertRaisesRegex(nr.RunError, "PRO-KV needs a Q8_0 or Q4_0"):
            self.engine("fp16")

    # ---- the cache is a function of its tokens

    def test_rewind_is_the_same_as_never_going_on(self):
        for quant in QUANT:
            for n in (1, 15, 16, 17, 64):
                for beyond in (15, 16, 40, 70):
                    if beyond < n:
                        continue
                    with self.subTest(quant=quant, n=n, beyond=beyond), self.engine(quant) as a, self.engine(quant) as b:
                        self.feed(a, IDS[:n] + IDS[50:50 + beyond - n])
                        a.rewind(n)
                        self.feed(b, IDS[:n])
                        self.assertEqual(self.after(a, IDS[:20]), self.after(b, IDS[:20]))

    def test_copy_prefix(self):
        with self.engine() as a, self.engine() as b, self.engine() as c, self.engine(pro=False) as plain:
            self.feed(a, IDS[:80])
            for n in (0, 9, 16, 33, 80):
                b.copy_prefix(a, n)
                c.reset()
                self.feed(c, IDS[:n])
                self.assertEqual(self.after(b, IDS[90:110]), self.after(c, IDS[90:110]))
            with self.assertRaisesRegex(nr.RunError, "another model or KV format"):
                plain.copy_prefix(a, 8)

    def test_batches_and_speculation(self):
        with self.engine() as a, self.engine() as b:
            for i in range(0, 40, 4):  # 3 + 4 + ..., so that one batch crosses the window
                self.assertTrue(a.step_k(IDS[i:i + 3] if not i else IDS[i - 1:i + 3]))
            self.feed(b, IDS[:39])
            self.assertEqual(self.after(a), self.after(b))
        prompt = [7, 11, 3, 90] * 3
        with self.engine() as e:
            want = e.generate(prompt, 40)
            e.reset()
            self.assertEqual(e.generate(prompt, 40, spec=True), want)
            self.assertGreater(e.spec_stats.drafted, 0)

    def test_self_speculation(self):  # its drafts leave out layers, and are rewound across the window
        with nr.Engine(self.model, kv_dtype=nr.Q4_0, kv_budget=1 << 20, threads=1, pro_kv=True) as e:
            for n in (9, 13, 15):
                e.reset()
                want = e.generate(list(range(n)), 24)
                e.reset()
                self.assertEqual(e.generate(list(range(n)), 24, spec="self"), want)
                self.assertGreater(e.spec_stats.drafted, 0)

    def test_threads(self):
        with self.engine() as a, self.engine(threads=3) as b:
            self.assertEqual(self.after(self.feed(a, IDS[:40])), self.after(self.feed(b, IDS[:40])))

    # ---- prefix cache

    def test_every_prefix_is_a_full_hit(self):
        for quant in QUANT:
            for n in EDGES:
                with self.subTest(quant=quant, n=n):
                    path = self.d / f"{quant}-{n}.nabi_kv"
                    with self.engine(quant) as e:
                        self.feed(e, IDS[:n]).vault_save(path)
                        want = self.after(e, IDS[:30])  # goes on across the window
                    with self.engine(quant) as e:
                        self.assertEqual(e.vault_load(path, IDS), n)  # n of n: nothing is computed again
                        self.assertEqual(self.snapshot(e), path.read_bytes())
                        self.assertEqual(self.after(e, IDS[:30]), want)
                    with self.engine(quant) as a, self.engine(quant) as b:  # rewinding a restored cache
                        a.vault_load(path, IDS)
                        a.rewind(n // 2)
                        self.feed(b, IDS[:n // 2])
                        self.assertEqual(self.after(a, IDS[:20]), self.after(b, IDS[:20]))

    def test_generation_from_a_hit(self):
        path = self.d / "gen.nabi_kv"
        for temperature in (0, .7):
            with self.engine() as e:
                want = e.generate(IDS[:70], 24, temperature=temperature, seed=4, kv_vault_save=path)
            for spec in (False, True):
                with self.subTest(temperature=temperature, spec=spec), self.engine() as e:
                    self.assertEqual(e.generate(IDS[:70], 24, temperature=temperature, seed=4, spec=spec,
                                                kv_vault_load=path), want)

    def test_file_layout(self):
        for quant in QUANT:
            for n in (9, 40):
                with self.engine(quant) as e, self.engine(quant, pro=False) as p:
                    data, plain = self.snapshot(self.feed(e, IDS[:n])), self.snapshot(self.feed(p, IDS[:n]))
                rows, pages = min(n, WINDOW), (n + 15) // 16
                at = 144 + 16 * pages + HEADS * DIM * 4 + 4 * n
                size = 16 + LAYERS * HEADS * DIM * (4 + 2 * rows)
                self.assertEqual(len(plain), at + pages * 16 * LAYERS * 2 * HEADS * ROW[quant] + 4)
                self.assertEqual(len(data), len(plain) + size)  # does not grow after the window
                code = {"q8": 1, "q4": 2}[quant]
                self.assertEqual(struct.unpack_from("<I", plain, 104)[0], code)
                self.assertEqual(struct.unpack_from("<I", data, 104)[0], code | PRO)
                self.assertEqual(struct.unpack_from("<4I", data, at), (WINDOW, rows, 0, 0))
                count = LAYERS * HEADS * DIM
                mean = struct.unpack_from(f"<{count}f", data, at + 16)
                calib = struct.unpack_from(f"<{rows * count}e", data, at + 16 + 4 * count)
                for i in range(0, count, 37):
                    want = math.fsum(calib[i::count]) / rows if n >= WINDOW else 0
                    self.assertAlmostEqual(mean[i], want, places=5)

    def test_refusals(self):
        path = self.d / "refuse.nabi_kv"
        saved = {}
        for pro in (False, True):
            with self.engine(pro=pro) as e:
                saved[pro] = self.snapshot(self.feed(e, IDS[:40]))
        for pro, why in ((True, "engine uses Q4_0 PRO-KV; load it with --kv-quant q4 and without --pro-kv"),
                         (False, "file holds Q4_0 PRO-KV KV, engine uses Q4_0; .*--kv-quant q4 --pro-kv")):
            path.write_bytes(saved[not pro])
            with self.engine(pro=pro) as e, self.assertRaisesRegex(nr.RunError, why):
                e.vault_load(path, IDS)
        at = 144 + 16 * 3 + HEADS * DIM * 4 + 4 * 40
        data = saved[True]
        forged = {"window": (at, struct.pack("<I", 8)), "rows": (at + 4, struct.pack("<I", 3)),
                  "reserved": (at + 8, b"\1"), "mean": (at + 16, struct.pack("<f", math.nan)),
                  "calib": (at + 16 + LAYERS * HEADS * DIM * 4, struct.pack("<e", math.inf))}
        with self.engine() as e:
            self.feed(e, IDS[:3])
            for name, (offset, value) in forged.items():
                bad = bytearray(data)
                bad[offset:offset + len(value)] = value
                path.write_bytes(sha(bad))
                with self.subTest(name), self.assertRaisesRegex(nr.RunError, "invalid PRO-KV mean keys"):
                    e.vault_load(path, IDS)
            for bad in (sha(data[:at + 20] + data[-4:]), data[:-1], data[:-9] + b"x" + data[-8:]):
                path.write_bytes(bad)
                with self.assertRaises(nr.RunError):
                    e.vault_load(path, IDS)
            path.write_bytes(data)
            with self.assertRaisesRegex(nr.RunError, "prompt prefix mismatch"):
                e.vault_load(path, IDS[1:])
            with self.assertRaisesRegex(nr.RunError, "prompt prefix mismatch"):
                e.vault_load(path, [])
            self.assertEqual(e.pos, 3)  # the live cache survives
            self.assertIsNotNone(e.step(4))
            self.assertEqual(e.vault_load(path, IDS), 40)

    def test_cli(self):
        def run(*args):
            return subprocess.run([str(ROOT / "build/nabi"), "--nabi", str(self.model), "--prompt", ",".join(map(str, IDS[:40])),
                                   "--max-tokens", "12", "--temperature", "0", "--threads", "1", "--json", *map(str, args)],
                                  capture_output=True, text=True)
        path = self.d / "cli.nabi_kv"
        save = run("--kv-quant", "q4", "--pro-kv", "--kv-vault-save", path)
        hit = run("--kv-quant", "q4", "--pro-kv", "--kv-vault-load", path)
        self.assertEqual((save.returncode, hit.returncode), (0, 0), save.stderr + hit.stderr)
        self.assertTrue(json.loads(hit.stdout)["pro_kv"])
        self.assertEqual(json.loads(save.stdout)["tokens"], json.loads(hit.stdout)["tokens"])
        with nr.Engine(self.model, kv_dtype=nr.Q4_0, kv_budget=8_000_000, threads=1, pro_kv=True) as e:
            self.assertEqual(e.vault_load(path, IDS), 39)  # the file of the CLI, without the last token
        plain = run("--kv-quant", "q4", "--kv-vault-load", path)
        self.assertEqual(plain.returncode, 1)
        self.assertIn("--pro-kv", plain.stderr)
        for args in (["--pro-kv"], ["--pro-kv", "--backend", "cuda"]):
            self.assertIn("--pro-kv requires", run(*args).stderr)


if __name__ == "__main__":
    unittest.main()
