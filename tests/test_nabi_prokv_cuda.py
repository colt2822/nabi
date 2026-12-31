"""PRO-KV on the product CUDA library with miniature Qwen3 dense and MoE models.

    make nabi-cuda
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 NABI_GPU=0 make test_nabi_prokv_cuda.run
"""
import ctypes as C
import math
import json
import subprocess
import tempfile
from pathlib import Path
import struct
import sys
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_run as nr
import test_nabi_moe as moe
import test_nabi_prokv as pro

WINDOW, DIM, PAGE = pro.WINDOW, pro.DIM, 16
HEADS, LAYERS, IDS = pro.HEADS, pro.LAYERS, pro.IDS
QUANTS, ROW = pro.QUANT, {**pro.ROW, "fp16": 256}


def error(got, want):
    """RMS difference relative to the RMS of want."""
    return (sum((a - b) ** 2 for a, b in zip(got, want)) / sum(b * b for b in want)) ** .5


def decode(data, quant):
    """The live rows of a vault as floats, from the documented format alone: {(layer, value, head, position): row}"""
    pages, pos = struct.unpack_from("<I", data, 12)[0], struct.unpack_from("<Q", data, 128)[0]
    at, block, rows = 144 + 16 * pages + HEADS * DIM * 4 + 4 * pos, PAGE * ROW[quant], {}
    for p in range(pages):
        for b in range(LAYERS * 2 * HEADS):
            for t in range(min(PAGE, pos - p * PAGE)):
                if quant == "fp16":
                    x = struct.unpack_from("<128e", data, at + t * 256)
                else:
                    codes = DIM if quant == "q8" else DIM // 2
                    scale = struct.unpack_from("<4e", data, at + PAGE * codes + t * 8)
                    if quant == "q8":
                        c = struct.unpack_from("<128b", data, at + t * codes)
                    else:  # signed, the even channel in the low half
                        c = [(n ^ 8) - 8 for v in data[at + t * codes:at + (t + 1) * codes] for n in (v & 15, v >> 4)]
                    x = [scale[i // 32] * c[i] for i in range(DIM)]
                rows[b // (2 * HEADS), b // HEADS % 2, b % HEADS, p * PAGE + t] = x
            at += block
    assert at == len(data) - 4
    return rows


@unittest.skipUnless(moe.CUDA, "set NABI_GPU and CUDA_VISIBLE_DEVICES after make nabi-cuda")
class CudaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.d, cls.lib = Path(tmp.name), nr.CUDA_LIB
        cls.model = moe.write_model(cls.d / "moe.nabi", pro.DIMS, moe.make_tensors(pro.DIMS))

    def engine(self, quant="q4", pro=True, model=None, **kw):
        kw.setdefault("max_seq", 113)  # last page has just one live row
        return nr.CudaEngine(model or self.model, self.lib, kv_quant=quant, pro_kv=pro, **kw)

    def save(self, e, name="cache"):
        path = self.d / (name + ".nabi_kv")
        e.vault_save(path)
        return path.read_bytes()

    def after(self, e, ids):
        return b"".join(bytes(e.step(t)) for t in ids)

    def test_all_prefixes(self):
        """Live and fresh engines, including the empty prefix and both sides of the fit."""
        for quant in QUANTS:
            for n in (0, 1, 15, 16, 17, 67):
                with self.subTest(quant=quant, length=n):
                    with self.engine(quant) as e:
                        self.assertTrue(e.prefill(IDS[:n]))
                        e.sync()
                        data = self.save(e)
                        expected = self.after(e, IDS[n:n + 4])
                    pages, rows = (n + 15) // 16, min(n, WINDOW)
                    off = 144 + pages * 16 + HEADS * DIM * 4 + n * 4
                    self.assertEqual(struct.unpack_from("<I", data, 104)[0], (2 if quant == "q4" else 1) | 0x100)
                    self.assertEqual(struct.unpack_from("<4I", data, off), (WINDOW, rows, 0, 0))
                    count = LAYERS * HEADS * DIM
                    mean = struct.unpack_from(f"<{count}f", data, off + 16)
                    keys = struct.unpack_from(f"<{rows * count}e", data, off + 16 + count * 4)
                    for i, value in enumerate(mean):
                        self.assertAlmostEqual(value, math.fsum(keys[i::count]) / rows if n >= WINDOW else 0, places=6)
                    if n >= WINDOW:
                        self.assertTrue(any(mean))
                    with self.engine(quant) as e:
                        self.assertEqual(e.vault_load(self.d / "cache.nabi_kv", IDS), n)
                        self.assertEqual(self.save(e, "reloaded"), data)
                        self.assertEqual(self.after(e, IDS[n:n + 4]), expected)

    def test_wide_prefill_rewind_and_split_batch(self):
        models = [moe.write_model(self.d / f"dense{scales}.nabi", moe.DENSE, moe.make_tensors(moe.DENSE, scales), scales)
                  for scales in (1, 2)]
        for model in [self.model, *models]:
            for quant in QUANTS:
                with self.subTest(model=model.name, quant=quant), self.engine(quant, model=model) as e:
                    # One 16-token calibration pass, two 32-token passes and a partial page.
                    self.assertTrue(e.prefill(IDS[:81]))
                    full = self.save(e)
                    expected = self.after(e, IDS[81:84])
                    e.vault_load(self.d / "cache.nabi_kv", IDS)
                    e.rewind(14)
                    before = self.save(e, "before")
                    out = (C.c_float * (4 * e.info.vocab))()
                    self.assertTrue(e.decode(IDS[14:18], out))
                    self.assertTrue(e.prefill(IDS[18:81]))
                    self.assertEqual(self.save(e, "again"), full)
                    self.assertEqual(self.after(e, IDS[81:84]), expected)
                    e.reset()
                    self.assertTrue(e.prefill(IDS[:14]))
                    self.assertEqual(self.save(e, "fresh"), before)
                    self.assertEqual(self.after(e, IDS[14:18]), bytes(out))
                    for at in range(18, 81, 4):
                        self.assertTrue(e.decode(IDS[at:min(at + 4, 81)]))
                    self.assertEqual(self.save(e, "narrow"), full)
                    e.rewind(0)
                    self.assertTrue(e.prefill(IDS[5:118]))
                    last = self.save(e, "last")
                    self.assertFalse(e.decode([1]))
                    self.assertEqual(self.save(e, "full"), last)

    def test_centered_keys_and_unchanged_values(self):
        """Decode the file independently. Layer zero sees the same input in all formats."""
        n = 33
        with self.engine("fp16", False) as e:
            self.assertTrue(e.prefill(IDS[:n]))
            ref = decode(self.save(e), "fp16")
        for q in QUANTS:
            with self.subTest(q=q), self.engine(q) as e, self.engine(q, False) as plain:
                self.assertTrue(e.prefill(IDS[:n]) and plain.prefill(IDS[:n]))
                data = self.save(e)
                raw = decode(self.save(plain), q)
                offset = 144 + 16 * 3 + HEADS * DIM * 4 + n * 4
                mean = struct.unpack_from(f"<{HEADS * DIM}f", data, offset + 16)
                end = offset + 16 + LAYERS * HEADS * DIM * (4 + 2 * WINDOW)
                centered = decode(data[:offset] + data[end:], q)
                for h in range(HEADS):
                    for t in range(n):
                        self.assertEqual(centered[0, 1, h, t], raw[0, 1, h, t])
                        want = list(ref[0, 0, h, t])
                        for i in range(DIM // 2):
                            angle = t * 1e6 ** (-2 * i / DIM)
                            c, s = math.cos(angle), math.sin(angle)
                            lo, hi = mean[h * DIM + i], mean[h * DIM + i + DIM // 2]
                            want[i] -= lo * c - hi * s
                            want[i + DIM // 2] -= hi * c + lo * s
                        self.assertLess(error(centered[0, 0, h, t], want), .13 if q == "q4" else .01)

    def test_cpu_cuda_interchange(self):
        """Identical serialized state. CPU and CUDA attention have different arithmetic."""
        for quant in QUANTS:
            with self.engine(quant) as gpu, nr.Engine(self.model, kv_dtype=QUANTS[quant], kv_budget=8_000_000,
                                                     threads=1, pro_kv=True) as cpu:
                for source, target in ((gpu, cpu), (cpu, gpu)):
                    for n in (15, 16, 67):
                        with self.subTest(quant=quant, source=type(source).__name__, length=n):
                            source.reset()
                            for at in range(0, n, 4):
                                part = IDS[at:min(n, at + 4)]
                                self.assertTrue(source.decode(part) if source is gpu else source.step_k(part))
                            raw = self.save(source)
                            self.assertEqual(target.vault_load(self.d / "cache.nabi_kv", IDS), n)
                            self.assertEqual(self.save(target, "other"), raw)
                            for t in IDS[n:n + 3]:
                                a, b = list(source.step(t)), list(target.step(t))
                                self.assertLess(error(a, b), 0.1)

    def test_cli(self):
        path = self.d / "cli.nabi_kv"
        for q in QUANTS:
            cli = [ROOT / "build/nabi", "--nabi", self.model, "--backend", "cuda", "--pro-kv", "--kv-quant", q,
                   "--prompt", ",".join(map(str, IDS[:32])), "--max-tokens", "12", "--temperature", "0", "--json"]
            saved, hit = [json.loads(subprocess.check_output([*cli, "--kv-vault-" + op, path], timeout=60))
                          for op in ("save", "load")]
            self.assertEqual(saved["tokens"], hit["tokens"])
            self.assertEqual(struct.unpack_from("<I", path.read_bytes(), 104)[0], 0x100 | (2 if q == "q4" else 1))

    def test_refusals_preserve_cache(self):
        with self.assertRaisesRegex(nr.RunError, "PRO-KV needs"):
            self.engine("fp16")
        path = self.d / "cache.nabi_kv"
        with self.engine() as e, self.engine(pro=False) as plain:
            self.assertTrue(e.prefill(IDS[:19]))
            data = self.save(e)
            self.assertGreater(e.memory().scratch, plain.memory().scratch)
            self.assertEqual(e.memory().kv_page, plain.memory().kv_page)
            self.assertTrue(plain.prefill(IDS[:19]))
            plain.vault_save(self.d / "plain.nabi_kv")
            with self.assertRaisesRegex(nr.RunError, "kv_quant mismatch"):
                plain.vault_load(path, IDS)
            with self.assertRaisesRegex(nr.RunError, "kv_quant mismatch"):
                e.vault_load(self.d / "plain.nabi_kv", IDS)
            with self.assertRaisesRegex(nr.RunError, "prompt prefix mismatch"):
                e.vault_load(path, IDS[1:])
            with self.assertRaisesRegex(nr.RunError, "cannot be mounted"):
                e.vault_mount([path])
            off = 144 + 2 * 16 + HEADS * DIM * 4 + 4 * 19
            for index, bad in ((off, struct.pack("<I", 8)), (off + 16, struct.pack("<f", math.nan)),
                               (off + 16 + LAYERS * HEADS * DIM * 4, struct.pack("<e", math.inf))):
                raw = bytearray(data)
                raw[index:index + len(bad)] = bad
                raw[-4:] = struct.pack("<I", zlib.crc32(raw[:-4]))
                path.write_bytes(raw)
                with self.assertRaisesRegex(nr.RunError, "invalid PRO-KV"):
                    e.vault_load(path, IDS)
            self.assertEqual(self.save(e, "intact"), data)

    def test_budget_and_native_options(self):
        with self.engine() as e:
            m = e.memory()
            fn = e.lib.nabi_cuda_pro_kv_window
            fn.restype, fn.argtypes = nr.u32, [C.c_void_p]
            self.assertEqual(e.call(fn), WINDOW)
            err = C.create_string_buffer(256)
            e.options.kv_quant = 0
            self.assertFalse(e.lib.nabi_cuda_create(C.byref(e.options), err, len(err)))
            self.assertIn(b"PRO-KV needs", err.value)
        with self.engine(pro=False) as plain:
            self.assertEqual(plain.call(fn), 0)
            # 113 positions include a partly used eighth page.
            extra = LAYERS * HEADS * DIM * (4 + 2 * WINDOW) + 8 * 16 * DIM * 4
            self.assertEqual(m.scratch - plain.memory().scratch, extra)
        with self.engine(vram_budget=m.total) as exact:
            self.assertEqual(exact.memory().total, m.total)
        with self.assertRaisesRegex(nr.RunError, "does not fit"):
            self.engine(vram_budget=m.total - 1)

    def test_page_order(self):
        """Restoring pages to different frames cannot change the logical RoPE positions."""
        def move(e, op, *pages):
            fn = getattr(e.lib, f"nabi_cuda_{op}_pages")
            fn.argtypes = [C.c_void_p, C.POINTER(nr.u16), nr.u32]
            e.check(e.call(fn, (nr.u16 * len(pages))(*pages), len(pages)))

        for q in QUANTS:
            with self.subTest(q=q), self.engine(q, hot_tokens=128) as e:
                self.assertTrue(e.prefill(IDS[:50]))
                e.vault_save(self.d / "resident.nabi_kv")
                want = self.after(e, IDS[50:53])
                e.vault_load(self.d / "resident.nabi_kv", IDS)
                move(e, "evict", 0, 2)
                move(e, "prefetch", 0, 2)  # free frames are handed back in reverse order
                self.assertEqual(self.after(e, IDS[50:53]), want)

    def test_speculation(self):
        path = self.d / "spec.nabi_kv"
        prompt = [7, 11, 3, 90] * 3 + [7, 11]
        with self.engine() as e:
            want = e.generate(prompt, 12, temperature=.7, seed=42, kv_vault_save=path)
            self.assertEqual(want[0], nr.OK)
            got = e.generate(prompt, 12, temperature=.7, seed=42, spec=True, kv_vault_load=path)
            self.assertEqual(got, want)
            self.assertGreater(e.spec_stats.drafted, 0)


if __name__ == "__main__":
    unittest.main()
