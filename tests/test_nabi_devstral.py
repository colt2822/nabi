"""Devstral Small 2 (Ministral 3): YaRN, queries scaled by position, and the file header that carries them.

    make nabi && python3 -m unittest tests/test_nabi_devstral.py

The oracles are written from the definitions (transformers' _compute_yarn_parameters and get_llama_4_attn_scale), without
the code under test. With $NABI_GPU and build/libnabi_cuda.so the GPU engine is compared with the CPU engine too.
"""
import ctypes
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_arch as arch  # noqa: E402
import nabi_format as fmt  # noqa: E402
import nabi_inspect as inspector  # noqa: E402
import nabi_run as nr  # noqa: E402
import nabi_serve as sv  # noqa: E402
import test_nabi_arch_adapter as toy  # noqa: E402

# What the planner reads of the published config.json (2026-12-31).
CONFIG = dict(
    model_type="mistral3", tie_word_embeddings=False,
    text_config=dict(
        model_type="ministral3", hidden_size=5120, intermediate_size=32768, num_hidden_layers=40, num_attention_heads=32,
        num_key_value_heads=8, head_dim=128, vocab_size=131072, max_position_embeddings=393216, rms_norm_eps=1e-5,
        hidden_act="silu", sliding_window=None, rope_parameters=dict(
            rope_type="yarn", rope_theta=1e8, factor=48.0, original_max_position_embeddings=8192, beta_fast=32.0,
            beta_slow=1.0, mscale=1.0, mscale_all_dim=1.0, llama_4_scaling_beta=0.1)))
ROPE = CONFIG["text_config"]["rope_parameters"]
YARN = {k: ROPE[k] for k in fmt.YARN_FIELDS}
# Small enough that a short text crosses `original` many times; mscale and mscale_all_dim differ, so cos and sin are scaled.
SMALL = dict(original_max_position_embeddings=4, factor=6.0, beta_fast=4.0, beta_slow=0.05, mscale=1.0, mscale_all_dim=0.5,
             llama_4_scaling_beta=0.4)
TEXT = [(7 * i * i + 3 * i + 1) % 64 for i in range(18)]


def yarn(theta, dim, y):
    """(frequencies, factor of cos and sin, position -> factor of the queries), from transformers' formulas."""
    original, factor = y["original_max_position_embeddings"], y["factor"]

    def channel(turns):
        return dim * math.log(original / (turns * 2 * math.pi)) / (2 * math.log(theta))

    def mscale(m):
        return 1.0 if factor <= 1 else 0.1 * m * math.log(factor) + 1

    low, high = max(math.floor(channel(y["beta_fast"])), 0), min(math.ceil(channel(y["beta_slow"])), dim - 1)
    if low == high:
        high += 0.001
    freqs = []
    for i in range(dim // 2):
        ramp, f = min(max((i - low) / (high - low), 0), 1), 1 / theta ** (2 * i / dim)
        freqs.append(f / factor * ramp + f * (1 - ramp))
    a, b = y["mscale"], y["mscale_all_dim"]
    return (freqs, mscale(a) / mscale(b) if a and b else mscale(1),
            lambda p: 1 + y["llama_4_scaling_beta"] * math.log(1 + p // original))


class RopeTests(unittest.TestCase):
    """include/nabi_rope.h with the published numbers."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        source, library = Path(tmp.name) / "rope.c", Path(tmp.name) / "rope.so"
        source.write_text('#include "nabi_rope.h"\n'
                          "float rope(const void *h, uint64_t n, float *f) { return nabi_file_rope(h, n, f); }\n"
                          "float grow(const void *h, uint64_t p) { return nabi_file_query_scale(h, p); }\n")
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", f"-I{ROOT / 'include'}",
                        source, "-o", library, "-lm"], check=True)
        lib = ctypes.CDLL(str(library))
        cls.rope, cls.grow = staticmethod(lib.rope), staticmethod(lib.grow)
        lib.rope.restype = lib.grow.restype = ctypes.c_float
        lib.rope.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_void_p]
        lib.grow.argtypes = [ctypes.c_char_p, ctypes.c_uint64]

    def header(self, y, theta=1e8, dim=128, flags=fmt.NO_QK_NORM | fmt.YARN_FLAG):
        h = fmt.HEADER.pack(fmt.MAGIC, 3, 256, fmt.ENDIAN, flags, 0, 256, 0, 128, 0, 40, 5120, 32768, 32, 8, dim, 131072, 393216,
                            1e-5, theta, 32, 128, 1600, 64, 0)
        return h[:fmt.YARN_AT] + fmt.YARN.pack(*y.values()) + h[fmt.YARN_AT + fmt.YARN.size:]

    def test_frequencies(self):
        for y, theta, dim in ((YARN, 1e8, 128), (SMALL, 1e4, 32), (dict(YARN, factor=1.0), 1e8, 128), (dict(YARN, mscale=0.0), 1e8, 128),
                              (dict(YARN, mscale=0.7), 1e6, 64)):
            out = (ctypes.c_float * (dim // 2))()
            mscale = self.rope(self.header(y, theta, dim), 0, out)
            freqs, want, _ = yarn(theta, dim, y)
            self.assertAlmostEqual(mscale, want, places=6)
            for a, b in zip(out, freqs):
                self.assertAlmostEqual(a / b, 1, places=6)
            again = (ctypes.c_float * (dim // 2))()
            self.assertEqual((self.rope(self.header(y, theta, dim), 1 << 22, again), list(again)), (mscale, list(out)))  # max_seq is ignored

    def test_devstral_bands(self):
        out = (ctypes.c_float * 64)()
        self.assertEqual(self.rope(self.header(YARN), 0, out), 1.0)  # mscale and mscale_all_dim cancel
        ratio = [f * 1e8 ** (i / 64) for i, f in enumerate(out)]
        # 32 turns in 8,192 positions: channel 12.9; one turn: 24.9.
        for i in range(64):
            self.assertAlmostEqual(ratio[i], 1 - 47 / 48 * min(max((i - 12) / 13, 0), 1), places=6)

    def test_query_scale(self):
        h = self.header(YARN)
        self.assertEqual({self.grow(h, p) for p in (0, 1, 8191)}, {1.0})
        for p, n in ((8192, 1), (16383, 1), (16384, 2), (393215, 47)):
            self.assertAlmostEqual(self.grow(h, p), 1 + 0.1 * math.log(1 + n), places=6)
        self.assertEqual(self.grow(self.header(dict(YARN, llama_4_scaling_beta=0.0)), 393215), 1.0)
        self.assertEqual(self.grow(self.header(YARN, flags=fmt.NO_QK_NORM), 393215), 1.0)


class PlanTests(unittest.TestCase):
    def test_profile(self):
        p = arch.load_arch("devstral-small-2-24b")
        self.assertEqual((p.unsupported, p.yarn, p.header()["yarn"]), ((), YARN, YARN))
        self.assertEqual(arch.from_hf_config(CONFIG), p)
        # The same shapes as an older Mistral. Only the flag tells them apart.
        self.assertEqual(arch.matching_profiles(p.header()), ["devstral-small-2-24b"])
        self.assertEqual(arch.matching_profiles(arch.load_arch("mistral-24b").header()), ["mistral-24b"])

    def test_configs_that_the_header_cannot_hold(self):
        text = CONFIG["text_config"]
        for rope in (dict(ROPE, rope_type="longrope"), dict(ROPE, factor=0.5), dict(ROPE, beta_fast=0.5), dict(ROPE, factor=None),
                     dict(ROPE, llama_4_scaling_beta=-1), dict(ROPE, original_max_position_embeddings=0)):
            with self.subTest(rope=rope), self.assertRaises(ValueError):
                arch.from_hf_config(dict(text, rope_parameters=rope))
        with self.assertRaises(ValueError):  # YaRN of a family whose use of it was not checked
            arch.from_hf_config(dict(text, model_type="mistral"))
        with self.assertRaises(ValueError):
            arch.from_hf_config(dict(CONFIG, text_config=None))


def stamp(path, y, flags=fmt.HADAMARD | fmt.NO_QK_NORM | fmt.YARN_FLAG):
    """Turns a file of test_nabi_arch_adapter.Model into one with YaRN."""
    with open(path, "r+b") as f:
        f.seek(20)
        f.write(struct.pack("<I", flags))
        f.seek(fmt.YARN_AT)
        f.write(fmt.YARN.pack(*y.values()))


class TokenizerTests(unittest.TestCase):
    """The split pattern of the published tokenizer.json, with \\p{Lu} and other two-letter classes."""
    SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
             r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")

    def test_words(self):
        import re
        import unicodedata
        split = re.compile(nr.Tokenizer.expand(self.SPLIT, unicodedata.category))
        for text, words in (  # as the tokenizers library splits them
                ("CamelCaseHTTPServer", ["Camel", "Case", "HTTPServer"]),
                ('f"{path}: {last},"', ['f', '"{', "path", "}:", " {", "last", '},"']), ("}\n\nDTYPE", ["}\n\n", "DTYPE"]),
                ("a 12/\n", ["a", " ", "1", "2", "/\n"]), ("日本 Ünï", ["日本", " Ünï"])):
            self.assertEqual(split.findall(text), words)


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "tiny.nabi"

    def test_cpu_engine_matches_the_reference(self):
        m = toy.Model(False, 1e4)
        m.write(self.path)
        stamp(self.path, SMALL)
        scaling = yarn(1e4, 32, SMALL)
        want = toy.reference(m, TEXT, scaling=scaling)
        for options in (dict(isa=0), dict(isa=-1)):
            with nr.Engine(self.path, threads=1, kv_dtype=nr.F32, **options) as e:
                self.assertLess(toy.error(toy.steps(e, TEXT), want), toy.CLOSE)
                for cut in (5, 17):  # generate() reads a prompt in batches, whose positions are computed elsewhere
                    e.reset()
                    e.generate(TEXT[:cut], 1)
                    self.assertEqual(e.pos, cut)
                    self.assertLess(toy.error([list(e.step(t)) for t in TEXT[cut:]], want[cut:]), toy.CLOSE)
        # Each part matters, by far more than the tolerance.
        freqs, mscale, grow = scaling
        plain = [1e4 ** (-2 * i / 32) for i in range(16)]
        for wrong in ((plain, mscale, grow), (freqs, 1, grow), (freqs, mscale, lambda p: 1)):
            self.assertGreater(toy.error(toy.reference(m, TEXT, scaling=wrong), want), 10 * toy.CLOSE)

    def test_block_runner_matches_the_reference(self):
        """One layer of src/nabi_block_runner.c against the first layer of the engine, whose logits are checked above."""
        dims = dict(toy.DIMS, n_layers=1)
        m = toy.Model(False, 1e4, dims)
        m.write(self.path)
        stamp(self.path, SMALL)
        want = toy.reference(m, TEXT, scaling=yarn(1e4, 32, SMALL))
        lib = ctypes.CDLL(str(nr.block_library()))
        P = ctypes.c_void_p
        lib.nabi_file_open.restype = lib.nabi_block_new.restype = P
        lib.nabi_file_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.nabi_block_new.argtypes = [P, ctypes.c_uint, ctypes.c_size_t, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        lib.nabi_block_step.argtypes, lib.nabi_block_step.restype = [P, P, P], ctypes.c_long
        lib.nabi_block_set_kv_dtype.argtypes = [P, ctypes.c_uint32]
        lib.nabi_block_free.argtypes = lib.nabi_file_close.argtypes = [P]
        err = ctypes.create_string_buffer(256)
        f = lib.nabi_file_open(str(self.path).encode(), err, 256)
        self.assertTrue(f, err.value)
        b = lib.nabi_block_new(f, 0, 64, 0, err, 256)
        self.assertTrue(b, err.value)
        self.assertEqual(lib.nabi_block_set_kv_dtype(b, fmt.F32), 0)
        got = []
        for pos, token in enumerate(TEXT):
            x = (ctypes.c_float * 128)(*m.w["model.embed_tokens.weight"][token])
            self.assertEqual(lib.nabi_block_step(b, x, x), pos)
            got.append(toy.product(m.w["lm_head.weight"], toy.rms_norm(list(x), m.w["model.norm"], m.eps)))
        lib.nabi_block_free(b)
        lib.nabi_file_close(f)
        self.assertLess(toy.error(got, want), toy.CLOSE)

    def test_bad_headers_are_refused(self):
        m = toy.Model(False, 1e4, dense=False)
        good = [*SMALL.items()]
        for change in (dict(original_max_position_embeddings=0), dict(factor=0.5), dict(factor=math.nan), dict(factor=math.inf),
                       dict(beta_slow=0.0), dict(beta_fast=0.05), dict(mscale=-1.0), dict(mscale_all_dim=math.nan),
                       dict(llama_4_scaling_beta=-0.1), dict(llama_4_scaling_beta=math.inf)):
            with self.subTest(change=change):
                m.write(self.path)
                stamp(self.path, {**dict(good), **change})
                with self.assertRaisesRegex(nr.RunError, "bad YaRN parameters"):
                    nr.Engine(self.path)
                self.assertTrue(any("YaRN" in e for e in inspector.inspect(self.path)["errors"]))
        m.write(self.path)  # parameters without the flag mean nothing; the inspector points at them
        stamp(self.path, SMALL, fmt.HADAMARD | fmt.NO_QK_NORM)
        self.assertTrue(any("reserved" in w for w in inspector.inspect(self.path)["warnings"]))

    def test_inspector_and_limits(self):
        m = toy.Model(False, 1e4, dense=False)
        m.write(self.path)
        stamp(self.path, SMALL)
        report = inspector.inspect(self.path)
        self.assertEqual((report["errors"], report["warnings"], report["header"]["yarn"]), ([], [], SMALL))
        self.assertEqual(report["flags"], ["hadamard", "no_qk_norm", "yarn"])
        self.assertIn("YaRN: original_max_position_embeddings 4, factor 6", inspector.to_ascii(report))
        r = subprocess.run([sys.executable, "-B", ROOT / "tools/nabi_inspect.py", "arch", self.path, "--json"], capture_output=True, text=True)
        self.assertEqual((r.returncode, json.loads(r.stdout)["header"]["yarn"]), (0, SMALL), r.stderr)
        h = nr.read_header(self.path)
        self.assertEqual((h.stretched_positions, h.max_positions), (512, 512))  # --hot-tokens cannot go beyond the file's own range
        self.assertNotIn("expert_count", sv.describe(self.path, h)["shape"])  # yarn_original is where version 4 has num_experts
        m.write(self.path)
        self.assertEqual(nr.read_header(self.path).stretched_positions, 8 * 512)

    def test_experts_and_yarn_exclude_each_other(self):
        """Both use the bytes from 124, so a version 4 file with the flag must not open."""
        toy.Model(False, 1e4, dense=False).write(self.path)
        stamp(self.path, SMALL)
        with open(self.path, "r+b") as f:
            f.seek(8)
            f.write(struct.pack("<I", fmt.VERSION_MOE))
        with self.assertRaisesRegex(nr.RunError, "YaRN and experts"):
            nr.Engine(self.path)
        self.assertTrue(any("YaRN and experts" in e for e in inspector.inspect(self.path)["errors"]))

    def test_pro_kv_has_the_same_rotation(self):
        """PRO-KV turns keys and their mean from a table of its own, which needs the factor of cos and sin too."""
        text = [(7 * i * i + 3 * i + 1) % 64 for i in range(90)]  # the mean is fitted after 64 tokens
        toy.Model(False, 1e4, dense=False).write(self.path)
        stamp(self.path, SMALL)

        def run(**options):
            with nr.Engine(self.path, threads=1, **options) as e:
                return toy.steps(e, text)

        want = run(kv_dtype=nr.F32)
        plain, pro = (toy.error(run(kv_dtype=nr.Q8_0, pro_kv=p)[64:], want[64:]) for p in (False, True))
        self.assertLess(plain, 0.05)
        self.assertLess(pro, 0.05)


@unittest.skipUnless(toy.GPU and toy.CUDA.exists(), "needs NABI_GPU and build/libnabi_cuda.so")
class CudaTests(unittest.TestCase):
    """The GPU engine against the CPU engine."""

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name) / "devstral.nabi"
        toy.Model(False, 1e4, dict(toy.DIMS, heads=4, kv_heads=2, head_dim=128), head=fmt.Q8_0, dense=False).write(cls.path)
        stamp(cls.path, dict(SMALL, original_max_position_embeddings=5))

    def engine(self, **kw):
        return nr.CudaEngine(self.path, toy.CUDA, 1 << 20, vram_budget=1 << 30, **kw)

    def test_steps_match_the_cpu(self):
        # An activation on a rounding boundary can get another INT8 code and move the logits after it by up to 1%.
        for quant, dtype, median, most in (("fp16", nr.F16, 1e-5, 0.03), ("q8", nr.Q8_0, 0.05, 0.05)):
            with self.subTest(quant), nr.Engine(self.path, threads=1, kv_dtype=dtype) as c, self.engine(kv_quant=quant) as g:
                off = sorted(toy.error([a], [b]) for a, b in zip(toy.steps(g, TEXT), toy.steps(c, TEXT)))
                self.assertLess(off[len(off) // 2], median)
                self.assertLess(off[-1], most)

    def test_prefill_scales_every_position(self):
        with self.engine() as g:
            want = toy.steps(g, TEXT)
            for cut in (3, 4, 11, 17):
                g.reset()
                self.assertTrue(g.prefill(TEXT[:cut]))
                self.assertLess(toy.error([list(g.step(t)) for t in TEXT[cut:]], want[cut:]), toy.CLOSE)

    def test_the_range_of_the_file_is_not_stretched(self):
        with self.assertRaisesRegex(nr.RunError, "above the 512 positions"):
            self.engine(max_seq=1024, hot_tokens=96)


if __name__ == "__main__":
    unittest.main()
