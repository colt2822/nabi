"""Llama 3 and Mistral next to Qwen3: config -> header, and the forward pass without QK norms.

The reference is a forward pass in plain Python, written from docs/NABI_V3_SPEC.md and the Hugging Face model
definitions, on tiny random models. No weights, NumPy or PyTorch needed. With $NABI_GPU and
build/libnabi_cuda.so the GPU engine is compared with the CPU engine too.

    make nabi && python3 -m unittest tests/test_nabi_arch_adapter.py
"""
import ctypes as C
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import nabi_arch as arch  # noqa: E402
import nabi_inspect as inspector  # noqa: E402
import nabi_run as nr  # noqa: E402

fmt = arch.fmt  # nabi_format or nabi_export_bin, whichever this repository has
CUDA, GPU = ROOT / "build/libnabi_cuda.so", os.environ.get("NABI_GPU")  # a device number as nvidia-smi counts
if GPU:
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU)
DIMS = dict(n_layers=2, hidden=128, intermediate=256, heads=4, kv_heads=2, head_dim=32, vocab=64, max_positions=512)
PROMPT = [1, 60, 7, 33, 2, 19]
CLOSE = 1e-3  # of the largest logit; about 1e-6 is usual, but an activation on a rounding boundary may get either code

LLAMA3 = dict(model_type="llama", num_hidden_layers=32, hidden_size=4096, intermediate_size=14336, num_attention_heads=32,
              num_key_value_heads=8, vocab_size=128256, max_position_embeddings=8192, rms_norm_eps=1e-5,
              rope_theta=500000.0, rope_scaling=None, hidden_act="silu", attention_bias=False, tie_word_embeddings=False)
MISTRAL = dict(LLAMA3, model_type="mistral", vocab_size=32768, max_position_embeddings=32768, rope_theta=1e6,
               sliding_window=None)
QWEN3 = dict(LLAMA3, model_type="qwen3", num_hidden_layers=36, intermediate_size=12288, head_dim=128, vocab_size=151936,
             max_position_embeddings=40960, rms_norm_eps=1e-6, rope_theta=1e6)
LLAMA31 = dict(LLAMA3, max_position_embeddings=131072, rope_scaling=dict(
    rope_type="llama3", factor=8.0, original_max_position_embeddings=8192, low_freq_factor=1.0, high_freq_factor=4.0))


# ---- a random model and its file ----------------------------------------------------------------

def panel_levels(panel):
    """[32][128] levels of one panel: the decoder of section 4 of the specification."""
    def level(row, col):
        def byte(n):
            return panel[512 * (n >> 2) + 64 * (row & 7) + 16 * (row >> 3) + 4 * (n & 3) + octet]
        first, octet, b = 3 * (col // 32), col % 32 // 8, col % 8
        i = 4 * (b & 1) + (b >> 1)
        if i < 6:
            code = byte(first + i // 2) >> (2 if i & 1 else 5) & 7
        else:
            spare = (byte(first) & 3) << 4 | (byte(first + 1) & 3) << 2 | byte(first + 2) & 3
            code = spare >> (0 if i & 1 else 3) & 7
        return 2 * (code - 8 if code & 4 else code) + 1
    return [[level(r, c) for c in range(fmt.COLS)] for r in range(fmt.ROWS)]


class Model:
    """Random weights as lists, and as the tensors of a .nabi file."""

    def __init__(self, qk_norm, theta, dims=DIMS, eps=1e-5, tied=False, head=fmt.F32, dense=True):
        self.qk_norm, self.theta, self.eps, self.tied, self.d = qk_norm, theta, eps, tied, dims
        self.r, self.tensors, self.w = random.Random(11), [], {}
        self.table("model.embed_tokens.weight", fmt.F32)
        for i in range(dims["n_layers"]):
            for name, n in fmt.norms(dims, qk_norm).items():
                self.norm(f"model.layers.{i}.{name}", n)
            for name, (rows, cols) in fmt.projections(dims).items():
                self.projection(f"model.layers.{i}.{name}", rows, cols, dense)
        self.norm("model.norm", dims["hidden"])
        if not tied:
            self.table("lm_head.weight", head)

    def norm(self, name, n):
        values = [self.r.randrange(32, 96) / 64 for _ in range(n)]
        self.w[name] = values
        self.tensors.append((name + ".weight", fmt.F32, 1, n, struct.pack(f"<{n}f", *values)))

    def table(self, name, dtype):
        rows, cols = self.d["vocab"], self.d["hidden"]
        if dtype == fmt.Q8_0:
            raw = b"".join(struct.pack("<e", 0.01) + self.r.randbytes(32) for _ in range(rows * cols // 32))
        else:
            self.w[name] = [[self.r.randrange(-128, 128) / 128 for _ in range(cols)] for _ in range(rows)]
            raw = b"".join(struct.pack(f"<{cols}f", *row) for row in self.w[name])
        self.tensors.append((name, dtype, rows, cols, raw))

    def projection(self, name, rows, cols, dense):
        size, raw, matrix = fmt.PANEL3[fmt.P3250], [], [[] for _ in range(rows)]
        unit = 0.2 / math.sqrt(cols)
        for _ in range(cols // fmt.COLS):
            for first in range(0, rows, fmt.ROWS):
                scales = struct.pack("<64e", *(self.r.uniform(0.7, 1.3) * unit for _ in range(64)))
                panel = self.r.randbytes(fmt.CODES3) + scales
                raw.append(panel)
                if dense:
                    scale = struct.unpack("<64e", scales)
                    for r, levels in enumerate(panel_levels(panel)):
                        matrix[first + r] += [v * scale[r + 32 * (c // 64)] for c, v in enumerate(levels)]
        self.w[name] = matrix
        self.tensors.append((name + ".nabi_panels", fmt.P3250, rows, cols, b"".join(raw)))
        assert len(raw[0]) == size

    def write(self, path, flags=None):
        if flags is None:
            flags = fmt.HADAMARD | (0 if self.qk_norm else fmt.NO_QK_NORM) | (fmt.TIED_EMBED if self.tied else 0)
        start = offset = fmt.align(fmt.HEADER.size + fmt.ENTRY.size * len(self.tensors))
        toc, data = b"", []
        for name, dtype, rows, cols, raw in self.tensors:
            toc += fmt.ENTRY.pack(name.encode(), dtype, zlib.crc32(raw), offset, len(raw), rows, cols)
            data.append(raw.ljust(fmt.align(len(raw)), b"\0"))
            offset += len(data[-1])
        header = fmt.HEADER.pack(fmt.MAGIC, fmt.VERSION3, fmt.HEADER.size, fmt.ENDIAN, flags, offset, fmt.HEADER.size,
                                 len(self.tensors), fmt.ENTRY.size, start, *self.d.values(), self.eps, self.theta,
                                 fmt.ROWS, fmt.COLS, fmt.PANEL3[fmt.P3250], fmt.ALIGN, zlib.crc32(toc))
        Path(path).write_bytes((header + toc).ljust(start, b"\0") + b"".join(data))
        return path


# ---- the reference --------------------------------------------------------------------------------

def rms_norm(x, weight, eps):
    scale = 1 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * scale * w for v, w in zip(x, weight)]


def hadamard(z):
    half, n = 1, len(z)
    while half < n:
        for i in range(0, n, 2 * half):
            for j in range(i, i + half):
                z[j], z[j + half] = z[j] + z[j + half], z[j] - z[j + half]
        half *= 2
    return [v / math.sqrt(n) for v in z]


def quantized(x):
    """What a projection multiplies: each group of 128 rotated, then rounded to INT8."""
    out = []
    for g in range(0, len(x), fmt.COLS):
        z = hadamard(x[g:g + fmt.COLS])
        unit = max(map(abs, z)) / 127 or 1
        out += [round(v / unit) * unit for v in z]
    return out


def product(matrix, x):
    return [sum(map(float.__mul__, row, x)) for row in matrix]


def silu(v):
    return v / (1 + math.exp(-v))


def reference(m, tokens, qk_norm=None, theta=None, scaling=None):
    """Logits after each token. qk_norm and theta replace those of the model, to see that they matter.
    scaling: (frequencies, factor of cos and sin, position -> factor of the queries)."""
    qk_norm, theta = m.qk_norm if qk_norm is None else qk_norm, theta or m.theta
    d, w, dim = m.d, m.w, m.d["head_dim"]
    freqs, mscale, grow = scaling or ([theta ** (-2 * i / dim) for i in range(dim // 2)], 1, lambda pos: 1)
    caches, out = [[] for _ in range(d["n_layers"])], []

    def heads(x, pos, weight):
        rows = [x[i:i + dim] for i in range(0, len(x), dim)]
        if pos is None:
            return rows
        done = []
        for v in rows:
            if qk_norm:
                v = rms_norm(v, weight or [1.0] * dim, m.eps)
            half, turned = dim // 2, [0.0] * dim
            for i in range(half):
                angle = pos * freqs[i]
                c, s = math.cos(angle) * mscale, math.sin(angle) * mscale
                turned[i], turned[i + half] = v[i] * c - v[i + half] * s, v[i + half] * c + v[i] * s
            done.append(turned)
        return done

    for pos, token in enumerate(tokens):
        x = w["model.embed_tokens.weight"][token]
        for i, cache in enumerate(caches):
            p = f"model.layers.{i}."
            n = quantized(rms_norm(x, w[p + "input_layernorm"], m.eps))
            q, k, v = (product(w[f"{p}self_attn.{c}_proj"], n) for c in "qkv")
            cache.append((heads(k, pos, w.get(p + "self_attn.k_norm")), heads(v, None, None)))
            attention = []
            for j, query in enumerate(heads(q, pos, w.get(p + "self_attn.q_norm"))):
                query = [v * grow(pos) for v in query]
                j //= d["heads"] // d["kv_heads"]
                score = [sum(map(float.__mul__, query, key[j])) / math.sqrt(dim) for key, _ in cache]
                share = [math.exp(s - max(score)) for s in score]
                attention += [sum(s * value[j][c] for s, (_, value) in zip(share, cache)) / sum(share) for c in range(dim)]
            h = [a + b for a, b in zip(x, product(w[p + "self_attn.o_proj"], quantized(attention)))]
            n = quantized(rms_norm(h, w[p + "post_attention_layernorm"], m.eps))
            gate, up = product(w[p + "mlp.gate_proj"], n), product(w[p + "mlp.up_proj"], n)
            mlp = product(w[p + "mlp.down_proj"], quantized([silu(g) * u for g, u in zip(gate, up)]))
            x = [a + b for a, b in zip(h, mlp)]
        head = w["model.embed_tokens.weight" if m.tied else "lm_head.weight"]
        out.append(product(head, rms_norm(x, w["model.norm"], m.eps)))
    return out


def error(got, want):
    """Largest difference relative to the largest logit, over all positions."""
    return max(max(abs(a - b) for a, b in zip(g, w)) / max(map(abs, w)) for g, w in zip(got, want))


def steps(engine, tokens):
    engine.reset()
    return [list(engine.step(t)) for t in tokens]


# ---- tests ------------------------------------------------------------------------------------------

class ConfigTests(unittest.TestCase):
    def test_flag_and_theta_come_from_the_config(self):
        for config, qk, theta, eps in ((LLAMA3, False, 5e5, 1e-5), (MISTRAL, False, 1e6, 1e-5), (QWEN3, True, 1e6, 1e-6),
                                       (dict(LLAMA3, rope_theta=10000.0), False, 1e4, 1e-5),
                                       (dict(MISTRAL, rope_theta=1e8), False, 1e8, 1e-5)):
            with self.subTest(config=config["model_type"], theta=theta):
                a = arch.from_hf_config(config)
                h = a.header()
                self.assertEqual((a.qk_norm, a.head_dim, a.unsupported), (qk, 128, ()))
                self.assertEqual((not h["flags"] & fmt.NO_QK_NORM, h["rope_theta"], h["rms_eps"]), (qk, theta, eps))
                self.assertEqual("self_attn.q_norm" in fmt.norms(h, a.qk_norm), qk)

    def test_newer_transformers_config(self):
        config = {k: v for k, v in LLAMA3.items() if k not in ("rope_theta", "rope_scaling")}
        config["rope_parameters"] = dict(rope_type="default", rope_theta=250000.0)
        self.assertEqual(arch.from_hf_config(config).header()["rope_theta"], 250000.0)

    def test_what_the_header_cannot_say_is_reported(self):
        self.assertEqual(arch.from_hf_config(LLAMA31).unsupported, ("llama3 rope_scaling",))
        self.assertEqual(arch.from_hf_config(dict(MISTRAL, sliding_window=4096)).unsupported, ("sliding window of 4096",))
        self.assertEqual(arch.from_hf_config(dict(MISTRAL, sliding_window=32768)).unsupported, ())

    def test_biased_or_non_silu_layers_are_refused(self):
        for change in (dict(hidden_act="gelu"), dict(attention_bias=True), dict(mlp_bias=True), dict(model_type="gemma2"),
                       dict(qk_norm=True), dict(num_local_experts=8)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                arch.from_hf_config(dict(LLAMA3, **change))

    def test_tensor_count(self):
        for qk, per_layer in ((True, 11), (False, 9)):
            for extra, good in ((-1, False), (0, True), (3, True), (4, False)):
                self.assertEqual(fmt.valid_v3_count(32, 32 * per_layer + extra, qk), good)


class ForwardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "tiny.nabi"

    def engine(self, **options):
        options.setdefault("threads", 1)
        e = nr.Engine(self.path, **options)
        self.addCleanup(e.close)
        return e

    def check(self, **options):
        m = Model(**options)
        m.write(self.path)
        want = reference(m, PROMPT)
        for isa in {0, -1}:  # scalar and the best one
            got = steps(self.engine(kv_dtype=nr.F32, isa=isa), PROMPT)
            self.assertLess(error(got, want), CLOSE)
        return m, want

    def test_llama_matches_the_reference(self):
        m, want = self.check(qk_norm=False, theta=5e5)
        # The comparison must be able to fail: wrong norms or a wrong theta are far outside its tolerance.
        self.assertGreater(error(reference(m, PROMPT, qk_norm=True), want), 20 * CLOSE)
        self.assertGreater(error(reference(m, PROMPT, theta=1e2), want), 20 * CLOSE)

    def test_mistral_matches_the_reference(self):
        self.check(qk_norm=False, theta=1e6, tied=True)

    def test_small_theta_matches_the_reference(self):
        self.check(qk_norm=False, theta=1e2)

    def test_qwen3_matches_the_reference(self):
        m, want = self.check(qk_norm=True, theta=1e6, eps=1e-6)
        self.assertGreater(error(reference(m, PROMPT, qk_norm=False), want), 20 * CLOSE)

    def test_every_cpu_path_agrees(self):
        Model(False, 5e5).write(self.path)
        for dtype in (nr.F32, nr.F16, nr.Q8_0, nr.Q4_0):
            e = self.engine(kv_dtype=dtype)
            want = steps(e, PROMPT)
            e.reset()
            rows = (C.c_float * (e.info.vocab * len(PROMPT)))()
            self.assertTrue(e.step_k(PROMPT, rows))
            got = [rows[i * e.info.vocab:(i + 1) * e.info.vocab] for i in range(len(PROMPT))]
            self.assertLess(error(got, want), 1e-5, dtype)

    def test_block_runner_matches_the_reference(self):
        m = Model(False, 5e5, dims=dict(DIMS, n_layers=1))
        m.write(self.path)
        P, lib = C.c_void_p, C.CDLL(str(nr.block_library()))
        for name, result, args in (("nabi_file_open", P, [C.c_char_p, C.c_char_p, C.c_size_t]), ("nabi_file_close", None, [P]),
                                   ("nabi_block_new", P, [P, C.c_uint, C.c_size_t, C.c_int, C.c_char_p, C.c_size_t]),
                                   ("nabi_block_free", None, [P]), ("nabi_block_step", C.c_long, [P, P, P]),
                                   ("nabi_block_set_kv_dtype", C.c_int, [P, C.c_uint32])):
            f = getattr(lib, name)
            f.restype, f.argtypes = result, args
        err = C.create_string_buffer(256)
        file = lib.nabi_file_open(os.fsencode(self.path), err, len(err))
        self.assertTrue(file, err.value)
        block = lib.nabi_block_new(file, 0, 16, 0, err, len(err))
        self.assertTrue(block, err.value)
        self.assertEqual(lib.nabi_block_set_kv_dtype(block, nr.F32), 0)
        x, got = (C.c_float * m.d["hidden"])(), []
        for token in PROMPT:
            x[:] = m.w["model.embed_tokens.weight"][token]
            self.assertGreaterEqual(lib.nabi_block_step(block, x, x), 0)
            got.append(product(m.w["lm_head.weight"], rms_norm(list(x), m.w["model.norm"], m.eps)))
        lib.nabi_block_free(block)
        lib.nabi_file_close(file)
        self.assertLess(error(got, reference(m, PROMPT)), CLOSE)

    def test_command_line_and_inspector(self):
        for qk in (False, True):
            m = Model(qk, 5e5)
            m.write(self.path)
            report = inspector.inspect(self.path)
            self.assertEqual((report["errors"], report["warnings"]), ([], []))
            self.assertEqual("no_qk_norm" in report["flags"], not qk)
            e = self.engine()
            _, ids = e.generate(PROMPT, 12)
            stored = sum(len(raw) for _, dtype, rows, _, raw in m.tensors if dtype == fmt.F32 and rows == 1)
            self.assertEqual(e.memory().norms, stored)
            planned = nr.plan(nr.load_library(), dict(DIMS, no_qk_norm=not qk), 1 << 24)  # also pins the size of nr.Shape
            self.assertEqual(planned.norms, stored)
            run = subprocess.run([ROOT / "build/nabi", "--nabi", self.path, "--prompt", ",".join(map(str, PROMPT)),
                                  "--temperature", "0", "--max-tokens", "12", "--threads", "1", "--json"],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["tokens"], ids)

    def test_flags_that_contradict_the_file_are_refused(self):
        without, with_norms = Model(False, 5e5, dense=False), Model(True, 5e5, dense=False)
        for model, flags, message in ((without, fmt.HADAMARD, "q_norm.weight: missing"),
                                      (without, fmt.HADAMARD | fmt.NO_QK_NORM | 16, "unknown flags"),
                                      (without, fmt.HADAMARD | fmt.NO_QK_NORM | fmt.YARN_FLAG, "bad YaRN parameters")):
            model.write(self.path, flags)
            with self.assertRaisesRegex(nr.RunError, message):
                self.engine()
        without.write(self.path, fmt.HADAMARD)
        self.assertTrue(inspector.inspect(self.path)["errors"])
        with_norms.write(self.path, fmt.HADAMARD | fmt.NO_QK_NORM)
        self.assertTrue(inspector.inspect(self.path)["errors"])

    @unittest.skipUnless(GPU and CUDA.exists(), "needs NABI_GPU and build/libnabi_cuda.so")
    def test_cuda_matches_the_cpu(self):
        dims = dict(DIMS, heads=4, kv_heads=1, head_dim=128)
        for qk in (False, True):
            Model(qk, 5e5, dims, head=fmt.Q8_0, dense=False).write(self.path)
            # The two engines round a Q8 cache differently, which moves these tiny models by about 2%, with QK norms too.
            for quant, dtype, close in (("fp16", nr.F16, CLOSE), ("q8", nr.Q8_0, 0.05)):
                want = steps(self.engine(kv_dtype=dtype), PROMPT)
                e = nr.CudaEngine(self.path, CUDA, kv_quant=quant, vram_budget=1 << 30)
                try:
                    got = steps(e, PROMPT)
                    self.assertLess(error(got, want), close)
                    e.reset()
                    self.assertTrue(e.prefill(PROMPT[:-1]))
                    self.assertLess(error([list(e.step(PROMPT[-1]))], got[-1:]), CLOSE)
                finally:
                    e.close()


@unittest.skipUnless(hasattr(fmt, "export"), "this repository has no exporter")
class ExportTests(unittest.TestCase):
    CONFIG = dict(LLAMA3, num_hidden_layers=1, hidden_size=128, intermediate_size=256, num_attention_heads=4,
                  num_key_value_heads=2, vocab_size=64, max_position_embeddings=512)

    def test_llama_checkpoint(self):
        r, tensors, d = random.Random(3), {}, fmt.parse_config(self.CONFIG)[0]
        for name, (rows, cols) in fmt.projections(d).items():
            shape = (cols // fmt.COLS, rows // fmt.ROWS, fmt.PANEL_BYTES)
            data = b"".join(r.randbytes(1024) + struct.pack("<32e", *[0.01] * 32) for _ in range(shape[0] * shape[1]))
            tensors[f"model.layers.0.{name}.nabi_panels"] = ("U8", shape, data)
        for name, n in (("model.layers.0.input_layernorm", 128), ("model.layers.0.post_attention_layernorm", 128), ("model.norm", 128)):
            tensors[name + ".weight"] = ("F32", (n,), struct.pack(f"<{n}f", *[1.0] * n))
        for name in ("model.embed_tokens.weight", "lm_head.weight"):
            values = [r.uniform(-1, 1) for _ in range(64 * 128)]
            tensors[name] = ("F32", (64, 128), struct.pack(f"<{len(values)}f", *values))
        header, body = {}, b""
        for name, (dtype, shape, data) in tensors.items():
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[len(body), len(body) + len(data)])
            body += data
        raw = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + body)
            (tmp / "config.json").write_text(json.dumps(self.CONFIG))
            info = fmt.export(tmp, tmp / "out.nabi")
            self.assertEqual((info["flags"] & fmt.NO_QK_NORM, info["rope_theta"]), (fmt.NO_QK_NORM, 5e5))
            fmt.verify(tmp / "out.nabi")
            self.assertEqual(inspector.inspect(tmp / "out.nabi")["errors"], [])
            e = nr.Engine(tmp / "out.nabi", threads=1)
            try:
                self.assertTrue(all(map(math.isfinite, e.step(5))))
            finally:
                e.close()

    def test_models_the_header_cannot_hold_are_refused(self):
        for config in (LLAMA31, dict(MISTRAL, sliding_window=4096), dict(LLAMA3, mlp_bias=True), dict(LLAMA3, model_type="gemma2")):
            with self.assertRaises(fmt.ExportError):
                fmt.parse_config(config)
        for config in (LLAMA3, MISTRAL, QWEN3):
            self.assertEqual(fmt.parse_config(config)[2], config["rope_theta"])


if __name__ == "__main__":
    unittest.main()
