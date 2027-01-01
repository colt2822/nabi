"""Mixture of experts (.nabi version 4): file, CPU engine and CUDA engine on miniature Qwen3-MoE models.

    make test_nabi_moe.run
    make cuda-engine && CUDA_VISIBLE_DEVICES=0 NABI_GPU=0 make test_nabi_moe.run

Standard library only. "Exact" means every bit:
  - the MoE layer in C against a reference in pure Python, which rounds to binary32 after every operation;
  - a model whose experts are all the MLP of a dense version 3 model, one per token, against that model;
  - a token alone against the same token in any batch.
Whole models with several experts per token are compared with a double-precision reference within a tolerance,
and so are the CPU and CUDA engines, which add up in different orders.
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
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import nabi_format as nx  # noqa: E402
import nabi_inspect as ni  # noqa: E402
import nabi_run as nr  # noqa: E402

CUDA = bool(os.environ.get("NABI_GPU") and os.environ.get("CUDA_VISIBLE_DEVICES") and nr.CUDA_LIB.exists())
DENSE = dict(n_layers=2, hidden=256, intermediate=384, heads=4, kv_heads=2, head_dim=128, vocab=96)
QWEN3_30B_A3B = dict(n_layers=48, hidden=2048, intermediate=6144, heads=32, kv_heads=4, head_dim=128, vocab=151936,
                     max_positions=40960, num_experts=128, num_experts_per_tok=8, moe_intermediate=768)
MAX_POSITIONS, EPS, THETA = 4096, 1e-6, 1e6
SCALES = {2: nx.P3250, 1: nx.P3125}
SCALAR, AVX2 = 0, 1


# ---- files ---------------------------------------------------------------------------------------

def moe_dims(experts, top_k, inter, **more):
    return dict(DENSE, **more, intermediate=top_k * inter, num_experts=experts, num_experts_per_tok=top_k, moe_intermediate=inter)


def random_panels(rng, rows, cols, scales):
    return b"".join(rng.randbytes(nx.CODES3) + struct.pack(f"<{32 * scales}e", *(rng.uniform(0.002, 0.012) for _ in range(32 * scales)))
                    for _ in range(rows // 32 * (cols // 128)))


def bf16(values):
    return b"".join(struct.pack("<f", v)[2:] for v in values)


def interleave(gate, up, groups, size):
    """[groups][outs] of gate and of up -> [groups][gate outs, up outs], one expert of the file."""
    n = len(gate) // groups
    assert n % size == 0
    return b"".join(m[g * n:(g + 1) * n] for g in range(groups) for m in (gate, up))


def make_tensors(d, scales=2, seed=1):
    """{name: (dtype, rows, cols, bytes)} of a random model; dense, or with experts if d has num_experts."""
    rng, t = random.Random(seed), {}
    vocab, hidden = d["vocab"], d["hidden"]
    floats = lambda n: array("f", [rng.uniform(0.5, 1.5) for _ in range(n)]).tobytes()
    blocks = lambda size, lo, hi: b"".join(struct.pack("<e", rng.uniform(lo, hi)) + rng.randbytes(size) for _ in range(vocab * hidden // 32))
    t[ni.EMBED] = (nx.Q4_0, vocab, hidden, blocks(16, 0.05, 0.2))
    for i in range(d["n_layers"]):
        p = f"model.layers.{i}."
        for part, n in nx.norms(d).items():
            t[f"{p}{part}.weight"] = (nx.F32, 1, n, floats(n))
        for part, (rows, cols) in nx.projections(d).items():
            t[f"{p}{part}.nabi_panels"] = (SCALES[scales], rows, cols, random_panels(rng, rows, cols, scales))
        for part, (rows, cols) in nx.routers(d).items():
            t[f"{p}{part}.weight"] = (nx.BF16, rows, cols, bf16(rng.gauss(0, 0.1) for _ in range(rows * cols)))
    t["model.norm.weight"] = (nx.F32, 1, hidden, floats(hidden))
    t[ni.HEAD] = (nx.Q8_0, vocab, hidden, blocks(32, 0.0005, 0.002))
    return t


def write_model(path, d, tensors, scales=2, version=None, header=None):
    """header: {offset: u32} to damage it."""
    moe = [d.get(k, 0) for k in nx.MOE_FIELDS]
    start = pos = nx.align(nx.HEADER.size + nx.ENTRY.size * len(tensors))
    toc, body = b"", b""
    for name, (dtype, rows, cols, data) in tensors.items():
        toc += nx.ENTRY.pack(name.encode(), dtype, zlib.crc32(data), pos, len(data), rows, cols)
        body += data + bytes(-len(data) % nx.ALIGN)
        pos += nx.align(len(data))
    version = version or (nx.VERSION_MOE if any(moe) else nx.VERSION3)
    head = bytearray(nx.HEADER.pack(nx.MAGIC, version, nx.HEADER.size, nx.ENDIAN, nx.HADAMARD, pos, nx.HEADER.size, len(tensors),
                                    nx.ENTRY.size, start, *(d[k] for k in ("n_layers", "hidden", "intermediate", "heads", "kv_heads",
                                                                          "head_dim", "vocab")), MAX_POSITIONS, EPS, THETA,
                                    nx.ROWS, nx.COLS, nx.PANEL3[SCALES[scales]], nx.ALIGN, zlib.crc32(toc)))
    nx.MOE_HEADER.pack_into(head, nx.MOE_AT, *moe)
    for at, value in (header or {}).items():
        struct.pack_into("<I", head, at, value)
    path.write_bytes(bytes(head) + toc + bytes(start - nx.HEADER.size - len(toc)) + body)
    return path


def file_level(panel, r, c):
    """One weight of a panel of a version 3 file, by the description of nabi3_panel."""
    b, octet, word = c & 7, c >> 3, c // 32 * 3
    i = 4 * (b & 1) + (b >> 1)
    lane = [panel[512 * (w >> 2) + 64 * (r & 7) + 16 * (r >> 3) + 4 * (w & 3) + octet % 4] for w in range(word, word + 3)]
    lane.append((lane[0] & 3) << 6 | (lane[1] & 3) << 4 | (lane[2] & 3) << 2)  # the fourth word
    code = lane[i // 2] >> (2 if i & 1 else 5) & 7
    return 2 * (code - 8 * (code > 3)) + 1


def as_experts(dense, d, experts, scales=2, seed=3):
    """The dense model with `experts` copies of each MLP and a random router, one expert per token."""
    rng, t = random.Random(seed), {}
    hidden, inter, size = d["hidden"], d["intermediate"], nx.PANEL3[SCALES[scales]]
    for name, entry in dense.items():
        if ".mlp." not in name:
            t[name] = entry
        elif ".gate_proj." in name:
            p, dtype = name.split("gate_proj")[0], entry[0]
            one = interleave(entry[3], dense[f"{p}up_proj.nabi_panels"][3], hidden // 128, size)
            t[f"{p}gate.weight"] = (nx.BF16, experts, hidden, bf16(rng.gauss(0, 0.1) for _ in range(experts * hidden)))
            t[f"{p}experts.gate_up_proj.nabi_panels"] = (dtype, experts * 2 * inter, hidden, one * experts)
            t[f"{p}experts.down_proj.nabi_panels"] = (dtype, experts * hidden, inter, dense[f"{p}down_proj.nabi_panels"][3] * experts)
    return t, moe_dims(experts, 1, inter)


# ---- reference: binary32 arithmetic in pure Python ---------------------------------------------------

libm = C.CDLL("libm.so.6")
libm.expf.argtypes, libm.expf.restype = [C.c_float], C.c_float
F32 = struct.Struct("<f")


def f32(x):
    """Round a double. One + - * / or sqrt of binary32 numbers in double, then this, is correctly rounded."""
    return F32.unpack(F32.pack(x))[0]


def fma(a, b, c):
    """a * b + c with one rounding. The product is exact in double; the sum is rounded to odd first."""
    p = a * b
    s = p + c
    back = s - p
    lost = (p - (s - back)) + (c - back)
    if lost and not struct.unpack("<q", struct.pack("<d", s))[0] & 1:
        s = math.nextafter(s, math.inf if lost > 0 else -math.inf)
    return f32(s)


def hadamard(z):
    half = 1
    while half < 128:
        for i in range(0, 128, 2 * half):
            for j in range(i, i + half):
                a, b = z[j], z[j + half]
                z[j], z[j + half] = f32(a + b), f32(a - b)
        half *= 2
    unit = f32(0.088388347648318440550)
    return [f32(v * unit) for v in z]


def encode(x, weight=1.0):
    codes, ax = [], []
    for g in range(0, len(x), 128):
        z = hadamard(list(x[g:g + 128]))
        scale = f32(max(map(abs, z)) / 127)
        codes.append([max(-127, min(127, round(f32(v / scale)))) if scale else 0 for v in z])
        ax.append(f32((scale or 1.0) * weight))
    return codes, ax


class Matrix:
    """Panels [groups][outs] unpacked by the description of the format."""

    def __init__(self, data, rows, cols, scales):
        self.rows, self.scales = rows, scales
        size, outs = nx.CODES3 + 64 * scales, rows // 32
        self.groups = []
        for g in range(cols // 128):
            panels = [data[(g * outs + o) * size:][:size] for o in range(outs)]
            self.groups.append([([file_level(p, r, c) for c in range(128)],
                                 [struct.unpack_from("<e", p, nx.CODES3 + 2 * (32 * s + r))[0] for s in range(scales)])
                                for p in panels for r in range(32)])

    def times(self, codes, ax):
        y, span = [0.0] * self.rows, 128 // self.scales
        for group, q, a in zip(self.groups, codes, ax):
            for r, (levels, gamma) in enumerate(group):
                for s in range(self.scales):
                    dot = sum(map(int.__mul__, levels[s * span:(s + 1) * span], q[s * span:(s + 1) * span]))
                    y[r] = fma(dot, f32(gamma[s] * a), y[r])
        return y


class Expert:
    def __init__(self, gate_up, down, hidden, inter, scales):
        self.inter = inter
        self.gate_up, self.down = Matrix(gate_up, 2 * inter, hidden, scales), Matrix(down, hidden, inter, scales)

    def __call__(self, codes, ax, weight):
        y = self.gate_up.times(codes, ax)
        gate, up = y[:self.inter], y[self.inter:]
        mid = [f32(u * f32(g / f32(1 + libm.expf(-g)))) for g, u in zip(gate, up)]
        return self.down.times(*encode(mid, weight))


def reference_route(router, x, top_k):
    """router: rows of floats. Returns logits, ids and weights."""
    logits = []
    for row in router:
        s = [0.0] * 32
        for i, (w, v) in enumerate(zip(row, x)):
            s[i % 32] = fma(w, v, s[i % 32])
        while len(s) > 1:
            half = len(s) // 2
            s = [f32(a + b) for a, b in zip(s[:half], s[half:])]
        logits.append(s[0])
    ids = sorted(range(len(logits)), key=lambda e: (-logits[e], e))[:top_k]
    e, total = [libm.expf(f32(logits[i] - logits[ids[0]])) for i in ids], 0.0
    for v in e:
        total = f32(total + v)
    return logits, ids, [f32(v / total) for v in e]


# ---- C interface ---------------------------------------------------------------------------------

class Moe(C.Structure):
    _fields_ = [("hidden", C.c_size_t), ("inter", C.c_size_t), ("experts", C.c_uint32), ("top_k", C.c_uint32),
                ("scales", C.c_int), ("hadamard", C.c_int), ("router", C.c_void_p), ("gate_up", C.c_void_p), ("down", C.c_void_p)]


class Route(C.Structure):
    _fields_ = [("id", C.c_uint32 * 8), ("weight", C.c_float * 8)]


class Layer:
    """One MoE layer for nabi3_moe_*() of libnabi_block.so."""

    def __init__(self, experts, top_k, hidden=256, inter=128, scales=2, seed=1, router=None):
        rng = random.Random(seed)
        self.hidden, self.inter, self.top_k, self.experts = hidden, inter, top_k, experts
        self.router = router or [[rng.gauss(0, 0.1) for _ in range(hidden)] for _ in range(experts)]
        raw = bf16(v for row in self.router for v in row)
        values = [struct.unpack("<f", b"\0\0" + raw[i:i + 2])[0] for i in range(0, len(raw), 2)]
        self.router = [values[i * hidden:(i + 1) * hidden] for i in range(experts)]
        self.gate_up = [random_panels(rng, 2 * inter, hidden, scales) for _ in range(experts)]
        self.down = [random_panels(rng, hidden, inter, scales) for _ in range(experts)]
        self.scales, self.held = scales, []
        self.c = Moe(hidden, inter, experts, top_k, scales, 1, *map(self.aligned, (raw, b"".join(self.gate_up), b"".join(self.down))))

    def aligned(self, data):
        buf = C.create_string_buffer(len(data) + 64)
        at = -C.addressof(buf) % 64
        C.memmove(C.addressof(buf) + at, data, len(data))
        self.held.append(buf)
        return C.addressof(buf) + at

    def run(self, xs, isa=SCALAR, threads=1):
        """(outputs as bytes, routes) of k = len(xs) tokens in one call."""
        k = len(xs)
        size = B.lib.nabi3_moe_scratch(C.byref(self.c), k)
        assert size
        scratch = self.aligned(b"\xff" * size)
        x, y = (C.c_float * (k * self.hidden))(*(v for x in xs for v in x)), (C.c_float * (k * self.hidden))()
        assert B.lib.nabi3_moe_ffn(isa, C.byref(self.c), x, k, y, scratch, None, threads) == 0
        routes = (Route * k).from_buffer_copy(C.string_at(scratch, k * C.sizeof(Route)))
        self.held.pop()
        raw = bytes(y)
        return [raw[t * 4 * self.hidden:(t + 1) * 4 * self.hidden] for t in range(k)], [(list(r.id)[:self.top_k], list(r.weight)[:self.top_k]) for r in routes]

    def reference(self, x):
        _, ids, weights = reference_route(self.router, x, self.top_k)
        codes, ax = encode(x)
        y = None
        for e, w in zip(ids, weights):
            part = Expert(self.gate_up[e], self.down[e], self.hidden, self.inter, self.scales)(codes, ax, w)
            y = part if y is None else [f32(a + b) for a, b in zip(y, part)]
        return struct.pack(f"<{len(y)}f", *y), ids, weights


def inputs(k, hidden=256, seed=5):
    rng = random.Random(seed)
    return [[f32(rng.gauss(0, 1)) for _ in range(hidden)] for _ in range(k)]


N_TOKENS = 41


def tokens(n=N_TOKENS, vocab=DENSE["vocab"]):
    return [(i * 37 + i // 7 * 11 + 5) % vocab for i in range(n)]


class Build:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = d = Path(self.tmp.name)
        self.lib = lib = C.CDLL(str(nr.block_library()))
        P = C.c_void_p
        lib.nabi3_moe_scratch.argtypes, lib.nabi3_moe_scratch.restype = [P, C.c_int], C.c_size_t
        lib.nabi3_moe_ffn.argtypes = [C.c_int, P, P, C.c_int, P, P, P, C.c_int]
        lib.nabi3_moe_route.argtypes = [C.c_int, P, P, C.c_int, P, P, C.c_int]
        lib.nabi_file_open.argtypes, lib.nabi_file_open.restype = [C.c_char_p, C.c_char_p, C.c_size_t], P
        lib.nabi_file_close.argtypes = [P]
        lib.nabi_block_new.argtypes, lib.nabi_block_new.restype = [P, C.c_uint, C.c_size_t, C.c_int, C.c_char_p, C.c_size_t], P
        lib.nabi_block_set_kv_dtype.argtypes = [P, C.c_uint32]
        lib.nabi_block_step.argtypes, lib.nabi_block_step.restype = [P, P, P], C.c_long
        lib.nabi_block_free.argtypes = [P]
        lib.nabi_block_trace_len.argtypes, lib.nabi_block_trace_len.restype = [P], C.c_size_t
        lib.nabi_block_trace.argtypes = [P, P]
        self.isas = [SCALAR] + [AVX2] * bool(lib.nabi3_have_avx2())
        self.moe = {}
        for scales in SCALES:
            dims = moe_dims(7, 3, 128)
            self.moe[scales] = write_model(d / f"moe{scales}.nabi", dims, make_tensors(dims, scales), scales)
        self.tensors = make_tensors(dims)
        self.dims = dims
        eight = moe_dims(16, 8, 128, n_layers=1)
        self.eight = write_model(d / "eight.nabi", eight, make_tensors(eight))
        dense = make_tensors(DENSE)
        self.dense = write_model(d / "dense.nabi", DENSE, dense)
        copies, dims = as_experts(dense, DENSE, 5)
        self.copies = write_model(d / "copies.nabi", dims, copies)

    def close(self):
        self.tmp.cleanup()

    def cpu(self, model, n=N_TOKENS, **options):
        with nr.Engine(model, kv_budget=8_000_000, max_seq=128, **options) as e:
            return b"".join(bytes(array("f", e.step(t))) for t in tokens(n))


def setUpModule():
    global B
    B = Build()


def tearDownModule():
    B.close()


def floats(raw):
    return array("f", raw)


def relative_error(got, want):
    a, b = floats(got), floats(want)
    assert len(a) == len(b) and all(map(math.isfinite, a))
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / sum(y * y for y in b))


class LayerTest(unittest.TestCase):
    def test_every_bit_of_the_python_reference(self):
        for experts, top_k, inter, scales in ((5, 3, 128, 2), (3, 2, 256, 1), (9, 8, 128, 2), (1, 1, 128, 2)):
            layer, xs = Layer(experts, top_k, inter=inter, scales=scales), inputs(2)
            want = [layer.reference(x) for x in xs]
            for isa in B.isas:
                with self.subTest(experts=experts, top_k=top_k, scales=scales, isa=isa):
                    y, routes = layer.run(xs, isa)
                    self.assertEqual(routes, [(ids, weights) for _, ids, weights in want])
                    self.assertEqual(y, [raw for raw, _, _ in want])

    def test_batch_threads_and_isa_change_no_bit(self):
        layer, xs = Layer(11, 4), inputs(16)
        want = [layer.run([x])[0][0] for x in xs]
        self.assertGreater(len({i for x in xs for i in layer.run([x])[1][0][0]}), 6)  # different experts
        for isa in B.isas:
            for k in (1, 2, 3, 7, 16):
                for threads in (1, 3, 0):
                    got = [y for at in range(0, 16, k) for y in layer.run(xs[at:at + k], isa, threads)[0]]
                    self.assertEqual(got, want, (isa, k, threads))

    def test_equal_logits_go_to_the_lowest_ids(self):
        row = [0.25] * 256
        layer, xs = Layer(6, 3, router=[[-v for v in row], row, row, [2 * v for v in row], row, row]), [[1.0] * 256] * 4
        y, routes = layer.run(xs)  # also: all tokens on the same experts
        self.assertEqual({tuple(ids) for ids, _ in routes}, {(3, 1, 2)})
        self.assertEqual(len(set(y)), 1)
        self.assertEqual(routes[0][1][1], routes[0][1][2])
        zero = [[0.0] * 256]
        (y,), ((ids, weights),) = layer.run(zero)
        self.assertEqual((ids, weights), ([0, 1, 2], [f32(1 / 3)] * 3))
        self.assertEqual(set(floats(y)), {0.0})

    def test_bad_input_stays_in_bounds_and_is_visible(self):
        layer, good = Layer(6, 3), inputs(1)[0]
        want = layer.run([good])[0][0]
        for isa in B.isas:
            for bad in (math.nan, math.inf, 3e38):
                x = [bad] * 256
                y, routes = layer.run([good, x], isa)
                self.assertEqual(routes[1][0], [0, 1, 2])
                self.assertTrue(all(map(math.isnan, routes[1][1])) and all(map(math.isnan, floats(y[1]))))
                self.assertEqual(y[0], want)

    def test_bad_shapes_are_refused(self):
        good = Layer(6, 3)
        for change in (dict(hidden=100), dict(inter=64), dict(experts=0), dict(top_k=0), dict(top_k=7), dict(scales=3), dict(experts=65536)):
            m = Moe.from_buffer_copy(good.c)
            for k, v in change.items():
                setattr(m, k, v)
            self.assertEqual(B.lib.nabi3_moe_scratch(C.byref(m), 1), 0, change)
        for k in (0, 17):
            self.assertEqual(B.lib.nabi3_moe_scratch(C.byref(good.c), k), 0)


class FileTest(unittest.TestCase):
    def open_error(self, path):
        err = C.create_string_buffer(300)
        f = B.lib.nabi_file_open(os.fsencode(path), err, len(err))
        if f:
            B.lib.nabi_file_close(f)
        return "" if f else err.value.decode()

    def test_header_and_inspector(self):
        for scales, path in B.moe.items():
            h = nr.read_header(path)
            self.assertEqual((h.version, h.num_experts, h.num_experts_per_tok, h.moe_intermediate, h.intermediate),
                             (nx.VERSION_MOE, 7, 3, 128, 384))
            r = ni.inspect(path)
            self.assertEqual((r["errors"], r["warnings"]), ([], []))
            self.assertEqual([r["header"][k] for k in nx.MOE_FIELDS], [7, 3, 128])
            self.assertIn("num_experts 7, num_experts_per_tok 3, moe_intermediate 128", ni.to_ascii(r))
            self.assertEqual(len(r["tensors"]), 2 * 11 + 3)
            self.assertTrue(ni.inspect(path, verify=True)["ok"])
            self.assertEqual(self.open_error(path), "")
        h = nr.read_header(B.dense)
        self.assertEqual((h.version, h.num_experts, h.num_experts_per_tok, h.moe_intermediate), (nx.VERSION3, 0, 0, 0))

    def test_damaged_headers_are_refused(self):
        """By nabi_file_open() and by the inspector."""
        cases = {"no experts": {124: 0}, "too many experts": {124: 65536}, "fewer experts than chosen": {124: 2}, "none chosen": {128: 0},
                 "nine chosen": {124: 16, 128: 9, 64: 9 * 128}, "expert size 0": {132: 0}, "expert size": {132: 100, 64: 300},
                 "width is not the product": {64: 512}, "version 5": {8: 5}, "reserved": {136: 1}, "end of reserved": {252: 1}}
        for name, header in cases.items():
            with self.subTest(name):
                path = write_model(B.dir / "bad.nabi", B.dims, B.tensors, header=header)
                self.assertNotEqual(self.open_error(path), "")
                self.assertTrue(ni.inspect(path, data=False)["errors"])

    def test_damaged_tensors_are_refused(self):
        """By the engine and by the inspector."""
        gate, bank = "model.layers.1.mlp.gate.weight", "model.layers.0.mlp.experts.down_proj.nabi_panels"
        n = len(B.tensors[bank][3]) // 7

        def change(name, entry):
            t = dict(B.tensors)
            t.pop(name) if entry is None else t.update({name: entry})
            return t
        dtype, rows, cols, data = B.tensors[gate]
        f16 = b"".join(struct.pack("<e", v) for v in [0.5] * (rows * cols))
        cases = {"no router": change(gate, None), "FP16 router": change(gate, (nx.F16, rows, cols, f16)),
                 "router of 6": change(gate, (dtype, 6, cols, data[:6 * 2 * cols])), "no bank": change(bank, None),
                 "bank of 6": change(bank, (nx.P3250, 6 * 256, 128, B.tensors[bank][3][:6 * n]))}
        for name, tensors in cases.items():
            with self.subTest(name):
                path = write_model(B.dir / "bad.nabi", B.dims, tensors)
                with self.assertRaises(nr.RunError):
                    nr.Engine(path, kv_budget=8_000_000).close()
                self.assertTrue(ni.inspect(path, data=False)["errors"])
        nan = change(gate, (dtype, rows, cols, b"\xc0\x7f" + data[2:]))
        self.assertTrue(ni.inspect(write_model(B.dir / "bad.nabi", B.dims, nan))["errors"])

    def test_plan_of_qwen3_30b_a3b(self):
        """Qwen3-30B-A3B with 3.25-bit panels and the full 40,960-position FP16 cache."""
        with nr.Engine(B.copies, kv_budget=8_000_000) as e:
            m = nr.plan(e.lib, QWEN3_30B_A3B, 48 * 2 * 4 * 256 * 40960)
        self.assertEqual((m.panels, m.routers, m.norms, m.head, m.embed), (12_145_655_808, 25_165_824, 843_776, 330_612_736, 175_030_272))
        self.assertEqual((m.kv, m.kv_tokens), (4_026_531_840, 40960))
        self.assertEqual(m.device, m.panels + m.routers + m.norms + m.head + m.embed + m.kv + m.scratch)


class CpuTest(unittest.TestCase):
    def test_quantized_attention_rejects_nonfinite_projections(self):
        lib, tensors = B.lib, make_tensors(DENSE)
        err = C.create_string_buffer(300)
        vector = C.c_float * DENSE["hidden"]
        x, y = vector(*inputs(1)[0]), vector()
        for part in ("q", "k", "v"):
            # Only the last head has a bad scale. write_model recomputes the checksums.
            name = f"model.layers.0.self_attn.{part}_proj.nabi_panels"
            dtype, rows, cols, data = tensors[name]
            bad = dtype, rows, cols, data[:-2] + struct.pack("<e", math.nan)
            path = write_model(B.dir / f"bad_{part}.nabi", DENSE, {**tensors, name: bad})
            f = lib.nabi_file_open(os.fsencode(path), err, len(err))
            self.assertTrue(f, err.value)
            self.addCleanup(lib.nabi_file_close, f)
            for kv in (nr.Q4_0, nr.Q8_0):
                with self.subTest(part=part, kv=kv, runner="block"):
                    b = lib.nabi_block_new(f, 0, 16, SCALAR, err, len(err))
                    self.assertTrue(b, err.value)
                    self.addCleanup(lib.nabi_block_free, b)
                    self.assertEqual(lib.nabi_block_set_kv_dtype(b, kv), 0)
                    self.assertEqual(lib.nabi_block_step(b, x, y), -1)
                why = "non-finite query" if part == "q" else "non-finite key or value"
                with self.subTest(part=part, kv=kv, runner="model"), nr.Engine(path, kv_dtype=kv, threads=2, max_seq=16) as e:
                    with self.assertRaisesRegex(nr.RunError, why):
                        e.step(0)
                    self.assertEqual(e.lib.nabi_run_position(e.run), 0)
                    e.reset()
                    with self.assertRaisesRegex(nr.RunError, why):
                        e.step_k([0, 1], last_only=True)

    def test_copies_of_a_dense_mlp_have_its_bits(self):
        for isa in B.isas:
            for kv in (nr.F16, nr.F32, nr.Q8_0):
                self.assertEqual(B.cpu(B.copies, isa=isa, kv_dtype=kv), B.cpu(B.dense, isa=isa, kv_dtype=kv), (isa, kv))

    def test_passes_of_several_tokens_change_no_bit(self):
        for path in (*B.moe.values(), B.eight):
            want, ids = B.cpu(path), tokens()
            for threads in (1, 3):
                for k in (2, 5, 16):
                    with nr.Engine(path, kv_budget=8_000_000, max_seq=128, threads=threads) as e:
                        got = b""
                        for at in range(0, len(ids), k):
                            part = ids[at:at + k]
                            out = (C.c_float * (len(part) * DENSE["vocab"]))()
                            self.assertEqual(e.lib.nabi_run_step_k(e._run, (C.c_uint32 * len(part))(*part), len(part), out), 0)
                            got += bytes(out)
                        self.assertEqual(got, want, (threads, k))

    def test_block_runner(self):
        """nabi_block_step() of layer 0, outputs and activation codes: the bits of the dense model, and of every ISA."""
        lib, xs = B.lib, inputs(5)

        def run(path, isa):
            err = C.create_string_buffer(300)
            f = lib.nabi_file_open(os.fsencode(path), err, 300)
            b = lib.nabi_block_new(f, 0, 16, isa, err, 300)
            self.assertTrue(b, err.value)
            codes = (C.c_int8 * lib.nabi_block_trace_len(b))()
            lib.nabi_block_trace(b, codes)
            out = []
            for i, x in enumerate(xs):
                y = (C.c_float * 256)()
                self.assertEqual(lib.nabi_block_step(b, (C.c_float * 256)(*x), y), i)
                out.append((bytes(y), bytes(codes)))
            lib.nabi_block_free(b)
            lib.nabi_file_close(f)
            return out
        for isa in B.isas:
            self.assertEqual(run(B.copies, isa), run(B.dense, isa))
            self.assertEqual(run(B.moe[2], isa), run(B.moe[2], SCALAR))  # a Q8_0 cache: every sum has a fixed order

    def test_generation_speculation_and_the_program(self):
        prompt, n = tokens(20), 40
        got = []
        for spec in (False, True, "self"):
            with nr.Engine(B.moe[2], kv_budget=8_000_000, max_seq=128) as e:
                got.append(e.generate(prompt, n, spec=spec))
        self.assertEqual(len(got[0][1]), n)
        self.assertEqual(got[1:], got[:1] * 2)
        r = subprocess.run([ROOT / "build/nabi", "--model", B.moe[2], "--prompt", ",".join(map(str, prompt)), "--max-tokens", str(n),
                            "--temperature", "0", "--threads", "2", "--json"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout)
        self.assertEqual(out["tokens"], got[0][1])
        self.assertEqual(out["memory"]["routers"], 2 * 7 * 256 * 2)

    def test_cli_perplexity(self):
        import test_nabi_tok as toy
        dims = moe_dims(5, 2, 128, vocab=320)
        model = write_model(B.dir / "score.nabi", dims, make_tensors(dims))
        (B.dir / "tokenizer.json").write_text(json.dumps(toy.train(10)))
        corpus = B.dir / "sample.txt"
        corpus.write_text("one small test of perplexity")
        ids = nr.Tokenizer(B.dir).encode(corpus.read_text(), bos=True)
        cli = [ROOT / "build/nabi", "--nabi", model, "--threads", "1", "--ppl", corpus, "--json"]
        with nr.Engine(model, threads=1) as e:
            for width in (1, 7, 32):
                nll = 0.
                for i, target in enumerate(ids[1:]):
                    if i % width == 0:
                        e.reset()
                    row = e.step(ids[i])
                    nll += math.log(math.fsum(math.exp(x - row[target]) for x in row))
                got = json.loads(subprocess.check_output([*cli, "--max-seq", str(width)], timeout=60))
                self.assertEqual((got["version"], got["num_experts"], got["scored_tokens"]), (4, 5, len(ids) - 1))
                self.assertEqual(got["windows"], math.ceil((len(ids) - 1) / width))
                self.assertAlmostEqual(got["nll"], nll, delta=1e-5)
                self.assertAlmostEqual(got["ppl"], math.exp(nll / (len(ids) - 1)), delta=1e-4)
        for flag in ("--bench", "--spec", "--self-spec"):
            r = subprocess.run([*cli, flag], capture_output=True, timeout=60)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(b"--ppl cannot", r.stderr)

    def test_whole_model_against_double_precision(self):
        n = 6
        for path in (B.moe[2], B.eight):
            want = Reference(path).logits(tokens(n))
            self.assertLess(relative_error(B.cpu(path, n, kv_dtype=nr.F32), want), 1e-4)


class Reference:
    """The whole model in double precision, with the engine's INT8 rounding. Written from the documentation only."""

    def __init__(self, path):
        raw = path.read_bytes()
        self.h = h = dict(zip(ni.HEADER_FIELDS, nx.HEADER.unpack(raw[:256])[1:]), **dict(zip(nx.MOE_FIELDS, struct.unpack_from("<3I", raw, 124))))
        self.t = {}
        for name, code, _, at, size, rows, cols in nx.ENTRY.iter_unpack(raw[256:256 + 128 * h["n_tensors"]]):
            self.t[name.rstrip(b"\0").decode()] = code, rows, cols, raw[at:at + size]
        self.cache = {}

    def vector(self, name):
        return array("f", self.t[name][3])

    def table(self, name, row):
        code, _, cols, data = self.t[name]
        size, out = {nx.Q4_0: 18, nx.Q8_0: 34}[code], []
        for b in range(cols // 32):
            block = data[(row * (cols // 32) + b) * size:][:size]
            d, = struct.unpack("<e", block[:2])
            codes = struct.unpack("<32b", block[2:]) if size == 34 else [(c & 15) - 8 for c in block[2:]] + [(c >> 4) - 8 for c in block[2:]]
            out += [d * c for c in codes]
        return out

    def matrix(self, name, index=0, count=1):
        """Matrix number `index` of a stack of `count`."""
        key = name, index
        if key not in self.cache:
            _, rows, cols, data = self.t[name + ".nabi_panels"]
            n = len(data) // count
            self.cache[key] = Matrix(data[index * n:(index + 1) * n], rows // count, cols, 2)
        return self.cache[key]

    @staticmethod
    def encode(x):
        codes, ax = [], []
        for g in range(0, len(x), 128):
            z = list(x[g:g + 128])
            half = 1
            while half < 128:
                z = [z[i] + z[i + half] if not i & half else z[i - half] - z[i] for i in range(128)]
                half *= 2
            scale = max(map(abs, z)) / math.sqrt(128) / 127
            codes.append([round(v / math.sqrt(128) / scale) for v in z])
            ax.append(scale)
        return codes, ax

    def times(self, m, x):
        codes, ax = self.encode(x)
        y = [0.0] * m.rows
        for group, q, a in zip(m.groups, codes, ax):
            for r, (levels, gamma) in enumerate(group):
                y[r] += a * sum(gamma[s] * sum(map(int.__mul__, levels[64 * s:64 * s + 64], q[64 * s:64 * s + 64])) for s in range(2))
        return y

    def norm(self, x, weight):
        s = 1 / math.sqrt(sum(v * v for v in x) / len(x) + self.h["rms_eps"])
        return [v * s * w for v, w in zip(x, weight)]

    def rope(self, x, pos):
        y = list(x)
        for i in range(64):
            angle = pos * self.h["rope_theta"] ** (-2 * i / 128)
            c, s = math.cos(angle), math.sin(angle)
            y[i], y[i + 64] = x[i] * c - x[i + 64] * s, x[i + 64] * c + x[i] * s
        return y

    def experts(self, p, x):
        n, top_k, inter = (self.h[k] for k in nx.MOE_FIELDS)
        raw = self.t[p + "mlp.gate.weight"][3]
        w = [struct.unpack("<f", b"\0\0" + raw[i:i + 2])[0] for i in range(0, len(raw), 2)]
        logits = [sum(a * b for a, b in zip(w[e * len(x):], x)) for e in range(n)]
        softmax = [math.exp(v - max(logits)) for v in logits]
        chosen = sorted(range(n), key=lambda e: -logits[e])[:top_k]
        total, y = sum(softmax[e] for e in chosen), [0.0] * len(x)
        for e in chosen:
            gu = self.times(self.matrix(p + "mlp.experts.gate_up_proj", e, n), x)
            mid = [u * g / (1 + math.exp(-g)) for g, u in zip(gu[:inter], gu[inter:])]
            down = self.times(self.matrix(p + "mlp.experts.down_proj", e, n), mid)
            y = [a + softmax[e] / total * b for a, b in zip(y, down)]
        return y

    def logits(self, ids):
        h, out = self.h, []
        share = h["heads"] // h["kv_heads"]
        keys, values = {}, {}
        for pos, token in enumerate(ids):
            x = self.table(ni.EMBED, token)
            for l in range(h["n_layers"]):
                p = f"model.layers.{l}."
                n = self.norm(x, self.vector(p + "input_layernorm.weight"))
                q, k, v = (self.times(self.matrix(f"{p}self_attn.{m}_proj"), n) for m in "qkv")
                for j in range(h["kv_heads"]):
                    keys.setdefault((l, j), []).append(self.rope(self.norm(k[j * 128:j * 128 + 128], self.vector(p + "self_attn.k_norm.weight")), pos))
                    values.setdefault((l, j), []).append(v[j * 128:j * 128 + 128])
                att = []
                for j in range(h["heads"]):
                    query = self.rope(self.norm(q[j * 128:j * 128 + 128], self.vector(p + "self_attn.q_norm.weight")), pos)
                    score = [sum(a * b for a, b in zip(query, key)) / math.sqrt(128) for key in keys[l, j // share]]
                    e = [math.exp(s - max(score)) for s in score]
                    att += [sum(w * val[i] for w, val in zip(e, values[l, j // share])) / sum(e) for i in range(128)]
                x = [a + b for a, b in zip(x, self.times(self.matrix(p + "self_attn.o_proj"), att))]
                x = [a + b for a, b in zip(x, self.experts(p, self.norm(x, self.vector(p + "post_attention_layernorm.weight"))))]
            n = self.norm(x, self.vector("model.norm.weight"))
            out += [sum(a * b for a, b in zip(self.table(ni.HEAD, r), n)) for r in range(h["vocab"])]
        return array("f", out).tobytes()


@unittest.skipUnless(CUDA, "set NABI_GPU and CUDA_VISIBLE_DEVICES after make cuda-engine")
class CudaTest(unittest.TestCase):
    """Use the product library, including its Python ABI and its 16- and 32-token prefill paths."""

    def cuda(self, path, mode, kv="fp16"):
        with nr.CudaEngine(path, nr.CUDA_LIB, kv_budget=8_000_000, max_seq=128, vram_budget=200_000_000, kv_quant=kv) as e:
            ids = tokens()
            if mode > 4:
                for at in range(0, len(ids) - 1, mode):
                    self.assertTrue(e.prefill(ids[at:min(at + mode, len(ids) - 1)]))
                return bytes(e.step(ids[-1]))
            out = bytearray()
            for at in range(0, len(ids), mode):
                part = ids[at:at + mode]
                logits = (C.c_float * (len(part) * e.info.vocab))()
                self.assertTrue(e.decode(part, logits))
                out.extend(bytes(logits))
            return bytes(out)

    def test_copies_of_a_dense_mlp_have_its_bits(self):
        for mode in (1, 3, 32):
            self.assertEqual(self.cuda(B.copies, mode), self.cuda(B.dense, mode), mode)

    def test_batches_change_no_bit_and_the_cpu_agrees(self):
        last = 4 * DENSE["vocab"]
        for path in (*B.moe.values(), B.eight):
            with self.subTest(path.name):
                one, cpu = self.cuda(path, 1), B.cpu(path)
                self.assertLess(relative_error(one, cpu), 2e-2)
                self.assertLess(relative_error(one[:4 * last], cpu[:4 * last]), 5e-3)
                for mode in (2, 3, 4, 16, 32):
                    self.assertEqual(self.cuda(path, mode), one if mode <= 4 else one[-last:], mode)

    def test_quantized_kv(self):
        for kv, dtype in (("q8", nr.Q8_0), ("q4", nr.Q4_0)):
            got = self.cuda(B.moe[2], 4, kv)
            self.assertLess(relative_error(got[:1536], B.cpu(B.moe[2], kv_dtype=dtype)[:1536]), 2e-2)


if __name__ == "__main__":
    unittest.main()
