"""The operations of src/nabi_qwen4_ops.cuh against PyTorch.

    python3 -m unittest tests/test_nabi_qwen4_ops.py                                       # reference only, no GPU
    NABI_GPU=0 NVCC="nvcc -ccbin g++-12" python3 -m unittest tests/test_nabi_qwen4_ops.py  # also the kernels on that card

Two steps, because PyTorch does not define the order of its sums and its exp differs between machines:
  - StockTest: class Ref, plain PyTorch on the CPU with a fixed order of operations, computes what the unmodified
    Qwen4-MoE modules of transformers compute. Integers must be equal, floats close.
  - GpuTest: the kernels give every bit of Ref. No tolerance.
NABI_Q4_OUT=file.json saves the counts and times.
"""
import ctypes as C
import json
import math
import os
import pathlib
import shlex
import subprocess
import tempfile
import time
import unittest

try:
    import torch
except ImportError:
    raise unittest.SkipTest("needs torch")
try:
    from transformers.modeling_layers import MtpLayerHC
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
except ImportError:
    hf = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
GPU, NVCC = os.environ.get("NABI_GPU"), os.environ.get("NVCC")
HIDDEN, STREAMS, WIDE, EPS, EOS = 2048, 4, 8192, 1e-6, 248044
PLAIN, SILU, INJECT = 0, 1, 2
REPORT = {"compared": {}, "microseconds": {}}


# ---- reference -----------------------------------------------------------------------------------------------------

def total(x, lanes):
    """Sum over the last dimension in the order of the kernels."""
    x = x.reshape(*x.shape[:-1], -1, lanes)
    s = torch.zeros_like(x[..., 0, :])
    for i in range(x.shape[-2]):
        s = s + x[..., i, :]
    return pairs(s)


def pairs(s):
    while s.shape[-1] > 1:
        s = s[..., ::2] + s[..., 1::2]
    return s[..., 0]


def exp(x):
    c = torch.where(x < 88.0, x, 88.0)
    n = torch.round(c * 1.44269504088896341)
    r = (c - n * 0.693359375) - n * -2.12194440e-4
    y = torch.full_like(r, 1.9875691500e-4)
    for k in (1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1):
        y = y * r + k
    y = ((y * r) * r + r) + 1.0
    return torch.where(x > -87.0, y * ((n.int() + 127) << 23).view(torch.float32), 0.0)


def sigmoid(x):
    return 1.0 / (1.0 + exp(-x))


def silu(x):
    return x / (1.0 + exp(-x))


def softplus(x):
    t = exp(-x.abs())
    s = t / (2.0 + t)
    z = s * s
    y = torch.full_like(z, 1 / 13)
    for k in (11, 9, 7, 5, 3, 1):
        y = y * z + 1 / k
    return torch.where(x > 0, x, 0.0) + (2.0 * s) * y


def sqrt_f32(x):
    # Some CPU vector implementations of float sqrt differ from CUDA by one
    # last bit. Evaluate in double and round the root to float before division.
    return torch.sqrt(x.double()).float()


def inv_sqrt(x):
    return 1.0 / sqrt_f32(x)


def rotate(x, table):
    """RoPE on the first 64 elements; table [..., 64]: cosines, then sines."""
    a, b, c, s = x[..., :32], x[..., 32:64], table[..., :32], table[..., 32:]
    return torch.cat((a * c + -b * s, b * c + a * s, x[..., 64:]), -1)


class Ref:
    """Every operation in float32 PyTorch on the CPU. States are tensors that the methods change in place."""

    def zeros(self, *shape):
        return torch.zeros(shape)

    def load(self, x):
        return x.clone()

    def get(self, x, shape=None):
        return x.clone()

    def norm(self, x, weight, eps=EPS, rope=None, pos=0):
        """x [k, heads, dim], weight [weights, dim]"""
        inv = inv_sqrt(total(x * x, 128) / x.shape[-1] + eps)[..., None]
        y = (x * inv) * (1.0 + weight[torch.arange(x.shape[1]) % len(weight)])
        return y if rope is None else rotate(y, rope[pos:pos + len(x), None])

    def mv(self, w, x, post=PLAIN):
        w, s = w.float(), torch.zeros(len(x), len(w), 128)
        for i in range(0, w.shape[1], 128):
            s = s + w[:, i:i + 128] * x[:, None, i:i + 128]
        y = pairs(s)
        return y if post == PLAIN else silu(y * 0.25) if post == SILU else 2.0 * sigmoid(y * 0.25)

    def conv(self, past, x, w, dilation, add=None, onto=None, keep=None):
        """past [3 * dilation, channels]; keeps the inputs up to token `keep` of this pass"""
        full, k = torch.cat((past, x)), len(x)
        y = w[0] * full[:k]
        for j in range(1, 4):
            y = y + w[j] * full[j * dilation:j * dilation + k]
        keep = k if keep is None else keep
        past.copy_(full[keep:keep + 3 * dilation])
        y = silu(y)
        return y if add is None else onto + (add + y)

    def gdn(self, state, qkv, a, b, z, p, snapshot=None, at=0):
        """qkv after the convolution. state [32, 128, 128]"""
        k = len(qkv)
        q, key, v = qkv[:, :2048].view(k, 16, 128), qkv[:, 2048:4096].view(k, 16, 128), qkv[:, 4096:].view(k, 32, 128)
        q, key = (x * inv_sqrt(total(x * x, 32) + 1e-6)[..., None] for x in (q, key))
        q = (q / math.sqrt(128)).repeat_interleave(2, 1)
        key = key.repeat_interleave(2, 1)
        decay, beta = exp(-(p["rate"] * softplus(a + p["bias"]))), sigmoid(b)
        y = torch.zeros(k, 32, 128)
        for t in range(k):
            s = state * decay[t, :, None, None]
            delta = (v[t] - total((s * key[t, :, :, None]).transpose(1, 2), 4)) * beta[t, :, None]
            s = s + key[t, :, :, None] * delta[:, None]
            y[t] = total((s * q[t, :, :, None]).transpose(1, 2), 4)
            state.copy_(s)
            if snapshot is not None and t == at:
                snapshot.copy_(s)
        inv = inv_sqrt(total(y * y, 32) / 128 + EPS)[..., None]
        return ((p["norm"] * (y * inv)) * sigmoid(z.view(k, 32, 128))).flatten(1)

    def hc_mix(self, up, z, x):
        w, s = up.float().view(4, HIDDEN, 256), torch.zeros(len(z), 4, HIDDEN, 32)
        for i in range(0, 256, 32):
            s = s + w[..., i:i + 32] * z[:, None, None, i:i + 32]
        return pairs((sigmoid(pairs(s)) * x).transpose(1, 2)) * 0.25

    def inject(self, h, y, weight=None):
        return h + (y[:, None] if weight is None else y[:, None] * weight[..., None])

    def index_append(self, tail, keys, qk, weight, rope, pos):
        raw = torch.cat((tail[:pos % 4], qk[:, 512:]))
        first, n = pos // 4, len(raw) // 4
        if n:
            v = pairs(raw[:4 * n].view(n, 4, 128).transpose(1, 2)) * 0.25
            inv = inv_sqrt(total(v * v, 128) / 128 + EPS)[:, None]
            keys[first:first + n] = rotate((v * inv) * (1.0 + weight), rope[4 * first:4 * (first + n):4])
        tail[:len(raw) - 4 * n] = raw[4 * n:]

    def scores(self, q, keys):
        s = torch.stack([total(q[t, :, None] * keys[None], 32) for t in range(len(q))])
        return pairs(torch.where(s > 0, s, 0.0).transpose(1, 2)) / math.sqrt(128)

    def select(self, q, keys, pos):
        """[(chosen groups ascending)] per token"""
        out = []
        for t in range(len(q)):
            n = (pos + t + 1) // 4
            if n <= 512:
                out.append(torch.arange(n))
            else:
                order = self.scores(q[t:t + 1], keys[:n])[0].sort(descending=True, stable=True).indices
                out.append(order[:512].sort().values)
        return out

    def attend(self, q, raw, keys, values, chosen, pos):
        """q [k, 16, 256]; raw [k, 8192]; keys and values [tokens, 2, 256]"""
        out = []
        for t in range(len(q)):
            seen = pos + t + 1
            at = torch.cat(((chosen[t][:, None] * 4 + torch.arange(4)).flatten(), torch.arange(seen // 4 * 4, seen)))
            n, heads = len(at), torch.arange(16) // 8
            k, v = keys[at][:, heads].transpose(0, 1), values[at][:, heads].transpose(0, 1)
            s = total(q[t, :, None] * k, 32) * 0.0625
            e = exp(s - s.amax(-1, keepdim=True))
            pad = -n % 256
            w = e / total(torch.nn.functional.pad(e, (0, pad)), 256)[:, None]
            y = total(torch.nn.functional.pad(w[..., None] * v, (0, 0, 0, -n % 4)).transpose(1, 2), 4)
            out.append(y * sigmoid(raw[t].view(16, 512)[:, 256:]))
        return torch.stack(out).flatten(1)

    def ple(self, tokens, factor, size, offset, table, staged=False, pick=None):
        """tokens [2 + k]. Rows of the table and their numbers."""
        now, one, two = tokens[2:], tokens[1:-1], tokens[:-2]
        two = torch.where(one == EOS, EOS, two)
        mix = now * factor[0] ^ one * factor[1]
        ids = torch.cat((mix[:, None] % size[:8], (mix ^ two * factor[2])[:, None] % size[8:]), 1) + offset
        return ids, (pick(ids) if pick else table[ids]).float().flatten(1)

    def ple_gate(self, key, query, value):
        g = total(key * query, 128) / math.sqrt(2048)
        root = sqrt_f32(torch.clamp_min(g.abs(), 1e-6))
        return sigmoid(root * g.sign())[..., None] * value[:, None]

    def argmax(self, logits):
        return torch.tensor([int((row == row.max()).nonzero()[0, 0]) for row in logits])


# ---- kernels -------------------------------------------------------------------------------------------------------

F, I, P = C.c_float, C.c_int32, C.c_void_p


STRUCTS = {
    "norm": [(n, P) for n in ("x", "weight", "y", "rope")]
            + [(n, I) for n in "k heads dim weights token_stride head_stride y_stride pos".split()] + [("eps", F)],
    "mv": [(n, P) for n in "wxy"] + [(n, I) for n in ("n", "rows", "cols", "post")],
    "conv": [(n, P) for n in ("x", "w", "add", "y")] + [(n, I) for n in ("k", "channels", "dilation")],
    "gdn": [(n, P) for n in "qkv a b rate bias gates state snapshot y z weight".split()]
           + [("k", I), ("snapshot_at", I), ("eps", F)],
    "hc_mix": [(n, P) for n in ("up", "z", "x", "y")] + [("k", I)],
    "index": [(n, P) for n in "qk q tail keys weight rope scores chosen count".split()]
             + [(n, I) for n in ("pos", "k", "stride")] + [("eps", F)],
    "attn": [(n, P) for n in "q raw keys values chosen count y".split()] + [("pos", I), ("k", I)],
    "ple": [("tokens", P), ("factor", C.c_int64 * 3), ("size", C.c_int64 * 16), ("offset", C.c_int64 * 16), ("table", P),
            ("staged", I), ("eos", I), ("k", I), ("ids", P), ("y", P)],
    "ple_gate": [(n, P) for n in ("key", "query", "value", "y")] + [("k", I)],
}
STRUCTS = {name: type(name, (C.Structure,), {"_fields_": fields}) for name, fields in STRUCTS.items()}

CALLS = dict(norm="norm", mv="mv", conv="conv", gdn_prep="gdn", gdn_scan="gdn", gdn_out="gdn", hc_mix="hc_mix",
             index_key="index", index_keep="index", index_select="index", attn="attn", ple_lookup="ple", ple_int4="ple", ple_gate="ple_gate")

DRIVER = r"""
#include "nabi_qwen4_ops.cuh"
#include <chrono>
#include <cstdio>
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int bad(cudaError_t e) { if (e) fprintf(stderr, "cuda: %s\n", cudaGetErrorString(e)); return e; }
/* Seconds of `reps` launches, or -1 */
#define TIMED(...) do { if (bad(cudaDeviceSynchronize())) return -1; const double t0 = now();       \
    for (int i = 0; i < reps; i++) { __VA_ARGS__; }                                                   \
    if (bad(cudaGetLastError()) || bad(cudaDeviceSynchronize())) return -1; return now() - t0; } while (0)
extern "C" {
void *t_device(size_t n) { void *p = 0; return bad(cudaMalloc(&p, n)) ? 0 : p; }
void *t_pinned(size_t n) { void *p = 0; return bad(cudaHostAlloc(&p, n, cudaHostAllocMapped)) ? 0 : p; }
void t_free(void *p) { bad(cudaFree(p)); }
void t_free_pinned(void *p) { bad(cudaFreeHost(p)); }
int t_fill(void *p, int v, size_t n) { return bad(cudaMemset(p, v, n)); }
int t_put(void *d, const void *s, size_t n) { return bad(cudaMemcpy(d, s, n, cudaMemcpyHostToDevice)); }
int t_get(void *d, const void *s, size_t n) { return bad(cudaMemcpy(d, s, n, cudaMemcpyDeviceToHost)); }
int t_name(char *name, int n) {
    cudaDeviceProp p; int count = 0;
    if (bad(cudaGetDeviceCount(&count)) || bad(cudaGetDeviceProperties(&p, 0))) return -1;
    snprintf(name, n, "%s, bus %02x, sm_%d%d", p.name, p.pciBusID, p.major, p.minor);
    return count;
}
// Keep anonymous-namespace argument types out of the exported C ABI.
int64_t t_ple_id(const void *a, const int32_t *tokens, int t, int h) {
    return q4_ple_id(*static_cast<const q4_ple_args *>(a), tokens, t, h);
}
double t_conv_keep(float *x, int k, int dilation, int channels, int reps) { TIMED(q4_conv_keep(x, k, dilation, channels)); }
double t_inject(float *h, const float *y, const float *w, int k, int reps) { TIMED(q4_inject(h, y, w, k)); }
double t_argmax(const float *x, int vocab, int32_t *id, int k, int reps) { TIMED(q4_argmax(x, vocab, id, k)); }
%s
}
"""


def driver_source():
    wrappers = (f"double t_{name}(const void *a, int reps) {{ "
                f"TIMED(q4_{name}(*static_cast<const q4_{args}_args *>(a))); }}"
                for name, args in CALLS.items())
    return DRIVER.replace("%s\n}", "\n".join(wrappers) + "\n}")


class Card:
    """The methods of Ref with the kernels. Tensors go in and out; states stay on the card."""

    def __init__(self):
        self.dir = tempfile.TemporaryDirectory(prefix="nabi_q4_", dir=os.environ.get("TMPDIR"))
        src, lib = pathlib.Path(self.dir.name, "driver.cu"), pathlib.Path(self.dir.name, "driver.so")
        src.write_text(driver_source())
        cmd = shlex.split(NVCC) + ["-std=c++17", "-O3", "--gpu-architecture", os.environ.get("NABI_Q4_ARCH", "sm_86"),
                                   f"-I{ROOT / 'src'}", "-shared", "-Xcompiler", "-fPIC", str(src), "-o", str(lib)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-4000:])
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU)
        self.so, self.seconds, self.reps = C.CDLL(str(lib)), {}, 1
        for name in ("t_device", "t_pinned"):
            getattr(self.so, name).restype, getattr(self.so, name).argtypes = P, [C.c_size_t]
        self.so.t_free.argtypes = self.so.t_free_pinned.argtypes = [P]
        self.so.t_put.argtypes = self.so.t_get.argtypes = [P, P, C.c_size_t]
        self.so.t_fill.argtypes = [P, C.c_int, C.c_size_t]
        self.so.t_ple_id.restype, self.so.t_ple_id.argtypes = C.c_int64, [P, P, C.c_int, C.c_int]
        self.so.t_conv_keep.argtypes = [P, C.c_int, C.c_int, C.c_int, C.c_int]
        self.so.t_inject.argtypes = [P, P, P, C.c_int, C.c_int]
        self.so.t_argmax.argtypes = [P, C.c_int, P, C.c_int, C.c_int]
        for name in list(CALLS) + ["conv_keep", "inject", "argmax"]:
            getattr(self.so, "t_" + name).restype = C.c_double
        name = C.create_string_buffer(200)
        self.count = self.so.t_name(name, 200)
        self.name = name.value.decode()

    class Buffer:
        def __init__(self, card, size, pinned=False):
            self.card, self.pinned = card, pinned
            self.p = (card.so.t_pinned if pinned else card.so.t_device)(max(size, 256))
            if not self.p:
                raise MemoryError(size)

        def __del__(self):
            (self.card.so.t_free_pinned if self.pinned else self.card.so.t_free)(self.p)

    def zeros(self, *shape):
        n = 4 * math.prod(shape)
        b = self.Buffer(self, n)
        b.shape = shape
        assert self.so.t_fill(b.p, 0, n) == 0
        return b

    def load(self, x):
        x = x.contiguous()
        b = self.Buffer(self, x.nbytes)
        b.shape = tuple(x.shape)
        assert self.so.t_put(b.p, x.data_ptr(), x.nbytes) == 0
        return b

    def get(self, b, shape=None, dtype=torch.float32):
        x = torch.empty(shape or b.shape, dtype=dtype)
        assert self.so.t_get(x.data_ptr(), b.p, x.nbytes) == 0
        return x

    def out(self, *shape, dtype=torch.float32):
        """Filled with NaN: a missing result is a mismatch."""
        b = self.Buffer(self, 8 * math.prod(shape))
        b.shape = shape
        assert self.so.t_fill(b.p, 255, 8 * math.prod(shape)) == 0
        return b

    def note(self, name, seconds):
        assert seconds >= 0, name
        self.seconds[name] = seconds / self.reps

    def call(self, name, reps=None, **args):
        a = STRUCTS[CALLS[name]](**{n: v.p if isinstance(v, self.Buffer) else v for n, v in args.items()})
        self.note(name, getattr(self.so, "t_" + name)(C.byref(a), reps or self.reps))

    def norm(self, x, weight, eps=EPS, rope=None, pos=0):
        k, heads, dim = x.shape
        y = self.out(k, heads, dim)
        self.call("norm", x=self.load(x), weight=self.load(weight), y=y, rope=None if rope is None else self.load(rope),
                  k=k, heads=heads, dim=dim, weights=len(weight), token_stride=heads * dim, head_stride=dim,
                  y_stride=heads * dim, pos=pos, eps=eps)
        return self.get(y)

    def mv(self, w, x, post=PLAIN):
        y = self.out(len(x), len(w))
        self.call("mv", w=self.load(w), x=self.load(x), y=y, n=len(x), rows=len(w), cols=w.shape[1], post=post)
        return self.get(y)

    def conv(self, past, x, w, dilation, add=None, onto=None, keep=None):
        rows, (k, channels) = 3 * dilation, x.shape
        full = self.load(torch.cat((self.get(past), x)))
        y = self.out(k, channels) if add is None else self.load(onto)
        self.call("conv", reps=1, x=full, w=self.load(w), add=None if add is None else self.load(add), y=y,
                  k=k, channels=channels, dilation=dilation)
        self.note("conv_keep", self.so.t_conv_keep(full.p, k if keep is None else keep, dilation, channels, 1))
        kept = self.get(full, (rows, channels))
        assert self.so.t_put(past.p, kept.data_ptr(), kept.nbytes) == 0
        return self.get(y)

    def gdn(self, state, qkv, a, b, z, p, snapshot=None, at=0):
        k = len(qkv)
        y = self.out(k, 4096)
        args = dict(qkv=self.load(qkv), a=self.load(a), b=self.load(b), rate=self.load(p["rate"]), bias=self.load(p["bias"]),
                    gates=self.out(k, 32, 2), state=state, snapshot=snapshot, y=y, z=self.load(z), weight=self.load(p["norm"]),
                    k=k, snapshot_at=at, eps=EPS)
        self.call("gdn_prep", reps=1, **args)
        self.call("gdn_scan", **args)
        self.call("gdn_out", reps=1, **args)
        return self.get(y)

    def hc_mix(self, up, z, x):
        y = self.out(len(z), HIDDEN)
        self.call("hc_mix", up=self.load(up), z=self.load(z), x=self.load(x), y=y, k=len(z))
        return self.get(y)

    def inject(self, h, y, weight=None):
        to, y, w = self.load(h), self.load(y), None if weight is None else self.load(weight)
        self.note("inject", self.so.t_inject(to.p, y.p, w and w.p, len(h), 1))
        return self.get(to)

    def index_append(self, tail, keys, qk, weight, rope, pos):
        args = dict(qk=self.load(qk), tail=tail, keys=keys, weight=self.load(weight), rope=self.load(rope), pos=pos, k=len(qk), eps=EPS)
        self.call("index_key", **args)
        self.call("index_keep", **args)

    def select(self, q, keys, pos):
        k = len(q)
        stride = (pos + k) // 4 + 5
        chosen, count = self.out(k, 512), self.out(k)
        self.call("index_select", q=self.load(q), keys=keys, scores=self.out(k, stride), chosen=chosen, count=count, pos=pos, k=k, stride=stride)
        chosen, count = self.get(chosen, dtype=torch.int32), self.get(count, dtype=torch.int32)
        assert bool((chosen[torch.arange(512) >= count[:, None]] == -1).all()), "wrote past the count"
        return [row[:n].long() for row, n in zip(chosen, count)]

    def attend(self, q, raw, keys, values, chosen, pos):
        k, table = len(q), torch.full((len(q), 512), -1, dtype=torch.int32)
        for row, c in zip(table, chosen):
            row[:len(c)] = c
        y = self.out(k, 4096)
        self.call("attn", q=self.load(q), raw=self.load(raw), keys=keys, values=values, chosen=self.load(table),
                  count=self.load(torch.tensor([len(c) for c in chosen], dtype=torch.int32)), y=y, pos=pos, k=k)
        return self.get(y)

    def ple(self, tokens, factor, size, offset, table, staged=False, pick=None):
        """The table is pinned host memory that the kernel reads over PCIe. staged: the host picks the rows first."""
        k, ids, y = len(tokens) - 2, self.out(len(tokens) - 2, 16, dtype=torch.int64), self.out(len(tokens) - 2, 2048)
        tokens = tokens.int().contiguous()
        ints = dict(factor=(C.c_int64 * 3)(*factor.tolist()), size=(C.c_int64 * 16)(*size.tolist()), offset=(C.c_int64 * 16)(*offset.tolist()))
        if staged:
            a = STRUCTS["ple"](eos=EOS, k=k, **ints)
            own = torch.tensor([[self.so.t_ple_id(C.byref(a), tokens.data_ptr(), t, h) for h in range(16)] for t in range(k)])
            table = pick(own.flatten()).contiguous() if pick else table[own.flatten()].contiguous()
        host = self.Buffer(self, table.nbytes, pinned=True)
        C.memmove(host.p, table.data_ptr(), table.nbytes)
        self.call("ple_lookup", tokens=self.load(tokens), table=host, staged=staged, eos=EOS, k=k, ids=ids, y=y, **ints)
        ids = self.get(ids, dtype=torch.int64)
        assert not staged or torch.equal(ids, own), "host and card disagree"
        return ids, self.get(y)

    def ple_gate(self, key, query, value):
        y = self.out(len(key), 4, HIDDEN)
        self.call("ple_gate", key=self.load(key), query=self.load(query), value=self.load(value), y=y, k=len(key))
        return self.get(y)

    def argmax(self, logits):
        id, x = self.out(len(logits)), self.load(logits)
        self.note("argmax", self.so.t_argmax(x.p, logits.shape[1], id.p, len(logits), self.reps))
        return self.get(id, dtype=torch.int32).long()


def mismatches(a, b):
    """Elements whose bits differ; -0.0 is not 0.0."""
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
    if a.dtype == torch.float32:
        a, b = a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
    return int((a != b).sum())


class Both:
    """Runs each operation on the reference and on the card, counts differing elements, and goes on with the card's."""
    STATEFUL = {"conv": (0,), "gdn": (0,), "index_append": (0, 1), "select": (1,), "attend": (2, 3)}

    def __init__(self, card, counts):
        self.ref, self.card, self.counts = Ref(), card, counts

    def zeros(self, *shape):
        return self.ref.zeros(*shape), self.card.zeros(*shape)

    def load(self, x):
        return self.ref.load(x), self.card.load(x)

    def check(self, name, want, got):
        n = self.counts.setdefault(name, [0, 0])
        n[0] += want.numel()
        n[1] += mismatches(want, got)

    def get(self, pair):
        return self.card.get(pair[1])

    def __getattr__(self, name):
        def run(*args, **kw):
            pairs_at = self.STATEFUL.get(name, ())
            mine = [[a[i] if n in pairs_at else a for n, a in enumerate(args)] for i in (0, 1)]
            kws = [{k: v[i] if k == "snapshot" and v is not None else v for k, v in kw.items()} for i in (0, 1)]
            want, got = getattr(self.ref, name)(*mine[0], **kws[0]), getattr(self.card, name)(*mine[1], **kws[1])
            for w, g in zip(want, got) if isinstance(want, (list, tuple)) else [] if want is None else [(want, got)]:
                self.check(name, w, g)
            for at in pairs_at:
                self.check(name + " state", args[at][0], self.card.get(args[at][1]))
            if kw.get("snapshot") is not None:
                self.check(name + " state", kw["snapshot"][0], self.card.get(kw["snapshot"][1]))
            return got
        return run


# ---- a Qwen4 layer from these operations ----------------------------------------------------------------------------

def config(**kw):
    c = Qwen4MoeTextConfig(**{**dict(
        num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"], hc_lowrank=256, indexer_head_dim=128,
        indexer_n_heads=4, indexer_kv_heads=1, output_gate_type="sigmoid", num_experts=4, num_experts_per_tok=2, vocab_size=248320,
        ple_layer_ids=[2], ple_embed_dim=2048, ngram_vocab_size_base=1000, make_ngram_vocab_size_divisible_by=512,
        eos_token_id=EOS, pad_token_id=None, max_position_embeddings=1 << 20,
        rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25, mrope_section=[11, 11, 10])), **kw})
    c._attn_implementation = "eager"
    return c


@torch.no_grad()
def scramble(module, seed):
    """Random BF16 weights of plausible size, held as float32."""
    g = torch.Generator().manual_seed(seed)
    for name, p in module.named_parameters():
        scale = 0.3 if p.ndim == 1 or "conv1d" in name else 1.0 if "embedding" in name else 1.5 / math.sqrt(p.shape[-1])
        x = torch.randn(p.shape, generator=g) * scale
        if name.endswith("A_log"):
            x = torch.rand(p.shape, generator=g).mul(15).add(0.01).log()
        elif name.endswith("dt_bias") or name.endswith("linear_attn.norm.weight"):
            x = x + 1
        p.copy_(x.bfloat16())
    return module.eval()


def rope_table(c, n):
    cos, sin = hf.Qwen4MoeTextRotaryEmbedding(c)(torch.zeros(1), torch.arange(n).view(1, 1, -1).expand(3, 1, -1))
    return (cos, sin), torch.cat((cos[0, :, :32], sin[0, :, :32]), -1)


class Block:
    """One decoder layer. The mixture of experts is not new in Qwen4: it stays the module of transformers."""

    def __init__(self, ops, layer, rope):
        self.ops, self.m, self.rope, self.pos = ops, layer, rope, 0
        b = lambda x: x.weight.detach().bfloat16()
        self.b = b
        if layer.ple is not None:
            self.ple_past, self.last = ops.zeros(9, WIDE), torch.tensor([EOS, EOS])
        if layer.layer_type == "linear_attention":
            at = layer.linear_attn
            self.past, self.state = ops.zeros(3, WIDE), ops.zeros(32, 128, 128)
            self.gates = dict(rate=at.A_log.detach().exp(), bias=at.dt_bias.detach(), norm=at.norm.weight.detach())
        else:
            self.tail, self.keys = ops.zeros(4, 128), ops.zeros(len(rope) // 4, 128)
            self.k, self.v = [], []

    def mix(self, hc, h):
        """input of the block, injection weights"""
        o, k = self.ops, len(h)
        x = o.norm(h, hc.hc_norm.weight.detach().view(4, HIDDEN))
        z = o.mv(self.b(hc.input_mix_weight_down), x.view(k, WIDE), SILU)
        y = o.hc_mix(self.b(hc.input_mix_weight_up), z, x)
        return y, None if hc.block_inject_weight is None else o.mv(self.b(hc.block_inject_weight), x.view(k, WIDE), INJECT)

    def linear(self, x):
        o, m = self.ops, self.m.linear_attn
        qkv = o.conv(self.past, o.mv(self.b(m.in_proj_qkv), x), m.conv1d.weight.detach()[:, 0].T, 1)
        y = o.gdn(self.state, qkv, o.mv(self.b(m.in_proj_a), x), o.mv(self.b(m.in_proj_b), x), o.mv(self.b(m.in_proj_z), x), self.gates)
        return o.mv(self.b(m.out_proj), y)

    def sparse(self, x):
        o, m, k = self.ops, self.m.self_attn, len(x)
        n = lambda f: f.weight.detach()[None]
        raw = o.mv(self.b(m.q_proj), x)
        q = o.norm(raw.view(k, 16, 512)[..., :256].contiguous(), n(m.q_norm), rope=self.rope, pos=self.pos)
        self.k.append(o.norm(o.mv(self.b(m.k_proj), x).view(k, 2, 256), n(m.k_norm), rope=self.rope, pos=self.pos))
        self.v.append(o.mv(self.b(m.v_proj), x).view(k, 2, 256))
        qk = o.mv(self.b(m.indexer.index_qk_proj), x)
        query = o.norm(qk[:, :512].reshape(k, 4, 128), n(m.indexer.q_layernorm), rope=self.rope, pos=self.pos)
        o.index_append(self.tail, self.keys, qk, m.indexer.k_layernorm.weight.detach(), self.rope, self.pos)
        chosen = o.select(query, self.keys, self.pos)
        y = o.attend(q, raw, o.load(torch.cat(self.k)), o.load(torch.cat(self.v)), chosen, self.pos)
        return o.mv(self.b(m.o_proj), y)

    def grams(self, h, tokens):
        o, m, k = self.ops, self.m.ple, len(h)
        w = lambda f: f.weight.detach().view(4, HIDDEN)
        e = m.ple_embedding
        history = torch.cat((self.last, tokens))
        self.last = history[-2:]
        _, x = o.ple(history, e.layer_multipliers, e.ngram_heads_vocab_sizes, e.ngram_heads_offsets, self.b(e.ngram_embedding))
        key = o.norm(o.mv(self.b(m.key_proj), x).view(k, 4, HIDDEN), w(m.norm_key))
        gated = o.ple_gate(key, o.norm(h, w(m.norm_query)), o.mv(self.b(m.value_proj), x))
        inner = o.norm(gated, w(m.norm_conv)).view(k, WIDE)
        return o.conv(self.ple_past, inner, m.conv1d.weight.detach()[:, 0].T, 3, add=gated.view(k, WIDE), onto=h.view(k, WIDE)).view(k, 4, HIDDEN)

    @torch.no_grad()
    def __call__(self, h, tokens=None):
        """h [k, 4, 2048]"""
        if self.m.ple is not None:
            h = self.grams(h, tokens)
        x, weight = self.mix(self.m.attn_hyper_connection, h)
        h = self.ops.inject(h, self.linear(x) if self.m.layer_type == "linear_attention" else self.sparse(x), weight)
        x, weight = self.mix(self.m.mlp_hyper_connection, h)
        self.pos += len(h)
        # one token at a time: the bits of a PyTorch matmul depend on the batch
        return self.ops.inject(h, torch.cat([self.m.mlp(row[None, None])[0] for row in x]), weight)


class Draft:
    """The MTP head: next token's embedding and the hidden streams go in, logits and the drafted token come out."""

    def __init__(self, ops, head, lm_head, rope):
        self.ops, self.m, self.lm_head, self.block = ops, head, lm_head, Block(ops, head.mtp_block, rope)

    @torch.no_grad()
    def __call__(self, embeds, h):
        o, m, b, k = self.ops, self.m, self.block.b, len(h)
        e = o.mv(b(m.e_proj), o.norm(embeds[:, None], m.enorm.weight.detach()[None])[:, 0])
        x = o.norm(h, m.hnorm.weight.detach().view(4, HIDDEN)).reshape(4 * k, HIDDEN)
        h = self.block(o.inject(o.mv(b(m.h_proj), x).view(k, 4, HIDDEN), e))
        logits = o.mv(self.lm_head, self.block.mix(m.hyper_connection_mixer, h)[0])
        return logits, o.argmax(logits)


def passes(n, sizes):
    at, out = 0, []
    while at < n:
        k = min(sizes[len(out) % len(sizes)], n - at)
        out.append((at, at + k))
        at += k
    return out


class Models:
    """Layers of transformers with random weights and the input they all get."""
    TOKENS = 13

    def __init__(self):
        c = self.c = config()
        g = torch.Generator().manual_seed(5)
        n = self.TOKENS
        self.position, self.rope = rope_table(c, 64)
        self.linear = scramble(hf.Qwen4MoeTextDecoderLayer(c, 1), 1)
        self.sparse = scramble(hf.Qwen4MoeTextDecoderLayer(c, 3), 2)
        self.head = scramble(MtpLayerHC(c, hf.Qwen4MoeTextDecoderLayer, hf.Qwen4MoeTextRMSNorm, hf.Qwen4MoeTextGatedResidual, 3), 3)
        self.lm_head = (torch.randn(4096, HIDDEN, generator=g) * 0.03).bfloat16()
        self.h, self.embeds = torch.randn(n, 4, HIDDEN, generator=g), torch.randn(n, HIDDEN, generator=g)
        self.tokens = torch.randint(0, 248000, (n,), generator=g)
        self.tokens[[4, 9, 10]] = EOS
        self.mask = torch.arange(n + 1)[None]

    def run(self, name, ops, sizes):
        n = self.TOKENS
        if name == "mtp":
            f = Draft(ops, self.head, self.lm_head, self.rope)
            out = [f(self.embeds[a:b], self.h[a:b]) for a, b in passes(n, sizes)]
            return torch.cat([x[0] for x in out]), torch.cat([x[1] for x in out])
        f = Block(ops, getattr(self, name), self.rope)
        return (torch.cat([f(self.h[a:b], self.tokens[a:b]) for a, b in passes(n, sizes)]),)

    @torch.no_grad()
    def stock(self, name):
        n, h = self.TOKENS, self.h.flatten(1)[None]
        if name == "mtp":
            y = self.head(self.embeds[None], h, tuple(x[:, :n] for x in self.position), self.mask, None, None)[0]
            logits = y @ self.lm_head.float().T
            return logits, logits.argmax(-1)
        y = getattr(self, name)(h, tuple(x[:, :n] for x in self.position), attention_mask=self.mask, ple_input_ids=self.tokens[None])
        return (y[0].view(n, 4, HIDDEN),)


MODELS = None


def models():
    global MODELS
    MODELS = MODELS or Models()
    return MODELS


def error(a, b):
    return float((a - b).norm() / b.norm())


@unittest.skipUnless(hf, "needs a transformers with Qwen4-MoE")
class StockTest(unittest.TestCase):
    """The reference against unmodified transformers. No GPU."""
    CLOSE = 1e-5

    def close(self, name, got, want, limit=CLOSE):
        e = error(got, want)
        REPORT.setdefault("reference_vs_transformers", {})[name] = e
        self.assertLess(e, limit, name)

    def test_functions(self):
        x = torch.cat((torch.linspace(-86, 87, 200001), torch.randn(100000)))
        for mine, theirs in ((exp, torch.exp), (sigmoid, torch.sigmoid), (softplus, torch.nn.functional.softplus)):
            e = float(((mine(x).double() - theirs(x.double())) / theirs(x.double())).abs().max())
            REPORT.setdefault("function_relative_error", {})[theirs.__name__] = e
            self.assertLess(e, 4e-7, theirs)

    def test_layers(self):
        m = models()
        for name in ("linear", "sparse", "mtp"):
            got, want = m.run(name, Ref(), (m.TOKENS,)), m.stock(name)
            # what the layer adds, not the residual that hides it
            base = m.h if name != "mtp" else 0
            self.close(name + " layer", got[0] - base, want[0] - base)
            if name == "mtp":
                self.assertEqual(got[1].tolist(), want[1].tolist())

    @torch.no_grad()
    def test_grams_are_equal(self):
        """Row numbers with the vocabulary of the real checkpoint; rows with a small table."""
        g = torch.Generator().manual_seed(8)
        tokens = torch.randint(0, 248320, (4000,), generator=g)
        tokens[torch.randint(0, 4000, (900,), generator=g)] = EOS
        history = torch.cat((torch.tensor([EOS, EOS]), tokens))
        for base in (1000, 10_000_000):
            with torch.device("meta"):
                e = hf.Qwen4MoeTextNGramEmbedding(config(ngram_vocab_size_base=base), 2048, 1, 0)
            factor = hf._build_layer_multipliers(248320, 3, 0, 1234)
            size, offset = torch.tensor(e.head_vocab_sizes), torch.tensor(e.head_offsets)
            e.layer_multipliers, e.ngram_heads_vocab_sizes, e.ngram_heads_offsets = factor, size, offset
            seen = []

            class Table(torch.nn.Module):
                weight = torch.zeros(1)

                def forward(self, ids):
                    seen.append(ids[0])
                    return torch.zeros(*ids.shape, 1)
            e.ngram_embedding = Table()
            e(tokens[None], None)
            ids, _ = Ref().ple(history, factor, size, offset, torch.zeros(1, 1).expand(int(offset[-1] + size[-1]), 1))
            self.assertTrue(torch.equal(ids, seen[0]))

    @torch.no_grad()
    def test_long_sparse_attention(self):
        """2,403 tokens: 600 groups for a budget of 512. The groups are equal, the output is close."""
        n, last, m = 2403, 5, models().sparse.self_attn
        x = torch.randn(1, n, HIDDEN, generator=torch.Generator().manual_seed(9))
        position, rope = rope_table(models().c, n)
        want = m(x, position, attention_mask=torch.arange(n + 1)[None])[0][0, -last:]
        o, at = Ref(), n - last
        norm = lambda y, f, heads, dim, pos=0: o.norm(y.reshape(-1, heads, dim), f.weight[None], rope=rope, pos=pos)
        raw = m.q_proj(x[0, at:])
        q = norm(raw.view(last, 16, 512)[..., :256], m.q_norm, 16, 256, at)
        keys, values = norm(m.k_proj(x[0]), m.k_norm, 2, 256), m.v_proj(x[0]).view(n, 2, 256)
        qk, tail, groups = m.indexer.index_qk_proj(x[0]), o.zeros(4, 128), o.zeros(n // 4, 128)
        query = norm(qk[at:, :512], m.indexer.q_layernorm, 4, 128, at)
        o.index_append(tail, groups, qk, m.indexer.k_layernorm.weight, rope, 0)
        chosen = o.select(query, groups, at)
        stock = hf.select_compression_indices(o.scores(query, groups)[None], torch.arange(n + 1)[None], 2048, 4)[0]
        for t in range(last):
            seen = at + t + 1
            mine = {4 * int(c) + i for c in chosen[t] for i in range(4)} | set(range(seen // 4 * 4, seen))
            self.assertEqual(mine, set(stock[t].tolist()) - {-1})
            self.assertEqual(len(chosen[t]), 512)
        self.close("sparse attention, 2403 tokens", m.o_proj(o.attend(q, raw, keys, values, chosen, at)), want)


@unittest.skipUnless(GPU and NVCC and hf, "set NABI_GPU and NVCC")
class GpuTest(unittest.TestCase):
    """The kernels against the reference, every bit."""

    @classmethod
    def setUpClass(cls):
        cls.card = Card()
        REPORT["card"] = cls.card.name
        assert cls.card.count == 1, "one card must be visible"

    def both(self, name):
        self.counts = REPORT["compared"].setdefault(name, {})
        return Both(self.card, self.counts)

    def clean(self):
        self.assertTrue(self.counts)
        for name, (n, wrong) in self.counts.items():
            with self.subTest(name):
                self.assertGreater(n, 0)
                self.assertEqual(wrong, 0)

    def layer(self, name):
        """Same bits as the reference after every operation, and the same output however the tokens are split."""
        ops, runs = self.both(name), [models().run(name, ops_, sizes) for ops_, sizes in (
            (self.both(name), (13,)), (self.both(name), (5, 1, 1, 2)))]
        for got in zip(*runs):
            ops.check("split passes", *got)
        self.clean()

    def test_linear_layer(self):
        self.layer("linear")

    def test_sparse_layer(self):
        self.layer("sparse")

    def test_draft_head(self):
        self.layer("mtp")

    def test_functions(self):
        """exp, sigmoid, softplus and division through the gates and the convolution, over a wide range"""
        o, g = self.both("functions"), torch.Generator().manual_seed(3)
        x = torch.cat((torch.linspace(-100, 100, 4096), torch.randn(4096, generator=g) * 10 ** torch.linspace(-30, 2, 4096)))
        w = torch.zeros(4, WIDE)
        w[3] = 1
        o.conv(o.zeros(3, WIDE), x[None], w, 1)
        k = 64
        a = torch.linspace(-110, 110, 32 * k).view(k, 32)
        p = dict(rate=torch.rand(32, generator=g) * 16, bias=torch.randn(32, generator=g), norm=torch.ones(128))
        o.gdn(o.zeros(32, 128, 128), torch.randn(k, WIDE, generator=g), a, a.flip(0), torch.linspace(-95, 95, 4096 * k).view(k, 4096), p)
        self.clean()

    def test_long_recurrence_and_rejected_drafts(self):
        """300 tokens. A pass whose last tokens are rejected leaves no trace."""
        o, g, n = self.both("recurrence"), torch.Generator().manual_seed(4), 300
        x, a, b, z = (torch.randn(n, s, generator=g) for s in (WIDE, 32, 32, 4096))
        w = torch.randn(4, WIDE, generator=g) * 0.5
        p = dict(rate=torch.rand(32, generator=g) * 2, bias=torch.randn(32, generator=g) - 3, norm=torch.randn(128, generator=g) + 1)
        past, state = o.zeros(3, WIDE), o.zeros(32, 128, 128)
        whole = [o.gdn(state, o.conv(past, x[i:j], w, 1), a[i:j], b[i:j], z[i:j], p) for i, j in passes(n, (200, 64, 1, 7))]
        whole, card = torch.cat(whole), self.card
        past, state, saved = card.zeros(3, WIDE), card.zeros(32, 128, 128), card.zeros(32, 128, 128)
        at, out, wrong = 0, [], torch.randn(4, WIDE, generator=g)
        while at < 60:
            keep, k = at % 3 + 1, 4 # tokens of this pass that stay; the others are wrong drafts
            y = torch.cat((x[at:at + keep], wrong[keep:]))
            y = card.gdn(state, card.conv(past, y, w, 1, keep=keep), a[at:at + k], b[at:at + k], z[at:at + k], p, snapshot=saved, at=keep - 1)
            state, saved = saved, state
            out.append(y[:keep])
            at += keep
        o.check("rejected drafts", whole[:at], torch.cat(out))
        self.clean()

    def test_long_sparse_attention(self):
        """Budget exceeded: 2,600 tokens with attention, 40,000 with the index, and equal scores."""
        o, g, n = self.both("long context"), torch.Generator().manual_seed(6), 2600
        _, rope = rope_table(models().c, 40040)
        w = [torch.randn(1, d, generator=g) * 0.1 for d in (256, 256, 128)]
        x = lambda *s: torch.randn(s, generator=g)
        keys = o.norm(x(n, 2, 256), w[0], rope=rope)
        qk, tail, groups = x(40040, 640), o.zeros(4, 128), o.zeros(10010, 128)
        for i, j in ((0, 2590), (2590, 2591), (2591, 2597), (2597, 2600), (2600, 39990), (39990, 40040)):
            o.index_append(tail, groups, qk[i:j], w[2][0], rope, i)
        values, stored = o.load(x(n, 2, 256)), o.load(keys)
        for pos, k in ((0, 9), (2040, 12), (2583, 16), (2599, 1)):
            q, raw = o.norm(x(k, 16, 256) * 3, w[1], rope=rope, pos=pos), x(k, 8192)
            chosen = o.select(o.norm(x(k, 4, 128), w[2], rope=rope, pos=pos), groups, pos)
            self.assertEqual([len(c) for c in chosen], [min((pos + t + 1) // 4, 512) for t in range(k)])
            o.attend(q, raw, stored, values, chosen, pos)
        o.select(o.norm(x(5, 4, 128), w[2], rope=rope, pos=40035), groups, 40035)
        few = o.norm(x(37, 1, 128), w[2])[:, 0]
        for table in (few[torch.arange(3000) % 37], few[:1].expand(3000, -1), torch.zeros(3000, 128)):
            o.select(o.norm(x(6, 4, 128), w[2]), o.load(table.contiguous()), 11990)
        self.clean()

    def test_grams(self):
        """Table in pinned host memory, read by the card or staged by the host; ids also at the size of the checkpoint."""
        o, g = self.both("n-grams"), torch.Generator().manual_seed(7)
        tokens = torch.randint(0, 248320, (514,), generator=g)
        tokens[torch.randint(0, 514, (120,), generator=g)] = EOS
        factor = hf._build_layer_multipliers(248320, 3, 0, 1234)
        for base in (100_000, 10_000_000):
            size, at = [], base - 1
            for _ in range(16):
                at = hf._find_nth_prime_after(at, 1)
                size.append(at)
            size = torch.tensor(size)
            offset = size.cumsum(0) - size
            if base == 100_000: # 1.6 million rows, 410 MB
                table = torch.randint(0, 0x7f00, (int(size.sum()), 128), dtype=torch.int16, generator=g).view(torch.bfloat16)
                o.ple(tokens, factor, size, offset, table)
                o.ple(tokens, factor, size, offset, table, staged=True)
            else: # 41 GB, more than the memory of this host: rows are a function of their number
                rows = lambda ids: ((ids[..., None] * 31 + torch.arange(128)) % 0x7f00).short().view(torch.bfloat16)
                o.ple(tokens, factor, size, offset, None, staged=True, pick=rows)
        self.clean()

    def test_grams_int4(self):
        """66-byte staged rows. Compare every FP32 product, including subnormal scales."""
        o, g = self.both("n-grams INT4"), torch.Generator().manual_seed(8)
        for k in (1, 2, 13, 32):
            codes = torch.randint(-7, 8, (k * 16, 128), dtype=torch.int8, generator=g)
            scales = torch.rand(k * 16, 1, generator=g).half()
            scales[:3, 0] = torch.tensor([0., 2. ** -24, 65504.])
            codes[0] = 0
            packed = (codes[:, ::2] & 15) | (codes[:, 1::2] << 4)
            table = torch.cat((scales.view(torch.int8), packed), dim=1)
            host = self.card.Buffer(self.card, table.nbytes, pinned=True)
            C.memmove(host.p, table.data_ptr(), table.nbytes)
            y = self.card.out(k * 16, 128)
            self.card.call("ple_int4", table=host, staged=1, k=k, y=y)
            o.check("FP16 scale times INT4", scales.float() * codes, self.card.get(y))
        self.clean()

    def test_drafts_with_equal_logits(self):
        o, g = self.both("argmax"), torch.Generator().manual_seed(2)
        x = torch.randn(9, 248320, generator=g)
        x[0] = 0
        x[1, [248319, 700, 188]] = 50
        x[2, 248319] = 50
        x[3] = -math.inf
        x[3, 77] = -1e30
        o.argmax(x)
        self.clean()

    def test_the_comparison_sees_one_bit(self):
        """One input moved by its last bit changes results, and the comparison counts them."""
        g, r = torch.Generator().manual_seed(1), Ref()
        x, w = torch.randn(2, 1, HIDDEN, generator=g), torch.randn(1, HIDDEN, generator=g)
        got = self.card.norm(x, w)
        self.assertEqual(mismatches(got, r.norm(x, w)), 0)
        x[1, 0, 5] = torch.nextafter(x[1, 0, 5], torch.tensor(9.0))
        self.assertGreater(mismatches(got, r.norm(x, w)), 0)
        self.assertEqual(mismatches(got[0], r.norm(x, w)[0]), 0)

    def test_times(self):
        """Not a test of speed, only a record: medians of 5 runs of 20 launches, sizes of the checkpoint."""
        c, g = self.card, torch.Generator().manual_seed(0)
        x = lambda *s: torch.randn(s, generator=g)
        up, down, rope = x(WIDE, 256).bfloat16(), x(256, WIDE).bfloat16(), x(8192, 64)
        p = dict(rate=torch.ones(32), bias=torch.zeros(32), norm=torch.ones(128))
        keys, values, groups = c.load(x(8192, 2, 256)), c.load(x(8192, 2, 256)), c.load(x(2048, 128))
        for k in (1, 32):
            pos, h, q, runs = 8192 - k, x(k, 4, HIDDEN), x(k, 16, 256), {}
            chosen = [torch.arange(512) * 3 for _ in range(k)]
            args = x(k, WIDE), x(k, 32), x(k, 32), x(k, 4096), p
            for _ in range(5):
                c.reps, c.seconds = 20, {}
                c.norm(h, x(4, HIDDEN)), c.mv(down, h.view(k, WIDE), SILU), c.hc_mix(up, x(k, 256), h)
                c.gdn(c.zeros(32, 128, 128), *args)
                c.select(x(k, 4, 128), groups, pos), c.attend(q, x(k, 8192), keys, values, chosen, pos)
                c.ple_gate(h, h, x(k, HIDDEN)), c.argmax(x(k, 248320))
                c.reps = 1 # not idempotent, or measured with their set-up elsewhere
                once = dict(c.seconds)
                for name in ("norm", "mv", "hc_mix", "gdn_scan", "index_select", "attn", "ple_gate", "argmax"):
                    runs.setdefault(name, []).append(once[name] * 1e6)
            REPORT["microseconds"][f"{k} tokens"] = {name: round(sorted(t)[2], 1) for name, t in runs.items()}


START = time.time()


def tearDownModule():
    REPORT["seconds"] = round(time.time() - START, 1)
    if os.environ.get("NABI_Q4_OUT"):
        pathlib.Path(os.environ["NABI_Q4_OUT"]).write_text(json.dumps(REPORT, indent=1))


if __name__ == "__main__":
    unittest.main()
