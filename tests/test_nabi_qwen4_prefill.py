"""Chunked prefill of Qwen4-35B-A3B (src/nabi_qwen4_prefill.cuh) against the kernels of the other passes, without a GPU.

    python3 -m unittest tests/test_nabi_qwen4_prefill.py

The kernels run on the emulated warps of cuda_emulator.py: every thread is a fiber, and a lane that misses a shuffle
or a barrier is an error. cublasGemmEx is a plain loop. Each part gets random weights and tokens, once through the
chunk and once 32 tokens at a time through the kernels that decoding uses. It cannot show races between warps or speed.
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import cuda_emulator as base  # noqa: E402

HEADERS = ("nabi_cuda_ops.cuh", "nabi3_cuda_ops.cuh", "nabi_qwen4_ops.cuh", "nabi_qwen4_moe_fast.cuh", "nabi_qwen4_prokv.cuh", "nabi_qwen4_prefill.cuh")


def launches(text):
    """kernel<..><<<blocks, threads, 0, stream>>>(args)  ->  HOST_LAUNCH(blocks, threads, kernel<..>(args))"""
    out, at = [], 0
    while (i := text.find("<<<", at)) >= 0:
        start = i
        if text[start - 1] == ">":
            depth = 0
            while True:
                start -= 1
                depth += (text[start] == ">") - (text[start] == "<")
                if not depth:
                    break
        while re.match(r"\w", text[start - 1]):
            start -= 1
        end = text.index(">>>", i)
        parts, depth, last = [], 0, i + 3
        for j in range(i + 3, end + 1):
            c = text[j]
            depth += (c in "([{") - (c in ")]}")
            if j == end or (c == "," and not depth):
                parts.append(text[last:j].strip())
                last = j + 1
        close, depth = end + 3, 0
        while True:
            depth += (text[close] == "(") - (text[close] == ")")
            close += 1
            if not depth:
                break
        out += [text[at:start], f"HOST_LAUNCH({parts[0]}, {parts[1]}, {text[start:i]}{text[end + 3:close]})"]
        at = close
    return "".join(out) + text[at:]


EXTRA = r"""
#include <algorithm>
using std::min;
using std::max;
template <class T> static inline T __ldg(const T *p) { return *p; }
static inline float __fmul_rn(float a, float b) { return a * b; }
static inline float __fadd_rn(float a, float b) { return a + b; }
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float __fsqrt_rn(float a) { return sqrtf(a); }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline int __ffs(int x) { return __builtin_ffs(x); }
static inline unsigned long long __shfl_xor_sync(unsigned mask, unsigned long long v, int d) {
    const unsigned a = __shfl_xor_sync(mask, (unsigned)v, d), b = __shfl_xor_sync(mask, (unsigned)(v >> 32), d);
    return (unsigned long long)b << 32 | a;
}
template <class T> static inline T __shfl_down_sync(unsigned, T v, int d) {
    const int t = threadIdx.x;
    const unsigned turn = ++host_fibers[t].shuffles;
    memcpy(&host_fibers[t].slot[turn & 1], &v, 4);
    host_wait(host_warp[t / 32], turn, 32, -d);
    if (t % 32 + d < 32) memcpy(&v, &host_fibers[t + d].slot[turn & 1], 4);
    return v;
}
static inline unsigned __ballot_sync(unsigned, bool b) {
    unsigned v = b ? 1u << threadIdx.x % 32 : 0;
    for (int d = 1; d < 32; d *= 2) v |= __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}
static inline int __syncthreads_or(int v) {
    static int all;
    if (threadIdx.x == 0) all = 0;
    __syncthreads();
    all |= v;
    __syncthreads();
    const int out = all;
    __syncthreads();
    return out;
}
"""

CUBLAS = r"""
#pragma once
#include "cuda_fp16.h"
typedef int cublasHandle_t_;
typedef int *cublasHandle_t;
enum { CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT };
enum cudaDataType { CUDA_R_16F, CUDA_R_32F };
static int cublasCreate(cublasHandle_t *) { return 0; }
static int cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
static int cublasGemmEx(cublasHandle_t, int ta, int tb, int m, int n, int k, const void *alpha, const void *A, cudaDataType at, int lda, const void *B,
                        cudaDataType bt, int ldb, const void *beta, void *C, cudaDataType ct, int ldc, int, int) {
    if (ta != CUBLAS_OP_T || tb != CUBLAS_OP_N || (*(const float *)beta != 0 && (*(const float *)beta != 1 || ct != CUDA_R_32F)) || lda < k || ldb < k || ldc < m) return 7;
    auto all = [&](const void *p, cudaDataType t, int rows, int ld) {
        std::vector<float> v((size_t)rows * k);
        for (int r = 0; r < rows; r++) for (int i = 0; i < k; i++)
            v[(size_t)r * k + i] = t == CUDA_R_16F ? nabi_f16_to_f32(((const uint16_t *)p)[(size_t)r * ld + i]) : ((const float *)p)[(size_t)r * ld + i];
        return v;
    };
    const std::vector<float> a = all(A, at, m, lda), b = all(B, bt, n, ldb);
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) {
        float lane[16] = {}, sum = 0;
        const float *x = &a[(size_t)i * k], *y = &b[(size_t)j * k];
        for (int e = 0; e < k / 16 * 16; e += 16) for (int l = 0; l < 16; l++) lane[l] += x[e + l] * y[e + l];
        for (int e = k / 16 * 16; e < k; e++) sum += x[e] * y[e];
        for (float l : lane) sum += l;
        sum *= *(const float *)alpha;
        if (ct == CUDA_R_16F) ((uint16_t *)C)[(size_t)j * ldc + i] = nabi_f32_to_f16(sum); else ((float *)C)[(size_t)j * ldc + i] = *(const float *)beta ? ((float *)C)[(size_t)j * ldc + i] + sum : sum;
    }
    return 0;
}
"""

PROGRAM = r"""
#include "nabi_qwen4_prefill.cuh"
#include <functional>
#include <random>
#include <string>
#include <vector>
typedef panel3<2> P3;
static std::mt19937_64 rng(11);
static float gauss() { static std::normal_distribution<float> n; return n(rng); }
template <class T> static T *room(size_t n) { void *p; cudaMalloc(&p, n * sizeof(T)); memset(p, 0, n * sizeof(T)); return (T *)p; }
static float *noise(size_t n, float s = 1) { float *p = room<float>(n); for (size_t i = 0; i < n; i++) p[i] = s * gauss(); return p; }
static uint16_t *bf16(size_t n, float s) { uint16_t *p = room<uint16_t>(n); for (size_t i = 0; i < n; i++) p[i] = __float_as_uint(s * gauss()) >> 16; return p; }
static uint16_t half(float x) { return nabi_f32_to_f16(x); }
/* INT8 products, binary16 products, and those with the rests of inputs and weights */
enum { INT, GEMM, FULL };
static const char *const MATH[] = {"INT8", "binary16", "binary16 with rests"};
/* B has the buffers for rests; without them it is the default */
static uint16_t *rest[4];
static void use(bulk_prefill &B, int math) {
    B.tensor = math != INT, B.rests = math != GEMM;
    B.n_rest = B.rests ? rest[0] : nullptr, B.z_rest = B.rests ? rest[1] : nullptr, B.half_rest = B.rests ? rest[2] : nullptr, B.wide_rest = math == FULL ? rest[3] : nullptr;
}
static void bits(void *p, size_t n) { for (size_t i = 0; i < n / 4; i++) ((uint32_t *)p)[i] = (uint32_t)rng(); }
static P3 *panels(int rows, int cols) {
    const size_t n = (size_t)rows * cols / 4096;
    P3 *p = room<P3>(n);
    bits(p, n * sizeof(P3));
    for (size_t i = 0; i < n; i++) for (int h = 0; h < 2; h++) for (int r = 0; r < 32; r++) p[i].scale[h][r] = half((0.2f + 0.1f * fabsf(gauss())) / sqrtf(cols));
    return p;
}
template <class T> static T *copy(const T *p, size_t n) { T *q = room<T>(n); memcpy(q, p, n * sizeof(T)); return q; }
static int wrong = 0;
static void report(const char *name, double v, double most) {
    printf("%-34s %.3g%s\n", name, v, v <= most ? "" : "   WRONG"), fflush(stdout);
    wrong += !(v <= most);
}
/* rms of the difference over the rms of the reference */
static void close(const char *name, const float *a, const float *ref, size_t n, double most) {
    double d = 0, r = 0;
    for (size_t i = 0; i < n; i++) d += pow((double)a[i] - ref[i], 2), r += pow((double)ref[i], 2);
    report(name, r > 0 ? sqrt(d / r) : INFINITY, most);
}
static void same(const char *name, const void *a, const void *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; i++) d += ((const char *)a)[i] != ((const char *)b)[i];
    report(name, d, 0);
}
enum { K = 35, MOST = 64, SEQ = 4608 };
static cudaStream_t s0;
static const float *ones;

/* codes of k tokens by act_kernel: x [k][128 groups] */
static act *encode(const float *x, int groups, int k) {
    act *to = room<act>((size_t)(k + 31) / 32 * 32 * groups);
    float *in = copy(x, (size_t)k * groups * 128);
    for (int t = 0; t < k; t += 32) {
        act_args a = {};
        a.k = min(32, k - t), a.groups = groups, a.variants = 1, a.hadamard = 1, a.qmax = NABI3_QMAX, a.in = a.out = in + (size_t)t * groups * 128, a.weight = ones, a.stride = 32;
        HOST_LAUNCH((a.k * groups + 3) / 4, 128, act_kernel<SRC_RESIDUAL>(a, to + (size_t)t * groups));
    }
    return to;
}
static void codes_close(const char *name, const act *a, const act *ref, int groups, int k, double most = 1e-3) {
    size_t far = 0, other = 0;
    for (int t = 0; t < k; t++) for (int g = 0; g < groups; g++) {
        const act &x = a[(t / 32 * groups + g) * 32 + t % 32], &y = ref[(t / 32 * groups + g) * 32 + t % 32];
        for (int i = 0; i < 128; i++) { const int d = abs(((const int8_t *)x.q)[i] - ((const int8_t *)y.q)[i]); far += d > 1, other += d == 1; }
        far += !(fabsf(x.ax - y.ax) <= 2e-3f * y.ax);
    }
    report(name, far, 0), report("    share that rounds differently", (double)other / (k * groups * 128.0), most);
}

/* the values of codes as a mixture would leave them for binary16 products */
static void values(bulk_prefill &B, const act *codes, int k) {
    for (int t = 0; t < k; t++) for (int g = 0; g < 16; g++) for (int c = 0; c < 128; c++) {
        const act &a = codes[(t / 32 * 16 + g) * 32 + t % 32];
        const float v = (float)a.q[c / 32][c & 1][(c & 7) >> 1][c % 32 >> 3] * a.ax * 16;
        const size_t at = t * 2048 + g * 128 + c;
        B.half[at] = half(v), rest[2][at] = half((v - nabi_f16_to_f32(half(v))) * 2048);
    }
}

struct mixer { const float *norm; const uint16_t *down, *up, *inject; };
struct layer {
    const P3 *in[3], *out;
    const uint8_t *bank; const uint32_t *refs; const uint16_t *router;
    const uint16_t *a, *b; const float *conv, *rate, *bias, *norm; float *state, *past;
    const float *nq, *nk, *niq, *nik; const uint16_t *index; float *tail; q4_pro_cache cache;
};
static float *positive(size_t n) { float *p = noise(n); for (size_t i = 0; i < n; i++) p[i] = 0.05f + fabsf(p[i]); return p; }

static void flow_test(bulk_prefill &B, int math) {
    const double most = math == GEMM ? 1e-3 : 1e-6;
    const mixer m = {noise(8192, 0.1f), bf16(256 * 8192, 0.02f), bf16(8192 * 256, 0.2f), bf16(4 * 8192, 0.03f)};
    float *h = noise(K * 8192), *h2 = copy(h, K * 8192), *debt = noise(K * 2048), *w = positive(K * 4), *n = room<float>(K * 8192), *z = room<float>(K * 256), *x = room<float>(K * 2048), *w2 = room<float>(K * 4);
    memcpy(B.w, w, K * 16);
    use(B, math), B.flow(m, h, K, debt, Q4_OWE_WEIGHTED, true, true);
    q4_inject(h2, debt, w, K), q4_norm({h2, m.norm, n, nullptr, K, 4, 2048, 4, 8192, 2048, 8192, 0, 1e-6f});
    q4_hc_low({m.down, m.inject, n, z, w2, K}), q4_hc_mix({m.up, z, n, x, K});
    same("streams", h, h2, K * 8192 * 4), close("injection weights", B.w, w2, K * 4, most), close("mixture", B.x, x, K * 2048, most);
    codes_close("codes", B.codes, encode(x, 16, K), 16, K, math == GEMM ? 0.04 : 1e-4);
    const P3 *p = panels(4096, 2048);
    float *y = room<float>(MOST * 4096), *y2 = room<float>(MOST * 4096);
    act *codes = encode(B.x, 16, K);
    memcpy(B.codes, codes, sizeof(act) * 16 * 64);
    values(B, codes, K);
    use(B, INT), B.dense(p, 4096, 2048, K, y2);
    use(B, GEMM), B.dense(p, 4096, 2048, K, y), close("dense: binary16 and INT8", y, y2, K * 4096, 1e-3);
    use(B, FULL), B.dense(p, 4096, 2048, K, y), close("dense: with rests and INT8", y, y2, K * 4096, 1e-6);
}

static void linear_test(bulk_prefill &B, int math) {
    layer l = {};
    l.in[0] = panels(8192, 2048), l.in[1] = panels(4096, 2048), l.out = panels(2048, 4096);
    l.a = bf16(32 * 2048, 0.02f), l.b = bf16(32 * 2048, 0.02f), l.conv = noise(4 * 8192, 0.5f), l.rate = positive(32), l.bias = noise(32), l.norm = positive(128);
    l.state = noise(32 * 128 * 128, 0.1f), l.past = noise(40 * 8192);
    float *state = copy(l.state, 32 * 128 * 128), *past = copy(l.past, 40 * 8192);
    q4_kept *kept = room<q4_kept>(1);
    *kept = {5, 0}; /* the history starts at row 5, as after a pass of five tokens */
    int from = 5;
    for (int k : {(int)K, 2}) {
        float *x = noise((size_t)MOST * 2048), *o = room<float>(MOST * 2048);
        act *codes = encode(x, 16, k);
        memcpy(B.x, x, (size_t)k * 2048 * 4), memcpy(B.codes, codes, sizeof(act) * 16 * ((k + 31) / 32 * 32));
        values(B, codes, k);
        use(B, math), B.linear(l, k, from), from = 0;
        /* as linear() of the runner, 32 tokens at a time */
        bulk_prefill R = B;
        R.tensor = false, R.codes = codes;
        float *qkv = room<float>(MOST * 8192), *gate = room<float>(MOST * 4096), *ga = room<float>(MOST * 32), *gb = room<float>(MOST * 32), *big = room<float>(MOST * 8192), *gates = room<float>(MOST * 64), *g = room<float>(MOST * 4096);
        R.dense(l.in[0], 8192, 2048, k, qkv), R.dense(l.in[1], 4096, 2048, k, gate);
        q4_mv({l.a, x, ga, k, 32, 2048, Q4_PLAIN}), q4_mv({l.b, x, gb, k, 32, 2048, Q4_PLAIN});
        for (int t = 0; t < k; t += 32) {
            const q4_gdn_next_args a = {qkv + t * 8192, past, l.conv, ga + t * 32, gb + t * 32, l.rate, l.bias, big + t * 8192, gates + t * 64, state, g + t * 4096, nullptr, kept, min(32, k - t), 1};
            q4_gdn_in(a), q4_gdn_step(a), *kept = {a.k, 0};
        }
        q4_gdn_args b = {};
        b.y = g, b.z = gate, b.weight = l.norm, b.k = k, b.eps = 1e-6f;
        q4_gdn_out(b), R.codes = encode(g, 32, k), R.dense(l.out, 2048, 4096, k, o);
        printf("%d tokens, %s\n", k, MATH[math]);
        const double most = math == GEMM ? 3e-3 : 1e-6;
        close("gates", B.gates, gates, k * 64, most), close("output of the heads", B.g, g, k * 4096, most), close("state", l.state, state, 32 * 128 * 128, most);
        close("history", l.past, past + kept->past * 8192, 3 * 8192, most), close("projection", B.o, o, k * 2048, math == GEMM ? 1e-2 : 2e-3);
    }
}

static void moe_test(bulk_prefill &B) {
    layer l = {};
    enum { KINDS = 6 };
    const size_t each = F_EXPERT_PANELS * sizeof(P3);
    uint8_t *bank = room<uint8_t>(each * KINDS);
    uint32_t *refs = room<uint32_t>(257);
    for (int e = 0; e < KINDS; e++) {
        P3 *p = panels(4096, F_EXPERT_PANELS);
        if (e & 1) memcpy(bank + e * each, p, each);
        else for (int i = 0; i < F_EXPERT_PANELS; i++) { panel2 *q = (panel2 *)(bank + e * each) + i; bits(q, sizeof *q), memcpy(q->scale, p[i].scale, sizeof q->scale); }
    }
    for (int e = 0; e < 257; e++) refs[e] = (uint32_t)(e % KINDS * each / 64) | (e % KINDS & 1 ? 0 : (uint32_t)REF_2BIT);
    l.bank = bank, l.refs = refs, l.router = bf16(257 * 2048, 0.02f);
    /* a few experts get most tokens, so that some have more than a tile */
    for (int e = 0; e < 5; e++) for (int i = 0; i < 2048; i++) ((uint16_t *)l.router)[e * 2048 + i] = __float_as_uint(0.01f) >> 16;
    float *x = noise(MOST * 2048), *y = room<float>(K * 2048);
    for (int i = 0; i < MOST * 2048; i++) x[i] += 0.3f;
    act *codes = encode(x, 16, K);
    memcpy(B.x, x, K * 2048 * 4), memcpy(B.codes, codes, sizeof(act) * 16 * 64);
    B.experts(l, K);
    moe_fast a = {};
    a.bank = bank, a.refs = refs, a.router = l.router, a.in_stride = 32;
    a.logits = room<float>(32 * F_LOGITS_STRIDE), a.routes = room<moe_route>(32), a.mid = room<float>(2 * 32 * F_MID), a.codes = room<act>(32 * F_CODES_STRIDE), a.flags = room<moe_flags>(32);
    int most = 0, tiles = *B.moe.tiles;
    for (int t = 0; t < tiles; t++) most = max(most, B.moe.tile[t].count);
    for (int t = 0; t < K; t += 32) {
        a.x = x + t * 2048, a.in = codes + t * 16, a.y = y + t * 2048, a.k = min(32, K - t);
        launch_moe_fast<4, 4>(a, s0, false);
        for (int i = 0; i < a.k; i++) for (int j = 0; j < 9; j++) if (a.routes[i].ref[j] != refs[B.moe.expert[(t + i) * 16 + j]]) wrong++, printf("other expert\n");
    }
    printf("%d tiles, the fullest with %d\n", tiles, most);
    report("more than a tile", most == 32 ? 0 : 1, 0);
    close("experts", B.o, y, K * 2048, 1e-5);
}

struct put_args { q4_norm_args q, key, iq; q4_index_args index; const float *value; q4_pro_cache cache; };
template <int QUANT> static void put_kernel(put_args a) { /* sparse_put_kernel of the runner */
    const int k = a.index.k;
    int b = blockIdx.x;
    if (b < 16 * k) return q4_norm_block(a.q, b);
    if ((b -= 16 * k) < 2 * k) return q4_pro_put_block<QUANT>(a.cache, a.key, a.value, b);
    if ((b -= 2 * k) < 4 * k) return q4_norm_block(a.iq, b);
    if ((b -= 4 * k) < k) return q4_ring_put(a.index, b);
    q4_pool_q8_block(a.index, a.cache.pool, b - k);
}
template <int QUANT> static void sparse_test(bulk_prefill &B, int p, int math) {
    const size_t row = QUANT == NABI_CUDA_KV_Q8 ? 128 : 64, block = kv_block(QUANT); /* bytes */
    layer l = {};
    l.in[0] = panels(8192, 2048), l.in[1] = panels(512, 2048), l.in[2] = panels(512, 2048), l.out = panels(2048, 4096);
    l.index = bf16(640 * 2048, 0.02f), l.nq = noise(256, 0.1f), l.nk = noise(256, 0.1f), l.niq = noise(128, 0.1f), l.nik = noise(128, 0.1f);
    const size_t kv = q4_pro_bytes(SEQ, QUANT), pool = q4_pool_bytes(SEQ);
    auto cache = [&] { q4_pro_cache c; c.kv = {room<uint16_t>(kv / 2), q4_pro_bytes(PAGE, QUANT) / 2, 2 * A_KV, 2 * A_HEADS, QUANT}; c.calib = room<__half>(16 * 512), c.mean = room<float>(512), c.pool = room<uint8_t>(pool); return c; };
    l.cache = cache(), l.tail = noise(64 * 128);
    if (p) { /* something to read before p */
        bits(l.cache.kv.data, kv), bits(l.cache.pool, pool);
        for (size_t at = 0; at < kv; at += block) for (int i = 0; i < PAGE * 4; i++) ((uint16_t *)((uint8_t *)l.cache.kv.data + at + PAGE * row))[i] = half((QUANT == NABI_CUDA_KV_Q8 ? 0.01f : 0.2f) * gauss());
        for (size_t at = 0; at < pool; at += KV_Q8_BLOCK) for (int i = 0; i < PAGE * 4; i++) ((uint16_t *)(l.cache.pool + at + PAGE * 128))[i] = half(0.01f * (1 + fabsf(gauss())));
        for (int i = 0; i < 512; i++) l.cache.mean[i] = 0.3f * gauss();
    }
    q4_pro_cache c = cache();
    memcpy(c.kv.data, l.cache.kv.data, kv), memcpy(c.pool, l.cache.pool, pool), memcpy(c.mean, l.cache.mean, 2048);
    float *tail = copy(l.tail, 64 * 128), *turn = room<float>((SEQ + 1) * 64);
    for (int i = 0; i <= SEQ; i++) for (int j = 0; j < 32; j++) { const float a = i * powf(1e7f, -j / 32.0f); turn[i * 64 + j] = cosf(a), turn[i * 64 + 32 + j] = sinf(a); }
    float *x = noise(MOST * 2048);
    act *codes = encode(x, 16, K);
    memcpy(B.x, x, K * 2048 * 4), memcpy(B.codes, codes, sizeof(act) * 16 * 64);
    values(B, codes, K);
    use(B, math), B.sparse(l, K, p, turn);
    /* compressed() of the runner */
    bulk_prefill R = B;
    R.tensor = false, R.codes = codes;
    float *raw = room<float>(MOST * 8192), *rk = room<float>(MOST * 512), *rv = room<float>(MOST * 512), *qk = room<float>(MOST * 640), *g = room<float>(MOST * 4096), *iq = room<float>(MOST * 512), *out = room<float>(MOST * 4096), *o = room<float>(MOST * 2048);
    int32_t *pick = room<int32_t>(MOST * 512);
    R.dense(l.in[0], 8192, 2048, K, raw), R.dense(l.in[1], 512, 2048, K, rk), R.dense(l.in[2], 512, 2048, K, rv), R.gemm(B.wide32, CUDA_R_32F, 640, 2048, x, 1, qk, CUDA_R_32F, K);
    qsa_args a = {};
    a.scores = room<float>(32 * (SEQ / 4 + 1)), a.score_stride = SEQ / 4 + 1, a.hist = room<uint32_t>(32 * I_BINS), a.cand = room<int32_t>(32 * a.score_stride), a.flags = room<qsa_flags>(32);
    a.part = room<float>(32 * 16 * A_JOIN * 256), a.stat = room<float2>(32 * 16 * A_JOIN), a.ones = ones, a.pool = c.pool, a.kv = c.kv, a.mean = c.mean, a.turn = turn, a.code_stride = 32;
    act *to = room<act>(32 * 32);
    for (int from = 0; from < K; from += a.k) {
        const int at = p + from;
        if (at == 16) HOST_LAUNCH(A_KV, 32, q4_pro_fit_kernel<QUANT>(c, turn));
        a.k = at < 16 ? min(K - from, 16 - at) : min(32, K - from), a.seen = at;
        const q4_index_args ix = {qk + from * 640, nullptr, tail, nullptr, l.nik, turn, nullptr, nullptr, nullptr, at, a.k, 0, 1e-6f};
        const put_args put = {{raw + from * 8192, l.nq, g + from * 4096, turn, a.k, 16, 256, 1, 8192, 512, 4096, at, 1e-6f}, {rk + from * 512, l.nk, nullptr, turn, a.k, 2, 256, 1, 512, 256, 512, at, 1e-6f},
                              {ix.qk, l.niq, iq + from * 512, turn, a.k, 4, 128, 1, 640, 128, 512, at, 1e-6f}, ix, rv + from * 512, c};
        HOST_LAUNCH(a.k * 23 + (at + a.k) / 4 - at / 4, 128, put_kernel<QUANT>(put));
        a.iq = iq + from * 512, a.q = g + from * 4096, a.pick = pick + from * 512, a.y = raw + from * 8192, a.out = out + from * 4096, a.codes = to;
        if ((at + a.k) / 4 > 512) HOST_LAUNCH((q4_index_blocks<1, QSA_SCORE>(at, a.k)), 128, q4_index_q8_kernel<1, QSA_SCORE>(a)), HOST_LAUNCH((q4_index_blocks<1, QSA_COLLECT>(at, a.k)), 128, q4_index_q8_kernel<1, QSA_COLLECT>(a));
        HOST_LAUNCH(a.k * A_KV * A_JOIN, 128, (qsa_gather_contiguous_kernel<QSA_ATTEND, QUANT>(a)));
        HOST_LAUNCH(a.k * A_HEADS, 128, (qsa_gather_contiguous_kernel<QSA_JOIN, QUANT>(a)));
    }
    R.codes = encode(out, 32, K), R.dense(l.out, 2048, 4096, K, o);
    printf("position %d, %s, Q%d\n", p, MATH[math], QUANT == NABI_CUDA_KV_Q8 ? 8 : 4);
    if (math == INT) {
        same("KV cache", l.cache.kv.data, c.kv.data, kv), same("pooled keys", l.cache.pool, c.pool, pool), same("mean", l.cache.mean, c.mean, 2048);
        for (int j = 1; j <= 3; j++) same("raw index keys", l.tail + (p + K - j) % 64 * 128, tail + (p + K - j) % 64 * 128, 512);
        size_t other = 0;
        for (int t = 0; t < K; t++) if ((p + t + 1) / 4 > 512) for (int i = 0; i < 512; i++) other += B.pick[t * 512 + i] != pick[t * 512 + i];
        report("chosen groups that differ", other, 0);
        codes_close("codes of the output", B.codes, R.codes, 32, K);
    }
    close("output", B.o, o, K * 2048, math == INT ? 2e-3 : QUANT == NABI_CUDA_KV_Q8 ? 1e-2 : 3e-2); /* binary16 products move a few values of the Q4 cache to the next code */
}

/* K tokens in one chunk, or the same ones in three: caches, states and history are the same bits, and so are the outputs of
 * attention. The cuts fall before the calibration of the keys, inside a group of four, and inside a step of DeltaNet. */
template <int QUANT> static void split_test(bulk_prefill &B) {
    layer l = {};
    l.in[0] = panels(8192, 2048), l.in[1] = panels(4096, 2048), l.out = panels(2048, 4096);
    l.a = bf16(32 * 2048, 0.02f), l.b = bf16(32 * 2048, 0.02f), l.conv = noise(4 * 8192, 0.5f), l.rate = positive(32), l.bias = noise(32), l.norm = positive(128);
    layer f = {};
    f.in[0] = l.in[0], f.in[1] = panels(512, 2048), f.in[2] = panels(512, 2048), f.out = l.out;
    f.index = bf16(640 * 2048, 0.02f), f.nq = noise(256, 0.1f), f.nk = noise(256, 0.1f), f.niq = noise(128, 0.1f), f.nik = noise(128, 0.1f);
    const size_t kv = q4_pro_bytes(SEQ, QUANT), pool = q4_pool_bytes(SEQ);
    float *turn = room<float>((SEQ + 1) * 64), *x = noise(MOST * 2048);
    for (int i = 0; i <= SEQ; i++) for (int j = 0; j < 32; j++) { const float a = i * powf(1e7f, -j / 32.0f); turn[i * 64 + j] = cosf(a), turn[i * 64 + 32 + j] = sinf(a); }
    struct result { float *o[2], *state, *past, *tail; q4_pro_cache c; } r[2];
    use(B, INT);
    for (int way = 0; way < 2; way++) {
        result &to = r[way];
        for (float *&o : to.o) o = room<float>(MOST * 2048);
        l.state = to.state = room<float>(32 * 128 * 128), l.past = to.past = room<float>(40 * 8192), f.tail = to.tail = room<float>(64 * 128);
        to.c.kv = {room<uint16_t>(kv / 2), q4_pro_bytes(PAGE, QUANT) / 2, 2 * A_KV, 2 * A_HEADS, QUANT}, to.c.calib = room<__half>(16 * 512), to.c.mean = room<float>(512), to.c.pool = room<uint8_t>(pool);
        f.cache = to.c;
        const std::vector<int> cuts = way ? std::vector<int>{0, 13, 18, K} : std::vector<int>{0, K};
        for (size_t i = 0; i + 1 < cuts.size(); i++) {
            const int at = cuts[i], k = cuts[i + 1] - at;
            const act *codes = encode(x + at * 2048, 16, k);
            auto feed = [&] { memcpy(B.x, x + at * 2048, (size_t)k * 2048 * 4), memcpy(B.codes, codes, sizeof(act) * 16 * ((k + 31) / 32 * 32)); };
            feed(), B.linear(l, k, 0), memcpy(to.o[0] + at * 2048, B.o, (size_t)k * 2048 * 4);
            feed(), B.template sparse<layer>(f, k, at, turn), memcpy(to.o[1] + at * 2048, B.o, (size_t)k * 2048 * 4);
        }
    }
    printf("one chunk and three, Q%d\n", QUANT == NABI_CUDA_KV_Q8 ? 8 : 4);
    same("KV cache", r[0].c.kv.data, r[1].c.kv.data, kv), same("pooled keys", r[0].c.pool, r[1].c.pool, pool), same("mean", r[0].c.mean, r[1].c.mean, 2048);
    same("raw index keys", r[0].tail, r[1].tail, 64 * 128 * 4), same("history", r[0].past, r[1].past, 3 * 8192 * 4), same("output of attention", r[0].o[1], r[1].o[1], K * 2048 * 4);
    close("state of DeltaNet", r[1].state, r[0].state, 32 * 128 * 128, 1e-6), close("output of DeltaNet", r[1].o[0], r[0].o[0], K * 2048, 2e-3);
}

static void gram_test(bulk_prefill &B, int math) {
    const double most = math == GEMM ? 1e-3 : 1e-6;
    use(B, math);
    bulk_prefill::gram_weights m = {bf16(8192 * 2048, 0.02f), bf16(2048 * 2048, 0.02f), noise(8192, 0.1f), noise(8192, 0.1f), noise(8192, 0.1f), noise(4 * 8192, 0.5f), noise((9 + 40) * 8192)};
    float *past = copy(m.past, (9 + 40) * 8192);
    q4_kept *kept = room<q4_kept>(1);
    *kept = {4, 0};
    int from = 4;
    for (int k : {(int)K, 5}) {
        float *x = noise(k * 2048, 0.1f), *X = noise(k * 8192), *key = room<float>(k * 8192), *nk = room<float>(k * 8192), *nq = room<float>(k * 8192), *value = room<float>(k * 2048), *big = room<float>(k * 8192), *nc = room<float>(k * 8192);
        memcpy(B.x, x, k * 2048 * 4), memcpy(B.X, X, k * 8192 * 4);
        B.gram(m, k, from), from = 0;
        auto norm = [&](const float *in, const float *w, float *y) { q4_norm({in, w, y, nullptr, k, 4, 2048, 4, 8192, 2048, 8192, 0, 1e-6f}); };
        cublasGemmEx(nullptr, CUBLAS_OP_T, CUBLAS_OP_N, 1, 1, 1, x, x, CUDA_R_32F, 1, x, CUDA_R_32F, 1, room<float>(1), room<float>(1), CUDA_R_32F, 1, 0, 0);
        q4_mv({m.key, x, key, k, 8192, 2048, Q4_PLAIN}), norm(key, m.nk, nk), norm(X, m.nq, nq), q4_mv({m.value, x, value, k, 2048, 2048, Q4_PLAIN});
        q4_ple_gate({nk, nq, value, big, k}), norm(big, m.nc, nc);
        for (int t = 0; t < k; t += 32) q4_conv_next({nc + t * 8192, past, m.conv, big + t * 8192, X + t * 8192, kept, min(32, k - t), 8192, 3}), *kept = {min(32, k - t), 0};
        printf("%d tokens\n", k);
        close("streams", B.X, X, k * 8192, most), close("history", m.past, past + kept->past * 8192, 9 * 8192, most);
    }
}

int main(int argc, char **argv) {
    float *one = room<float>(4096);
    for (int i = 0; i < 4096; i++) one[i] = 1;
    ones = one;
    bulk_prefill B;
    B.rests = true;
    B.start(s0, MOST, SEQ);
    rest[0] = B.n_rest, rest[1] = B.z_rest, rest[2] = B.half_rest, rest[3] = B.wide_rest;
    const std::string what = argv[1], math = argc > 2 ? argv[2] : "";
    const int m = math == "int" ? INT : math == "gemm" ? GEMM : FULL;
    if (what == "flow") flow_test(B, m);
    if (what == "linear") linear_test(B, m);
    if (what == "moe") moe_test(B);
    if (what == "gram") gram_test(B, m);
    if (what == "sparse-q4") sparse_test<NABI_CUDA_KV_Q4>(B, atoi(argv[3]), m);
    if (what == "sparse-q8") sparse_test<NABI_CUDA_KV_Q8>(B, atoi(argv[3]), m);
    if (what == "split-q4") split_test<NABI_CUDA_KV_Q4>(B);
    if (what == "split-q8") split_test<NABI_CUDA_KV_Q8>(B);
    return wrong ? 1 : 0;
}
"""

CASES = [("flow", "gemm"), ("flow", "full"), ("linear", "int"), ("linear", "gemm"), ("linear", "full"), ("moe",), ("gram", "gemm"), ("gram", "full"), ("split-q4",), ("split-q8",),
         *(("sparse-q4", "int", p) for p in ("0", "9", "2021", "4001")), ("sparse-q4", "gemm", "0"), ("sparse-q4", "full", "0"),
         *(("sparse-q8", "int", p) for p in ("0", "9", "4001")), ("sparse-q8", "gemm", "0"), ("sparse-q8", "full", "0")]


def build(d, sanitize):
    d.mkdir(exist_ok=True)
    (d / "cuda_runtime.h").write_text(base.CUDA_RUNTIME_H + EXTRA)
    (d / "cuda_fp16.h").write_text(base.CUDA_FP16_H + "static inline __half __ushort_as_half(uint16_t v) { return {v}; }\n")
    (d / "cublas_v2.h").write_text(CUBLAS)
    for name in HEADERS:
        text = (ROOT / "src" / name).read_text().replace('"+l"', '"+r"')
        (d / name).write_text(launches(text))
    (d / "main.cpp").write_text(PROGRAM)
    subprocess.run(["gcc", "-O2", "-mf16c", f"-I{ROOT / 'include'}", "-c", ROOT / "src/nabi_kernel.c", "-o", d / "kernel.o"], check=True)
    flags = ["-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"] if sanitize else ["-O3"]
    r = subprocess.run(["g++", "-std=c++17", "-w", "-mavx2", "-mfma", "-mf16c", "-ffp-contract=off", *flags, f"-I{d}", f"-I{ROOT / 'include'}", d / "main.cpp", d / "kernel.o", "-o", d / "prefill"], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[:6000])
    return d / "prefill"


class PrefillTest(unittest.TestCase):
    def test_parts(self):
        with tempfile.TemporaryDirectory() as d:
            program = build(Path(d), os.environ.get("NABI_SANITIZE") == "1")
            env = {**os.environ, "ASAN_OPTIONS": "detect_leaks=0:detect_stack_use_after_return=0"}
            with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
                jobs = {c: pool.submit(subprocess.run, [program, *c], capture_output=True, text=True, env=env) for c in CASES}
                for case, job in jobs.items():
                    r = job.result()
                    if os.environ.get("NABI_VERBOSE"):
                        print(f"== {' '.join(case)}: {r.returncode}\n{r.stdout}{r.stderr[-1500:]}")
                    with self.subTest(" ".join(case)):
                        self.assertEqual(r.returncode, 0, r.stdout + r.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
