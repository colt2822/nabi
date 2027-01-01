/*
 * nabi_qwen4_prefill.cuh - Qwen4-35B-A3B: a prompt in chunks of up to 2,048 tokens instead of 32.
 *
 * The passes of 32 read each routed expert from memory once per token, and the matrices of the hyper-connections once per
 * four tokens: about 500 MB per token, which is what limited them. Here a whole chunk shares every read:
 *
 *   dense projections    3.25-bit panels are expanded to binary16, used by one cublasGemmEx (tensor cores) and dropped
 *   hyper-connections    the same with their BF16 matrices
 *   experts              the (token, expert) pairs of a chunk are sorted by expert and cut into tiles of 32. Codes stay INT8
 *                        and the sums of an expert are the integer sums of the other passes
 *   DeltaNet             16 tokens at a time: products with the state before them, a small recurrence, one update of rank 16
 *   sparse attention     a block per token and key head, without intermediate results in memory
 *
 * Decoding uses none of this. What a chunk leaves behind (states, caches, history of the convolutions) is what the other
 * passes expect. The results are not their bits: binary16 products and another order of sums differ by rounding. The codes of
 * the next block amplify any such difference: setting the last bit of the embeddings (1e-7) moves the logits of the other
 * passes as far as a chunk does (KL 0.02 after 4,096 tokens). So the default is the fast one. With `rests` an input of a binary16
 * product is two numbers, the rounded value and what the rounding left (BULK_REST times as large), each with its own product
 * into the same FP32 sums: the error of a product falls from 3e-4 to 2e-7, that of the logits does not.
 * Needs tensor cores to be worth it, so sm_61 builds leave it out.
 */
#ifndef NABI_QWEN4_PREFILL_CUH
#define NABI_QWEN4_PREFILL_CUH

#include "nabi_qwen4_prokv.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {

enum {
    BULK_MOST = 2048,  /* tokens of a chunk */
    BULK_TILE = WIDE,  /* tokens of an expert that a block takes together; also of a slice of codes */
    BULK_SPAN = 128,   /* tokens whose index scores are in memory at a time */
    BULK_RANK = 16,    /* tokens of a step of DeltaNet */
    BULK_UP = 16,      /* inputs of binary16 products are 16 times the value: small ones keep their bits */
    BULK_REST = 2048   /* factor of the second part of a value: at most half as large as the first */
};

__device__ __forceinline__ uint16_t bulk_half(float x) {
    const __half h = __float2half_rn(x);
    return *(const uint16_t *)&h;
}
__device__ __forceinline__ float bulk_float(uint16_t x) { return __half2float(*(const __half *)&x); }
__device__ __forceinline__ uint2 bulk_half4(float a, float b, float c, float d) {
    return make_uint2(bulk_half(a) | (uint32_t)bulk_half(b) << 16, bulk_half(c) | (uint32_t)bulk_half(d) << 16);
}

/* x = first + rest / BULK_REST, to about 22 bits. An infinity or a NaN stays in the first part. */
__device__ __forceinline__ uint16_t bulk_rest(float x, uint16_t first) {
    const float r = (x - bulk_float(first)) * (float)BULK_REST;
    return fabsf(r) <= 65504.0f ? bulk_half(r) : (uint16_t)0;
}
__device__ __forceinline__ float bulk_both(uint16_t first, uint16_t rest) { return bulk_float(first) + bulk_float(rest) * (1.0f / BULK_REST); }

/* ---- matrices ---------------------------------------------------------------------------------------------- */

/* BF16 to binary16 or FP32. A BF16 has 8 bits of precision, so nothing is lost down to 2^-17. 4,096 elements a block. */
template <bool HALF> __global__ void bulk_convert_kernel(const uint16_t *in, void *out, size_t n) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const size_t at = ((size_t)blockIdx.x * 4 + i) * 256 + threadIdx.x;
        if (at * 4 >= n) continue;
        const uint2 v = ((const uint2 *)in)[at];
        const float a = q4_bf16(v.x & 0xffffu), b = q4_bf16(v.x >> 16), c = q4_bf16(v.y & 0xffffu), d = q4_bf16(v.y >> 16);
        if (HALF) ((uint2 *)out)[at] = bulk_half4(a, b, c, d);
        else ((float4 *)out)[at] = make_float4(a, b, c, d);
    }
}

/* Panels to a binary16 matrix [32 * outs][128 * groups], and if wanted what its rounding left. A block per panel, a thread per
 * row and 32 inputs. */
__global__ void bulk_expand_kernel(const panel3<2> *panels, int groups, int outs, uint16_t *to, uint16_t *rest) {
    const int g = blockIdx.x / outs, o = blockIdx.x % outs, row = threadIdx.x >> 2, h = threadIdx.x >> 1 & 1, w = threadIdx.x & 1;
    const panel3<2> *p = panels + blockIdx.x;
    const uint2 m = ((const uint2 *)p->code[1][row & 7][row >> 3])[h];
    const uint4 f = *(const uint4 *)p->code[2 * h][row & 7][row >> 3];
    const uint32_t x = w ? (h ? f.y : f.w) : (h ? m.x : f.x), y = w ? (h ? f.z : m.x) : (h ? m.y : f.y), z = w ? (h ? f.w : m.y) : (h ? f.x : f.z);
    uint32_t s = (x << 6 & 0xc0c0c0c0u) | (y << 4 & 0x3f3f3f3fu); /* as in panel3_add() */
    s = (s & 0xf0f0f0f0u) | (z << 2 & 0x0f0f0f0fu);
    const uint32_t word[4] = {x, y, z, s};
    const float scale = bulk_float(p->scale[h][row]) * 0.0625f;
    const size_t at = ((size_t)o * NABI_ROWS + row) * groups * NABI_COLS + g * NABI_COLS + 64 * h + 32 * w;
    uint2 *out = (uint2 *)(to + at);
#pragma unroll
    for (int octet = 0; octet < 4; octet++) {
        float v[8];
#pragma unroll
        for (int b = 0; b < 8; b++) {
            const int i = 4 * (b & 1) + (b >> 1);
            const uint32_t byte = word[i >> 1] >> 8 * octet << (i & 1 ? 3 : 0);
            v[b] = scale * (float)(int)(int8_t)(uint8_t)((byte & 0xe0u) | 0x10u);
        }
        out[2 * octet] = bulk_half4(v[0], v[1], v[2], v[3]), out[2 * octet + 1] = bulk_half4(v[4], v[5], v[6], v[7]);
        if (rest)
#pragma unroll
            for (int b = 0; b < 8; b++) rest[at + 8 * octet + b] = bulk_rest(v[b], bulk_half(v[b]));
    }
}

/* ---- activations -------------------------------------------------------------------------------------------- */

/* The last part of act_group(): transform, INT8 codes, and the rounded values as binary16. Any output may be missing. */
__device__ __forceinline__ void bulk_round(float z[4], int lane, float factor, act *out, uint16_t *half, uint16_t *rest) {
    fwht128(z, lane);
    float top = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        z[j] *= 0.088388347648318440550f; /* 1 / sqrt(128) */
        const float v = fabsf(z[j]);
        top = fmaxf(top, v <= FLT_MAX ? v : INFINITY);
    }
    top = warp_max(top);
    const float scale = top / (float)NABI3_QMAX;
    const bool finite = top <= FLT_MAX, zero = !finite || scale == 0;
    const float ax = zero ? (finite ? 1.0f : NAN) : scale;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int q = zero ? 0 : (int)fmaxf(-(float)NABI3_QMAX, fminf((float)NABI3_QMAX, rintf(z[j] / scale)));
        if (out) out->q[j][lane & 1][(lane & 7) >> 1][lane >> 3] = (int8_t)q;
        const float v = (float)q * ax * (float)BULK_UP;
        const uint16_t first = bulk_half(v);
        if (half) half[32 * j + lane] = first;
        if (rest) rest[32 * j + lane] = bulk_rest(v, first);
    }
    if (out && lane == 0) out->sum = 0, out->ax = ax * factor, out->sq = 0;
}
/* Codes of a chunk: slices of 32 tokens, each [groups][32]. */
__device__ __forceinline__ act *bulk_code(act *codes, int groups, int t, int g) {
    return codes + ((size_t)(t / BULK_TILE) * groups + g) * BULK_TILE + t % BULK_TILE;
}

/* ---- hyper-connections --------------------------------------------------------------------------------------- */

/* q4_hc_norm_block for all tokens, with a result in two parts. */
struct bulk_norm_args {
    float *h;                   /* [k][4][2048] */
    const float *y, *weight;    /* what the streams are owed: [k][2048], [k][4] */
    const float *norm;
    uint16_t *n, *rest;         /* [k][4][2048] */
    int32_t owed;
};
__global__ void bulk_norm_kernel(bulk_norm_args a) {
    enum { EACH = Q4_HIDDEN / 128 };
    __shared__ float part[4];
    const int b = blockIdx.x, t = b / Q4_STREAMS, s = b % Q4_STREAMS, i = threadIdx.x;
    float *h = a.h + (size_t)b * Q4_HIDDEN, v[EACH], sq = 0;
    const float *y = a.y + (size_t)t * Q4_HIDDEN, w = a.owed == Q4_OWE_WEIGHTED ? a.weight[b] : 1.0f;
#pragma unroll
    for (int j = 0; j < EACH; j++) {
        v[j] = a.owed == Q4_OWE_FIRST ? 0.0f : h[128 * j + i];
        if (a.owed != Q4_OWE_NOTHING) v[j] = q4_add(v[j], q4_mul(y[128 * j + i], w)), h[128 * j + i] = v[j];
        sq = q4_mul_add(v[j], v[j], sq);
    }
    const float inv = q4_inv_sqrt(q4_add(__fdiv_rn(q4_block_sum(sq, part), (float)Q4_HIDDEN), 1e-6f));
#pragma unroll
    for (int j = 0; j < EACH; j++) {
        const float x = q4_mul(q4_mul(v[j], inv), q4_add(1.0f, a.norm[s * Q4_HIDDEN + 128 * j + i]));
        const size_t at = (size_t)b * Q4_HIDDEN + 128 * j + i;
        const uint16_t first = bulk_half(x);
        a.n[at] = first;
        if (a.rest) a.rest[at] = bulk_rest(x, first);
    }
}
/* [k][260] products, the 256 of z first, to z and the weights of the coming output. A block per token. */
enum { BULK_LOW = Q4_RANK + Q4_STREAMS };
__global__ void bulk_low_kernel(const float *y, uint16_t *z, uint16_t *rest, float *weight) {
    const int t = blockIdx.x, i = threadIdx.x;
    y += (size_t)t * BULK_LOW;
#pragma unroll
    for (int j = 0; j < Q4_RANK; j += 128) {
        const float x = q4_post(y[j + i], Q4_SILU_4TH);
        const uint16_t first = bulk_half(x);
        z[(size_t)t * Q4_RANK + j + i] = first;
        if (rest) rest[(size_t)t * Q4_RANK + j + i] = bulk_rest(x, first);
    }
    if (i < Q4_STREAMS) weight[(size_t)t * Q4_STREAMS + i] = q4_post(y[Q4_RANK + i], Q4_INJECT);
}
/* Mixture of the streams and its codes: a warp per token and 128 channels. */
struct bulk_mix_args { const float *v; const uint16_t *n, *n_rest; float *x; act *codes; uint16_t *half, *rest; };
__global__ void bulk_mix_kernel(bulk_mix_args a) {
    enum { GROUPS = Q4_HIDDEN / 128 };
    const int unit = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = unit / GROUPS, g = unit % GROUPS;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const size_t at = (size_t)t * Q4_WIDE + g * 128 + 32 * j + lane;
        float e[Q4_STREAMS];
#pragma unroll
        for (int s = 0; s < Q4_STREAMS; s++) e[s] = (a.n_rest ? bulk_both(a.n[at + s * Q4_HIDDEN], a.n_rest[at + s * Q4_HIDDEN]) : bulk_float(a.n[at + s * Q4_HIDDEN])) / (1.0f + expf(-a.v[at + s * Q4_HIDDEN]));
        x[j] = ((e[0] + e[1]) + (e[2] + e[3])) * 0.25f;
        a.x[(size_t)unit * 128 + 32 * j + lane] = x[j];
    }
    bulk_round(x, lane, 1, a.codes ? bulk_code(a.codes, GROUPS, t, g) : nullptr, a.half ? a.half + (size_t)unit * 128 : nullptr, a.rest ? a.rest + (size_t)unit * 128 : nullptr);
}

/* FP32 to binary16 in two parts, BULK_UP times as large. 4,096 elements a block. */
__global__ void bulk_narrow_kernel(const float *in, uint16_t *out, uint16_t *rest, size_t n) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const size_t at = ((size_t)blockIdx.x * 4 + i) * 256 + threadIdx.x;
        if (at * 4 >= n) continue;
        const float4 v = ((const float4 *)in)[at];
        const float x[4] = {v.x * BULK_UP, v.y * BULK_UP, v.z * BULK_UP, v.w * BULK_UP};
        ((uint2 *)out)[at] = bulk_half4(x[0], x[1], x[2], x[3]);
        if (rest)
#pragma unroll
            for (int j = 0; j < 4; j++) rest[at * 4 + j] = bulk_rest(x[j], bulk_half(x[j]));
    }
}

/* ---- convolutions: every token by itself ----------------------------------------------------------------------- */

/* past: the inputs before the chunk start at row `from`. Token t of the chunk, or the history for t < 0. */
struct bulk_conv_args {
    const float *x;    /* [k][channels] */
    const float *past; /* [from + 3 * dilation ..][channels] */
    const float *w, *add;
    float *y;
    int32_t k, from, channels, dilation;
};
__device__ __forceinline__ const float *bulk_row(const float *x, const float *past, int from, int rows, int t, size_t n) {
    return t >= 0 ? x + t * n : past + (from + rows + t) * n;
}
__global__ void bulk_ple_conv_kernel(bulk_conv_args a) { /* y += add + silu(conv) */
    const int blocks = a.channels / 256, t = blockIdx.x / blocks, c = blockIdx.x % blocks * 256 + threadIdx.x, rows = 3 * a.dilation;
    const size_t n = a.channels, at = t * n + c;
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Q4_KERNEL; j++) {
        const float x = bulk_row(a.x, a.past, a.from, rows, t - rows + j * a.dilation, n)[c];
        sum = j ? q4_mul_add(a.w[j * n + c], x, sum) : q4_mul(a.w[c], x);
    }
    a.y[at] = q4_add(a.y[at], q4_add(a.add[at], q4_silu(sum)));
}
/* Afterwards: the last rows of history and chunk become rows 0 .. of the history. */
__global__ void bulk_keep_kernel(float *past, const float *x, int k, int from, int rows, int channels) {
    enum { MOST = 9 };
    const size_t n = channels, c = (size_t)blockIdx.x * 256 + threadIdx.x;
    float v[MOST];
#pragma unroll
    for (int r = 0; r < MOST; r++) v[r] = r < rows ? bulk_row(x, past, from, rows, k - rows + r, n)[c] : 0;
#pragma unroll
    for (int r = 0; r < MOST; r++) if (r < rows) past[r * n + c] = v[r];
}

/* ---- DeltaNet ------------------------------------------------------------------------------------------------- */

/* q4_gdn_in_kernel, a warp per token and vector. */
struct bulk_gdn_args {
    const float *x, *past, *w; /* projections [k][8192], history, [4][8192] */
    const float *ab;           /* [k][64]: the products with in_proj_a, then those with in_proj_b */
    const float *rate, *bias;
    float *qkv, *gates, *state, *y;
    int32_t k, from;
};
__global__ void bulk_gdn_in_kernel(bulk_gdn_args a) {
    enum { HEADS = Q4_LINEAR_WIDE / Q4_LINEAR_DIM };
    const int unit = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = unit / HEADS, h = unit % HEADS;
    const size_t n = Q4_LINEAR_WIDE, c = h * Q4_LINEAR_DIM + lane;
    float y[4] = {}, sq = 0;
#pragma unroll
    for (int j = 0; j < Q4_KERNEL; j++) {
        const float *x = bulk_row(a.x, a.past, a.from, Q4_KERNEL - 1, t - (Q4_KERNEL - 1) + j, n) + c;
#pragma unroll
        for (int i = 0; i < 4; i++) y[i] = q4_mul_add(a.w[j * n + c + 32 * i], x[32 * i], y[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) y[i] = q4_silu(y[i]), sq = q4_mul_add(y[i], y[i], sq);
    float *to = a.qkv + t * n + c;
    if (h >= 2 * Q4_KEY_HEADS) {
#pragma unroll
        for (int i = 0; i < 4; i++) to[32 * i] = y[i];
        return;
    }
    const float inv = q4_inv_sqrt(q4_add(q4_warp_sum(sq), 1e-6f));
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float u = q4_mul(y[i], inv);
        to[32 * i] = h < Q4_KEY_HEADS ? __fdiv_rn(u, 11.3137084989847603904f /* sqrt(128) */) : u;
    }
    if (lane == 0) {
        const float *ab = a.ab + (size_t)t * 2 * Q4_VALUE_HEADS + h;
        const size_t i = (size_t)t * Q4_VALUE_HEADS + h;
        a.gates[2 * i] = q4_exp(-q4_mul(a.rate[h], q4_softplus(q4_add(ab[0], a.bias[h]))));
        a.gates[2 * i + 1] = q4_sigmoid(ab[Q4_VALUE_HEADS]);
    }
}

/* The recurrence of q4_gdn_scan_kernel, T = BULK_RANK tokens at a time. With d, b the gates, P(t) = d(1) .. d(t),
 * R(u, t) = d(u + 1) .. d(t) and S the state before the step,
 *     D(t) = b(t) (v(t) - P(t) S'k(t) - sum over u < t of R(u, t) (k(u).k(t)) D(u))
 *     y(t) = P(t) S'q(t) + sum over u <= t of R(u, t) (k(u).q(t)) D(u)
 *     S   <- P(T) S + sum over u of R(u, T) k(u) D(u)'.
 * A block has 32 of the 128 columns of a head. Tokens past the end have d = 1 and b = 0 and change nothing. */
__global__ void bulk_gdn_step_kernel(bulk_gdn_args a) {
    enum { T = BULK_RANK, COLS = 32, D = Q4_LINEAR_DIM, QUADS = T / 4 };
    __shared__ float4 s[D][COLS / 4], in[2][D][QUADS]; /* in: keys, queries, a row per channel */
    __shared__ float4 seen4[2][T][COLS / 4], delta4[T][COLS / 4]; /* aligned for loads of four */
    __shared__ float cross[2][T][T], decay[T], beta[T], run[T + 1];
    float (*const seen)[T][COLS] = (float(*)[T][COLS])seen4, (*const delta)[COLS] = (float(*)[COLS])delta4;
    const int id = threadIdx.x, lane = id & 31, warp = id >> 5, h = blockIdx.x >> 2, from = (blockIdx.x & 3) * COLS;
    float4 *state = (float4 *)(a.state + (size_t)h * D * D + from);
#pragma unroll
    for (int i = 0; i < D * COLS / 4 / 128; i++) { const int e = i * 128 + id; s[e / (COLS / 4)][e % (COLS / 4)] = state[(size_t)(e / (COLS / 4)) * (D / 4) + e % (COLS / 4)]; }

    for (int first = 0; first < a.k; first += T) {
        const int n = a.k - first < T ? a.k - first : T;
        const float *qkv = a.qkv + (size_t)first * Q4_LINEAR_WIDE;
#pragma unroll
        for (int i = 0; i < T; i++) {
            const size_t at = (size_t)i * Q4_LINEAR_WIDE + h / 2 * D + id;
            ((float *)in[0][id])[i] = i < n ? qkv[at + Q4_KEY_HEADS * D] : 0.0f;
            ((float *)in[1][id])[i] = i < n ? qkv[at] : 0.0f;
        }
        if (id < T) {
            const float *gate = a.gates + 2 * ((size_t)(first + id) * Q4_VALUE_HEADS + h);
            decay[id] = id < n ? gate[0] : 1.0f, beta[id] = id < n ? gate[1] : 0.0f;
        }
        __syncthreads();

        /* S'k and S'q. A thread has four columns, four tokens of one of them, and every second channel. */
        {
            const int which = id >> 6, quad = id >> 4 & 3, col = id >> 1 & 7, half = id & 1;
            float4 sum[4] = {};
#pragma unroll 8
            for (int r = half; r < D; r += 2) {
                const float4 v = s[r][col], k = in[which][r][quad];
                sum[0].x = __fmaf_rn(v.x, k.x, sum[0].x), sum[0].y = __fmaf_rn(v.y, k.x, sum[0].y), sum[0].z = __fmaf_rn(v.z, k.x, sum[0].z), sum[0].w = __fmaf_rn(v.w, k.x, sum[0].w);
                sum[1].x = __fmaf_rn(v.x, k.y, sum[1].x), sum[1].y = __fmaf_rn(v.y, k.y, sum[1].y), sum[1].z = __fmaf_rn(v.z, k.y, sum[1].z), sum[1].w = __fmaf_rn(v.w, k.y, sum[1].w);
                sum[2].x = __fmaf_rn(v.x, k.z, sum[2].x), sum[2].y = __fmaf_rn(v.y, k.z, sum[2].y), sum[2].z = __fmaf_rn(v.z, k.z, sum[2].z), sum[2].w = __fmaf_rn(v.w, k.z, sum[2].w);
                sum[3].x = __fmaf_rn(v.x, k.w, sum[3].x), sum[3].y = __fmaf_rn(v.y, k.w, sum[3].y), sum[3].z = __fmaf_rn(v.z, k.w, sum[3].z), sum[3].w = __fmaf_rn(v.w, k.w, sum[3].w);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float other[4] = {__shfl_xor_sync(0xffffffffu, sum[i].x, 1), __shfl_xor_sync(0xffffffffu, sum[i].y, 1),
                                        __shfl_xor_sync(0xffffffffu, sum[i].z, 1), __shfl_xor_sync(0xffffffffu, sum[i].w, 1)};
                if (!half) seen4[which][4 * quad + i][col] = make_float4(sum[i].x + other[0], sum[i].y + other[1], sum[i].z + other[2], sum[i].w + other[3]);
            }
        }
        /* k.k and k.q: four by four tokens, every fourth channel */
        {
            const int which = id >> 6, u = id >> 4 & 3, t = id >> 2 & 3, share = id & 3;
            float sum[4][4] = {};
#pragma unroll 8
            for (int r = share; r < D; r += 4) {
                const float4 x = in[0][r][u], y = in[which][r][t];
                const float p[4] = {x.x, x.y, x.z, x.w}, q[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) sum[i][j] = __fmaf_rn(p[i], q[j], sum[i][j]);
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float v = sum[i][j];
                    v += __shfl_xor_sync(0xffffffffu, v, 1), v += __shfl_xor_sync(0xffffffffu, v, 2);
                    if (share == 0) cross[which][4 * u + i][4 * t + j] = v;
                }
        }
        if (id == 0) { /* P(t); P(T) once more at the end, where it stays when R(t, T) takes the place of the others */
            float p = 1;
            for (int i = 0; i < T; i++) p *= decay[i], run[i] = p;
            run[T] = p;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2 * T * T / 128; i++) {
            const int e = i * 128 + id, which = e / (T * T), u = e / T % T, t = e % T;
            float r = 1;
            for (int v = u + 1; v <= t; v++) r *= decay[v];
            cross[which][u][t] *= r;
        }
        __syncthreads();
        if (warp == 0) { /* a lane per column */
            float memory[T];
#pragma unroll
            for (int t = 0; t < T; t++) memory[t] = run[t] * seen[0][t][lane];
#pragma unroll
            for (int u = 0; u < T; u++) {
                const float v = u < n ? qkv[(size_t)u * Q4_LINEAR_WIDE + (2 * Q4_KEY_HEADS + h) * D + from + lane] : 0.0f;
                const float d = beta[u] * (v - memory[u]);
                delta[u][lane] = d;
#pragma unroll
                for (int t = u + 1; t < T; t++) memory[t] = __fmaf_rn(cross[0][u][t], d, memory[t]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = warp; t < T; t += 4) {
            float y = run[t] * seen[1][t][lane];
#pragma unroll
            for (int u = 0; u < T; u++) if (u <= t) y = __fmaf_rn(cross[1][u][t], delta[u][lane], y);
            if (t < n) a.y[((size_t)(first + t) * Q4_VALUE_HEADS + h) * D + from + lane] = y;
        }
        __syncthreads();
        const float all = run[T];
        if (id < T) { /* delta(u) R(u, T) */
            float r = 1;
            for (int v = id + 1; v < T; v++) r *= decay[v];
            run[id] = r;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T * COLS / 128; i++) { const int e = i * 128 + id; delta[e / COLS][e % COLS] *= run[e / COLS]; }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; i++) { /* a tile of four channels by four columns */
            const int e = i * 128 + id, r = e / (COLS / 4) * 4, col = e % (COLS / 4);
            float4 v[4];
#pragma unroll
            for (int j = 0; j < 4; j++) v[j] = s[r + j][col], v[j].x *= all, v[j].y *= all, v[j].z *= all, v[j].w *= all;
#pragma unroll
            for (int q = 0; q < QUADS; q++) {
                float4 d[4];
#pragma unroll
                for (int j = 0; j < 4; j++) d[j] = delta4[4 * q + j][col];
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float4 k = in[0][r + j][q];
                    const float c[4] = {k.x, k.y, k.z, k.w};
#pragma unroll
                    for (int u = 0; u < 4; u++)
                        v[j].x = __fmaf_rn(c[u], d[u].x, v[j].x), v[j].y = __fmaf_rn(c[u], d[u].y, v[j].y),
                        v[j].z = __fmaf_rn(c[u], d[u].z, v[j].z), v[j].w = __fmaf_rn(c[u], d[u].w, v[j].w);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; j++) s[r + j][col] = v[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < D * COLS / 4 / 128; i++) { const int e = i * 128 + id; state[(size_t)(e / (COLS / 4)) * (D / 4) + e % (COLS / 4)] = s[e / (COLS / 4)][e % (COLS / 4)]; }
}

/* The output of DeltaNet and its codes, as gdn_out_codes_kernel. */
__global__ void bulk_gdn_out_kernel(q4_gdn_args a, act *codes, uint16_t *half, uint16_t *rest) {
    q4_gdn_out_block(a, blockIdx.x);
    const int unit = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = unit / Q4_VALUE_HEADS, g = unit % Q4_VALUE_HEADS;
    float z[4];
#pragma unroll
    for (int j = 0; j < 4; j++) z[j] = a.y[(size_t)unit * 128 + 32 * j + lane];
    bulk_round(z, lane, 1, codes ? bulk_code(codes, Q4_VALUE_HEADS, t, g) : nullptr, half ? half + (size_t)unit * 128 : nullptr, rest ? rest + (size_t)unit * 128 : nullptr);
}

/* ---- experts ---------------------------------------------------------------------------------------------------- */

struct bulk_tile { uint32_t ref; int32_t count; }; /* up to 32 entries of one expert */
struct bulk_moe {
    const uint8_t *bank;
    const uint32_t *refs;
    const act *in;      /* codes of the chunk, slices of [16][32] */
    const float *logits; /* [k][F_LOGITS_STRIDE] */
    float *weight;      /* [k][16]: of the slots of a token */
    int32_t *expert;    /* [k][16] */
    int32_t *count, *base; /* [F_ROWS]: entries of an expert, and its first one. Entry = 32 * tile + place */
    int32_t *tiles;     /* how many */
    bulk_tile *tile;
    int32_t *place;     /* [k][16]: the entry of a slot */
    float *share;       /* [entries]: weight */
    act *up_codes;      /* [tiles][16][32] */
    float *mid;         /* [entries][1024]: gate, up */
    act *down_codes;    /* [tiles][4][32] */
    float *out;         /* [entries][2048] */
    float *y;           /* [k][2048] */
    int32_t k;
};
__host__ __device__ constexpr int bulk_tiles(int k) { return k * F_TOP_K / BULK_TILE + F_EXPERTS + k / BULK_TILE + 2; }

/* The second half of route_block(): the eight best experts and their weights. Counts the tokens of each. */
__global__ void bulk_rank_kernel(bulk_moe a) {
    enum { EACH = F_EXPERTS / BLOCK };
    __shared__ uint64_t high[BLOCK / 32];
    __shared__ int id[F_TOP_K];
    const int t = blockIdx.x, lane = threadIdx.x & 31;
    const float *logits = a.logits + (size_t)t * F_LOGITS_STRIDE;
    uint64_t mine[EACH];
    int bad = 0;
#pragma unroll
    for (int i = 0; i < EACH; i++) {
        const int at = threadIdx.x + i * BLOCK;
        const float v = logits[at];
        bad |= !(fabsf(v) <= FLT_MAX);
        mine[i] = (uint64_t)order_key(v) << 32 | (uint32_t)(F_EXPERTS - at);
    }
    const bool finite = !__syncthreads_or(bad);
#pragma unroll 1
    for (int r = 0; r < F_TOP_K; r++) {
        uint64_t m = mine[0];
#pragma unroll
        for (int i = 1; i < EACH; i++) m = mine[i] > m ? mine[i] : m;
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, (unsigned long long)m, h);
            m = o > m ? o : m;
        }
        if (lane == 0) high[threadIdx.x >> 5] = m;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < BLOCK / 32; w++) m = high[w] > m ? high[w] : m;
#pragma unroll
        for (int i = 0; i < EACH; i++) if (mine[i] == m) mine[i] = 0;
        if (threadIdx.x == 0) id[r] = finite ? F_EXPERTS - (int)(uint32_t)m : r;
        __syncthreads();
    }
    const int s = threadIdx.x;
    if (s > F_TOP_K) return;
    float weight;
    if (s < F_TOP_K) {
        float total = 0;
        for (int i = 0; i < F_TOP_K; i++) total += expf(logits[id[i]] - logits[id[0]]);
        weight = finite ? expf(logits[id[s]] - logits[id[0]]) / total : NAN;
    } else weight = 1.0f / (1.0f + expf(-logits[F_EXPERTS]));
    const int e = s < F_TOP_K ? id[s] : F_EXPERTS;
    a.weight[(size_t)t * 16 + s] = weight, a.expert[(size_t)t * 16 + s] = e;
    atomicAdd(&a.count[e], 1);
}
/* One block: where the entries of every expert go. */
enum { BULK_PLAN_THREADS = 288 };
__global__ void bulk_plan_kernel(bulk_moe a) {
    __shared__ int n[F_ROWS], base[F_ROWS];
    const int e = threadIdx.x;
    if (e < F_ROWS) n[e] = a.count[e], a.count[e] = 0;
    __syncthreads();
    if (e == 0) {
        int at = 0;
        for (int i = 0; i < F_ROWS; i++) base[i] = at, at += (n[i] + BULK_TILE - 1) / BULK_TILE;
        *a.tiles = at;
    }
    __syncthreads();
    if (e >= F_ROWS) return;
    a.base[e] = base[e] * BULK_TILE;
    for (int i = 0; i * BULK_TILE < n[e]; i++) a.tile[base[e] + i] = {a.refs[e], min(n[e] - i * BULK_TILE, (int)BULK_TILE)};
}
/* A block per slot of a token: takes the next place of its expert and brings the codes there. The place depends on timing,
 * the result does not. */
__global__ void bulk_gather_kernel(bulk_moe a) {
    enum { WORDS = sizeof(act) / 16 * F_UP_GROUPS }; /* 144 */
    __shared__ int at;
    const int t = blockIdx.x / F_SLOTS, slot = blockIdx.x % F_SLOTS, e = a.expert[(size_t)t * 16 + slot];
    if (threadIdx.x == 0) {
        at = a.base[e] + atomicAdd(&a.count[e], 1);
        a.place[(size_t)t * 16 + slot] = at, a.share[at] = a.weight[(size_t)t * 16 + slot];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < WORDS; i += BLOCK) {
        const int g = i / 9, w = i % 9;
        ((int4 *)bulk_code(a.up_codes, F_UP_GROUPS, at, g))[w] = ((const int4 *)bulk_code((act *)a.in, F_UP_GROUPS, t, g))[w];
    }
}

/* (x & 0xc0c0c0c0) | half in one instruction, see code_operand(). */
__device__ __forceinline__ int bulk_operand2(uint32_t x) {
#ifdef __CUDA_ARCH__
    int out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(x), "r"(0xc0c0c0c0u), "r"(0x20202020u));
    return out;
#else
    return (int)((x & 0xc0c0c0c0u) | 0x20202020u);
#endif
}
/* panel2_add() for K tokens next to each other. The sum of 64 terms 32 w q stays below 2^22, see DOT_ZERO. */
template <int K, int ROWS>
__device__ __forceinline__ void panel2_add_wide(const panel2 *__restrict__ p, int band, int first, const act *__restrict__ a, float sum[ROWS][K]) {
    float ax[K];
#pragma unroll
    for (int k = 0; k < K; k++) ax[k] = a[k].ax;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int dot[ROWS][K];
        uint4 c[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            c[r] = *(const uint4 *)p->code[h][first + r][band];
#pragma unroll
            for (int k = 0; k < K; k++) dot[r][k] = DOT_ZERO;
        }
#pragma unroll
        for (int w = 0; w < 2; w++) { /* 32 inputs */
            int4 e[K], o[K];
#pragma unroll
            for (int k = 0; k < K; k++) {
                const int4 *q = (const int4 *)a[k].q[2 * h + w];
                e[k] = q[0], o[k] = q[1];
            }
#pragma unroll
            for (int r = 0; r < ROWS; r++) {
                const uint32_t x = w ? c[r].z : c[r].x, y = w ? c[r].w : c[r].y;
                const int u[8] = {bulk_operand2(x), bulk_operand2(x << 2), bulk_operand2(x << 4), bulk_operand2(x << 6),
                                  bulk_operand2(y), bulk_operand2(y << 2), bulk_operand2(y << 4), bulk_operand2(y << 6)};
#pragma unroll
                for (int k = 0; k < K; k++) {
                    int acc = dot[r][k];
                    acc = __dp4a(u[0], e[k].x, acc), acc = __dp4a(u[1], e[k].y, acc), acc = __dp4a(u[2], e[k].z, acc), acc = __dp4a(u[3], e[k].w, acc);
                    acc = __dp4a(u[4], o[k].x, acc), acc = __dp4a(u[5], o[k].y, acc), acc = __dp4a(u[6], o[k].z, acc), acc = __dp4a(u[7], o[k].w, acc);
                    dot[r][k] = acc;
                }
            }
        }
        float scale[ROWS];
        load_scales<ROWS>(p->scale[h] + 8 * band + first, scale);
#pragma unroll
        for (int r = 0; r < ROWS; r++)
#pragma unroll
            for (int k = 0; k < K; k++) sum[r][k] = __fmaf_rn(__int_as_float(dot[r][k]) - 12582912.0f, scale[r] * 0.03125f * ax[k], sum[r][k]);
    }
}

/* Gate and up, or down, of a tile. A warp has a panel for eight tokens: a lane four rows and a quarter of the input groups. The
 * four warps that share a panel read it at about the same time, so the L1 cache has it. Warps do not wait for each other. */
template <bool DOWN>
__global__ void __launch_bounds__(256) bulk_expert_kernel(bulk_moe a, uint32_t half) {
    enum { GROUPS = DOWN ? F_DOWN_GROUPS : F_UP_GROUPS, OUTS = DOWN ? F_DOWN_OUTS : F_UP_OUTS, TEAMS = 4, KW = BULK_TILE / TEAMS, ROWS = 4 };
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tile = blockIdx.x / (OUTS / 2), team = warp % TEAMS;
    const int o = blockIdx.x % (OUTS / 2) * 2 + warp / TEAMS, band = lane & 3, first = (lane >> 2 & 1) * ROWS, share = lane >> 3;
    if (tile >= *a.tiles) return;
    const bulk_tile what = a.tile[tile];
    if (team * KW >= what.count) return;
    const uint8_t *base = a.bank + (size_t)(what.ref & ~REF_2BIT) * 64;
    const act *in = (DOWN ? a.down_codes : a.up_codes) + (size_t)tile * GROUPS * BULK_TILE + team * KW;
    float sum[ROWS][KW];
#pragma unroll
    for (int r = 0; r < ROWS; r++)
#pragma unroll
        for (int k = 0; k < KW; k++) sum[r][k] = 0;
    for (int g = share * (GROUPS / 4); g < (share + 1) * (GROUPS / 4); g++) {
        const int index = DOWN ? F_UP_PANELS + g * F_DOWN_OUTS + o : g * F_UP_OUTS + o;
        if (what.ref & REF_2BIT) panel2_add_wide<KW, ROWS>((const panel2 *)base + index, band, first, in + g * BULK_TILE, sum);
        else panel3_add_wide<2, KW, ROWS>((const panel3<2> *)base + index, band, first, in + g * BULK_TILE, half, sum);
    }
#pragma unroll
    for (int h = 8; h < 32; h *= 2)
#pragma unroll
        for (int r = 0; r < ROWS; r++)
#pragma unroll
            for (int k = 0; k < KW; k++) sum[r][k] += __shfl_xor_sync(0xffffffffu, sum[r][k], h);
    if (share) return;
    float *out = (DOWN ? a.out : a.mid) + ((size_t)tile * BULK_TILE + team * KW) * (OUTS * NABI_ROWS) + o * NABI_ROWS + 8 * band + first;
#pragma unroll
    for (int k = 0; k < KW; k++)
        if (team * KW + k < what.count)
#pragma unroll
            for (int r = 0; r < ROWS; r++) out[(size_t)k * (OUTS * NABI_ROWS) + r] = sum[r][k];
}
/* SwiGLU and codes: a block per entry, a warp per 128 channels. */
__global__ void bulk_glu_kernel(bulk_moe a) {
    const int entry = blockIdx.x, tile = entry / BULK_TILE, g = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (tile >= *a.tiles || entry % BULK_TILE >= a.tile[tile].count) return;
    const float *gate = a.mid + (size_t)entry * 2 * F_INTER + g * 128 + lane;
    float z[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float s = gate[32 * j];
        z[j] = gate[F_INTER + 32 * j] * (s / (1.0f + expf(-s)));
    }
    bulk_round(z, lane, a.share[entry], bulk_code(a.down_codes, F_DOWN_GROUPS, entry, g), nullptr, nullptr);
}
/* The nine outputs of a token. */
__global__ void bulk_join_kernel(bulk_moe a) {
    const int t = blockIdx.x;
    const float4 *from[F_SLOTS];
#pragma unroll
    for (int s = 0; s < F_SLOTS; s++) from[s] = (const float4 *)(a.out + (size_t)a.place[(size_t)t * 16 + s] * F_HIDDEN);
#pragma unroll
    for (int i = threadIdx.x; i < F_HIDDEN / 4; i += BLOCK) {
        float4 y = {0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < F_SLOTS; s++) { const float4 v = from[s][i]; y.x += v.x, y.y += v.y, y.z += v.z, y.w += v.w; }
        ((float4 *)(a.y + (size_t)t * F_HIDDEN))[i] = y;
    }
}

/* ---- sparse attention ------------------------------------------------------------------------------------------ */

/* The score part of qsa_index() with sums as in sum_scores(): 31 shuffles for the 32 products of four heads and eight keys
 * instead of 160. The same scores. `blocks` blocks share the keys, for K tokens each. */
enum { BULK_KEYS = 32 / I_HEADS };
template <int N> __device__ __forceinline__ float bulk_products(const float q[I_HEADS][4], const float k[BULK_KEYS][4], int i) { /* see sum_scores() */
    if constexpr (N == 1) {
        const float *a = q[i / BULK_KEYS], *b = k[i % BULK_KEYS];
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    } else {
        const float a = bulk_products<N / 2>(q, k, i), b = bulk_products<N / 2>(q, k, i + N / 2);
        return a + __shfl_xor_sync(0xffffffffu, b, N / 2);
    }
}
template <int K> __global__ void bulk_score_kernel(qsa_args a, int blocks) {
    enum { ROWS = BULK_KEYS, SET = I_HEADS };
    __shared__ uint32_t hist[K][I_BINS], sums[BLOCK];
    const int lane = threadIdx.x & 31, me = threadIdx.x, own = lane / ROWS, row = lane % ROWS, b = blockIdx.x % blocks, first = blockIdx.x / blocks * K;
    a.seen += first, a.iq += (size_t)first * I_HEADS * I_DIM, a.scores += (size_t)first * a.score_stride;
    a.hist += first * I_BINS, a.flags += first;
#pragma unroll
    for (int t = 0; t < K; t++)
        for (int i = me; i < I_BINS; i += BLOCK) hist[t][i] = 0;
    __syncthreads();
    float q[K][SET][4];
#pragma unroll
    for (int t = 0; t < K; t++)
#pragma unroll
        for (int h = 0; h < SET; h++) {
            const float4 v = ((const float4 *)(a.iq + (t * I_HEADS + (h ^ own)) * I_DIM))[lane];
            q[t][h][0] = v.x, q[t][h][1] = v.y, q[t][h][2] = v.z, q[t][h][3] = v.w;
        }
    const int most = complete_groups(a, K - 1), warps = blocks * (BLOCK / 32), w = b * (BLOCK / 32) + (me >> 5), chunks = (most + ROWS - 1) / ROWS;
    for (int c = (int)((int64_t)chunks * w / warps), end = (int)((int64_t)chunks * (w + 1) / warps); c < end; c++) {
        const uint8_t *block = a.pool + (size_t)(c * ROWS / PAGE) * KV_Q8_BLOCK;
        float k[ROWS][4];
        uint2 raw[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) raw[r] = kv_load<NABI_CUDA_KV_Q8>(block, c * ROWS % PAGE + (r ^ row), lane);
#pragma unroll
        for (int r = 0; r < ROWS; r++) kv_unpack_fast<NABI_CUDA_KV_Q8>(raw[r], k[r]);
        const int g = c * ROWS + row;
#pragma unroll
        for (int t = 0; t < K; t++) {
            const float v = fmaxf(bulk_products<32>(q[t], k, 0), 0.0f);
            const float v1 = __shfl_xor_sync(0xffffffffu, v, 8), v2 = __shfl_xor_sync(0xffffffffu, v, 16), v3 = __shfl_xor_sync(0xffffffffu, v, 24);
            if (own == 0 && g < complete_groups(a, t)) {
                const float s = ((v + v1) + v2) + v3;
                a.scores[(size_t)t * a.score_stride + g] = s;
                atomicAdd(&hist[t][__float_as_uint(s) >> 21], 1u);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < K; t++)
        for (int i = me; i < I_BINS; i += BLOCK)
            if (hist[t][i]) atomicAdd(&a.hist[t * I_BINS + i], hist[t][i]);
    if (!last_block(&a.flags[0].scored, blocks)) return;
    for (int t = 0; t < K; t++) {
        for (int i = me; i < I_BINS; i += BLOCK) hist[0][i] = a.hist[t * I_BINS + i], a.hist[t * I_BINS + i] = 0;
        __syncthreads();
        int need = I_BUDGET;
        const int bin = cut_bin(hist[0], sums, &need);
        if (me == 0) a.flags[t].bin = bin, a.flags[t].need = need;
        __syncthreads();
    }
}

/* sparse_put_kernel of the runner without its limit of 32 tokens. That comes from the ring of raw index keys, which here is
 * written by another launch, after the pooled keys have read it, and only for the last tokens. */
struct bulk_put_args { q4_norm_args q, key, iq; q4_index_args index; const float *value; q4_pro_cache cache; };
template <int QUANT> __global__ void bulk_put_kernel(bulk_put_args a) {
    const int k = a.index.k;
    int b = blockIdx.x;
    if (b < 16 * k) return q4_norm_block(a.q, b);
    if ((b -= 16 * k) < 2 * k) return q4_pro_put_block<QUANT>(a.cache, a.key, a.value, b);
    if ((b -= 2 * k) < 4 * k) return q4_norm_block(a.iq, b);
    q4_pool_q8_block(a.index, a.cache.pool, b - 4 * k);
}
__global__ void bulk_ring_kernel(q4_index_args a, int first) { q4_ring_put(a, first + blockIdx.x); }

/* Attention of a token with one key head, its output gate and the codes for o_proj. Eight warps share the groups; what
 * qsa_gather() passes through memory stays in shared memory. */
struct bulk_attend_args {
    const float *y;    /* [k][16][2][256]: query (unused here) and gate */
    const float *q;    /* [k][16][256] */
    const float *mean, *turn;
    const int32_t *pick; /* [k][512] */
    kv_cache kv;
    act *codes;
    uint16_t *half, *rest; /* [k][4096] */
    int32_t seen, first; /* tokens before the chunk; the first token of this launch */
};
template <int N> __device__ __forceinline__ float bulk_sum(const float q[A_SHARE][8], const float k[I_RATIO][8], const float ca[A_SHARE],
                                                           const float cb[A_SHARE], const float cosine[I_RATIO], const float sine[I_RATIO], int i) {
    if constexpr (N == 1) { /* see sum_scores() */
        const int s = i / I_RATIO, r = i % I_RATIO;
        float v = __fmaf_rn(cb[s], sine[r], ca[s] * cosine[r]);
#pragma unroll
        for (int c = 0; c < 8; c++) v = __fmaf_rn(q[s][c], k[r][c], v);
        return v;
    } else {
        const float a = bulk_sum<N / 2>(q, k, ca, cb, cosine, sine, i), b = bulk_sum<N / 2>(q, k, ca, cb, cosine, sine, i + N / 2);
        return a + __shfl_xor_sync(0xffffffffu, b, N / 2);
    }
}
template <int QUANT> __global__ void __launch_bounds__(256) bulk_attend_kernel(bulk_attend_args a) {
    enum { WARPS = 8, ROWS = I_RATIO };
    static_assert(A_SHARE * ROWS == 32, "a lane per score");
    __shared__ float4 weight[WARPS][ROWS + 1][A_SHARE / 4]; /* and the factor of what came before */
    __shared__ float4 mine[WARPS][A_DIM / 4];
    __shared__ float2 stat[WARPS][A_SHARE];
    __shared__ float result[A_SHARE][A_DIM];
    const int me = threadIdx.x, lane = me & 31, warp = me >> 5, own = lane / ROWS, row = lane % ROWS;
    const int t = a.first + blockIdx.x / A_KV, kv_head = blockIdx.x % A_KV, seen = a.seen + t + 1, groups = seen / I_RATIO;
    const int picks = min(groups, (int)I_BUDGET), chunks = picks + (seen % I_RATIO != 0);
    const float *m = a.mean + kv_head * A_DIM;
    float q[A_SHARE][8], acc[A_SHARE][8], ca[A_SHARE], cb[A_SHARE], top = -INFINITY, total = 0;
#pragma unroll
    for (int s = 0; s < A_SHARE; s++) { /* slot s has head s ^ own */
        const float *from = a.q + ((size_t)t * A_HEADS + kv_head * A_SHARE + (s ^ own)) * A_DIM;
        const float4 lo = ((const float4 *)from)[lane], hi = ((const float4 *)from)[lane + 32];
        q[s][0] = lo.x, q[s][1] = lo.y, q[s][2] = lo.z, q[s][3] = lo.w, q[s][4] = hi.x, q[s][5] = hi.y, q[s][6] = hi.z, q[s][7] = hi.w;
        const float x = from[lane], y = from[lane + A_TURN], mx = m[lane], my = m[lane + A_TURN];
        ca[s] = x * mx + y * my, cb[s] = y * mx - x * my;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[s][i] = 0;
    }
    for (int c = chunks * warp / WARPS, end = chunks * (warp + 1) / WARPS; c < end; c++) {
        const int g = c == picks ? groups : groups <= I_BUDGET ? c : a.pick[(size_t)t * I_BUDGET + c], used = c < picks ? (int)ROWS : seen % ROWS;
        const int page = g / (PAGE / ROWS), r0 = g % (PAGE / ROWS) * ROWS;
        const uint8_t *keys = kv_row_block<QUANT>(a.kv, page, 0, 0, 2 * kv_head), *values = kv_row_block<QUANT>(a.kv, page, 0, 1, 2 * kv_head);
        const float *turn = a.turn + (size_t)g * ROWS * 2 * A_TURN + lane;
        uint2 kb[ROWS][2], vb[ROWS][2];
        float k[ROWS][8], cosine[ROWS], sine[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                kb[r][h] = kv_load<QUANT>(keys + h * kv_block(QUANT), r0 + (r ^ row), lane);
                vb[r][h] = kv_load<QUANT>(values + h * kv_block(QUANT), r0 + r, lane);
            }
            cosine[r] = turn[(r ^ row) * 2 * A_TURN], sine[r] = turn[(r ^ row) * 2 * A_TURN + A_TURN];
        }
#pragma unroll
        for (int r = 0; r < ROWS; r++) kv_unpack_fast<QUANT>(kb[r][0], k[r]), kv_unpack_fast<QUANT>(kb[r][1], k[r] + 4);
        float score = bulk_sum<32>(q, k, ca, cb, cosine, sine, 0) * 0.0625f; /* 1 / sqrt(256) */
        if (row >= used) score = -INFINITY;
        float high = fmaxf(score, __shfl_xor_sync(0xffffffffu, score, 1));
        high = fmaxf(top, fmaxf(high, __shfl_xor_sync(0xffffffffu, high, 2)));
        if (row == 0) ((float *)weight[warp][ROWS])[own] = expf(top - high);
        ((float *)weight[warp][row])[own] = expf(score - high);
        top = high;
        __syncwarp();
        float w[ROWS + 1][A_SHARE];
#pragma unroll
        for (int r = 0; r <= ROWS; r++)
#pragma unroll
            for (int s = 0; s < A_SHARE; s += 4) {
                const float4 f = weight[warp][r][s / 4];
                w[r][s] = f.x, w[r][s + 1] = f.y, w[r][s + 2] = f.z, w[r][s + 3] = f.w;
            }
        const float *one = (const float *)weight[warp];
        total = total * one[ROWS * A_SHARE + own] + ((one[own] + one[A_SHARE + own]) + (one[2 * A_SHARE + own] + one[3 * A_SHARE + own]));
        __syncwarp(); /* before the next weights */
#pragma unroll
        for (int s = 0; s < A_SHARE; s++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[s][i] *= w[ROWS][s];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            if (r >= used) break;
            float x[8];
            kv_unpack_fast<QUANT>(vb[r][0], x), kv_unpack_fast<QUANT>(vb[r][1], x + 4);
#pragma unroll
            for (int s = 0; s < A_SHARE; s++)
#pragma unroll
                for (int i = 0; i < 8; i++) acc[s][i] = __fmaf_rn(w[r][s], x[i], acc[s][i]);
        }
    }
    if (row == 0) stat[warp][own] = make_float2(top, total);
    __syncthreads();
#pragma unroll /* an index known only at run time would put acc in memory */
    for (int s = 0; s < A_SHARE; s++) { /* the warps join their shares, a head at a time */
        float high = -INFINITY, sum = 0;
#pragma unroll
        for (int w = 0; w < WARPS; w++) high = fmaxf(high, stat[w][s].x);
#pragma unroll
        for (int w = 0; w < WARPS; w++) sum += stat[w][s].y > 0 ? expf(stat[w][s].x - high) * stat[w][s].y : 0.0f;
        const float f = stat[warp][s].y > 0 ? expf(stat[warp][s].x - high) : 0.0f; /* an empty share has no largest score */
        mine[warp][lane] = make_float4(acc[s][0] * f, acc[s][1] * f, acc[s][2] * f, acc[s][3] * f);
        mine[warp][lane + 32] = make_float4(acc[s][4] * f, acc[s][5] * f, acc[s][6] * f, acc[s][7] * f);
        __syncthreads();
        float x = 0;
#pragma unroll
        for (int w = 0; w < WARPS; w++) x += ((const float *)mine[w])[me];
        const float gate = a.y[(((size_t)t * A_HEADS + kv_head * A_SHARE + s) * 2 + 1) * A_DIM + me];
        result[s][me] = x / sum / (1.0f + expf(-gate));
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int g = 2 * warp + i, at = (kv_head * A_SHARE * 2 + g) * 128;
        float z[4];
#pragma unroll
        for (int j = 0; j < 4; j++) z[j] = result[g / 2][g % 2 * 128 + 32 * j + lane];
        bulk_round(z, lane, 1, a.codes ? bulk_code(a.codes, 2 * A_HEADS, t, at / 128) : nullptr, a.half ? a.half + (size_t)t * (A_HEADS * A_DIM) + at : nullptr,
                   a.rest ? a.rest + (size_t)t * (A_HEADS * A_DIM) + at : nullptr);
    }
}

/* ---- the chunk ---------------------------------------------------------------------------------------------------- */

#define BULK_CHECK(x) bulk_check((int)(x), #x, __LINE__)
inline void bulk_check(int status, const char *what, int line) {
    if (status) fprintf(stderr, "error: prefill: %s gave %d (line %d)\n", what, status, line), exit(2);
}

/* Buffers and steps of a chunk. MIXER and LAYER are those of the runner. */
struct bulk_prefill {
    cudaStream_t s = 0;
    cublasHandle_t blas = nullptr;
    int most = 0, stride = 0;   /* tokens of a chunk; scores of a token */
    bool tensor = true;         /* dense projections by cublasGemmEx; otherwise by gemv3_wide_kernel, 32 tokens at a time */
    bool rests = false;         /* products by cublasGemmEx also with the rests of inputs, dense ones with those of weights */
    size_t bytes = 0;
    float *X, *D, *e, *low, *w, *x, *o, *raw, *small, *big, *gates, *g, *iq, *scores, *wide32, *v;
    uint16_t *n, *z, *half, *wide16, *n_rest = nullptr, *z_rest = nullptr, *half_rest = nullptr, *wide_rest = nullptr; /* see bulk_rest() */
    act *codes;
    int32_t *pick;
    qsa_args index = {};
    bulk_moe moe = {};

    template <class T> T *take(size_t count) {
        void *p;
        BULK_CHECK(cudaMalloc(&p, count * sizeof(T)));
        BULK_CHECK(cudaMemsetAsync(p, 0, count * sizeof(T), s));
        bytes += count * sizeof(T);
        return (T *)p;
    }
    void start(cudaStream_t stream, int tokens, int max_seq) {
        s = stream, most = tokens, stride = max_seq / Q4_GROUP + 1;
        BULK_CHECK(cublasCreate(&blas));
        BULK_CHECK(cublasSetStream(blas, s));
        const size_t k = most, tiles = bulk_tiles(most), entries = tiles * BULK_TILE;
        X = take<float>(k * Q4_WIDE), D = take<float>(k * Q4_WIDE), e = take<float>((k + 1) * 2048), low = take<float>(k * BULK_LOW), w = take<float>(k * 4);
        x = take<float>(k * 2048), o = take<float>(k * 2048), raw = take<float>(k * 12288), small = take<float>(k * 640), big = take<float>(k * Q4_LINEAR_WIDE);
        gates = take<float>(k * 64), g = take<float>(k * 4096), iq = take<float>(k * 512);
        n = take<uint16_t>(k * Q4_WIDE), z = take<uint16_t>(k * Q4_RANK), v = take<float>(k * Q4_WIDE), half = take<uint16_t>(k * 4096);
        if (rests) n_rest = take<uint16_t>(k * Q4_WIDE), z_rest = take<uint16_t>(k * Q4_RANK), half_rest = take<uint16_t>(k * 4096);
        if (rests && tensor) wide_rest = take<uint16_t>((size_t)8192 * 2048);
        wide16 = take<uint16_t>((size_t)8192 * 2048), wide32 = take<float>(640 * 2048);
        codes = take<act>(k * 32), pick = take<int32_t>(k * Q4_BUDGET);
        index.scores = take<float>((size_t)BULK_SPAN * stride), index.cand = take<int32_t>((size_t)BULK_SPAN * stride);
        index.hist = take<uint32_t>(BULK_SPAN * I_BINS), index.flags = take<qsa_flags>(BULK_SPAN), index.score_stride = stride;
        moe.logits = take<float>(k * F_LOGITS_STRIDE), moe.weight = take<float>(k * 16), moe.expert = take<int32_t>(k * 16), moe.place = take<int32_t>(k * 16);
        moe.count = take<int32_t>(F_ROWS), moe.base = take<int32_t>(F_ROWS), moe.tiles = take<int32_t>(1), moe.tile = take<bulk_tile>(tiles);
        moe.share = take<float>(entries), moe.up_codes = take<act>(entries * F_UP_GROUPS), moe.mid = take<float>(entries * 2 * F_INTER);
        moe.down_codes = take<act>(entries * F_DOWN_GROUPS), moe.out = take<float>(entries * F_HIDDEN), moe.y = o;
        /* cuBLAS loads its code at the first product of a kind, a third of a second in all: not while somebody waits for a prompt */
        for (int rows : {8192, 4096, 2048, 512}) if (tensor) gemm(wide16, CUDA_R_16F, rows, rows == 2048 ? 4096 : 2048, half, 1, raw, CUDA_R_32F, most);
        gemm(wide16, CUDA_R_16F, 2048, 2048, half, 1, raw, CUDA_R_32F, most);
        gemm(wide16, CUDA_R_16F, BULK_LOW, Q4_WIDE, n, 1, low, CUDA_R_32F, most), gemm(wide16, CUDA_R_16F, Q4_WIDE, Q4_RANK, z, 1, v, CUDA_R_32F, most);
        for (int rows : {640, (int)F_ROWS, 64}) gemm(wide32, CUDA_R_32F, rows, 2048, x, 1, raw, CUDA_R_32F, most);
    }

    /* y [k][rows] = x [k][cols] times the transpose of w [rows][cols], all row by row */
    void gemm(const void *w, cudaDataType type, int rows, int cols, const void *x, float alpha, void *y, cudaDataType to, int k, int step = 0, bool add = false) {
        const float beta = add ? 1.0f : 0.0f;
        BULK_CHECK(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, k, cols, &alpha, w, type, cols, x, type, cols, &beta, y, to, step ? step : rows,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    /* The same with an input `up` times as large, in two parts if `rest` is not null. BF16 weights are exact in binary16. */
    void gemm2(const uint16_t *w, int rows, int cols, const uint16_t *x, const uint16_t *rest, float up, float *y, int k) {
        gemm(w, CUDA_R_16F, rows, cols, x, 1.0f / up, y, CUDA_R_32F, k);
        if (rest) gemm(w, CUDA_R_16F, rows, cols, rest, 1.0f / (up * BULK_REST), y, CUDA_R_32F, k, 0, true);
    }
    void narrow(const float *in, uint16_t *out, uint16_t *rest, size_t count) { bulk_narrow_kernel<<<(int)((count + 4095) / 4096), 256, 0, s>>>(in, out, rest, count); }
    void to_half(const uint16_t *m, size_t count, uint16_t *to) { bulk_convert_kernel<true><<<(int)((count + 4095) / 4096), 256, 0, s>>>(m, to, count); }
    void to_float(const uint16_t *m, size_t count, float *to) { bulk_convert_kernel<false><<<(int)((count + 4095) / 4096), 256, 0, s>>>(m, to, count); }

    /* One matrix of panels with the codes, or their binary16 values, of the last mixture or output. */
    void dense(const panel3<2> *p, int rows, int cols, int k, float *y) {
        const int groups = cols / NABI_COLS, outs = rows / NABI_ROWS;
        if (tensor) {
            bulk_expand_kernel<<<groups * outs, 128, 0, s>>>(p, groups, outs, wide16, wide_rest);
            gemm2(wide16, rows, cols, half, half_rest, BULK_UP, y, k);
            if (wide_rest) gemm(wide_rest, CUDA_R_16F, rows, cols, half, 1.0f / ((float)BULK_UP * BULK_REST), y, CUDA_R_32F, k, 0, true);
            return;
        }
        job j = {};
        j.m[0].panels = (const nabi_panel *)p, j.m[0].outs = j.outs = outs, j.mats = 1, j.groups = groups;
        for (int t = 0; t < k; t += WIDE)
            gemv3_wide_kernel<2, WIDE, 8, 2, 1><<<outs, 256, 0, s>>>(j, codes + (size_t)t * groups, y + (size_t)t * rows, 0x10101010u);
    }

    /* Adds what the streams are owed; x and its codes or binary16 values for the next block. */
    template <class MIXER> void flow(const MIXER &m, float *streams, int k, const float *debt, int owed, bool want_codes, bool want_half) {
        bulk_norm_kernel<<<k * Q4_STREAMS, 128, 0, s>>>(bulk_norm_args{streams, debt, w, m.norm, n, n_rest, owed});
        to_half(m.down, (size_t)Q4_RANK * Q4_WIDE, wide16), to_half(m.inject, (size_t)Q4_STREAMS * Q4_WIDE, wide16 + (size_t)Q4_RANK * Q4_WIDE);
        gemm2(wide16, BULK_LOW, Q4_WIDE, n, n_rest, 1, low, k);
        bulk_low_kernel<<<k, 128, 0, s>>>(low, z, z_rest, w);
        to_half(m.up, (size_t)Q4_RANK * Q4_WIDE, wide16);
        gemm2(wide16, Q4_WIDE, Q4_RANK, z, z_rest, 1, v, k);
        bulk_mix_kernel<<<k * 4, 128, 0, s>>>(bulk_mix_args{v, n, n_rest, x, want_codes ? codes : nullptr, want_half ? half : nullptr, want_half ? half_rest : nullptr});
    }

    /* DeltaNet: x and its codes -> o. `from`: where the history starts. */
    template <class LAYER> void linear(const LAYER &l, int k, int from) {
        to_float(l.a, 32 * 2048, wide32), to_float(l.b, 32 * 2048, wide32 + 32 * 2048);
        gemm(wide32, CUDA_R_32F, 64, 2048, x, 1, small, CUDA_R_32F, k);
        float *gate = raw + (size_t)most * Q4_LINEAR_WIDE;
        dense(l.in[0], 8192, 2048, k, raw), dense(l.in[1], 4096, 2048, k, gate);
        const bulk_gdn_args a = {raw, l.past, l.conv, small, l.rate, l.bias, big, gates, l.state, g, k, from};
        bulk_gdn_in_kernel<<<k * 16, 128, 0, s>>>(a);
        bulk_keep_kernel<<<Q4_LINEAR_WIDE / 256, 256, 0, s>>>(l.past, raw, k, from, Q4_KERNEL - 1, (int)Q4_LINEAR_WIDE);
        bulk_gdn_step_kernel<<<Q4_VALUE_HEADS * 4, 128, 0, s>>>(a);
        q4_gdn_args b = {};
        b.y = g, b.z = gate, b.weight = l.norm, b.k = k, b.eps = 1e-6f;
        bulk_gdn_out_kernel<<<k * 8, 128, 0, s>>>(b, tensor ? nullptr : codes, tensor ? half : nullptr, tensor ? half_rest : nullptr);
        dense(l.out, 2048, 4096, k, o);
    }

    /* The best 512 groups of k tokens from position p on, which are tokens first .. of the chunk. */
    void select(const q4_pro_cache &cache, const float *rope, int p, int first, int k) {
        for (int t = 0, now; t < k; t += now) {
            now = k - t >= 4 ? std::min<int>((k - t) / 4 * 4, BULK_SPAN) : 1;
            qsa_args a = index;
            a.pool = cache.pool, a.turn = rope, a.seen = p + t, a.k = now;
            a.iq = iq + (size_t)(first + t) * 512, a.pick = pick + (size_t)(first + t) * Q4_BUDGET;
            const int groups = (p + t + now) / Q4_GROUP, blocks = std::max(1, std::min(64, groups / 256)), collect = std::max(1, std::min(16, groups / 4096));
            if (now >= 4) {
                bulk_score_kernel<4><<<now / 4 * blocks, BLOCK, 0, s>>>(a, blocks);
                q4_index_q8_kernel<4, QSA_COLLECT><<<now * collect, BLOCK, 0, s>>>(a);
            } else {
                bulk_score_kernel<1><<<blocks, BLOCK, 0, s>>>(a, blocks);
                q4_index_q8_kernel<1, QSA_COLLECT><<<collect, BLOCK, 0, s>>>(a);
            }
        }
    }
    /* Sparse attention of tokens p .. p + k - 1: x and its codes -> o. */
    template <class LAYER> void sparse(const LAYER &l, int k, int p, const float *rope) {
        if (l.cache.kv.quant == NABI_CUDA_KV_Q8) sparse<NABI_CUDA_KV_Q8>(l, k, p, rope);
        else sparse<NABI_CUDA_KV_Q4>(l, k, p, rope);
    }
    template <int QUANT, class LAYER> void sparse(const LAYER &l, int k, int p, const float *rope) {
        to_float(l.index, 640 * 2048, wide32);
        gemm(wide32, CUDA_R_32F, 640, 2048, x, 1, small, CUDA_R_32F, k);
        float *rk = raw + (size_t)most * 8192, *rv = rk + (size_t)most * 512;
        dense(l.in[0], 8192, 2048, k, raw), dense(l.in[1], 512, 2048, k, rk), dense(l.in[2], 512, 2048, k, rv);
        /* The first 16 tokens attend to keys without a mean; then it is known and they are stored again. */
        for (int from = 0, now; from < k; from += now) {
            const int at = p + from;
            now = at < Q4_CALIB ? std::min(k - from, Q4_CALIB - at) : k - from;
            if (at == Q4_CALIB) q4_pro_fit_kernel<QUANT><<<A_KV, 32, 0, s>>>(l.cache, rope);
            const float *qk = small + (size_t)from * Q4_INDEX_WIDE;
            const q4_index_args ix = {qk, nullptr, l.tail, nullptr, l.nik, rope, nullptr, nullptr, nullptr, at, now, 0, 1e-6f};
            const bulk_put_args put = {
                {raw + (size_t)from * 8192, l.nq, g + (size_t)from * 4096, rope, now, 16, 256, 1, 8192, 512, 4096, at, 1e-6f},
                {rk + (size_t)from * 512, l.nk, nullptr, rope, now, 2, 256, 1, 512, 256, 512, at, 1e-6f},
                {qk, l.niq, iq + (size_t)from * 512, rope, now, 4, 128, 1, 640, 128, 512, at, 1e-6f},
                ix, rv + (size_t)from * 512, l.cache};
            bulk_put_kernel<QUANT><<<now * 22 + (at + now) / Q4_GROUP - at / Q4_GROUP, 128, 0, s>>>(put);
            const int last = std::min<int>(now, Q4_RING / 2);
            bulk_ring_kernel<<<last, 128, 0, s>>>(ix, now - last);
            if ((at + now) / Q4_GROUP > Q4_BUDGET) select(l.cache, rope, at, from, now);
            bulk_attend_kernel<QUANT><<<now * A_KV, 256, 0, s>>>(bulk_attend_args{raw, g, l.cache.mean, rope, pick, l.cache.kv, tensor ? nullptr : codes, tensor ? half : nullptr, tensor ? half_rest : nullptr, p, from});
        }
        dense(l.out, 2048, 4096, k, o);
    }

    /* The n-gram layer: x has the rows of the table. Weights as in the runner; X is complete. */
    struct gram_weights { const uint16_t *key, *value; const float *nk, *nq, *nc, *conv; float *past; };
    void gram(const gram_weights &m, int k, int from) {
        float *key = moe.out, *other = key + (size_t)k * Q4_WIDE; /* idle here, and large enough */
        auto norm = [&](const float *in, const float *weight, float *y) { q4_norm({in, weight, y, nullptr, k, 4, 2048, 4, Q4_WIDE, 2048, Q4_WIDE, 0, 1e-6f}, s); };
        narrow(x, half, half_rest, (size_t)k * 2048);
        to_half(m.key, (size_t)Q4_WIDE * 2048, wide16);
        gemm2(wide16, Q4_WIDE, 2048, half, half_rest, BULK_UP, other, k);
        norm(other, m.nk, key), norm(X, m.nq, other);
        to_half(m.value, 2048 * 2048, wide16);
        gemm2(wide16, 2048, 2048, half, half_rest, BULK_UP, o, k);
        q4_ple_gate({key, other, o, big, k}, s);
        norm(big, m.nc, other);
        bulk_ple_conv_kernel<<<k * (Q4_WIDE / 256), 256, 0, s>>>(bulk_conv_args{other, m.past, m.conv, big, X, k, from, (int)Q4_WIDE, 3});
        bulk_keep_kernel<<<Q4_WIDE / 256, 256, 0, s>>>(m.past, other, k, from, 9, (int)Q4_WIDE);
    }

    template <class LAYER> void experts(const LAYER &l, int k) { /* x and its codes -> o */
        bulk_moe a = moe;
        a.bank = l.bank, a.refs = l.refs, a.in = codes, a.k = k;
        const int tiles = bulk_tiles(k);
        BULK_CHECK(cudaMemsetAsync(a.count, 0, F_ROWS * sizeof(int32_t), s));
        to_float(l.router, (size_t)F_ROWS * F_HIDDEN, wide32);
        gemm(wide32, CUDA_R_32F, F_ROWS, F_HIDDEN, x, 1, (float *)a.logits, CUDA_R_32F, k, F_LOGITS_STRIDE);
        bulk_rank_kernel<<<k, BLOCK, 0, s>>>(a);
        bulk_plan_kernel<<<1, BULK_PLAN_THREADS, 0, s>>>(a);
        bulk_gather_kernel<<<k * F_SLOTS, BLOCK, 0, s>>>(a);
        bulk_expert_kernel<false><<<tiles * (F_UP_OUTS / 2), 256, 0, s>>>(a, 0x10101010u);
        bulk_glu_kernel<<<tiles * BULK_TILE, BLOCK, 0, s>>>(a);
        bulk_expert_kernel<true><<<tiles * (F_DOWN_OUTS / 2), 256, 0, s>>>(a, 0x10101010u);
        bulk_join_kernel<<<k, BLOCK, 0, s>>>(a);
    }
};

} /* namespace */

#endif
