/*
 * nabi_qwen4_ops.cuh - the operations Qwen4-35B-A3B adds to Qwen3-MoE.
 *
 *     Gated DeltaNet       q4_conv, q4_gdn_prep, q4_gdn_scan, q4_gdn_out
 *     hyper-connections    q4_norm, q4_mv, q4_hc_mix, q4_inject
 *     sparse attention     q4_norm, q4_mv, q4_index_key, q4_index_score, q4_index_select, q4_attn
 *     n-gram embedding     q4_ple_lookup, q4_mv, q4_norm, q4_ple_gate, q4_conv
 *     MTP draft head       q4_norm, q4_mv, q4_inject, the two groups above, q4_argmax
 *
 * Every result has the bits of the PyTorch reference in tests/test_nabi_qwen4_ops.py, on any card and in any batch:
 *   - products and sums round separately. The _rn intrinsics are never fused, whatever -fmad says. -ftz must be off;
 *   - exp is a polynomial of such operations, since expf differs between libraries; sin and cos come from a table;
 *   - a sum over n has a fixed order: lane l adds the terms l, l + LANES, l + 2 LANES, ... to zero, one by one,
 *     then neighbouring lanes are added pairwise. LANES is 128 unless stated otherwise.
 *
 * All activations and states are FP32. Matrices of q4_mv and q4_hc_mix are BF16. A pass has k tokens of one sequence;
 * `pos` is the position of the first. The large projections (in_proj, q, k, v, o, out_proj) belong to the engine.
 */
#ifndef NABI_QWEN4_OPS_CUH
#define NABI_QWEN4_OPS_CUH

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

enum {
    Q4_HIDDEN = 2048, Q4_STREAMS = 4, Q4_WIDE = Q4_HIDDEN * Q4_STREAMS, Q4_RANK = 256,
    Q4_KEY_HEADS = 16, Q4_VALUE_HEADS = 32, Q4_LINEAR_DIM = 128, Q4_KERNEL = 4,
    Q4_LINEAR_WIDE = (2 * Q4_KEY_HEADS + Q4_VALUE_HEADS) * Q4_LINEAR_DIM, /* q, k, v */
    Q4_HEADS = 16, Q4_KV_HEADS = 2, Q4_HEAD_DIM = 256, Q4_ROPE_DIM = 64,
    Q4_INDEX_HEADS = 4, Q4_INDEX_DIM = 128, Q4_GROUP = 4, Q4_BUDGET = 2048 / Q4_GROUP, /* groups */
    Q4_GRAM_HEADS = 16, Q4_GRAM_DIM = 128, Q4_GRAMS = 3, Q4_GRAM_INT4_BYTES = 2 + Q4_GRAM_DIM / 2
};

/* ---- arithmetic ------------------------------------------------------------------------ */

__device__ __forceinline__ float q4_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float q4_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float q4_mul_add(float a, float b, float c) { return __fadd_rn(__fmul_rn(a, b), c); }
__device__ __forceinline__ float q4_bf16(uint32_t x) { return __int_as_float((int)(x << 16)); }

/* Cephes expf without fused operations. Zero below -87, clamped above 88. */
__device__ __forceinline__ float q4_exp(float x) {
    const float c = x < 88.0f ? x : 88.0f, n = rintf(q4_mul(c, 1.44269504088896341f));
    const float r = q4_add(q4_add(c, -q4_mul(n, 0.693359375f)), -q4_mul(n, -2.12194440e-4f));
    float y = 1.9875691500e-4f;
    y = q4_mul_add(y, r, 1.3981999507e-3f);
    y = q4_mul_add(y, r, 8.3334519073e-3f);
    y = q4_mul_add(y, r, 4.1665795894e-2f);
    y = q4_mul_add(y, r, 1.6666665459e-1f);
    y = q4_mul_add(y, r, 5.0000001201e-1f);
    y = q4_add(q4_add(q4_mul(q4_mul(y, r), r), r), 1.0f);
    return x > -87.0f ? q4_mul(y, __int_as_float(((int)n + 127) << 23)) : 0.0f;
}
__device__ __forceinline__ float q4_sigmoid(float x) { return __fdiv_rn(1.0f, q4_add(1.0f, q4_exp(-x))); }
__device__ __forceinline__ float q4_silu(float x) { return __fdiv_rn(x, q4_add(1.0f, q4_exp(-x))); }

/* log(1 + exp(x)) = max(x, 0) + 2 atanh(t / (2 + t)), t = exp(-|x|) */
__device__ __forceinline__ float q4_softplus(float x) {
    const float t = q4_exp(-fabsf(x)), s = __fdiv_rn(t, q4_add(2.0f, t)), z = q4_mul(s, s);
    float y = 1.0f / 13;
    y = q4_mul_add(y, z, 1.0f / 11);
    y = q4_mul_add(y, z, 1.0f / 9);
    y = q4_mul_add(y, z, 1.0f / 7);
    y = q4_mul_add(y, z, 1.0f / 5);
    y = q4_mul_add(y, z, 1.0f / 3);
    y = q4_mul_add(y, z, 1.0f);
    return q4_add(x > 0 ? x : 0.0f, q4_mul(q4_mul(2.0f, s), y));
}
__device__ __forceinline__ float q4_inv_sqrt(float x) { return __fdiv_rn(1.0f, __fsqrt_rn(x)); }

/* Pairwise sum of the 32 lanes; all of them get it. */
__device__ __forceinline__ float q4_warp_sum(float x) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) x = q4_add(x, __shfl_xor_sync(0xffffffffu, x, h));
    return x;
}
/* Pairwise sum of 128 threads. One use of `part` per kernel. */
__device__ __forceinline__ float q4_block_sum(float x, float *part) {
    x = q4_warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    return q4_add(q4_add(part[0], part[1]), q4_add(part[2], part[3]));
}

/* Element i of a rotated head. `row` has cosines, then sines, of one position; `pair` is element i ^ half. */
__device__ __forceinline__ float q4_rotate(float x, float pair, int i, const float *row) {
    enum { HALF = Q4_ROPE_DIM / 2 };
    const float c = row[i & (HALF - 1)], s = row[HALF + (i & (HALF - 1))];
    return q4_add(q4_mul(x, c), q4_mul(i < HALF ? -pair : pair, s));
}

/* ---- shared by several operations -------------------------------------------------------- */

/* RMSNorm with a weight around zero, y = x / rms(x) * (1 + weight), and RoPE on the first Q4_ROPE_DIM elements if
 * there is a table. In place only without RoPE. */
struct q4_norm_args {
    const float *x;      /* [k][token_stride], heads head_stride apart */
    const float *weight; /* [weights][dim]; head h uses h % weights */
    float *y;            /* [k][y_stride], heads dim apart */
    const float *rope;   /* [positions][Q4_ROPE_DIM], or null */
    int32_t k, heads, dim, weights, token_stride, head_stride, y_stride, pos;
    float eps;
};

__device__ __forceinline__ void q4_norm_block(const q4_norm_args &a, int b) {
    __shared__ float part[4];
    const int t = b / a.heads, h = b % a.heads;
    const float *x = a.x + (size_t)t * a.token_stride + (size_t)h * a.head_stride;
    const float *w = a.weight + (size_t)(h % a.weights) * a.dim;
    float *y = a.y + (size_t)t * a.y_stride + (size_t)h * a.dim;
    float sq = 0;
    for (int i = threadIdx.x; i < a.dim; i += 128) sq = q4_mul_add(x[i], x[i], sq);
    sq = q4_block_sum(sq, part);
    const float inv = q4_inv_sqrt(q4_add(__fdiv_rn(sq, (float)a.dim), a.eps));
    for (int i = threadIdx.x; i < a.dim; i += 128) {
        float v = q4_mul(q4_mul(x[i], inv), q4_add(1.0f, w[i]));
        if (a.rope && i < Q4_ROPE_DIM) {
            const int j = i ^ (Q4_ROPE_DIM / 2);
            v = q4_rotate(v, q4_mul(q4_mul(x[j], inv), q4_add(1.0f, w[j])), i,
                          a.rope + (size_t)(a.pos + t) * Q4_ROPE_DIM);
        }
        y[i] = v;
    }
}
__global__ void q4_norm_kernel(q4_norm_args a) { q4_norm_block(a, blockIdx.x); }
static inline void q4_norm(const q4_norm_args &a, cudaStream_t stream = 0) { q4_norm_kernel<<<a.k * a.heads, 128, 0, stream>>>(a); }

/* y = post(W x) with a BF16 matrix. */
enum { Q4_PLAIN, Q4_SILU_4TH /* silu(y / 4) */, Q4_INJECT /* 2 sigmoid(y / 4) */ };
struct q4_mv_args {
    const uint16_t *w; /* [rows][cols], cols a multiple of 128 */
    const float *x;    /* [n][cols] */
    float *y;          /* [n][rows] */
    int32_t n, rows, cols, post;
};

/* One row times x, a warp. A thread has four of the 128 lanes, so a load is 8 bytes; the sums are those of 128 threads. */
__device__ __forceinline__ float q4_row(const uint16_t *__restrict__ row, const float *__restrict__ x, int cols) {
    const int lane = threadIdx.x & 31, groups = cols / 128;
    const uint2 *w = (const uint2 *)row + lane;
    const float4 *v = (const float4 *)x + lane;
    float a = 0, b = 0, c = 0, d = 0;
#pragma unroll 8 /* loads that are issued together */
    for (int g = 0; g < groups; g++) {
        const uint2 e = __ldg(w + 32 * g);
        const float4 f = __ldg(v + 32 * g);
        a = q4_mul_add(q4_bf16(e.x & 0xffffu), f.x, a), b = q4_mul_add(q4_bf16(e.x >> 16), f.y, b);
        c = q4_mul_add(q4_bf16(e.y & 0xffffu), f.z, c), d = q4_mul_add(q4_bf16(e.y >> 16), f.w, d);
    }
    return q4_warp_sum(q4_add(q4_add(a, b), q4_add(c, d)));
}
__device__ __forceinline__ float q4_post(float y, int post) {
    if (post == Q4_SILU_4TH) return q4_silu(q4_mul(y, 0.25f));
    if (post == Q4_INJECT) return q4_mul(2.0f, q4_sigmoid(q4_mul(y, 0.25f)));
    return y;
}

__global__ void q4_mv_kernel(q4_mv_args a) {
    enum { ROWS = 4 };
    const int blocks = (a.rows + ROWS - 1) / ROWS, t = blockIdx.x / blocks, r = blockIdx.x % blocks * ROWS + (threadIdx.x >> 5);
    if (r >= a.rows) return;
    const float y = q4_row(a.w + (size_t)r * a.cols, a.x + (size_t)t * a.cols, a.cols);
    if ((threadIdx.x & 31) == 0) a.y[(size_t)t * a.rows + r] = q4_post(y, a.post);
}
static inline void q4_mv(const q4_mv_args &a, cudaStream_t stream = 0) { q4_mv_kernel<<<a.n * ((a.rows + 3) / 4), 128, 0, stream>>>(a); }

/* Causal depthwise convolution over 4 tokens `dilation` apart, then SiLU. The 3 * dilation inputs before this pass
 * stand in front of x. With `add`, y += add + result, as the n-gram layer needs. */
struct q4_conv_args {
    const float *x;   /* [3 * dilation + k][channels] */
    const float *w;   /* [4][channels], oldest token first */
    const float *add; /* [k][channels], or null */
    float *y;         /* [k][channels] */
    int32_t k, channels, dilation;
};

__global__ void q4_conv_kernel(q4_conv_args a) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, c = i % a.channels, step = (size_t)a.dilation * a.channels;
    float v = q4_mul(a.w[c], a.x[i]);
#pragma unroll
    for (int j = 1; j < Q4_KERNEL; j++) v = q4_mul_add(a.w[(size_t)j * a.channels + c], a.x[i + j * step], v);
    v = q4_silu(v);
    a.y[i] = a.add ? q4_add(a.y[i], q4_add(a.add[i], v)) : v;
}
static inline void q4_conv(const q4_conv_args &a, cudaStream_t stream = 0) { q4_conv_kernel<<<a.k * (a.channels / 256), 256, 0, stream>>>(a); }

/* Keeps the last `rows` inputs of a convolution for the next pass, once `k` tokens are known to stay. */
__global__ void q4_conv_keep_kernel(float *x, int k, int rows, int channels) {
    float v[9];
    const size_t c = (size_t)blockIdx.x * 256 + threadIdx.x;
#pragma unroll
    for (int r = 0; r < 9; r++) v[r] = r < rows ? x[(size_t)(k + r) * channels + c] : 0;
#pragma unroll
    for (int r = 0; r < 9; r++)
        if (r < rows) x[(size_t)r * channels + c] = v[r];
}
static inline void q4_conv_keep(float *x, int k, int dilation, int channels, cudaStream_t stream = 0) {
    q4_conv_keep_kernel<<<channels / 256, 256, 0, stream>>>(x, k, 3 * dilation, channels);
}

/* ---- Gated DeltaNet ---------------------------------------------------------------------- */

struct q4_gdn_args {
    float *qkv;             /* [k][Q4_LINEAR_WIDE] from q4_conv; prep normalizes q and k in place */
    const float *a, *b;     /* [k][32], projections */
    const float *rate;      /* [32], exp(A_log) */
    const float *bias;      /* [32], dt_bias */
    float *gates;           /* [k][32][2]: decay, beta */
    float *state;           /* [32][128 key][128 value] */
    float *snapshot;        /* the state after token `snapshot_at` of the pass, or null: undoes rejected drafts */
    float *y;               /* [k][32][128] */
    const float *z;         /* [k][32][128], projection for the output gate */
    const float *weight;    /* [128], output norm */
    int32_t k, snapshot_at;
    float eps;
};

/* A warp per vector; sums over 32 lanes. */
__global__ void q4_gdn_prep_kernel(q4_gdn_args a) {
    const int t = blockIdx.x / 8, h = blockIdx.x % 8 * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    float *x = a.qkv + (size_t)t * Q4_LINEAR_WIDE + h * Q4_LINEAR_DIM;
    float v[4], sq = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = x[32 * i + lane], sq = q4_mul_add(v[i], v[i], sq);
    const float inv = q4_inv_sqrt(q4_add(q4_warp_sum(sq), 1e-6f));
#pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = q4_mul(v[i], inv);
        x[32 * i + lane] = h < Q4_KEY_HEADS ? __fdiv_rn(v[i], 11.3137084989847603904f /* sqrt(128) */) : v[i];
    }
    if (lane == 0) {
        const size_t i = (size_t)t * Q4_VALUE_HEADS + h;
        a.gates[2 * i] = q4_exp(-q4_mul(a.rate[h], q4_softplus(q4_add(a.a[i], a.bias[h]))));
        a.gates[2 * i + 1] = q4_sigmoid(a.b[i]);
    }
}
static inline void q4_gdn_prep(const q4_gdn_args &a, cudaStream_t stream = 0) { q4_gdn_prep_kernel<<<a.k * 8, 128, 0, stream>>>(a); }

/* The recurrence, token by token: S = decay S;  S += k (beta (v - S'k))';  y = S'q. Sums over 4 lanes.
 * A block has 64 of the 128 columns of a head in shared memory, 32 KB, four threads to a column. */
__global__ void q4_gdn_scan_kernel(q4_gdn_args a) {
    enum { LANES = 4, COLS = 64, DEPTH = Q4_LINEAR_DIM / LANES };
    __shared__ float s[Q4_LINEAR_DIM][COLS], key[Q4_LINEAR_DIM], query[Q4_LINEAR_DIM], part[2][LANES][COLS];
    const int h = blockIdx.x >> 1, half = (blockIdx.x & 1) * COLS, col = threadIdx.x & (COLS - 1), lane = threadIdx.x / COLS;
    const size_t at = (size_t)h * Q4_LINEAR_DIM * Q4_LINEAR_DIM + half + col;
    for (int i = lane; i < Q4_LINEAR_DIM; i += LANES) s[i][col] = a.state[at + i * Q4_LINEAR_DIM];

    for (int t = 0; t < a.k; t++) {
        const float *qkv = a.qkv + (size_t)t * Q4_LINEAR_WIDE;
        const int i = threadIdx.x & (Q4_LINEAR_DIM - 1), from = h / (Q4_VALUE_HEADS / Q4_KEY_HEADS) * Q4_LINEAR_DIM + i;
        if (threadIdx.x < Q4_LINEAR_DIM) query[i] = qkv[from];
        else key[i] = qkv[Q4_KEY_HEADS * Q4_LINEAR_DIM + from];
        const float decay = a.gates[2 * ((size_t)t * Q4_VALUE_HEADS + h)];
        const float beta = a.gates[2 * ((size_t)t * Q4_VALUE_HEADS + h) + 1];
        const float v = qkv[(2 * Q4_KEY_HEADS + h) * Q4_LINEAR_DIM + half + col];
        __syncthreads();

        float sum = 0;
#pragma unroll 8
        for (int m = 0; m < DEPTH; m++) {
            const int r = LANES * m + lane;
            sum = q4_mul_add(q4_mul(s[r][col], decay), key[r], sum);
        }
        part[0][lane][col] = sum;
        __syncthreads();
        const float memory = q4_add(q4_add(part[0][0][col], part[0][1][col]), q4_add(part[0][2][col], part[0][3][col]));
        const float delta = q4_mul(q4_add(v, -memory), beta);

        sum = 0;
#pragma unroll 8
        for (int m = 0; m < DEPTH; m++) {
            const int r = LANES * m + lane;
            const float n = q4_add(q4_mul(s[r][col], decay), q4_mul(key[r], delta));
            s[r][col] = n;
            sum = q4_mul_add(n, query[r], sum);
        }
        part[1][lane][col] = sum;
        __syncthreads();
        if (lane == 0)
            a.y[((size_t)t * Q4_VALUE_HEADS + h) * Q4_LINEAR_DIM + half + col] =
                q4_add(q4_add(part[1][0][col], part[1][1][col]), q4_add(part[1][2][col], part[1][3][col]));
        if (a.snapshot && t == a.snapshot_at)
            for (int r = lane; r < Q4_LINEAR_DIM; r += LANES) a.snapshot[at + r * Q4_LINEAR_DIM] = s[r][col];
    }
    for (int i = lane; i < Q4_LINEAR_DIM; i += LANES) a.state[at + i * Q4_LINEAR_DIM] = s[i][col];
}
static inline void q4_gdn_scan(const q4_gdn_args &a, cudaStream_t stream = 0) { q4_gdn_scan_kernel<<<Q4_VALUE_HEADS * 2, 256, 0, stream>>>(a); }

/* y = weight * y / rms(y) * sigmoid(z), in place. A warp per head; sums over 32 lanes. */
__device__ __forceinline__ void q4_gdn_out_block(const q4_gdn_args &a, int b) {
    const int lane = threadIdx.x & 31;
    const size_t at = ((size_t)b * 4 + (threadIdx.x >> 5)) * Q4_LINEAR_DIM + lane;
    float v[4], sq = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = a.y[at + 32 * i], sq = q4_mul_add(v[i], v[i], sq);
    const float inv = q4_inv_sqrt(q4_add(q4_mul(q4_warp_sum(sq), 1.0f / Q4_LINEAR_DIM), a.eps));
#pragma unroll
    for (int i = 0; i < 4; i++)
        a.y[at + 32 * i] = q4_mul(q4_mul(a.weight[32 * i + lane], q4_mul(v[i], inv)), q4_sigmoid(a.z[at + 32 * i]));
}
__global__ void q4_gdn_out_kernel(q4_gdn_args a) { q4_gdn_out_block(a, blockIdx.x); }
static inline void q4_gdn_out(const q4_gdn_args &a, cudaStream_t stream = 0) { q4_gdn_out_kernel<<<a.k * (Q4_VALUE_HEADS / 4), 128, 0, stream>>>(a); }

/* ---- hyper-connections ------------------------------------------------------------------- */

/* The input of a block from the four residual streams: mean over s of sigmoid(U z)[s] * x[s]. A warp per output;
 * sums over 32 lanes. x comes from q4_norm, z from q4_mv with Q4_SILU_4TH. */
struct q4_hc_mix_args {
    const uint16_t *up; /* [4][Q4_HIDDEN][Q4_RANK] */
    const float *z;     /* [k][Q4_RANK] */
    const float *x;     /* [k][4][Q4_HIDDEN] */
    float *y;           /* [k][Q4_HIDDEN] */
    int32_t k;
};

/* Eight threads per stream, each with four of the 32 lanes. */
__global__ void q4_hc_mix_kernel(q4_hc_mix_args a) {
    enum { WARPS = 4, BLOCKS = 64, EACH = Q4_HIDDEN / WARPS / BLOCKS, AHEAD = 2, PLACES = Q4_RANK / 32 };
    const int t = blockIdx.x / BLOCKS, lane = threadIdx.x & 31, s = lane >> 3, place = lane & 7;
    const int first = (blockIdx.x % BLOCKS * WARPS + (threadIdx.x >> 5)) * EACH;
    float4 z[PLACES];
#pragma unroll
    for (int i = 0; i < PLACES; i++) z[i] = ((const float4 *)(a.z + (size_t)t * Q4_RANK + 32 * i))[place];
    for (int d = first; d < first + EACH; d += AHEAD) {
        uint2 w[AHEAD][PLACES];
#pragma unroll
        for (int u = 0; u < AHEAD; u++)
#pragma unroll
            for (int i = 0; i < PLACES; i++) w[u][i] = __ldg((const uint2 *)(a.up + (size_t)(s * Q4_HIDDEN + d + u) * Q4_RANK + 32 * i) + place);
#pragma unroll
        for (int u = 0; u < AHEAD; u++) {
            float4 c = make_float4(0, 0, 0, 0);
#pragma unroll
            for (int i = 0; i < PLACES; i++) {
                const uint2 e = w[u][i];
                c.x = q4_mul_add(q4_bf16(e.x & 0xffffu), z[i].x, c.x), c.y = q4_mul_add(q4_bf16(e.x >> 16), z[i].y, c.y);
                c.z = q4_mul_add(q4_bf16(e.y & 0xffffu), z[i].z, c.z), c.w = q4_mul_add(q4_bf16(e.y >> 16), z[i].w, c.w);
            }
            float v = q4_add(q4_add(c.x, c.y), q4_add(c.z, c.w));
#pragma unroll
            for (int h = 1; h < 8; h *= 2) v = q4_add(v, __shfl_xor_sync(0xffffffffu, v, h));
            v = q4_mul(q4_sigmoid(v), a.x[((size_t)t * Q4_STREAMS + s) * Q4_HIDDEN + d + u]);
            v = q4_add(v, __shfl_xor_sync(0xffffffffu, v, 8));
            v = q4_add(v, __shfl_xor_sync(0xffffffffu, v, 16));
            if (lane == 0) a.y[(size_t)t * Q4_HIDDEN + d + u] = q4_mul(v, 0.25f);
        }
    }
}
static inline void q4_hc_mix(const q4_hc_mix_args &a, cudaStream_t stream = 0) { q4_hc_mix_kernel<<<a.k * 64, 128, 0, stream>>>(a); }

/* The two products of a hyper-connection with the same input in one launch: z = silu(down x / 4), weight = 2 sigmoid(inject x / 4). */
struct q4_hc_low_args {
    const uint16_t *down, *inject; /* [Q4_RANK][Q4_WIDE], [4][Q4_WIDE] */
    const float *x;                /* [k][Q4_WIDE] */
    float *z, *weight;             /* [k][Q4_RANK], [k][4] */
    int32_t k;
};
__global__ void q4_hc_low_kernel(q4_hc_low_args a) {
    enum { BLOCKS = Q4_RANK / 4 + 1 };
    const int t = blockIdx.x / BLOCKS, warp = threadIdx.x >> 5, b = blockIdx.x % BLOCKS; /* the injection first: it is not alone at the end */
    const bool low = b > 0;
    const int r = low ? (b - 1) * 4 + warp : warp;
    const float y = q4_row((low ? a.down : a.inject) + (size_t)r * Q4_WIDE, a.x + (size_t)t * Q4_WIDE, Q4_WIDE);
    if (threadIdx.x & 31) return;
    if (low) a.z[(size_t)t * Q4_RANK + r] = q4_post(y, Q4_SILU_4TH);
    else a.weight[(size_t)t * Q4_STREAMS + r] = q4_post(y, Q4_INJECT);
}
static inline void q4_hc_low(const q4_hc_low_args &a, cudaStream_t stream = 0) { q4_hc_low_kernel<<<a.k * (Q4_RANK / 4 + 1), 128, 0, stream>>>(a); }

/* h[t][s] += y[t] * weight[t][s]; without weights, h[t][s] += y[t]. */
__global__ void q4_inject_kernel(float *h, const float *y, const float *weight) {
    const int t = blockIdx.x / 32, s = blockIdx.x % 32 / 8, d = blockIdx.x % 8 * 256 + threadIdx.x;
    const float v = y[(size_t)t * Q4_HIDDEN + d];
    float *to = h + ((size_t)t * Q4_STREAMS + s) * Q4_HIDDEN + d;
    *to = q4_add(*to, weight ? q4_mul(v, weight[(size_t)t * Q4_STREAMS + s]) : v);
}
static inline void q4_inject(float *h, const float *y, const float *weight, int k, cudaStream_t stream = 0) {
    q4_inject_kernel<<<k * 32, 256, 0, stream>>>(h, y, weight);
}

/* ---- sparse attention --------------------------------------------------------------------- */

/* Tokens 4g .. 4g + 3 form group g once all of them are there. A token attends to the Q4_BUDGET groups that score
 * highest, equal scores going to the lower group, and to the up to 3 tokens up to itself that are in no group yet. */
struct q4_index_args {
    const float *qk;     /* [k][5][128] from q4_mv: four queries, then the key */
    const float *q;      /* [k][4][128]: the queries after q4_norm with RoPE */
    float *tail;         /* raw keys: [4][128] in the reference, [Q4_RING][128] in the runner */
    float *keys;         /* [groups][128], finished ones */
    const float *weight; /* [128], norm of the key */
    const float *rope;
    float *scores;       /* [k][stride], unused while there are no more than Q4_BUDGET groups */
    int32_t *chosen;     /* [k][Q4_BUDGET], ascending */
    int32_t *count;      /* [k] */
    int32_t pos, k, stride;
    float eps;
};
enum { Q4_INDEX_WIDE = (Q4_INDEX_HEADS + 1) * Q4_INDEX_DIM, Q4_RING = 64 };

/* key = rope(norm(mean of the four raw keys)) at the position of the first */
template <bool RING> __device__ __forceinline__ float q4_index_key_element(const q4_index_args &a, int g, float *part) {
    const int i = threadIdx.x, j = i ^ (Q4_ROPE_DIM / 2);
    float x[Q4_GROUP], p[Q4_GROUP];
#pragma unroll
    for (int m = 0; m < Q4_GROUP; m++) {
        const int t = g * Q4_GROUP + m - a.pos;
        const float *raw = t < 0 ? a.tail + (RING ? (g * Q4_GROUP + m) % Q4_RING : m) * Q4_INDEX_DIM
                                 : a.qk + (size_t)t * Q4_INDEX_WIDE + Q4_INDEX_HEADS * Q4_INDEX_DIM;
        x[m] = raw[i], p[m] = raw[j];
    }
    float v = q4_mul(q4_add(q4_add(x[0], x[1]), q4_add(x[2], x[3])), 0.25f);
    float pair = q4_mul(q4_add(q4_add(p[0], p[1]), q4_add(p[2], p[3])), 0.25f);
    const float sq = q4_block_sum(q4_mul_add(v, v, 0.0f), part);
    const float inv = q4_inv_sqrt(q4_add(q4_mul(sq, 1.0f / Q4_INDEX_DIM), a.eps));
    v = q4_mul(q4_mul(v, inv), q4_add(1.0f, a.weight[i]));
    if (i < Q4_ROPE_DIM) {
        pair = q4_mul(q4_mul(pair, inv), q4_add(1.0f, a.weight[j]));
        v = q4_rotate(v, pair, i, a.rope + (size_t)g * Q4_GROUP * Q4_ROPE_DIM);
    }
    return v;
}
template <bool RING> __device__ __forceinline__ void q4_index_key_block(const q4_index_args &a, int b) {
    __shared__ float part[4];
    const int g = a.pos / Q4_GROUP + b;
    a.keys[(size_t)g * Q4_INDEX_DIM + threadIdx.x] = q4_index_key_element<RING>(a, g, part);
}
__global__ void q4_index_key_kernel(q4_index_args a) { q4_index_key_block<false>(a, blockIdx.x); }
static inline void q4_index_key(const q4_index_args &a, cudaStream_t stream = 0) {
    const int n = (a.pos + a.k) / Q4_GROUP - a.pos / Q4_GROUP;
    if (n) q4_index_key_kernel<<<n, 128, 0, stream>>>(a);
}

/* Keeps the raw keys of the unfinished group, once the k tokens are known to stay. */
__global__ void q4_index_keep_kernel(q4_index_args a) {
    const int end = a.pos + a.k, m = blockIdx.x, t = end / Q4_GROUP * Q4_GROUP + m;
    if (t >= a.pos && t < end)
        a.tail[m * Q4_INDEX_DIM + threadIdx.x] =
            a.qk[(size_t)(t - a.pos) * Q4_INDEX_WIDE + Q4_INDEX_HEADS * Q4_INDEX_DIM + threadIdx.x];
}
static inline void q4_index_keep(const q4_index_args &a, cudaStream_t stream = 0) { q4_index_keep_kernel<<<Q4_GROUP - 1, 128, 0, stream>>>(a); }

/* score = sum over heads of max(q.key, 0), over sqrt(128). A warp per group; sums over 32 lanes. */
enum { Q4_SCORED = 64 /* groups per block */ };
__global__ void q4_index_score_kernel(q4_index_args a) {
    enum { WARPS = 8, EACH = Q4_SCORED / WARPS };
    __shared__ float q[Q4_INDEX_HEADS * Q4_INDEX_DIM];
    const int blocks = gridDim.x / a.k, t = blockIdx.x / blocks, lane = threadIdx.x & 31;
    const int groups = (a.pos + t + 1) / Q4_GROUP;
    for (int i = threadIdx.x; i < Q4_INDEX_HEADS * Q4_INDEX_DIM; i += 256)
        q[i] = a.q[(size_t)t * Q4_INDEX_HEADS * Q4_INDEX_DIM + i];
    __syncthreads();
    const int first = blockIdx.x % blocks * WARPS * EACH + (threadIdx.x >> 5);
    for (int g = first; g < first + WARPS * EACH && g < groups; g += WARPS) {
        const float *key = a.keys + (size_t)g * Q4_INDEX_DIM + lane;
        float sum[Q4_INDEX_HEADS];
#pragma unroll
        for (int h = 0; h < Q4_INDEX_HEADS; h++) sum[h] = 0;
#pragma unroll
        for (int i = 0; i < Q4_INDEX_DIM / 32; i++) {
            const float v = key[32 * i];
#pragma unroll
            for (int h = 0; h < Q4_INDEX_HEADS; h++) sum[h] = q4_mul_add(q[h * Q4_INDEX_DIM + 32 * i + lane], v, sum[h]);
        }
#pragma unroll
        for (int h = 0; h < Q4_INDEX_HEADS; h++) sum[h] = q4_warp_sum(sum[h]), sum[h] = sum[h] > 0 ? sum[h] : 0.0f;
        if (lane == 0)
            a.scores[(size_t)t * a.stride + g] =
                __fdiv_rn(q4_add(q4_add(sum[0], sum[1]), q4_add(sum[2], sum[3])), 11.3137084989847603904f);
    }
}

/* A block per token. Scores are not negative, so their bits sort like integers: four passes find the score of the
 * last group that fits, then eight warps, each with an eighth of the groups, write those at or above it. */
__global__ void q4_index_select_kernel(q4_index_args a) {
    __shared__ uint32_t hist[256], cut, above;
    __shared__ int32_t more[8], same[8];
    const int t = blockIdx.x, groups = (a.pos + t + 1) / Q4_GROUP, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t *key = (const uint32_t *)a.scores + (size_t)t * a.stride;
    int32_t *to = a.chosen + (size_t)t * Q4_BUDGET;
    if (threadIdx.x == 0) a.count[t] = groups < Q4_BUDGET ? groups : Q4_BUDGET;
    if (groups <= Q4_BUDGET) {
        for (int g = threadIdx.x; g < groups; g += 256) to[g] = g;
        return;
    }
    if (threadIdx.x == 0) cut = 0, above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0;
        __syncthreads();
        const uint32_t prefix = shift == 24 ? 0 : cut >> (shift + 8);
        for (int g = threadIdx.x; g < groups; g += 256) {
            const uint32_t v = key[g];
            if (shift == 24 || v >> (shift + 8) == prefix) atomicAdd(&hist[v >> shift & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int digit = 255;
            while (above + hist[digit] < Q4_BUDGET) above += hist[digit--];
            cut |= (uint32_t)digit << shift;
        }
        __syncthreads();
    }
    const uint32_t limit = cut;
    const int ties = Q4_BUDGET - (int)above, rows = (groups + 31) / 32, end = rows * (warp + 1) / 8;
    int n_more = 0, n_same = 0;
    for (int r = rows * warp / 8; r < end; r++) {
        const int g = 32 * r + lane;
        const uint32_t v = g < groups ? key[g] : 0;
        n_more += __popc(__ballot_sync(0xffffffffu, g < groups && v > limit));
        n_same += __popc(__ballot_sync(0xffffffffu, g < groups && v == limit));
    }
    if (lane == 0) more[warp] = n_more, same[warp] = n_same;
    __syncthreads();
    int before = 0, equal = 0;
    for (int w = 0; w < warp; w++) before += more[w], equal += same[w];
    before += equal < ties ? equal : ties;
    const uint32_t lower = (1u << lane) - 1;
    for (int r = rows * warp / 8; r < end; r++) {
        const int g = 32 * r + lane;
        const uint32_t v = g < groups ? key[g] : 0;
        const uint32_t tied = __ballot_sync(0xffffffffu, g < groups && v == limit);
        const bool take = g < groups && (v > limit || (v == limit && equal + __popc(tied & lower) < ties));
        const uint32_t taken = __ballot_sync(0xffffffffu, take);
        if (take) to[before + __popc(taken & lower)] = g;
        before += __popc(taken), equal += __popc(tied);
    }
}
static inline void q4_index_select(const q4_index_args &a, cudaStream_t stream = 0) {
    const int groups = (a.pos + a.k) / Q4_GROUP;
    if (groups > Q4_BUDGET) q4_index_score_kernel<<<a.k * ((groups + Q4_SCORED - 1) / Q4_SCORED), 256, 0, stream>>>(a);
    q4_index_select_kernel<<<a.k, 256, 0, stream>>>(a);
}

/* Softmax attention over the chosen tokens in ascending order, times sigmoid(gate). A block has four query heads that
 * share keys and values. Sums over 32 lanes (q.key), 256 (softmax) and 4 (values). */
struct q4_attn_args {
    const float *q;        /* [k][16][256] after q4_norm with RoPE */
    const float *raw;      /* [k][16][2][256] from q_proj: query, then gate */
    const float *keys;     /* [tokens][2][256] after q4_norm with RoPE */
    const float *values;   /* [tokens][2][256] */
    const int32_t *chosen; /* [k][Q4_BUDGET], ascending groups; null: all groups, which must be within the budget */
    const int32_t *count;  /* [k], unused without `chosen` */
    float *y;              /* [k][16][256] */
    int32_t pos, k;
};

__device__ __forceinline__ void q4_attn_block(const q4_attn_args &a) {
    enum { SET = 4, WARPS = 8, KEYS = 4, VALUES = 16 /* loads issued together */, MOST = Q4_BUDGET * Q4_GROUP + Q4_GROUP };
    __shared__ float q[SET][Q4_HEAD_DIM], w[SET][MOST], part[SET][WARPS];
    __shared__ int32_t group[Q4_BUDGET];
    const int t = blockIdx.x / (Q4_HEADS / SET), first = blockIdx.x % (Q4_HEADS / SET) * SET;
    const int kv = first / (Q4_HEADS / Q4_KV_HEADS), warp = threadIdx.x >> 5, lane = threadIdx.x & 31, id = threadIdx.x;
    const int seen = a.pos + t + 1, whole = (a.chosen ? a.count[t] : seen / Q4_GROUP) * Q4_GROUP, n = whole + seen % Q4_GROUP;
    const int rest = seen / Q4_GROUP * Q4_GROUP - whole; /* entry j >= whole is token j + rest */
    for (int h = 0; h < SET; h++) q[h][id] = a.q[((size_t)t * Q4_HEADS + first + h) * Q4_HEAD_DIM + id];
    for (int i = id; i < whole / Q4_GROUP; i += 256) group[i] = a.chosen ? a.chosen[(size_t)t * Q4_BUDGET + i] : i;
    __syncthreads();
#define Q4_TOKEN(j) ((size_t)((j) < whole ? group[(j) / Q4_GROUP] * Q4_GROUP + (j) % Q4_GROUP : (j) + rest))

    for (int j = warp; j < n; j += WARPS * KEYS) {
        float v[KEYS][Q4_HEAD_DIM / 32], sum[KEYS][SET];
#pragma unroll
        for (int u = 0; u < KEYS; u++) {
            const int e = j + u * WARPS < n ? j + u * WARPS : j;
            const float *__restrict__ key = a.keys + (Q4_TOKEN(e) * Q4_KV_HEADS + kv) * Q4_HEAD_DIM + lane;
#pragma unroll
            for (int i = 0; i < Q4_HEAD_DIM / 32; i++) v[u][i] = key[32 * i];
#pragma unroll
            for (int h = 0; h < SET; h++) sum[u][h] = 0;
        }
#pragma unroll
        for (int i = 0; i < Q4_HEAD_DIM / 32; i++)
#pragma unroll
            for (int h = 0; h < SET; h++) {
                const float f = q[h][32 * i + lane];
#pragma unroll
                for (int u = 0; u < KEYS; u++) sum[u][h] = q4_mul_add(f, v[u][i], sum[u][h]);
            }
#pragma unroll
        for (int u = 0; u < KEYS; u++)
#pragma unroll
            for (int h = 0; h < SET; h++) {
                const float s = q4_mul(q4_warp_sum(sum[u][h]), 0.0625f /* 1 / sqrt(256) */);
                if (lane == h && j + u * WARPS < n) w[h][j + u * WARPS] = s;
            }
    }
    __syncthreads();
    float high[SET], total[SET];
#pragma unroll
    for (int h = 0; h < SET; h++) {
        float m = -INFINITY;
        for (int j = id; j < n; j += 256) m = fmaxf(m, w[h][j]);
#pragma unroll
        for (int s = 1; s < 32; s *= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
        if (lane == 0) part[h][warp] = m;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < SET; h++) {
        high[h] = part[h][0];
#pragma unroll
        for (int i = 1; i < WARPS; i++) high[h] = fmaxf(high[h], part[h][i]);
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < SET; h++) {
        float sum = 0;
        for (int j = id; j < n; j += 256) {
            const float e = q4_exp(q4_add(w[h][j], -high[h]));
            w[h][j] = e, sum = q4_add(sum, e);
        }
        sum = q4_warp_sum(sum);
        if (lane == 0) part[h][warp] = sum;
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < SET; h++) {
        const float *p = part[h];
        total[h] = q4_add(q4_add(q4_add(p[0], p[1]), q4_add(p[2], p[3])), q4_add(q4_add(p[4], p[5]), q4_add(p[6], p[7])));
        for (int j = id; j < n; j += 256) w[h][j] = __fdiv_rn(w[h][j], total[h]);
    }
    __syncthreads();

    float sum[SET][4];
#pragma unroll
    for (int i = 0; i < SET * 4; i++) sum[i / 4][i % 4] = 0;
    for (int j = 0; j < n; j += VALUES) {
        float v[VALUES];
#pragma unroll
        for (int u = 0; u < VALUES; u++) {
            const int e = j + u < n ? j + u : j;
            v[u] = a.values[(Q4_TOKEN(e) * Q4_KV_HEADS + kv) * Q4_HEAD_DIM + id];
        }
#pragma unroll
        for (int u = 0; u < VALUES; u++)
            if (j + u < n)
#pragma unroll
                for (int h = 0; h < SET; h++) sum[h][u % 4] = q4_mul_add(w[h][j + u], v[u], sum[h][u % 4]);
    }
#undef Q4_TOKEN
#pragma unroll
    for (int h = 0; h < SET; h++) {
        const size_t head = (size_t)t * Q4_HEADS + first + h;
        const float gate = a.raw[(2 * head + 1) * Q4_HEAD_DIM + id];
        a.y[head * Q4_HEAD_DIM + id] =
            q4_mul(q4_add(q4_add(sum[h][0], sum[h][1]), q4_add(sum[h][2], sum[h][3])), q4_sigmoid(gate));
    }
}
__global__ void q4_attn_kernel(q4_attn_args a) { q4_attn_block(a); }
static inline void q4_attn(const q4_attn_args &a, cudaStream_t stream = 0) { q4_attn_kernel<<<a.k * 4, 256, 0, stream>>>(a); }

/* ---- several tokens per pass, undone for free ------------------------------------------------
 *
 * The kernels below give the bits of those above, with two differences:
 *   - weights are read once for up to 4 tokens, not once per token;
 *   - nothing is copied when a pass ends. A pass leaves behind what it would take to go on from any of its tokens, and
 *     the next pass is told how many of them stayed. A rejected draft costs no launch and no copy of a state. */
enum { Q4_SHARE = 4 };
struct q4_kept {
    int32_t past; /* tokens of the last pass that stay: where the history of a convolution starts */
    int32_t late; /* updates of the last pass that are in the log and not yet in the DeltaNet states */
};

/* A pointer to what an earlier block of the same launch wrote. Without this the compiler may move a load that it takes
 * for constant to before the wait. The hardware has no old copy: no block reads these lines before they are complete. */
template <class T> __device__ __forceinline__ const T *q4_fresh(const T *p) {
    asm volatile("" : "+l"(p));
    return p;
}

/* q4_row for K vectors `cols` apart. */
template <int K>
__device__ __forceinline__ void q4_row_shared(const uint16_t *__restrict__ row, const float *__restrict__ x, int cols, float y[K]) {
    enum { AHEAD = K == 1 ? 8 : K == 2 ? 4 : 2 };
    const int lane = threadIdx.x & 31, groups = cols / 128;
    const uint2 *w = (const uint2 *)row + lane;
    const float4 *v = (const float4 *)x + lane;
    float4 s[K];
#pragma unroll
    for (int k = 0; k < K; k++) s[k] = make_float4(0, 0, 0, 0);
    for (int g = 0; g < groups; g += AHEAD) {
        uint2 e[AHEAD];
        float4 f[AHEAD][K];
#pragma unroll
        for (int u = 0; u < AHEAD; u++) {
            e[u] = __ldg(w + 32 * (g + u));
#pragma unroll
            for (int k = 0; k < K; k++) f[u][k] = __ldg(v + 32 * (g + u) + (size_t)k * (cols / 4));
        }
#pragma unroll
        for (int u = 0; u < AHEAD; u++) {
            const float a = q4_bf16(e[u].x & 0xffffu), b = q4_bf16(e[u].x >> 16), c = q4_bf16(e[u].y & 0xffffu), d = q4_bf16(e[u].y >> 16);
#pragma unroll
            for (int k = 0; k < K; k++) {
                s[k].x = q4_mul_add(a, f[u][k].x, s[k].x), s[k].y = q4_mul_add(b, f[u][k].y, s[k].y);
                s[k].z = q4_mul_add(c, f[u][k].z, s[k].z), s[k].w = q4_mul_add(d, f[u][k].w, s[k].w);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < K; k++) y[k] = q4_warp_sum(q4_add(q4_add(s[k].x, s[k].y), q4_add(s[k].z, s[k].w)));
}

/* q4_mv for K vectors. */
template <int K> __global__ void q4_mv_shared_kernel(q4_mv_args a) {
    const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= a.rows) return;
    float y[K];
    q4_row_shared<K>(a.w + (size_t)r * a.cols, a.x, a.cols, y);
    if ((threadIdx.x & 31) == 0)
#pragma unroll
        for (int k = 0; k < K; k++) a.y[(size_t)k * a.rows + r] = q4_post(y[k], a.post);
}
static inline void q4_mv_shared(q4_mv_args a, cudaStream_t stream = 0) {
    const int blocks = (a.rows + 3) / 4;
    for (int left = a.n; left > 0; left -= Q4_SHARE, a.x += (size_t)Q4_SHARE * a.cols, a.y += (size_t)Q4_SHARE * a.rows)
        switch (left) {
        case 1: q4_mv_shared_kernel<1><<<blocks, 128, 0, stream>>>(a); break;
        case 2: q4_mv_shared_kernel<2><<<blocks, 128, 0, stream>>>(a); break;
        case 3: q4_mv_shared_kernel<3><<<blocks, 128, 0, stream>>>(a); break;
        default: q4_mv_shared_kernel<4><<<blocks, 128, 0, stream>>>(a);
        }
}

/* q4_conv with `add`, which finds its history by itself: `past` has 3 * dilation inputs from before the last pass, then
 * those of the last pass. Afterwards the same for this one. */
struct q4_conv_next_args {
    const float *x;      /* [k][channels] */
    float *past;         /* [3 * dilation + most tokens of a pass][channels] */
    const float *w, *add;
    float *y;
    const q4_kept *kept;
    int32_t k, channels, dilation;
};
__global__ void q4_conv_next_kernel(q4_conv_next_args a) {
    enum { MOST = 9 };
    const size_t c = (size_t)blockIdx.x * 256 + threadIdx.x, n = a.channels;
    const int rows = 3 * a.dilation, from = a.kept->past;
    float v[MOST], w[Q4_KERNEL];
#pragma unroll
    for (int r = 0; r < MOST; r++) v[r] = r < rows ? a.past[(from + r) * n + c] : 0;
#pragma unroll
    for (int j = 0; j < Q4_KERNEL; j++) w[j] = a.w[j * n + c];
#pragma unroll
    for (int r = 0; r < MOST; r++) if (r < rows) a.past[r * n + c] = v[r];
    for (int t = 0; t < a.k; t++) {
        const float now = a.x[t * n + c];
        float sum = 0;
#pragma unroll
        for (int j = 0; j < Q4_KERNEL; j++) {
            const int i = t + j * a.dilation;
            const float x = i < rows ? v[i] : a.x[(i - rows) * n + c];
            sum = j ? q4_mul_add(w[j], x, sum) : q4_mul(w[j], x);
        }
        a.past[(rows + t) * n + c] = now;
        a.y[t * n + c] = q4_add(a.y[t * n + c], q4_add(a.add[t * n + c], q4_silu(sum)));
    }
}
static inline void q4_conv_next(const q4_conv_next_args &a, cudaStream_t stream = 0) { q4_conv_next_kernel<<<a.channels / 256, 256, 0, stream>>>(a); }

/* q4_conv and q4_gdn_prep in one: a warp has a whole vector of q, k or v, for all tokens. */
struct q4_gdn_next_args {
    const float *x;         /* [k][Q4_LINEAR_WIDE], projections */
    float *past;            /* as in q4_conv_next_args, dilation 1 */
    const float *w;         /* [4][Q4_LINEAR_WIDE] */
    const float *a, *b;     /* [k][32] */
    const float *rate, *bias;
    float *qkv, *gates, *state, *y; /* as in q4_gdn_args */
    float *log;             /* [Q4_SHARE][64][Q4_LOG]: updates of the last pass */
    const q4_kept *kept;
    int32_t k, settled;     /* settled: all tokens stay, so the state is stored with their updates and the log unused */
};
enum { Q4_LOG = 256 /* key [128], delta [64], decay */ };
__global__ void q4_gdn_in_kernel(q4_gdn_next_args a) {
    const int h = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, from = a.kept->past;
    const size_t c = (size_t)h * Q4_LINEAR_DIM + lane, n = Q4_LINEAR_WIDE;
    float w[Q4_KERNEL][4], v[Q4_KERNEL][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < Q4_KERNEL; j++) w[j][i] = a.w[j * n + c + 32 * i];
#pragma unroll
        for (int r = 0; r < Q4_KERNEL - 1; r++) v[r][i] = a.past[(from + r) * n + c + 32 * i];
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int r = 0; r < Q4_KERNEL - 1; r++) a.past[r * n + c + 32 * i] = v[r][i];
    for (int t = 0; t < a.k; t++) {
        float y[4], sq = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            v[3][i] = a.x[t * n + c + 32 * i];
            a.past[(size_t)(Q4_KERNEL - 1 + t) * n + c + 32 * i] = v[3][i];
            float s = q4_mul(w[0][i], v[0][i]);
#pragma unroll
            for (int j = 1; j < Q4_KERNEL; j++) s = q4_mul_add(w[j][i], v[j][i], s);
            y[i] = q4_silu(s), sq = q4_mul_add(y[i], y[i], sq);
            v[0][i] = v[1][i], v[1][i] = v[2][i], v[2][i] = v[3][i];
        }
        float *to = a.qkv + t * n + c;
        if (h >= 2 * Q4_KEY_HEADS) { /* values stay as they are */
#pragma unroll
            for (int i = 0; i < 4; i++) to[32 * i] = y[i];
            continue;
        }
        const float inv = q4_inv_sqrt(q4_add(q4_warp_sum(sq), 1e-6f));
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float u = q4_mul(y[i], inv);
            to[32 * i] = h < Q4_KEY_HEADS ? __fdiv_rn(u, 11.3137084989847603904f /* sqrt(128) */) : u;
        }
        if (lane == 0) {
            const size_t i = (size_t)t * Q4_VALUE_HEADS + h;
            a.gates[2 * i] = q4_exp(-q4_mul(a.rate[h], q4_softplus(q4_add(a.a[i], a.bias[h]))));
            a.gates[2 * i + 1] = q4_sigmoid(a.b[i]);
        }
    }
}
static inline void q4_gdn_in(const q4_gdn_next_args &a, cudaStream_t stream = 0) { q4_gdn_in_kernel<<<Q4_LINEAR_WIDE / Q4_LINEAR_DIM / 4, 128, 0, stream>>>(a); }

/* q4_gdn_scan that first makes up for the updates of the last pass that stayed. The state in memory is that before the
 * tokens in the log. Each half of a head has a log of its own, since the other half may still be reading. */
__global__ void q4_gdn_step_kernel(q4_gdn_next_args a) {
    enum { LANES = 4, COLS = 64, DEPTH = Q4_LINEAR_DIM / LANES };
    __shared__ float s[Q4_LINEAR_DIM][COLS], key[Q4_LINEAR_DIM], query[Q4_LINEAR_DIM], part[2][LANES][COLS];
    const int h = blockIdx.x >> 1, half = (blockIdx.x & 1) * COLS, col = threadIdx.x & (COLS - 1), lane = threadIdx.x / COLS;
    const int i = threadIdx.x & (Q4_LINEAR_DIM - 1), late = a.kept->late;
    const size_t at = (size_t)h * Q4_LINEAR_DIM * Q4_LINEAR_DIM + half + col;
#pragma unroll 8
    for (int m = 0; m < DEPTH; m++) s[LANES * m + lane][col] = a.state[at + (LANES * m + lane) * Q4_LINEAR_DIM];

    for (int t = 0; t < late; t++) {
        const float *log = a.log + ((size_t)t * 2 * Q4_VALUE_HEADS + blockIdx.x) * Q4_LOG;
        if (threadIdx.x < Q4_LINEAR_DIM) key[i] = log[i];
        const float delta = log[Q4_LINEAR_DIM + col], decay = log[Q4_LINEAR_DIM + COLS];
        __syncthreads();
#pragma unroll 8
        for (int m = 0; m < DEPTH; m++) {
            const int r = LANES * m + lane;
            s[r][col] = q4_add(q4_mul(s[r][col], decay), q4_mul(key[r], delta));
        }
        __syncthreads();
    }
    if (late && !a.settled)
#pragma unroll 8
        for (int m = 0; m < DEPTH; m++) a.state[at + (LANES * m + lane) * Q4_LINEAR_DIM] = s[LANES * m + lane][col];

    for (int t = 0; t < a.k; t++) {
        const float *qkv = a.qkv + (size_t)t * Q4_LINEAR_WIDE;
        const int from = h / (Q4_VALUE_HEADS / Q4_KEY_HEADS) * Q4_LINEAR_DIM + i;
        if (threadIdx.x < Q4_LINEAR_DIM) query[i] = qkv[from];
        else key[i] = qkv[Q4_KEY_HEADS * Q4_LINEAR_DIM + from];
        const float decay = a.gates[2 * ((size_t)t * Q4_VALUE_HEADS + h)];
        const float beta = a.gates[2 * ((size_t)t * Q4_VALUE_HEADS + h) + 1];
        const float v = qkv[(2 * Q4_KEY_HEADS + h) * Q4_LINEAR_DIM + half + col];
        __syncthreads();

        float sum = 0;
#pragma unroll 8
        for (int m = 0; m < DEPTH; m++) {
            const int r = LANES * m + lane;
            sum = q4_mul_add(q4_mul(s[r][col], decay), key[r], sum);
        }
        part[0][lane][col] = sum;
        __syncthreads();
        const float memory = q4_add(q4_add(part[0][0][col], part[0][1][col]), q4_add(part[0][2][col], part[0][3][col]));
        const float delta = q4_mul(q4_add(v, -memory), beta);
        if (!a.settled) {
            float *log = a.log + ((size_t)t * 2 * Q4_VALUE_HEADS + blockIdx.x) * Q4_LOG;
            if (threadIdx.x < Q4_LINEAR_DIM) log[i] = key[i];
            if (lane == 0) log[Q4_LINEAR_DIM + col] = delta;
            if (threadIdx.x == 0) log[Q4_LINEAR_DIM + COLS] = decay;
        }

        sum = 0;
#pragma unroll 8
        for (int m = 0; m < DEPTH; m++) {
            const int r = LANES * m + lane;
            const float next = q4_add(q4_mul(s[r][col], decay), q4_mul(key[r], delta));
            s[r][col] = next;
            sum = q4_mul_add(next, query[r], sum);
        }
        part[1][lane][col] = sum;
        __syncthreads();
        if (lane == 0)
            a.y[((size_t)t * Q4_VALUE_HEADS + h) * Q4_LINEAR_DIM + half + col] =
                q4_add(q4_add(part[1][0][col], part[1][1][col]), q4_add(part[1][2][col], part[1][3][col]));
        __syncthreads(); /* the next token's key and query */
    }
    if (a.settled)
#pragma unroll 8
        for (int m = 0; m < DEPTH; m++) a.state[at + (LANES * m + lane) * Q4_LINEAR_DIM] = s[LANES * m + lane][col];
}
static inline void q4_gdn_step(const q4_gdn_next_args &a, cudaStream_t stream = 0) { q4_gdn_step_kernel<<<Q4_VALUE_HEADS * 2, 256, 0, stream>>>(a); }

/* The raw keys of the last tokens by position, so that a rejected one is simply overwritten: `tail` is [Q4_RING][128]. */
__device__ __forceinline__ void q4_ring_put(const q4_index_args &a, int t) {
    const int i = threadIdx.x;
    a.tail[(size_t)((a.pos + t) % Q4_RING) * Q4_INDEX_DIM + i] = a.qk[(size_t)t * Q4_INDEX_WIDE + Q4_INDEX_HEADS * Q4_INDEX_DIM + i];
}

/* The two products of a hyper-connection and its mixture for K tokens; see q4_hc_low_kernel and q4_hc_mix_kernel. */
template <int K>
__device__ __forceinline__ void q4_hc_low_block(const q4_hc_low_args &a, int b) { /* b: 0 .. Q4_RANK / 4, the injection first */
    const int warp = threadIdx.x >> 5, r = b ? (b - 1) * 4 + warp : warp;
    float y[K];
    q4_row_shared<K>((b ? a.down : a.inject) + (size_t)r * Q4_WIDE, a.x, Q4_WIDE, y);
    if (threadIdx.x & 31) return;
#pragma unroll
    for (int t = 0; t < K; t++)
        if (b) a.z[t * Q4_RANK + r] = q4_post(y[t], Q4_SILU_4TH);
        else a.weight[t * Q4_STREAMS + r] = q4_post(y[t], Q4_INJECT);
}
#ifndef Q4_MIX_BLOCKS
#define Q4_MIX_BLOCKS 64
#endif
template <int K>
__device__ __forceinline__ void q4_hc_mix_block(const q4_hc_mix_args &a, int b) { /* b < Q4_MIX_BLOCKS */
    enum { EACH = Q4_HIDDEN / 4 / Q4_MIX_BLOCKS, AHEAD = 2, PLACES = Q4_RANK / 32 };
    __shared__ float4 z[K][Q4_RANK / 4];
    const int lane = threadIdx.x & 31, s = lane >> 3, place = lane & 7, first = (b * 4 + (threadIdx.x >> 5)) * EACH;
    for (int i = threadIdx.x; i < K * (Q4_RANK / 4); i += 128) z[i / (Q4_RANK / 4)][i % (Q4_RANK / 4)] = ((const float4 *)a.z)[i];
    __syncthreads();
    for (int d = first; d < first + EACH; d += AHEAD) {
        uint2 w[AHEAD][PLACES];
#pragma unroll
        for (int u = 0; u < AHEAD; u++)
#pragma unroll
            for (int i = 0; i < PLACES; i++) w[u][i] = __ldg((const uint2 *)(a.up + (size_t)(s * Q4_HIDDEN + d + u) * Q4_RANK + 32 * i) + place);
#pragma unroll
        for (int u = 0; u < AHEAD; u++)
#pragma unroll
            for (int t = 0; t < K; t++) {
                float4 c = make_float4(0, 0, 0, 0);
#pragma unroll
                for (int i = 0; i < PLACES; i++) {
                    const uint2 e = w[u][i];
                    const float4 f = z[t][8 * i + place];
                    c.x = q4_mul_add(q4_bf16(e.x & 0xffffu), f.x, c.x), c.y = q4_mul_add(q4_bf16(e.x >> 16), f.y, c.y);
                    c.z = q4_mul_add(q4_bf16(e.y & 0xffffu), f.z, c.z), c.w = q4_mul_add(q4_bf16(e.y >> 16), f.w, c.w);
                }
                float v = q4_add(q4_add(c.x, c.y), q4_add(c.z, c.w));
#pragma unroll
                for (int h = 1; h < 8; h *= 2) v = q4_add(v, __shfl_xor_sync(0xffffffffu, v, h));
                v = q4_mul(q4_sigmoid(v), a.x[((size_t)t * Q4_STREAMS + s) * Q4_HIDDEN + d + u]);
                v = q4_add(v, __shfl_xor_sync(0xffffffffu, v, 8));
                v = q4_add(v, __shfl_xor_sync(0xffffffffu, v, 16));
                if (lane == 0) a.y[(size_t)t * Q4_HIDDEN + d + u] = q4_mul(v, 0.25f);
            }
    }
}

/* The last output of a block, added to one of its four streams, and the RMSNorm of the result: q4_inject, then q4_norm. */
enum { Q4_OWE_NOTHING, Q4_OWE_WEIGHTED, Q4_OWE_PLAIN, Q4_OWE_FIRST /* the streams are zero, whatever memory has */ };
struct q4_hc_norm_args {
    float *h;            /* [K][4][Q4_HIDDEN] */
    const float *y;      /* [K][Q4_HIDDEN] */
    const float *weight; /* [K][4] */
    const float *norm;   /* [Q4_WIDE] */
    float *n;            /* as h */
    int32_t owed;
};
__device__ __forceinline__ void q4_hc_norm_block(const q4_hc_norm_args &a, int b) { /* b < 4 K */
    enum { EACH = Q4_HIDDEN / 128 };
    __shared__ float part[4];
    const int t = b / Q4_STREAMS, s = b % Q4_STREAMS, i = threadIdx.x;
    float *h = a.h + (size_t)b * Q4_HIDDEN, v[EACH], sq = 0;
    const float *y = a.y + (size_t)t * Q4_HIDDEN, w = a.owed == Q4_OWE_WEIGHTED ? a.weight[b] : 0.0f;
#pragma unroll
    for (int j = 0; j < EACH; j++) {
        v[j] = a.owed == Q4_OWE_FIRST ? 0.0f : h[128 * j + i];
        if (a.owed != Q4_OWE_NOTHING) v[j] = q4_add(v[j], a.owed == Q4_OWE_WEIGHTED ? q4_mul(y[128 * j + i], w) : y[128 * j + i]);
    }
#pragma unroll
    for (int j = 0; j < EACH; j++) {
        if (a.owed != Q4_OWE_NOTHING) h[128 * j + i] = v[j];
        sq = q4_mul_add(v[j], v[j], sq);
    }
    const float inv = q4_inv_sqrt(q4_add(__fdiv_rn(q4_block_sum(sq, part), (float)Q4_HIDDEN), 1e-6f));
#pragma unroll
    for (int j = 0; j < EACH; j++)
        a.n[(size_t)b * Q4_HIDDEN + 128 * j + i] = q4_mul(q4_mul(v[j], inv), q4_add(1.0f, a.norm[s * Q4_HIDDEN + 128 * j + i]));
}

/* ---- n-gram embedding ---------------------------------------------------------------------- */

struct q4_ple_args {
    const int32_t *tokens;  /* [2 + k]: the two tokens before this pass, `eos` where there are none */
    int64_t factor[Q4_GRAMS], size[Q4_GRAM_HEADS], offset[Q4_GRAM_HEADS];
    const uint16_t *table;  /* pinned host memory, BF16 [rows][128] or staged INT4 [rows][33] words */
    int32_t staged;         /* the host has put the rows of this pass in order: [k][16][128] */
    int32_t eos, k;
    int64_t *ids;           /* [k][16], or null: rows of the whole table */
    float *y;               /* [k][16][128] */
};

/* Row of the table for head h (0-7: two tokens, 8-15: three) at token t. Tokens before an end of text do not count.
 * Also for the host, which stages rows when the table does not fit in memory. */
__host__ __device__ __forceinline__ int64_t q4_ple_id(const q4_ple_args &a, const int32_t *tokens, int t, int h) {
    const int32_t *at = tokens + 2 + t;
    const int64_t one = at[-1], two = at[-1] == a.eos ? a.eos : at[-2];
    uint64_t mix = (uint64_t)at[0] * (uint64_t)a.factor[0] ^ (uint64_t)one * (uint64_t)a.factor[1];
    if (h >= Q4_GRAM_HEADS / 2) mix ^= (uint64_t)two * (uint64_t)a.factor[2];
    return (int64_t)(mix % (uint64_t)a.size[h]) + a.offset[h]; /* factors are small enough for mix < 2^63 */
}

/* A warp per row, 8 bytes per lane: a row is two bursts of 128 bytes over PCIe. */
__global__ void q4_ple_lookup_kernel(q4_ple_args a) {
    const int t = blockIdx.x / 4, h = blockIdx.x % 4 * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const size_t place = (size_t)t * Q4_GRAM_HEADS + h;
    int64_t id = 0;
    if (a.ids || !a.staged) id = q4_ple_id(a, a.tokens, t, h);
    if (a.ids && lane == 0) a.ids[place] = id;
    if (a.staged) id = (int64_t)place;
    const uint2 v = ((const uint2 *)(a.table + (size_t)id * Q4_GRAM_DIM))[lane];
    float4 *y = (float4 *)(a.y + place * Q4_GRAM_DIM) + lane;
    *y = make_float4(q4_bf16(v.x & 0xffffu), q4_bf16(v.x >> 16), q4_bf16(v.y & 0xffffu), q4_bf16(v.y >> 16));
}
static inline void q4_ple_lookup(const q4_ple_args &a, cudaStream_t stream = 0) { q4_ple_lookup_kernel<<<a.k * 4, 128, 0, stream>>>(a); }

/* One warp per staged row. Each lane reads four signed nibbles, low first.
 * The product of a half and a 4-bit integer is exact in FP32. */
__global__ void q4_ple_int4_kernel(const uint16_t *table, float *out) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint16_t *p = table + row * (Q4_GRAM_INT4_BYTES / 2);
    const float scale = __half2float(__ushort_as_half(p[0]));
    const int q = p[1 + lane] ^ 0x8888;
    ((float4 *)out)[row * 32 + lane] = make_float4(
        scale * ((q & 15) - 8), scale * (((q >> 4) & 15) - 8),
        scale * (((q >> 8) & 15) - 8), scale * ((q >> 12) - 8));
}
static inline void q4_ple_int4(const q4_ple_args &a, cudaStream_t stream = 0) {
    q4_ple_int4_kernel<<<a.k * Q4_GRAM_HEADS / 4, 128, 0, stream>>>(a.table, a.y);
}

/* y[s] = sigmoid(g) * value, where g is the signed root of key[s].query[s] / sqrt(2048) */
struct q4_ple_gate_args {
    const float *key, *query; /* [k][4][Q4_HIDDEN], both after q4_norm */
    const float *value;       /* [k][Q4_HIDDEN] */
    float *y;                 /* [k][4][Q4_HIDDEN] */
    int32_t k;
};
__global__ void q4_ple_gate_kernel(q4_ple_gate_args a) {
    __shared__ float part[4];
    const size_t at = (size_t)blockIdx.x * Q4_HIDDEN;
    const float *value = a.value + at / Q4_WIDE * Q4_HIDDEN;
    float g = 0;
    for (int i = threadIdx.x; i < Q4_HIDDEN; i += 128) g = q4_mul_add(a.key[at + i], a.query[at + i], g);
    g = __fdiv_rn(q4_block_sum(g, part), 45.2548339959390415616f);
    const float root = __fsqrt_rn(fmaxf(fabsf(g), 1e-6f));
    g = q4_sigmoid(g > 0 ? root : g < 0 ? -root : 0.0f);
    for (int i = threadIdx.x; i < Q4_HIDDEN; i += 128) a.y[at + i] = q4_mul(g, value[i]);
}
static inline void q4_ple_gate(const q4_ple_gate_args &a, cudaStream_t stream = 0) { q4_ple_gate_kernel<<<a.k * Q4_STREAMS, 128, 0, stream>>>(a); }

/* ---- draft head ------------------------------------------------------------------------------ */

/* The drafted token of each of k rows of logits; equal logits go to the lowest id. */
__global__ void q4_argmax_kernel(const float *logits, int vocab, int32_t *token) {
    __shared__ float top[256];
    __shared__ int32_t id[256];
    const float *x = logits + (size_t)blockIdx.x * vocab;
    float best = -INFINITY;
    int at = vocab;
    for (int i = threadIdx.x; i < vocab; i += 256)
        if (x[i] > best) best = x[i], at = i;
    top[threadIdx.x] = best, id[threadIdx.x] = at;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < 256; i++)
        if (top[i] > best || (top[i] == best && id[i] < at)) best = top[i], at = id[i];
    token[blockIdx.x] = at < vocab ? at : 0;
}
static inline void q4_argmax(const float *logits, int vocab, int32_t *token, int k, cudaStream_t stream = 0) {
    q4_argmax_kernel<<<k, 256, 0, stream>>>(logits, vocab, token);
}

} /* namespace */

#endif
