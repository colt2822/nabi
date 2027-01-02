/*
 * nabi_cuda_ops.cuh - the kernels of src/nabi_cuda_engine.cu.
 *
 * One decoder layer is nine launches:
 *
 *     act<RESIDUAL> gemv<QKV> attention act<ATTENTION> gemv<PLAIN>          h = x + O(att)
 *     act<RESIDUAL> gemv<PLAIN>         act<SWIGLU>    gemv<PLAIN>          y = h + down(..)
 *
 *   act        one warp per 128 input channels: fused source, Hadamard transform, rounding.
 *   gemv       one warp per output panel (32 rows): lane = 4 * split + band. A lane owns 8 rows
 *              and one eighth of the input groups; shuffles add the eighths.
 *   attention  one warp per (token, key head, share of the pages), one pass over K and V.
 *
 * RMSNorm needs the sum of squares of the whole vector, which no single warp has. But the codes
 * do not depend on a common factor, so act<RESIDUAL> rounds H(x * weight), leaves each group's sum
 * of squares beside its codes, and gemv adds them up and applies the factor to its output.
 */
#ifndef NABI_CUDA_OPS_CUH
#define NABI_CUDA_OPS_CUH

#include "nabi_cuda_engine.h"
#include "nabi_kv_quant.h"

#include <cfloat>
#include <cmath>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

/* __dp4a is one instruction from sm_61 on. Older devices would run it in software. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
#error "libnabi_cuda needs sm_61 or later"
#endif

/* Positions whose keys and values one lane has in flight. Ampere has the registers for eight;
 * Pascal gets four, which leaves room for more warps per SM. Neither value has been tuned. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define NABI_ATT_ROWS 8
#else
#define NABI_ATT_ROWS 4
#endif

namespace {

enum {
    KMAX = NABI_CUDA_KMAX,
    PAGE = NABI_CUDA_PAGE_TOKENS,
    PRO = NABI_KVQ_MEAN_TOKENS,
    DIM = NABI_CUDA_HEAD_DIM,
    SPLITS = 8,         /* shares of the input groups in gemv */
    PARTS = 32,         /* shares of the KV pages in attention, at most */
    MATS = 3,           /* matrices with a common input */
    BLOCK = 128,        /* threads: four warps */
    SAMPLE_BLOCK = 512
};
static_assert(PRO > 0 && PRO <= PAGE, "PRO-KV rewrites its window in the first page");
static_assert(NABI_KV_MAX_PAGES <= 65535, "a page list entry packs a frame and a logical page");
static_assert((int)DIM == (int)NABI_COLS && (int)DIM == (int)BLOCK, "a head is one input group and one gemv block");

/* One rounded input group. q is in dp4a order, as in src/nabi_cuda.cu. */
struct alignas(16) act {
    int8_t q[4][2][4][4]; /* [channel / 32][parity][i][octet % 4] */
    int32_t sum;          /* of all codes */
    float ax;             /* scale */
    float sq;             /* sum of squares before weight and transform; act<RESIDUAL> only */
    float pad;
};
static_assert(sizeof(act) == 144, "nine 16-byte loads");

struct matrix {
    const nabi_panel *panels; /* [groups][outs] */
    const int32_t *cols;      /* overlay: [n_cols] input channels */
    const void *vals;         /*          [n_cols][32 * outs], int8 or binary16 */
    const float *scale;       /*          [n_cols], int8 only */
    int32_t outs, n_cols, is_i8;
};

struct job {
    matrix m[MATS];
    const uint32_t *mask; /* [mats][cols / 32] channels the panels must not see, or NULL */
    int32_t mats, outs;   /* outs: of all matrices */
    int32_t groups;
    float inv_n, eps;     /* RMSNorm of the input; inv_n = 0: none */
};

/* What a step uploads. The page list (uint32_t frames in position order) and the embedding rows follow. */
struct step_info {
    float cos[KMAX][DIM / 2], sin[KMAX][DIM / 2];
    uint32_t frame[KMAX], slot[KMAX]; /* where each new position goes */
    float grow[KMAX]; /* the queries of a position are multiplied by this after RoPE; 1 without NABI_FILE_YARN */
};
static_assert(sizeof(step_info) % 16 == 0, "the page list and rows after it stay aligned");

struct sampled {
    uint32_t id, bad; /* bad: a logit was NaN or +infinity */
    uint32_t cut; /* smallest kept logit, as order_key(); 0 when greedy */
    uint32_t pad;
};

/* KV frames: [layer][key, value][kv_head] blocks. A block is [PAGE][DIM] binary16, or with quant
 * [PAGE][DIM] int8 (Q8_0) or int4 (Q4_0, the even channel in the low half of a byte) followed by
 * [PAGE][DIM / 32] binary16 scales. A position never shares a scale or a byte with another one, so
 * rewinding and overwriting rows works the same way in all formats. */
enum {
    KV_GROUPS = DIM / 32, /* scales per head and position */
    KV_F16_BLOCK = PAGE * DIM * 2,
    KV_Q8_BLOCK = PAGE * (DIM + KV_GROUPS * 2),
    KV_Q4_BLOCK = PAGE * (DIM / 2 + KV_GROUPS * 2)
};
static_assert((int)KV_Q8_BLOCK % 128 == 0 && (int)KV_Q4_BLOCK % 128 == 0, "blocks stay aligned to 128 bytes");
__host__ __device__ constexpr size_t kv_block(int quant) {
    return quant == NABI_CUDA_KV_Q4 ? KV_Q4_BLOCK : quant ? KV_Q8_BLOCK : KV_F16_BLOCK;
}
struct kv_cache {
    uint16_t *data;
    size_t frame; /* in units of two bytes */
    int32_t kv_heads, heads;
    int32_t quant = 0; /* NABI_CUDA_KV_* */
};

/* A load of what no thread writes while the kernel runs. sm_61 keeps global loads in L1 only if they are LDG, which
 * nvcc makes of few of them by itself. From sm_80 on every load is cached. */
template <class T> __device__ __forceinline__ T load_constant(const T *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return __ldg(p);
#else
    return *p;
#endif
}

/* ---- warp helpers -------------------------------------------------------- */

__device__ __forceinline__ float warp_sum(float v) { /* the same bits in every lane */
#pragma unroll
    for (int h = 1; h < 32; h *= 2) v += __shfl_xor_sync(0xffffffffu, v, h);
    return v;
}
__device__ __forceinline__ int warp_sum(int v) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) v += __shfl_xor_sync(0xffffffffu, v, h);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, h));
    return v;
}

/* As warp_max(), but a NaN in any lane gives NaN; fmaxf() would drop it. */
__device__ __forceinline__ float warp_max_or_nan(float v) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, v, h);
        v = v != v || v >= other ? v : other;
    }
    return v;
}

/* Unscaled Walsh-Hadamard transform in Sylvester order; element = lane. */
__device__ __forceinline__ float fwht32(float v, int lane) {
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        float other = __shfl_xor_sync(0xffffffffu, v, h);
        v = lane & h ? other - v : v + other;
    }
    return v;
}

/* Element = lane + 32 j. Same order of operations as hadamard128() of nabi_run.c. */
__device__ __forceinline__ void fwht128(float z[4], int lane) {
#pragma unroll
    for (int j = 0; j < 4; j++) z[j] = fwht32(z[j], lane);
    float a = z[0] + z[1], b = z[0] - z[1], c = z[2] + z[3], d = z[2] - z[3];
    z[0] = a + c, z[1] = b + d, z[2] = a - c, z[3] = b - d;
}

__device__ __forceinline__ void half2_to_float(uint32_t bits, float *out) {
    float2 f = __half22float2(*(const __half2 *)&bits);
    out[0] = f.x, out[1] = f.y;
}

/* ---- embedding ----------------------------------------------------------- */

/* ggml Q4_0 rows: [k][cols / 32] blocks of a binary16 scale and 16 bytes. */
__global__ void embed_kernel(const uint8_t *__restrict__ rows, int k, int cols, float *__restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k * cols) return;
    const uint8_t *block = rows + (i >> 5) * 18; /* rows have no padding */
    int j = i & 31, byte = block[2 + (j & 15)];
    x[i] = (float)((j < 16 ? byte & 15 : byte >> 4) - 8) * __half2float(*(const __half *)block);
}

/* ---- source + Hadamard + rounding ---------------------------------------- */

enum { SRC_RESIDUAL, SRC_ATTENTION, SRC_SWIGLU, SRC_MOE };

/* The experts of a token, best first. See nabi_moe_cuda_ops.cuh. */
struct route {
    uint32_t id[NABI_MOE_TOP_K_MAX];
    float weight[NABI_MOE_TOP_K_MAX];
};

struct act_args {
    int32_t k, groups, variants; /* variants: 1, or one per matrix if the overlays differ */
    int32_t hadamard;
    float qmax;                  /* largest code: 31 with 2-bit panels, which were trained so, 127 with 3-bit */
    const uint32_t *mask;        /* [variants][4 * groups], or NULL */
    float *raw;                  /* [k][cols] input before the transform, for overlays; or NULL */
    /* SRC_RESIDUAL: out = in + add, then out * weight */
    const float *in, *add, *weight;
    float *out;
    /* SRC_ATTENTION: join the parts of attention_kernel */
    const float *part_out;       /* [k][heads][PARTS][DIM] */
    const float2 *part_stat;     /* [k][heads][PARTS] {max, sum} */
    const float2 *page_stat;     /* [k][heads][frames] {sum, max}, or NULL */
    int32_t parts, frames, seen; /* seen: positions before this step */
    float mass_unit;
    float *mass;                 /* [frames], by place in the page list */
    /* SRC_SWIGLU */
    const float *gate_up;        /* [k][gate, up][cols] */
    int32_t stride = KMAX;       /* tokens per group in the output */
    /* SRC_MOE: SRC_SWIGLU, and the scales times the weight of the expert that made the group */
    const route *routes;         /* [k] */
    int32_t slot_groups;         /* groups per expert */
};

/* One warp: group g of token t. */
template <int SRC>
__device__ __forceinline__ void act_group(const act_args &a, act *__restrict__ acts, int g, int t, int variant, int lane) {
    int cols = a.groups * NABI_COLS, at = t * cols + g * NABI_COLS + lane;
    float z[4], sq = 0;

    if (SRC == SRC_RESIDUAL) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float x = a.in[at + 32 * j];
            if (a.add) x += a.add[at + 32 * j];
            if (variant == 0) a.out[at + 32 * j] = x;
            sq += x * x;
            z[j] = x * a.weight[g * NABI_COLS + lane + 32 * j];
        }
        sq = warp_sum(sq);
    } else if (SRC == SRC_ATTENTION) { /* group = head */
        const float2 *stat = a.part_stat + (size_t)(t * a.groups + g) * PARTS;
        const float *part = a.part_out + ((size_t)(t * a.groups + g) * PARTS) * DIM + lane;
        float top = -INFINITY, total = 0;
        for (int p = 0; p < a.parts; p++) top = fmaxf(top, stat[p].x);
#pragma unroll
        for (int j = 0; j < 4; j++) z[j] = 0;
        for (int p = 0; p < a.parts; p++) {
            float f = expf(stat[p].x - top);
            total += f * stat[p].y;
#pragma unroll
            for (int j = 0; j < 4; j++) z[j] += f * part[p * DIM + 32 * j];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) z[j] /= total;
        if (a.page_stat && variant == 0) {
            const float2 *page = a.page_stat + (size_t)(t * a.groups + g) * a.frames;
            int pages = (a.seen + t + PAGE) / PAGE; /* ceil((seen + t + 1) / PAGE) */
            for (int v = lane; v < pages; v += 32)
                atomicAdd(&a.mass[v], a.mass_unit * page[v].x * expf(page[v].y - top) / total);
        }
    } else {
        const float *gate = a.gate_up + (size_t)t * cols + g * NABI_COLS + lane;
        const float *up = gate + (size_t)a.k * cols;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float s = gate[32 * j];
            z[j] = up[32 * j] * (s / (1.0f + expf(-s)));
        }
    }

    if (a.raw && variant == 0)
#pragma unroll
        for (int j = 0; j < 4; j++) a.raw[at + 32 * j] = z[j];
    if (a.mask)
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (a.mask[(variant * a.groups + g) * 4 + j] >> lane & 1) z[j] = 0;

    if (a.hadamard) {
        fwht128(z, lane);
#pragma unroll
        for (int j = 0; j < 4; j++) z[j] *= 0.088388347648318440550f; /* 1 / sqrt(128) */
    }

    /* nabi_quantize_activations(), up to qmax */
    float top = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        float v = fabsf(z[j]);
        top = fmaxf(top, v <= FLT_MAX ? v : INFINITY); /* fmaxf would drop a NaN */
    }
    top = warp_max(top);
    float scale = top / a.qmax;
    bool finite = top <= FLT_MAX, zero = !finite || scale == 0;
    act *out = acts + (size_t)(variant * a.groups + g) * a.stride + t;
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int q = zero ? 0 : (int)fmaxf(-a.qmax, fminf(a.qmax, rintf(z[j] / scale)));
        sum += q;
        out->q[j][lane & 1][(lane & 7) >> 1][lane >> 3] = (int8_t)q;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        out->sum = sum;
        out->ax = zero ? (finite ? 1.0f : NAN) : scale;
        if (SRC == SRC_MOE) out->ax *= a.routes[t].weight[g / a.slot_groups];
        out->sq = sq;
    }
}

template <int SRC>
__global__ void act_kernel(act_args a, act *__restrict__ acts) {
    int unit = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (unit >= a.variants * a.k * a.groups) return;
    act_group<SRC>(a, acts, unit % a.groups, unit / a.groups % a.k, unit / a.groups / a.k, lane);
}

/* ---- weights ------------------------------------------------------------- */

/* Exact dot products of rows 8 * band .. + 7 of a panel with K positions.
 *
 * A weight is 2c - 3 for the code c = s + 2t, so dot = 2 sum(c q) - 3 sum(q). Interleaving the s and
 * t planes of 32 channels gives two words of 2-bit codes; (word >> 2i) & 0x03030303 are four of them. */
template <int K>
__device__ __forceinline__ void panel_dot8(const nabi_panel *__restrict__ p, int band,
                                           const act *__restrict__ a, int dot[8][K]) {
    const uint4 *st = (const uint4 *)p->st + (band >> 1) * 32 + (band & 1);
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int k = 0; k < K; k++) dot[r][k] = 0;
#pragma unroll
    for (int w = 0; w < 4; w++) { /* 32 channels = 4 octets, 32 bytes apart */
        const uint4 o0 = st[8 * w], o1 = st[8 * w + 2], o2 = st[8 * w + 4], o3 = st[8 * w + 6];
        const uint32_t word[4][4] = {{o0.x, o1.x, o2.x, o3.x}, {o0.y, o1.y, o2.y, o3.y},
                                     {o0.z, o1.z, o2.z, o3.z}, {o0.w, o1.w, o2.w, o3.w}};
        int4 e[K], o[K];
#pragma unroll
        for (int k = 0; k < K; k++) {
            const int4 *q = (const int4 *)a[k].q[w];
            e[k] = q[0], o[k] = q[1];
        }
#pragma unroll
        for (int r = 0; r < 8; r++) { /* a word is s, t of an even row, then s, t of the odd one */
            const uint32_t *v = word[r >> 1];
            uint32_t a01 = __byte_perm(v[0], v[1], r & 1 ? 0x7632 : 0x5410);
            uint32_t a23 = __byte_perm(v[2], v[3], r & 1 ? 0x7632 : 0x5410);
            uint32_t s = __byte_perm(a01, a23, 0x6420), t = __byte_perm(a01, a23, 0x7531);
            uint32_t even = (s & 0x55555555u) | ((t << 1) & 0xaaaaaaaau);
            uint32_t odd = ((s >> 1) & 0x55555555u) | (t & 0xaaaaaaaau);
#pragma unroll
            for (int k = 0; k < K; k++) {
                int acc = dot[r][k];
                acc = __dp4a((int)(even & 0x03030303u), e[k].x, acc);
                acc = __dp4a((int)(even >> 2 & 0x03030303u), e[k].y, acc);
                acc = __dp4a((int)(even >> 4 & 0x03030303u), e[k].z, acc);
                acc = __dp4a((int)(even >> 6 & 0x03030303u), e[k].w, acc);
                acc = __dp4a((int)(odd & 0x03030303u), o[k].x, acc);
                acc = __dp4a((int)(odd >> 2 & 0x03030303u), o[k].y, acc);
                acc = __dp4a((int)(odd >> 4 & 0x03030303u), o[k].z, acc);
                acc = __dp4a((int)(odd >> 6 & 0x03030303u), o[k].w, acc);
                dot[r][k] = acc;
            }
        }
    }
}

enum { OUT_PLAIN, OUT_QKV };

struct gemv_args {
    const float *raw; /* [k][cols], for overlays */
    float *y;         /* OUT_PLAIN: [matrix][k][32 * its outs] */
    /* OUT_QKV: the outputs are heads of q, then of k, then of v */
    const step_info *step;
    const float *norm_q, *norm_k; /* NULL without QK norms */
    float *q;         /* [k][heads][DIM] after the norm, if any, and RoPE */
    float *sketch;    /* [k][heads + kv_heads][DIM] after the norm, if any, before RoPE; or NULL */
    kv_cache kv;
    const float *mean; /* PRO-KV after calibration: [layer][kv_head][DIM] */
    __half *calib;     /* during calibration: first token of this pass, same inner layout */
    size_t stride;     /* elements per calibration token */
    int32_t layer;
    float eps;
};

/* Encodes one group of 32 channels of a KV row, one per lane. `code` is the group's first byte. */
__device__ __forceinline__ void kv_put_q4(uint8_t *code, __half *scale, float x, int lane) {
    /* the value farthest from zero gets code -8, so the scale has a sign */
    const float high = warp_max_or_nan(x), low = -warp_max_or_nan(-x);
    const __half h = __float2half_rn((high >= -low ? high : low) / -8.0f); /* NaN and infinity as below */
    const float s = __half2float(h), inv = s != 0 ? 1.0f / s : 0.0f;
    const int c = (int)fminf(fmaxf(rintf(x * inv), -8.0f), 7.0f), other = __shfl_xor_sync(0xffffffffu, c, 1);
    if (!(lane & 1)) code[lane / 2] = (uint8_t)((c & 15) | (other & 15) << 4);
    if (lane == 0) *scale = h;
}
__device__ __forceinline__ void kv_put_q8(int8_t *code, __half *scale, float x, int lane) {
    /* a NaN or an infinity makes the scale one, and so reaches the logits */
    const __half h = __float2half_rn(warp_max_or_nan(fabsf(x)) / 127.0f);
    const float s = __half2float(h), inv = s > 0 ? 1.0f / s : 0.0f;
    code[lane] = (int8_t)(int)fminf(fmaxf(rintf(x * inv), -127.0f), 127.0f);
    if (lane == 0) *scale = h;
}

struct alignas(16) rotation {
    float c[DIM / 2], s[DIM / 2];
};

__device__ __forceinline__ void rotate_head(float x[4], const float *cosine, const float *sine, int lane) {
#pragma unroll
    for (int j = 0; j < 2; j++) { /* channel i turns with i + 64 */
        const float c = cosine[lane + 32 * j], s = sine[lane + 32 * j];
        const float lo = x[j], hi = x[j + 2];
        x[j] = lo * c - hi * s;
        x[j + 2] = hi * c + lo * s;
    }
}

__device__ __forceinline__ void put_kv(const kv_cache &kv, uint32_t frame, size_t index, int slot, const float x[4], int lane) {
    if (kv.quant == NABI_CUDA_KV_Q4) {
        uint8_t *block = (uint8_t *)(kv.data + frame * kv.frame) + index * KV_Q4_BLOCK;
        uint8_t *code = block + slot * (DIM / 2);
        __half *scale = (__half *)(block + PAGE * (DIM / 2)) + slot * KV_GROUPS;
#pragma unroll
        for (int j = 0; j < 4; j++) kv_put_q4(code + 16 * j, scale + j, x[j], lane);
    } else if (kv.quant) {
        uint8_t *block = (uint8_t *)(kv.data + frame * kv.frame) + index * KV_Q8_BLOCK;
        int8_t *code = (int8_t *)block + slot * DIM;
        __half *scale = (__half *)(block + PAGE * DIM) + slot * KV_GROUPS;
#pragma unroll
        for (int j = 0; j < 4; j++) kv_put_q8(code + 32 * j, scale + j, x[j], lane);
    } else { /* keys and values of all heads are consecutive in a frame */
        size_t row = index * PAGE + slot;
        __half *dst = (__half *)(kv.data + frame * kv.frame + row * DIM + lane);
#pragma unroll
        for (int j = 0; j < 4; j++) dst[32 * j] = __float2half_rn(x[j]);
    }
}

/* Heads of 128 rows out of the block's shared memory: QK-RMSNorm if the model has it, RoPE, KV store. Warp = token. */
__device__ __forceinline__ void finish_head(const gemv_args &a, const float *x_in, int head, int t, int lane) {
    const int kind = head < a.kv.heads ? 0 : head < a.kv.heads + a.kv.kv_heads ? 1 : 2;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; j++) x[j] = x_in[lane + 32 * j];
    if (kind < 2) {
        const float *weight = kind ? a.norm_k : a.norm_q;
        if (weight) {
            float sq = warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
            float scale = 1.0f / sqrtf(sq / DIM + a.eps);
#pragma unroll
            for (int j = 0; j < 4; j++) x[j] = x[j] * scale * weight[lane + 32 * j];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (a.sketch) a.sketch[(t * (a.kv.heads + a.kv.kv_heads) + head) * DIM + lane + 32 * j] = x[j];
        }
        if (kind == 1 && (a.calib || a.mean)) {
            const size_t offset = ((size_t)a.layer * a.kv.kv_heads + head - a.kv.heads) * DIM + lane;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (a.calib) { /* use the saved precision now, so a rewind can reproduce these rows */
                    const __half h = __float2half_rn(x[j]);
                    a.calib[t * a.stride + offset + j * 32] = h;
                    x[j] = __half2float(h);
                } else x[j] -= a.mean[offset + j * 32];
            }
        }
        rotate_head(x, a.step->cos[t], a.step->sin[t], lane);
    }
    if (kind == 0) {
        float *q = a.q + (t * a.kv.heads + head) * DIM + lane;
#pragma unroll
        for (int j = 0; j < 4; j++) q[32 * j] = x[j] * a.step->grow[t]; /* x * 1 has the bits of x */
    } else {
        const size_t index = (size_t)a.layer * 2 * a.kv.kv_heads + head - a.kv.heads;
        put_kv(a.kv, a.step->frame[t], index, a.step->slot[t], x, lane);
    }
}

/* One warp owns a layer and key head. The pass ending at PRO attends to the original
 * keys. Only then fit and encode the whole window, including the last layer of wide
 * prefill. On rewind to n < PRO, reproduce the uncentered prefix from the same halves. */
__global__ void pro_encode_kernel(kv_cache kv, uint32_t frame, size_t stride, const __half *calib,
                                  float *mean, const rotation *turn, int n) {
    const int lane = threadIdx.x & 31, head = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5);
    const size_t at = (size_t)head * DIM + lane;
    if (at >= stride) return;
    const size_t index = head + head / kv.kv_heads * kv.kv_heads;
    float m[4] = {};
    if (n == PRO) {
        for (int t = 0; t < PRO; t++)
#pragma unroll
            for (int j = 0; j < 4; j++) m[j] += __half2float(calib[t * stride + at + 32 * j]);
#pragma unroll
        for (int j = 0; j < 4; j++) m[j] /= PRO;
    }
#pragma unroll
    for (int j = 0; j < 4; j++) mean[at + 32 * j] = m[j];
    for (int t = 0; t < n; t++) {
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; j++) x[j] = __half2float(calib[t * stride + at + 32 * j]) - m[j];
        rotate_head(x, turn[t].c, turn[t].s, lane);
        put_kv(kv, frame, index, t, x, lane);
    }
}

/* Frames are consecutive immediately after reset. Each block owns one (position, layer, KV head)
 * and turns its key by the document's offset; channel i turns with i + 64. V is never rounded a
 * second time. Q8_0 and Q4_0 keys are: a turned row needs new codes and scales. */
template <int QUANT>
__global__ void rotate_document(uint8_t *kv, size_t first, int layers, int heads, rotation r) {
    enum { CODES = QUANT == NABI_CUDA_KV_Q4 ? DIM / 2 : QUANT ? DIM : DIM * 2 }; /* bytes per row */
    const size_t unit = blockIdx.x, p = first + unit / (layers * heads), slot = p % PAGE;
    const size_t at = (p / PAGE * layers + unit / heads % layers) * 2 * heads + unit % heads;
    uint8_t *block = kv + at * kv_block(QUANT), *row = block + slot * CODES;
    const int i = threadIdx.x, lane = i & 31, group = i >> 5;
    const float c = r.c[i], s = r.s[i];
    if (!QUANT) {
        __half *lo = (__half *)row + i, *hi = lo + DIM / 2;
        const float x = __half2float(*lo), y = __half2float(*hi);
        *lo = __float2half_rn(x * c - y * s);
        *hi = __float2half_rn(y * c + x * s);
        return;
    }
    __half *scale = (__half *)(block + PAGE * CODES) + slot * KV_GROUPS;
    float v[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int n = i + j * (DIM / 2);
        const int code = QUANT == NABI_CUDA_KV_Q4 ? (int)((uint32_t)row[n / 2] << (28 - 4 * (n & 1))) >> 28 : (int)(int8_t)row[n];
        v[j] = __half2float(scale[group + 2 * j]) * (float)code;
    }
    const float turned[2] = {v[0] * c - v[1] * s, v[1] * c + v[0] * s};
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int g = group + 2 * j;
        if (QUANT == NABI_CUDA_KV_Q4) kv_put_q4(row + g * 16, scale + g, turned[j], lane);
        else kv_put_q8((int8_t *)row + g * 32, scale + g, turned[j], lane);
    }
}

template <int K, int OUT>
__global__ void gemv_kernel(job j, gemv_args a, const act *__restrict__ acts) {
    __shared__ float head[OUT == OUT_QKV ? K : 1][DIM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int split = lane >> 2, band = lane & 3;
    int o = blockIdx.x * (BLOCK / 32) + warp, mi = 0, before = 0;
    if (o >= j.outs) return; /* never in OUT_QKV: a head is four panels */
    while (o - before >= j.m[mi].outs) before += j.m[mi++].outs;
    o -= before;
    const matrix &m = j.m[mi];
    const nabi_panel *__restrict__ panels = m.panels + o;
    if (j.mask) acts += (size_t)mi * j.groups * KMAX;

    float sum[8][K], sq[K];
#pragma unroll
    for (int k = 0; k < K; k++) {
        sq[k] = 0;
#pragma unroll
        for (int r = 0; r < 8; r++) sum[r][k] = 0;
    }
    const int end = j.groups * (split + 1) / SPLITS;
    for (int g = j.groups * split / SPLITS; g < end; g++) {
        const nabi_panel *__restrict__ p = panels + (size_t)g * m.outs;
        const act *__restrict__ in = acts + g * KMAX;
        int dot[8][K];
        panel_dot8<K>(p, band, in, dot);
        const uint4 h = ((const uint4 *)p->gamma)[band];
        float gamma[8];
        half2_to_float(h.x, gamma), half2_to_float(h.y, gamma + 2);
        half2_to_float(h.z, gamma + 4), half2_to_float(h.w, gamma + 6);
#pragma unroll
        for (int k = 0; k < K; k++) {
            const int4 tail = ((const int4 *)&in[k])[8]; /* sum, ax, sq */
            const float ax = __int_as_float(tail.y);
            sq[k] += __int_as_float(tail.z);
#pragma unroll
            for (int r = 0; r < 8; r++)
                sum[r][k] = __fmaf_rn((float)(2 * dot[r][k] - 3 * tail.x), gamma[r] * ax, sum[r][k]);
        }
    }

    /* Overlay columns are dealt to the lanes like the groups: 8 rows of one column per load. */
    for (int s = split; s < m.n_cols; s += SPLITS) {
        const size_t row = (size_t)s * m.outs * NABI_ROWS + o * NABI_ROWS + band * 8;
        float v[8];
        if (m.is_i8) {
            const uint2 b = *(const uint2 *)((const int8_t *)m.vals + row);
            const float scale = m.scale[s];
#pragma unroll
            for (int r = 0; r < 8; r++) v[r] = (float)(int8_t)((r < 4 ? b.x : b.y) >> (8 * (r & 3))) * scale;
        } else {
            const uint4 b = *(const uint4 *)((const uint16_t *)m.vals + row);
            half2_to_float(b.x, v), half2_to_float(b.y, v + 2);
            half2_to_float(b.z, v + 4), half2_to_float(b.w, v + 6);
        }
#pragma unroll
        for (int k = 0; k < K; k++) {
            const float x = a.raw[k * j.groups * NABI_COLS + m.cols[s]];
#pragma unroll
            for (int r = 0; r < 8; r++) sum[r][k] = __fmaf_rn(v[r], x, sum[r][k]);
        }
    }

#pragma unroll
    for (int h = 4; h < 32; h *= 2)
#pragma unroll
        for (int k = 0; k < K; k++) {
            sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], h);
#pragma unroll
            for (int r = 0; r < 8; r++) sum[r][k] += __shfl_xor_sync(0xffffffffu, sum[r][k], h);
        }

    if (split == 0)
#pragma unroll
        for (int k = 0; k < K; k++) {
            const float scale = j.inv_n > 0 ? 1.0f / sqrtf(sq[k] * j.inv_n + j.eps) : 1.0f;
            float *out = OUT == OUT_QKV ? &head[k][warp * NABI_ROWS + band * 8]
                                        : a.y + (size_t)(before * K + k * m.outs + o) * NABI_ROWS + band * 8;
#pragma unroll
            for (int r = 0; r < 8; r++) out[r] = sum[r][k] * scale;
        }
    if (OUT == OUT_QKV) {
        __syncthreads();
        if (warp < K) finish_head(a, head[warp], blockIdx.x, warp, lane);
    }
}

/* ---- attention ------------------------------------------------------------ */

struct attention_args {
    int32_t k, seen, parts, frames, layer, segment;
    const float *q;
    const uint32_t *pages; /* logical page in the high half, resident frame in the low half */
    const float *mean;     /* PRO-KV: [layer][kv_head][DIM] */
    const rotation *turn;  /* indexed by logical position, including after paging */
    kv_cache kv;
    float *out;            /* as in act_args */
    float2 *stat, *page_stat;
};

/* Fuse the FP32 correction into the key in registers. All queries sharing this
 * key get <q, dequant(R(k-mean)) + R mean>, with no expanded cache in VRAM.
 * Each lane reads four channels. Its RoPE partners are in lane (lane ^ 16). */
struct mean_lane { float4 same, other; };

__device__ __forceinline__ mean_lane load_mean(const attention_args &a, int head, int lane) {
    const float4 *p = (const float4 *)(a.mean + ((size_t)a.layer * a.kv.kv_heads + head) * DIM);
    const float4 other = p[lane ^ 16];
    return {p[lane], lane < 16 ? make_float4(-other.x, -other.y, -other.z, -other.w) : other};
}

__device__ __forceinline__ void add_mean(const mean_lane &m, float k[4], const rotation &r, int lane) {
    const float4 c = ((const float4 *)r.c)[lane & 15], s = ((const float4 *)r.s)[lane & 15];
    k[0] += __fmaf_rn(m.other.x, s.x, m.same.x * c.x);
    k[1] += __fmaf_rn(m.other.y, s.y, m.same.y * c.y);
    k[2] += __fmaf_rn(m.other.z, s.z, m.same.z * c.z);
    k[3] += __fmaf_rn(m.other.w, s.w, m.same.w * c.w);
}

/* What one lane reads of row r of a KV block: channels 4 * lane .. 4 * lane + 3. */
template <int QUANT> __device__ __forceinline__ uint2 kv_load(const uint8_t *block, int r, int lane) {
    if (!QUANT) return ((const uint2 *)block)[r * (DIM / 4) + lane];
    if (QUANT == NABI_CUDA_KV_Q4)
        return make_uint2(((const uint16_t *)block)[r * (DIM / 4) + lane],
                          ((const uint16_t *)(block + PAGE * (DIM / 2)))[r * KV_GROUPS + (lane >> 3)]);
    return make_uint2(((const uint32_t *)block)[r * (DIM / 4) + lane],
                      ((const uint16_t *)(block + PAGE * DIM))[r * KV_GROUPS + (lane >> 3)]);
}
template <int QUANT> __device__ __forceinline__ void kv_unpack(uint2 b, float x[4]) {
    if (!QUANT) {
        half2_to_float(b.x, x), half2_to_float(b.y, x + 2);
        return;
    }
    const uint16_t h = (uint16_t)b.y;
    const float scale = __half2float(*(const __half *)&h);
#pragma unroll
    for (int i = 0; i < 4; i++)
        x[i] = scale * (float)(QUANT == NABI_CUDA_KV_Q4 ? (int)(b.x << (28 - 4 * i)) >> 28 : (int)(int8_t)(b.x >> (8 * i)));
}

/* Softmax over a share of the pages in one pass: weights are relative to the largest score so far
 * and the sums are rescaled when it grows. SHARE query heads read the same keys and values. */
template <int SHARE, int QUANT = 0, bool CENTERED = false>
__global__ void attention_kernel(attention_args a) {
    int unit = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (unit >= a.k * a.kv.kv_heads * a.parts) return;
    int part = unit % a.parts, kv_head = unit / a.parts % a.kv.kv_heads, t = unit / a.parts / a.kv.kv_heads;
    const int seen = a.seen + t + 1, pages = (seen + PAGE - 1) / PAGE;
    const size_t first = (size_t)t * a.kv.heads + kv_head * SHARE;
    const mean_lane mean = CENTERED ? load_mean(a, kv_head, lane) : mean_lane{};

    float q[SHARE][4], acc[SHARE][4], top[SHARE], total[SHARE];
#pragma unroll
    for (int s = 0; s < SHARE; s++) {
        const float4 v = ((const float4 *)(a.q + (first + s) * DIM))[lane];
        q[s][0] = v.x, q[s][1] = v.y, q[s][2] = v.z, q[s][3] = v.w;
        acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = total[s] = 0;
        top[s] = -INFINITY;
    }
    for (int v = pages * part / a.parts, end = pages * (part + 1) / a.parts; v < end; v++) {
        const size_t block = kv_block(QUANT);
        const uint32_t page_id = a.pages[v];
        const uint8_t *keys = (const uint8_t *)(a.kv.data + (uint16_t)page_id * a.kv.frame) +
                              ((size_t)a.layer * 2 * a.kv.kv_heads + kv_head) * block;
        const uint8_t *values = keys + a.kv.kv_heads * block;
        const int used = seen - v * PAGE < PAGE ? seen - v * PAGE : PAGE;
        float page[SHARE];
#pragma unroll
        for (int s = 0; s < SHARE; s++) page[s] = 0;
        const int skip = a.segment > v * PAGE ? a.segment - v * PAGE : 0;
        for (int r0 = skip - skip % NABI_ATT_ROWS; r0 < used; r0 += NABI_ATT_ROWS) {
            uint2 kb[NABI_ATT_ROWS], vb[NABI_ATT_ROWS];
#pragma unroll
            for (int r = 0; r < NABI_ATT_ROWS; r++) {
                kb[r] = kv_load<QUANT>(keys, r0 + r, lane);
                vb[r] = kv_load<QUANT>(values, r0 + r, lane);
            }
            float w[SHARE][NABI_ATT_ROWS];
#pragma unroll
            for (int r = 0; r < NABI_ATT_ROWS; r++) {
                float k[4];
                kv_unpack<QUANT>(kb[r], k);
                if (CENTERED) add_mean(mean, k, a.turn[(page_id >> 16) * PAGE + r0 + r], lane);
#pragma unroll
                for (int s = 0; s < SHARE; s++)
                    w[s][r] = q[s][0] * k[0] + q[s][1] * k[1] + q[s][2] * k[2] + q[s][3] * k[3];
            }
#pragma unroll
            for (int s = 0; s < SHARE; s++) {
                float high = top[s];
#pragma unroll
                for (int r = 0; r < NABI_ATT_ROWS; r++) { /* rows past the end hold anything */
                    const float score = warp_sum(w[s][r]) * 0.088388347648318440550f;
                    w[s][r] = r0 + r >= skip && r0 + r < used ? score : -INFINITY;
                    high = fmaxf(high, w[s][r]);
                }
                const float f = expf(top[s] - high);
                top[s] = high;
                total[s] *= f;
                page[s] *= f;
#pragma unroll
                for (int i = 0; i < 4; i++) acc[s][i] *= f;
#pragma unroll
                for (int r = 0; r < NABI_ATT_ROWS; r++) {
                    w[s][r] = expf(w[s][r] - high);
                    total[s] += w[s][r];
                    page[s] += w[s][r];
                }
            }
#pragma unroll
            for (int r = 0; r < NABI_ATT_ROWS; r++) {
                if (r0 + r >= used) break; /* 0 * NaN */
                float x[4];
                kv_unpack<QUANT>(vb[r], x);
#pragma unroll
                for (int s = 0; s < SHARE; s++)
#pragma unroll
                    for (int i = 0; i < 4; i++) acc[s][i] += w[s][r] * x[i];
            }
        }
        if (a.page_stat && lane == 0)
#pragma unroll
            for (int s = 0; s < SHARE; s++) a.page_stat[(first + s) * a.frames + v] = make_float2(page[s], top[s]);
    }
#pragma unroll
    for (int s = 0; s < SHARE; s++) {
        const size_t to = (first + s) * PARTS + part;
        ((float4 *)(a.out + to * DIM))[lane] = make_float4(acc[s][0], acc[s][1], acc[s][2], acc[s][3]);
        if (lane == 0) a.stat[to] = make_float2(top[s], total[s]);
    }
}

/* ---- head ------------------------------------------------------------------ */

/* out = in + add, y = RMSNorm(out). One block per token: only here is the norm needed in full. */
__global__ void final_norm_kernel(const float *__restrict__ in, const float *__restrict__ add,
                                  const float *__restrict__ weight, int n, float eps,
                                  float *__restrict__ out, float *__restrict__ y) {
    __shared__ float part[BLOCK / 32];
    const size_t base = (size_t)blockIdx.x * n;
    float sq = 0;
    for (int c = threadIdx.x; c < n; c += BLOCK) {
        const float x = in[base + c] + add[base + c];
        out[base + c] = x;
        sq += x * x;
    }
    sq = warp_sum(sq);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float scale = 1.0f / sqrtf((part[0] + part[1] + part[2] + part[3]) / n + eps);
    for (int c = threadIdx.x; c < n; c += BLOCK) y[base + c] = out[base + c] * scale * weight[c];
}

/* logits[k][row] = Q8_0 row . x. The ggml blocks are rearranged on load without padding, so that a
 * warp reads whole lines: code[row / 32][2 * group + half][row & 31] holds 16 codes,
 * scale[row / 32][group][row & 31] a binary16. x stays FP32. */
template <int K>
__global__ void head_kernel(const uint4 *__restrict__ code, const uint16_t *__restrict__ scale,
                            const float *__restrict__ x, int cols, int rows, float *__restrict__ logits) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x, lane = row & 31, groups = cols / 32;
    if (row >= rows) return;
    const size_t base = (size_t)(row >> 5) * groups * 32 + lane;
    float sum[K];
#pragma unroll
    for (int k = 0; k < K; k++) sum[k] = 0;
    for (int g = 0; g < groups; g++) {
        const uint4 lo = code[2 * base + 64 * g - lane], hi = code[2 * base + 64 * g + 32 - lane];
        const uint32_t word[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const float d = __half2float(*(const __half *)&scale[base + 32 * g]);
        float part[K];
#pragma unroll
        for (int k = 0; k < K; k++) part[k] = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float c[4] = {(float)(int8_t)word[i], (float)(int8_t)(word[i] >> 8),
                                (float)(int8_t)(word[i] >> 16), (float)(int8_t)(word[i] >> 24)};
#pragma unroll
            for (int k = 0; k < K; k++) {
                const float4 v = ((const float4 *)(x + (size_t)k * cols + 32 * g))[i];
                part[k] += v.x * c[0] + v.y * c[1] + v.z * c[2] + v.w * c[3];
            }
        }
#pragma unroll
        for (int k = 0; k < K; k++) sum[k] = __fmaf_rn(part[k], d, sum[k]);
    }
#pragma unroll
    for (int k = 0; k < K; k++) logits[(size_t)k * rows + row] = sum[k];
}

/* ---- sampler ---------------------------------------------------------------- */

/* Unsigned order = float order, for anything but NaN. */
__device__ __forceinline__ uint32_t order_key(float x) {
    const uint32_t u = __float_as_uint(x + 0.0f); /* -0 -> +0 */
    return u ^ (u >> 31 ? 0xffffffffu : 0x80000000u);
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) { /* splitmix64 */
    x += 0x9e3779b97f4a7c15u;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9u;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebu;
    return x ^ (x >> 31);
}

/* Uniform in (0, 1). Rounding 64 bits to FP32 can give 1, and zero bits give 0; at either end the
 * Gumbel noise would be infinite. Clamping, unlike dropping bits, keeps the resolution near 0. */
__device__ __forceinline__ float open_unit(uint64_t bits) {
    return fminf(fmaxf((float)bits * 0x1p-64f, 0x1p-64f), 0x1.fffffep-1f);
}

/* One block per position. Without sorting: the cut-offs of top-k and top-p are found by radix
 * selection, eight bits at a time, and argmax(logit / T + Gumbel noise) over the kept tokens draws
 * from their softmax. Weights are summed as integers, so the result does not depend on timing. */
__global__ void sample_kernel(const float *__restrict__ all, int vocab, float temperature, float top_p,
                              uint32_t top_k, uint64_t seed, sampled *out) {
    __shared__ unsigned long long best, weight[256];
    __shared__ unsigned count[256], broken;
    const float *__restrict__ logits = all + (size_t)blockIdx.x * vocab;
    const int tid = threadIdx.x;
    if (tid == 0) best = 0, broken = 0;
    __syncthreads();

    unsigned long long mine = 0;
    bool bad = false;
    for (int i = tid; i < vocab; i += SAMPLE_BLOCK) {
        bad |= !(logits[i] <= FLT_MAX); /* NaN or +infinity; -infinity excludes a token */
        const unsigned long long c = (unsigned long long)order_key(logits[i]) << 32 | (uint32_t)~i;
        if (c > mine) mine = c;
    }
    atomicMax(&best, mine);
    if (bad) atomicOr(&broken, 1u);
    __syncthreads();
    uint32_t cut = 0;

    const float top = logits[~(uint32_t)best];
    __syncthreads(); /* best is reused below */
    if (temperature > 0 && !broken && top >= -FLT_MAX) {
        /* Divide by the temperature: its reciprocal overflows below 2^-128, and 0 * infinity is NaN. */
        for (int by_weight = 0; by_weight < 2; by_weight++) {
            if (by_weight ? !(top_p < 1) : top_k == 0 || top_k >= (uint32_t)vocab) continue;
            unsigned long long target = top_k, passed = 0;
            uint32_t prefix = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                if (tid < 256) count[tid] = 0, weight[tid] = 0;
                __syncthreads();
                for (int i = tid; i < vocab; i += SAMPLE_BLOCK) {
                    const uint32_t key = order_key(logits[i]);
                    if (key < cut || (shift < 24 && key >> (shift + 8) != prefix)) continue;
                    const uint32_t digit = key >> shift & 255;
                    if (by_weight)
                        atomicAdd(&weight[digit], (unsigned long long)(expf((logits[i] - top) / temperature) * 0x1p40f));
                    else atomicAdd(&count[digit], 1u);
                }
                __syncthreads();
                if (by_weight && shift == 24) {
                    unsigned long long sum = 0;
                    for (int d = 0; d < 256; d++) sum += weight[d];
                    target = top_p > 0 ? (unsigned long long)ceil((double)top_p * (double)sum) : 0;
                    if (target < 1) target = 1;
                    if (target > sum) target = sum;
                }
                int d = 255;
                for (; d > 0; d--) {
                    const unsigned long long n = by_weight ? weight[d] : count[d];
                    if (passed + n >= target) break;
                    passed += n;
                }
                prefix = prefix << 8 | d;
                __syncthreads();
            }
            cut = prefix;
        }
        if (tid == 0) best = 0;
        __syncthreads();
        mine = 0;
        const uint64_t stream = mix64(seed + blockIdx.x);
        for (int i = tid; i < vocab; i += SAMPLE_BLOCK) {
            if (order_key(logits[i]) < cut) continue;
            const float u = open_unit(mix64(stream ^ (uint64_t)i));
            const float score = (logits[i] - top) / temperature - logf(-log1pf(-u));
            const unsigned long long c = (unsigned long long)order_key(score) << 32 | (uint32_t)~i;
            if (c > mine) mine = c;
        }
        atomicMax(&best, mine);
        __syncthreads();
    }
    if (tid == 0) {
        sampled s = {~(uint32_t)best, broken, cut, 0};
        out[blockIdx.x] = s;
    }
}

} /* namespace */

#endif
