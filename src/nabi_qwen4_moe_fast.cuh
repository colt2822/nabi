/*
 * nabi_qwen4_moe_fast.cuh - Qwen4-35B-A3B: the mixture of experts in one launch, with 3.25-bit and 2.25-bit
 * experts in the same layer, and sparse attention over a PRO-KV Q4_0 cache.
 *
 * The runner scores and collects separately and can fuse attend and join on a contiguous cache.
 * The roofline benchmark can fuse both pairs on a paged cache.
 *
 *     moe_fast_kernel     router, 8 routed experts and the shared one: gate/up, SiLU, down
 *     qsa_put_kernel      norms and RoPE of a pass; centered keys and values into the cache
 *     qsa_index_kernel    scores of the pooled keys and the exact best 512 groups
 *     qsa_gather_kernel   attention over those groups; output gate and codes for o_proj
 *
 * One launch instead of several: the blocks of a launch have ROLES, in block order. A block of a later role
 * waits for a flag that the last block of the role before it sets. This ends because
 *   - a block never waits for a block with a higher index, and
 *   - the hardware starts blocks in the order of their index, so whatever a running block waits for has started.
 * CUDA does not document the second point. `first` selects the blocks to launch: launching the roles one after
 * another gives the same bits and needs no such assumption. That is the fallback, and what the tests compare.
 *
 * Flags hold the number of the launch (epoch), so nobody has to reset them.
 */
#ifndef NABI_QWEN4_MOE_FAST_CUH
#define NABI_QWEN4_MOE_FAST_CUH

#include "nabi3_cuda_ops.cuh"

namespace {

enum {
    F_HIDDEN = 2048, F_INTER = 512, F_EXPERTS = 256, F_TOP_K = 8,
    F_SLOTS = F_TOP_K + 1,                   /* the shared expert is slot 8 */
    F_ROWS = F_EXPERTS + 1,                  /* of the router: the last is shared_expert_gate */
    F_UP_GROUPS = F_HIDDEN / NABI_COLS,      /* 16 */
    F_UP_OUTS = 2 * F_INTER / NABI_ROWS,     /* 32: 16 of gate, 16 of up */
    F_DOWN_GROUPS = F_INTER / NABI_COLS,     /* 4 */
    F_DOWN_OUTS = F_HIDDEN / NABI_ROWS,      /* 64 */
    F_UP_PANELS = F_UP_GROUPS * F_UP_OUTS,   /* 512 */
    F_EXPERT_PANELS = F_UP_PANELS + F_DOWN_GROUPS * F_DOWN_OUTS, /* 768 */
    F_MID = F_SLOTS * F_INTER,               /* 4608 */
    F_CODES = F_SLOTS * F_DOWN_GROUPS,       /* 36 groups of codes for down */
    F_CODES_STRIDE = 40,                     /* 5760 bytes: tokens share no 128-byte line */
    F_LOGITS_STRIDE = 288,
    F_ROUTER_BLOCKS = (F_ROWS + BLOCK / 32 - 1) / (BLOCK / 32) /* per token */
};
static_assert(F_CODES_STRIDE * sizeof(act) % 128 == 0 && F_LOGITS_STRIDE % 32 == 0, "whole lines");

/* ---- 2.25 bits ----------------------------------------------------------------------------------------
 *
 * 32 rows x 128 inputs like panel3, weights scale * {-3, -1, 1, 3}, one binary16 scale per row and 64 inputs:
 * (2 * 4096 + 64 * 16) / 4096 = 2.25 bits, 1,152 bytes. Level v is stored as (v - 1) / 2 in two's complement, so a
 * code in the top two bits of a byte with the next bit set is 32 v, and no sum of codes is needed.
 *
 * code[half][r][band] holds, for row 8 * band + r, the words of inputs 64 * half + ..:
 *     word = 2 * chunk + parity, for input 32 * chunk + 8 * octet + 2 * i + parity
 * with the code of octet and i in bits 6 - 2i .. 7 - 2i of byte `octet`. That is the order of act::q. */
struct alignas(64) panel2 {
    uint32_t code[2][8][4][4];
    uint16_t scale[2][NABI_ROWS];
};
enum { P2250_BYTES = 1152 };
static_assert(sizeof(panel2) == P2250_BYTES, "2.25 bits per weight");
static_assert(32LL * NABI_COLS * 3 * NABI3_QMAX < 1LL << 24, "the sum of 32 w q is exact in FP32");

template <int ROWS>
__device__ __forceinline__ void panel2_add(const panel2 *p, int band, int first, const act *a, float sum[ROWS]) {
    const float ax = a->ax;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int4 q[4];
#pragma unroll
        for (int w = 0; w < 4; w++) q[w] = ((const int4 *)a->q[2 * h + (w >> 1)])[w & 1];
        float scale[ROWS];
        load_scales<ROWS>(p->scale[h] + 8 * band + first, scale);
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint4 c = load_constant((const uint4 *)p->code[h][first + r][band]);
            const uint32_t word[4] = {c.x, c.y, c.z, c.w};
            int dot = 0;
#pragma unroll
            for (int w = 0; w < 4; w++) {
                const uint32_t v = word[w];
                dot = __dp4a((int)((v & 0xc0c0c0c0u) | 0x20202020u), q[w].x, dot);
                dot = __dp4a((int)((v << 2 & 0xc0c0c0c0u) | 0x20202020u), q[w].y, dot);
                dot = __dp4a((int)((v << 4 & 0xc0c0c0c0u) | 0x20202020u), q[w].z, dot);
                dot = __dp4a((int)((v << 6 & 0xc0c0c0c0u) | 0x20202020u), q[w].w, dot);
            }
            sum[r] = __fmaf_rn((float)(dot >> 5), scale[r] * ax, sum[r]);
        }
    }
}

/* ---- flags ---------------------------------------------------------------------------------------------- */

__device__ __forceinline__ void wait_for(const int *flag, int epoch) { /* one lane polls, the others are at the barrier */
    if (threadIdx.x == 0)
        while (*(const volatile int *)flag != epoch) {}
    __syncthreads();
    __threadfence(); /* the flag before what it guards */
}
/* Called by every thread of the one block that saw last_block(). */
__device__ __forceinline__ void raise_flag(int *flag, int epoch) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        *(volatile int *)flag = epoch;
    }
}

/* ---- experts ---------------------------------------------------------------------------------------------- */

/* Where an expert starts: offset in the bank in units of 64 bytes, and the top bit for 2.25 bits. An expert is
 * gate_up [16][32], then down [4][64], all panels of one format. */
enum : uint32_t { REF_2BIT = 0x80000000u };

struct alignas(128) moe_route {
    uint32_t ref[16]; /* [F_SLOTS] */
    float weight[16];
};
struct alignas(128) moe_flags {
    int routed;  /* blocks */
    int coded;   /* groups */
    int pad0[30];
    int route_ready, codes_ready; /* epochs, on a line that no counter shares */
    int pad1[30];
    int group[F_CODES];
    int pad2[28];
};

struct moe_fast {
    const uint8_t *bank;
    const uint32_t *refs;   /* [F_ROWS], the shared expert last */
    const uint16_t *router; /* [F_ROWS][F_HIDDEN] BF16 */
    const float *x;         /* [k][F_HIDDEN], what the codes were made from */
    const act *in;          /* [F_UP_GROUPS][in_stride] */
    float *logits;          /* [k][F_LOGITS_STRIDE] */
    moe_route *routes;      /* [k] */
    float *mid;             /* [gate, up][k][F_MID] */
    act *codes;             /* [k][F_CODES_STRIDE] */
    float *y;               /* [k][F_HIDDEN] */
    moe_flags *flags;       /* [k], 0 before the first launch */
    int32_t in_stride, k, epoch;
};

__device__ __forceinline__ float bf16_even(uint32_t x) { return __int_as_float((int)(x << 16)); }
__device__ __forceinline__ float bf16_odd(uint32_t x) { return __int_as_float((int)(x & 0xffff0000u)); }

/* A warp per row. The last block of a token ranks: equal logits go by the lower id; a logit that is not finite
 * gives experts 0 .. 7 and NaN weights. Weights are the softmax over all experts divided by the sum of the eight. */
__device__ __forceinline__ void route_block(const moe_fast &a, int b) {
    __shared__ float best[F_TOP_K];
    __shared__ int id[F_TOP_K];
    const int t = b / F_ROUTER_BLOCKS, e = b % F_ROUTER_BLOCKS * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    float *logits = a.logits + (size_t)t * F_LOGITS_STRIDE;
    if (e < F_ROWS) {
        const float4 *x = (const float4 *)(a.x + (size_t)t * F_HIDDEN) + lane;
        const uint2 *row = (const uint2 *)(a.router + (size_t)e * F_HIDDEN) + lane;
        float sum = 0;
#pragma unroll 4
        for (int g = 0; g < F_UP_GROUPS; g++) {
            const float4 h = load_constant(x + g * 32); /* of an earlier launch */
            const uint2 r = load_constant(row + g * 32);
            sum = __fmaf_rn(h.x, bf16_even(r.x), sum), sum = __fmaf_rn(h.y, bf16_odd(r.x), sum);
            sum = __fmaf_rn(h.z, bf16_even(r.y), sum), sum = __fmaf_rn(h.w, bf16_odd(r.y), sum);
        }
        sum = warp_sum(sum);
        if (lane == 0) logits[e] = sum;
    }
    if (!last_block(&a.flags[t].routed, F_ROUTER_BLOCKS)) return;

    /* Eight rounds of a maximum over all lanes, each of which holds two logits: everything stays in registers.
     * A place is order_key(logit), then the inverted id, so equal logits go by the lower id. */
    enum { EACH = F_EXPERTS / BLOCK };
    __shared__ uint64_t high[BLOCK / 32];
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
        if (threadIdx.x == 0) id[r] = F_EXPERTS - (int)(uint32_t)m;
        __syncthreads();
    }
    if (threadIdx.x < F_TOP_K) best[threadIdx.x] = finite ? logits[id[threadIdx.x]] : 0.0f;
    __syncthreads();
    const int s = threadIdx.x;
    moe_route *to = a.routes + t;
    if (s < F_TOP_K) {
        float total = 0;
        for (int i = 0; finite && i < F_TOP_K; i++) total += expf(best[i] - best[0]);
        to->ref[s] = a.refs[finite ? id[s] : s];
        to->weight[s] = finite ? expf(best[s] - best[0]) / total : NAN;
    } else if (s == F_TOP_K) {
        to->ref[s] = a.refs[F_EXPERTS];
        to->weight[s] = 1.0f / (1.0f + expf(-logits[F_EXPERTS]));
    }
    raise_flag(&a.flags[t].route_ready, a.epoch);
}

/* PANELS neighbouring output panels, WARPS warps each. The sums have the terms and the order of moe_kernel, so for
 * 3.25-bit experts they are its bits. DOWN: groups of all slots, else of the expert `ref`. */
template <bool DOWN, int WARPS, int PANELS>
__device__ __forceinline__ void expert_products(const moe_fast &a, const moe_route *r, uint32_t ref, int o0, const act *in,
                                                int stride, float *out) {
    enum { ROWS = 8 / WARPS, SHARES = SPLITS / WARPS, GROUPS = DOWN ? F_CODES : F_UP_GROUPS };
    static_assert(WARPS * PANELS * 32 == BLOCK && (WARPS == 1 || WARPS == 2 || WARPS == 4), "four warps, two rows a lane");
    __shared__ float part[PANELS][WARPS][NABI_ROWS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, panel = warp / WARPS, member = warp % WARPS, band = lane & 3;
    const int first = (lane >> 2) % WARPS * ROWS, share = (lane >> 2) / WARPS, split = member * SHARES + share;
    const int o = o0 + panel;
    float sum[ROWS];
#pragma unroll
    for (int i = 0; i < ROWS; i++) sum[i] = 0;
    const int end = GROUPS * (split + 1) / SPLITS;
    for (int g = GROUPS * split / SPLITS; g < end; g++) {
        const uint32_t at = DOWN ? r->ref[g / F_DOWN_GROUPS] : ref;
        const int index = DOWN ? F_UP_PANELS + g % F_DOWN_GROUPS * F_DOWN_OUTS + o : g * F_UP_OUTS + o;
        const uint8_t *base = a.bank + (size_t)(at & ~REF_2BIT) * 64;
        const act *q = in + (size_t)g * stride;
        if (at & REF_2BIT) panel2_add<ROWS>((const panel2 *)base + index, band, first, q, sum);
        else panel3_add<2, 1, ROWS>((const panel3<2> *)base + index, band, first, q, (float(*)[1])sum);
    }
#pragma unroll
    for (int h = 4 * WARPS; h < 32; h *= 2)
#pragma unroll
        for (int i = 0; i < ROWS; i++) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], h);
    if (WARPS == 1) {
        if (split == 0)
#pragma unroll
            for (int i = 0; i < ROWS; i++) out[panel * NABI_ROWS + band * 8 + i] = sum[i];
        return;
    }
    if (share == 0)
#pragma unroll
        for (int i = 0; i < ROWS; i++) part[panel][member][band * 8 + first + i] = sum[i];
    __syncthreads();
    if (member == 0) {
        float s[WARPS];
#pragma unroll
        for (int w = 0; w < WARPS; w++) s[w] = part[panel][w][lane];
#pragma unroll
        for (int h = WARPS / 2; h > 0; h /= 2)
#pragma unroll
            for (int w = 0; w < h; w++) s[w] = s[2 * w] + s[2 * w + 1];
        out[panel * NABI_ROWS + lane] = s[0];
    }
}

struct moe_shape { int router, up, down; }; /* blocks */
template <int UP_PANELS, int DOWN_PANELS> __host__ __device__ constexpr moe_shape moe_blocks(int k) {
    return {k * F_ROUTER_BLOCKS, k * (F_SLOTS * F_UP_OUTS / UP_PANELS), k * (F_DOWN_OUTS / DOWN_PANELS)};
}

/* Blocks: router, gate and up (the shared expert first: it needs no route), down. A kernel with roles of its own before
 * these calls it once x and the codes are complete. first: index of block 0. */
template <int UP_WARPS, int DOWN_WARPS>
__device__ __forceinline__ void moe_fast_block(const moe_fast &a, int b) {
    enum { UP_PANELS = BLOCK / 32 / UP_WARPS, DOWN_PANELS = BLOCK / 32 / DOWN_WARPS, HALF = F_UP_OUTS / 2, GROUP = NABI_COLS / NABI_ROWS };
    const moe_shape n = moe_blocks<UP_PANELS, DOWN_PANELS>(a.k);
    if (b < n.router) {
        route_block(a, b);
        return;
    }
    b -= n.router;
    if (b < n.up) {
        const int per_slot = F_UP_OUTS / UP_PANELS, slot = (b / a.k / per_slot + F_TOP_K) % F_SLOTS;
        const int t = b % a.k, o = b / a.k % per_slot * UP_PANELS;
        const moe_route *r = a.routes + t;
        uint32_t ref;
        if (slot == F_TOP_K) ref = a.refs[F_EXPERTS];
        else {
            wait_for(&a.flags[t].route_ready, a.epoch);
            ref = r->ref[slot];
        }
        float *out = a.mid + ((size_t)(o / HALF * a.k + t) * F_SLOTS + slot) * F_INTER + o % HALF * NABI_ROWS;
        expert_products<false, UP_WARPS, UP_PANELS>(a, r, ref, o, a.in + t, a.in_stride, out);

        const int group = slot * F_DOWN_GROUPS + o % HALF / GROUP;
        if (!last_block(&a.flags[t].group[group], 2 * GROUP / UP_PANELS)) return;
        if (slot == F_TOP_K) wait_for(&a.flags[t].route_ready, a.epoch);
        if (threadIdx.x < 32) {
            act_args next = {};
            next.k = a.k, next.groups = F_CODES, next.variants = 1, next.hadamard = 1, next.qmax = NABI3_QMAX;
            next.gate_up = a.mid, next.stride = 1;
            act *codes = a.codes + (size_t)t * F_CODES_STRIDE;
            act_group<SRC_SWIGLU>(next, codes - t, group, t, 0, threadIdx.x);
            if (threadIdx.x == 0) codes[group].ax *= r->weight[slot];
        }
        __syncthreads();
        if (last_block(&a.flags[t].coded, F_CODES)) raise_flag(&a.flags[t].codes_ready, a.epoch);
        return;
    }
    b -= n.up;
    const int t = b % a.k, o = b / a.k * DOWN_PANELS;
    wait_for(&a.flags[t].codes_ready, a.epoch);
    expert_products<true, DOWN_WARPS, DOWN_PANELS>(a, a.routes + t, 0, o, a.codes + (size_t)t * F_CODES_STRIDE, 1,
                                                   a.y + (size_t)t * F_HIDDEN + o * NABI_ROWS);
}

template <int UP_WARPS, int DOWN_WARPS>
__global__ void moe_fast_kernel(moe_fast a, int first) { moe_fast_block<UP_WARPS, DOWN_WARPS>(a, blockIdx.x + first); }

/* flow: one launch. Otherwise a launch per role. */
template <int UP_WARPS, int DOWN_WARPS>
void launch_moe_fast(moe_fast &a, cudaStream_t stream, bool flow) {
    const moe_shape n = moe_blocks<4 / UP_WARPS, 4 / DOWN_WARPS>(a.k);
    a.epoch++;
    if (flow) moe_fast_kernel<UP_WARPS, DOWN_WARPS><<<n.router + n.up + n.down, BLOCK, 0, stream>>>(a, 0);
    else {
        moe_fast_kernel<UP_WARPS, DOWN_WARPS><<<n.router, BLOCK, 0, stream>>>(a, 0);
        moe_fast_kernel<UP_WARPS, DOWN_WARPS><<<n.up, BLOCK, 0, stream>>>(a, n.router);
        moe_fast_kernel<UP_WARPS, DOWN_WARPS><<<n.down, BLOCK, 0, stream>>>(a, n.router + n.up);
    }
}

/* ---- sparse attention over PRO-KV ----------------------------------------------------------------------
 *
 * Qwen4's "full_attention" layers are Qwen Sparse Attention: an indexer scores one pooled key per four tokens,
 * and the 16 query heads see the best 512 groups and the unfinished one, at most 2,051 positions at any context.
 *
 * A head has 256 channels. The cache stores it as two heads of 128, so frames, blocks and Q4_0 rows are those of
 * nabi_cuda_ops.cuh: 4 "KV heads" per layer, 576 bytes per position. PRO-KV stores Q4(R (k - mean)). The query must
 * see <q, R (k - mean)> + <q, R mean>. RoPE turns channels 0 .. 63 only, i with i + 32. For the other 192,
 * <q, mean> is the same for all positions, and the softmax does not see a constant. What is left is
 *     sum over i < 32 of  A[i] cos(p, i) + B[i] sin(p, i),
 *     A = q[i] m[i] + q[i+32] m[i+32],   B = q[i+32] m[i] - q[i] m[i+32]:   one pair per lane. */
enum {
    A_HEADS = 16, A_KV = 2, A_DIM = 256, A_SHARE = A_HEADS / A_KV, A_TURN = 32,
    I_HEADS = 4, I_DIM = 128, I_RATIO = 4, I_BUDGET = 512, /* groups */
    A_ROWS = (2 * A_HEADS + 2 * A_KV) * A_DIM + (I_HEADS + 1) * I_DIM, /* 9856 outputs: q and gate by head, k, v, index q, k */
    A_PARTS = 128 /* warps per key head */, A_JOIN = A_PARTS / (BLOCK / 32) /* what a block leaves */,
    I_BINS = 1024, I_ID_BITS = 18, I_MAX_GROUPS = 1 << I_ID_BITS /* up to 1,048,576 positions */
};

struct alignas(128) qsa_flags {
    int scored, collected, candidates, pad0[29];
    int bin, need, picks, pad1[29];
    int cut_ready, picks_ready, pad2[30];
    int part[A_KV], pad3[30];
    int att_ready[A_KV], pad4[30];
};

struct qsa_args {
    const float *y;           /* [k][A_ROWS], the product of the stacked projections */
    const float *norm_q, *norm_k, *norm_iq, *norm_ik;
    const float *mean;        /* [A_KV][A_DIM] of this layer, before RoPE; zeros: plain Q4_0 */
    const float *turn;        /* [positions][2][A_TURN]: cos, sin */
    const uint32_t *pages;    /* frames in position order */
    kv_cache kv;              /* Q4_0 or Q8_0, kv_heads = 2 * A_KV */
    uint8_t *pool;            /* pooled keys, blocks of kv_block(QUANT) in order */
    float *pool_tail;         /* [I_RATIO][I_DIM] the unfinished group */
    float *q;                 /* [k][A_HEADS][A_DIM] */
    float *iq;                /* [k][I_HEADS][I_DIM] */
    float *scores;            /* [k][score_stride] */
    uint32_t *hist;           /* [k][I_BINS], 0 between launches */
    int32_t *cand;            /* [k][score_stride] */
    int32_t *pick;            /* [k][I_BUDGET], rising */
    float *part;              /* [k][A_HEADS][A_JOIN][A_DIM] */
    float2 *stat;             /* [k][A_HEADS][A_JOIN] */
    float *out;               /* [k][A_HEADS * A_DIM], gated */
    const float *ones;        /* [A_HEADS * A_DIM] */
    act *codes;               /* [32][code_stride] for o_proj */
    qsa_flags *flags;         /* [k] */
    int32_t score_stride, code_stride, layer, k, seen, epoch;
};

template <int QUANT = NABI_CUDA_KV_Q4> __device__ __forceinline__ uint8_t *kv_row_block(const kv_cache &kv, uint32_t frame, int layer, int value, int half_head) {
    return (uint8_t *)(kv.data + (size_t)frame * kv.frame) + ((size_t)(2 * layer + value) * kv.kv_heads + half_head) * kv_block(QUANT);
}
template <int QUANT> __device__ __forceinline__ void put_row(uint8_t *block, int slot, const float x[4], int lane) {
    if (QUANT == NABI_CUDA_KV_Q4) {
#pragma unroll
        for (int j = 0; j < 4; j++)
            kv_put_q4(block + slot * (DIM / 2) + 16 * j, (__half *)(block + PAGE * (DIM / 2)) + slot * KV_GROUPS + j, x[j], lane);
    } else if (QUANT == NABI_CUDA_KV_Q8) {
#pragma unroll
        for (int j = 0; j < 4; j++)
            kv_put_q8((int8_t *)block + slot * DIM + 32 * j, (__half *)(block + PAGE * DIM) + slot * KV_GROUPS + j, x[j], lane);
    } else
#pragma unroll
        for (int j = 0; j < 4; j++) ((__half *)block)[slot * DIM + 32 * j + lane] = __float2half_rn(x[j]);
}

/* A warp per head and token, and one more that pools the index keys of all tokens in order. */
template <int QUANT>
__global__ void qsa_put_kernel(qsa_args a) {
    enum { UNITS = A_HEADS + 2 * A_KV + I_HEADS };
    const int unit = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (unit > a.k * UNITS) return;
    if (unit == a.k * UNITS) {
        for (int t = 0; t < a.k; t++) {
            const float *from = a.y + (size_t)t * A_ROWS + (2 * A_HEADS + 2 * A_KV) * A_DIM + I_HEADS * I_DIM + lane;
            const int p = a.seen + t, at = p % I_RATIO, g = p / I_RATIO;
#pragma unroll
            for (int j = 0; j < 4; j++) a.pool_tail[at * I_DIM + 32 * j + lane] = from[32 * j];
            if (at != I_RATIO - 1) continue;
            float x[4], sq = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                x[j] = from[32 * j];
                for (int i = 0; i < I_RATIO - 1; i++) x[j] += a.pool_tail[i * I_DIM + 32 * j + lane];
                x[j] *= 1.0f / I_RATIO, sq += x[j] * x[j];
            }
            const float scale = 1.0f / sqrtf(warp_sum(sq) / I_DIM + 1e-6f);
#pragma unroll
            for (int j = 0; j < 4; j++) x[j] *= scale * a.norm_ik[32 * j + lane];
            const float *turn = a.turn + (size_t)g * I_RATIO * 2 * A_TURN + lane; /* of the group's first token */
            const float c = turn[0], s = turn[A_TURN], lo = x[0], hi = x[1];
            x[0] = lo * c - hi * s, x[1] = hi * c + lo * s;
            put_row<QUANT>(a.pool + (size_t)(g / PAGE) * kv_block(QUANT), g % PAGE, x, lane);
        }
        return;
    }
    const int t = unit / UNITS, head = unit % UNITS, p = a.seen + t;
    const float *y = a.y + (size_t)t * A_ROWS;
    const bool index = head >= A_HEADS + 2 * A_KV, value = head >= A_HEADS + A_KV && !index, key = head >= A_HEADS && !index && !value;
    const int n = index ? 4 : 8;
    const float *from = head < A_HEADS ? y + 2 * head * A_DIM
        : index ? y + (2 * A_HEADS + 2 * A_KV) * A_DIM + (head - A_HEADS - 2 * A_KV) * I_DIM : y + (A_HEADS + head) * A_DIM;
    float x[8], sq = 0;
    for (int j = 0; j < 8; j++) {
        x[j] = j < n ? from[32 * j + lane] : 0.0f;
        sq += x[j] * x[j];
    }
    if (!value) {
        const float *norm = index ? a.norm_iq : key ? a.norm_k : a.norm_q;
        const float scale = 1.0f / sqrtf(warp_sum(sq) / (32 * n) + 1e-6f);
        for (int j = 0; j < n; j++) {
            x[j] *= scale * norm[32 * j + lane];
            if (key) x[j] -= a.mean[((head - A_HEADS) * 8 + j) * 32 + lane];
        }
        const float *turn = a.turn + (size_t)p * 2 * A_TURN + lane;
        const float c = turn[0], s = turn[A_TURN], lo = x[0], hi = x[1];
        x[0] = lo * c - hi * s, x[1] = hi * c + lo * s;
    }
    if (key || value) {
        const int kv_head = key ? head - A_HEADS : head - A_HEADS - A_KV;
        for (int half = 0; half < 2; half++)
            put_row<NABI_CUDA_KV_Q4>(kv_row_block(a.kv, a.pages[p / PAGE], a.layer, value, 2 * kv_head + half), p % PAGE, x + 4 * half, lane);
    } else {
        float *to = index ? a.iq + ((size_t)t * I_HEADS + head - A_HEADS - 2 * A_KV) * I_DIM : a.q + ((size_t)t * A_HEADS + head) * A_DIM;
        for (int j = 0; j < n; j++) to[32 * j + lane] = x[j];
    }
}

__device__ __forceinline__ int complete_groups(const qsa_args &a, int t) { return (a.seen + t + 1) / I_RATIO; }

/* The m-th largest place in a histogram of I_BINS counts in shared memory. `need` becomes how many of that bin belong
 * to the best m. Bin -1: there are fewer than m in all. */
__device__ __forceinline__ int cut_bin(const uint32_t *hist, uint32_t *sums, int *need) {
    enum { EACH = I_BINS / BLOCK };
    uint32_t mine = 0;
#pragma unroll
    for (int i = 0; i < EACH; i++) mine += hist[threadIdx.x * EACH + i];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t sum = mine;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        const uint32_t next = __shfl_down_sync(0xffffffffu, sum, s);
        if (lane + s < 32) sum += next;
    }
    if (!lane) sums[warp] = sum;
    __syncthreads();
    int left = *need - (int)(sum - mine);
    for (int w = warp + 1; w < BLOCK / 32; w++) left -= sums[w];
    if (threadIdx.x == 0) sums[4] = 0;
    __syncthreads();
    if (left > 0 && left <= (int)mine) {
        int bin = threadIdx.x * EACH + EACH - 1;
        while ((int)hist[bin] < left) left -= hist[bin--];
        sums[4] = bin + 1, sums[5] = left;
    }
    __syncthreads();
    const int bin = (int)sums[4] - 1;
    if (bin >= 0) *need = sums[5];
    __syncthreads();
    return bin;
}

/* Blocks: score_blocks that score and count, then k * collect_blocks that collect. The scores are sums of ReLUs, so
 * their bits rise with them. Of the best 512, those above the bin of the last are safe; the rest are chosen by
 * radix over the remaining 21 bits and, for equal scores, the lower group. picks[] rises, so the attention adds
 * in an order that does not depend on timing. */
enum { QSA_BOTH, QSA_SCORE, QSA_COLLECT };
template <int K, int QUANT, int ROLE>
__device__ __forceinline__ void qsa_index(const qsa_args &a, int score_blocks, int collect_blocks, int b) {
    /* Scores and the final selection use shared memory at different times. Overlay their scratch
     * in the fused benchmark. A split score launch has no bitset and can run more resident blocks. */
    union scratch {
        uint32_t hist[K][I_BINS];
        struct { uint32_t bins[I_BINS], bits[ROLE == QSA_SCORE ? 1 : I_MAX_GROUPS / 32]; } select;
    };
    __shared__ scratch sm;
    __shared__ uint32_t sums[BLOCK];
    const int lane = threadIdx.x & 31, me = threadIdx.x;
    if (ROLE == QSA_SCORE || (ROLE == QSA_BOTH && b < score_blocks)) {
        auto &hist = sm.hist;
#pragma unroll
        for (int t = 0; t < K; t++)
            for (int i = me; i < I_BINS; i += BLOCK) hist[t][i] = 0;
        __syncthreads();
        float4 q[K][I_HEADS];
#pragma unroll
        for (int t = 0; t < K; t++)
#pragma unroll
            for (int h = 0; h < I_HEADS; h++) q[t][h] = ((const float4 *)(a.iq + (t * I_HEADS + h) * I_DIM))[lane];
        const int most = complete_groups(a, K - 1), warps = score_blocks * (BLOCK / 32), w = b * (BLOCK / 32) + (me >> 5);
        const int chunks = (most + NABI_ATT_ROWS - 1) / NABI_ATT_ROWS;
        for (int c = (int)((int64_t)chunks * w / warps), end = (int)((int64_t)chunks * (w + 1) / warps); c < end; c++) {
            uint2 raw[NABI_ATT_ROWS];
            const int g0 = c * NABI_ATT_ROWS;
#pragma unroll
            for (int r = 0; r < NABI_ATT_ROWS; r++)
                raw[r] = kv_load<QUANT>(a.pool + (size_t)((g0 + r) / PAGE) * kv_block(QUANT), (g0 + r) % PAGE, lane);
#pragma unroll
            for (int r = 0; r < NABI_ATT_ROWS; r++) {
                float k[4];
                kv_unpack<QUANT>(raw[r], k);
#pragma unroll
                for (int t = 0; t < K; t++) {
                    float s = 0;
#pragma unroll
                    for (int h = 0; h < I_HEADS; h++) {
                        const float4 &v = q[t][h];
                        s += fmaxf(warp_sum(v.x * k[0] + v.y * k[1] + v.z * k[2] + v.w * k[3]), 0.0f);
                    }
                    const int g = g0 + r;
                    if (lane == 0 && g < complete_groups(a, t)) {
                        a.scores[(size_t)t * a.score_stride + g] = s; /* without the factor 1 / sqrt(128) */
                        atomicAdd(&hist[t][__float_as_uint(s) >> 21], 1u);
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < K; t++)
            for (int i = me; i < I_BINS; i += BLOCK)
                if (hist[t][i]) atomicAdd(&a.hist[t * I_BINS + i], hist[t][i]);
        if (!last_block(&a.flags[0].scored, score_blocks)) return;
        for (int t = 0; t < K; t++) {
            for (int i = me; i < I_BINS; i += BLOCK) hist[0][i] = a.hist[t * I_BINS + i], a.hist[t * I_BINS + i] = 0;
            __syncthreads();
            int need = I_BUDGET;
            const int bin = cut_bin(hist[0], sums, &need);
            if (me == 0) a.flags[t].bin = bin, a.flags[t].need = need;
            if (ROLE == QSA_BOTH) raise_flag(&a.flags[t].cut_ready, a.epoch);
            __syncthreads();
        }
        return;
    }
    if (ROLE == QSA_BOTH) b -= score_blocks;
    uint32_t *bits = sm.select.bits, *hist = sm.select.bins;
    const int t = b % K, part = b / K, groups = complete_groups(a, t);
    qsa_flags *f = a.flags + t;
    const float *scores = a.scores + (size_t)t * a.score_stride;
    int32_t *cand = a.cand + (size_t)t * a.score_stride;
    if (ROLE == QSA_BOTH) wait_for(&f->cut_ready, a.epoch);
    const int bin = f->bin;
    for (int g = (int)((int64_t)groups * part / collect_blocks) + me, end = (int)((int64_t)groups * (part + 1) / collect_blocks); g < end; g += BLOCK)
        if ((int)(__float_as_uint(scores[g]) >> 21) >= bin) cand[atomicAdd(&f->candidates, 1)] = g;
    if (!last_block(&f->collected, collect_blocks)) return;

    const int n = f->candidates;
    int need = f->need;
    const int words = (groups + 32 * BLOCK - 1) / (32 * BLOCK);
    for (int i = me; i < words * BLOCK; i += BLOCK) bits[i] = 0;
    __syncthreads();
    /* A candidate as 21 bits of its score, 18 of the inverted group, and above them whether it is in the bin of the cut.
     * The first eight of a lane stay in registers; more than 1,024 candidates are read again in every round. */
    enum { KEEP = 8 };
    const uint64_t IN_BIN = 1ull << (21 + I_ID_BITS);
    auto load = [&](int g) {
        const uint32_t s = __float_as_uint(scores[g]);
        return (uint64_t)(s & 0x1fffff) << I_ID_BITS | (~(uint32_t)g & (I_MAX_GROUPS - 1)) | ((int)(s >> 21) == bin ? IN_BIN : 0);
    };
    uint64_t kept[KEEP];
    int ids[KEEP];
#pragma unroll
    for (int j = 0; j < KEEP; j++) ids[j] = me + j * BLOCK < n ? cand[me + j * BLOCK] : -1;
#pragma unroll
    for (int j = 0; j < KEEP; j++) kept[j] = ids[j] >= 0 ? load(ids[j]) : 0;
    auto each = [&](auto &&use) {
#pragma unroll
        for (int j = 0; j < KEEP; j++) if (ids[j] >= 0) use(ids[j], kept[j]);
        for (int i = me + KEEP * BLOCK; i < n; i += BLOCK) { const int g = cand[i]; use(g, load(g)); }
    };
    each([&](int g, uint64_t v) { if (!(v & IN_BIN)) atomicOr(&bits[g >> 5], 1u << (g & 31)); });
    __syncthreads();
    if (bin >= 0) { /* 39 bits, ten at a time, the last time nine */
        uint64_t prefix = 0;
        for (int shift = 29; ; shift = shift > 10 ? shift - 10 : 0) {
            const int width = shift ? 10 : 9, mask = (1 << width) - 1;
            const uint64_t want = prefix | IN_BIN >> (shift + width);
            for (int i = me; i < I_BINS; i += BLOCK) hist[i] = 0;
            __syncthreads();
            each([&](int, uint64_t v) { if (v >> (shift + width) == want) atomicAdd(&hist[(int)(v >> shift) & mask], 1u); });
            __syncthreads();
            const int digit = cut_bin(hist, sums, &need);
            const bool all = shift == 0 || (int)hist[digit] == need;
            each([&](int g, uint64_t v) {
                const int d = (int)(v >> shift) & mask;
                if (v >> (shift + width) == want && (d > digit || (all && d == digit))) atomicOr(&bits[g >> 5], 1u << (g & 31));
            });
            __syncthreads();
            if (all) break;
            prefix = prefix << width | digit;
        }
    }
    uint32_t mine = 0;
    for (int i = 0; i < words; i++) mine += __popc(bits[me * words + i]);
    sums[me] = mine;
    __syncthreads();
    int at = 0;
    for (int i = 0; i < me; i++) at += sums[i];
    for (int i = 0; i < words; i++) {
        const int word = me * words + i;
        for (uint32_t v = bits[word]; v; v &= v - 1) a.pick[(size_t)t * I_BUDGET + at++] = word * 32 + __ffs(v) - 1;
    }
    if (me == BLOCK - 1) f->picks = at, f->candidates = 0;
    if (ROLE == QSA_BOTH) raise_flag(&f->picks_ready, a.epoch);
}
template <int K, int QUANT>
__global__ void qsa_index_kernel(qsa_args a, int score_blocks, int collect_blocks, int first) {
    qsa_index<K, QUANT, QSA_BOTH>(a, score_blocks, collect_blocks, blockIdx.x + first);
}

/* Blocks: k * A_KV * A_PARTS / 4 that attend (a warp per token, key head and share of the groups), then
 * k * A_HEADS that join the shares, apply the output gate and make two groups of codes for o_proj. */
enum { QSA_FLOW, QSA_ATTEND, QSA_JOIN, QSA_CONTIG_FLOW };
template <int ROLE, int QUANT = NABI_CUDA_KV_Q4>
__device__ __forceinline__ void qsa_gather(const qsa_args &a, int b) {
    constexpr bool fused = ROLE == QSA_FLOW || ROLE == QSA_CONTIG_FLOW;
    const int lane = threadIdx.x & 31, attend = a.k * A_KV * A_PARTS / (BLOCK / 32);
    if (ROLE == QSA_ATTEND || (fused && b < attend)) {
        const int unit = b * (BLOCK / 32) + (threadIdx.x >> 5), part = unit % A_PARTS;
        const int kv_head = unit / A_PARTS % A_KV, t = unit / A_PARTS / A_KV, seen = a.seen + t + 1, groups = seen / I_RATIO;
        const int picks = ROLE == QSA_FLOW ? a.flags[t].picks : min(groups, (int)I_BUDGET);
        const int chunks = picks + (seen % I_RATIO != 0);
        float q[A_SHARE][8], acc[A_SHARE][8], ca[A_SHARE], cb[A_SHARE], top[A_SHARE], total[A_SHARE];
        const float *m = a.mean + kv_head * A_DIM;
#pragma unroll
        for (int s = 0; s < A_SHARE; s++) {
            const float *from = a.q + ((size_t)t * A_HEADS + kv_head * A_SHARE + s) * A_DIM;
            const float4 lo = ((const float4 *)from)[lane], hi = ((const float4 *)from)[lane + 32];
            q[s][0] = lo.x, q[s][1] = lo.y, q[s][2] = lo.z, q[s][3] = lo.w;
            q[s][4] = hi.x, q[s][5] = hi.y, q[s][6] = hi.z, q[s][7] = hi.w;
            const float x = from[lane], y = from[lane + A_TURN], mx = m[lane], my = m[lane + A_TURN];
            ca[s] = x * mx + y * my, cb[s] = y * mx - x * my;
#pragma unroll
            for (int i = 0; i < 8; i++) acc[s][i] = 0;
            top[s] = -INFINITY, total[s] = 0;
        }
        for (int c = chunks * part / A_PARTS, end = chunks * (part + 1) / A_PARTS; c < end; c++) {
            const int g = c == picks ? groups : groups <= I_BUDGET ? c : a.pick[(size_t)t * I_BUDGET + c];
            const int used = c < picks ? I_RATIO : seen % I_RATIO;
            const uint32_t page = g / (PAGE / I_RATIO), frame = ROLE == QSA_FLOW ? a.pages[page] : page;
            const int r0 = g % (PAGE / I_RATIO) * I_RATIO;
            const uint8_t *keys = kv_row_block<QUANT>(a.kv, frame, a.layer, 0, 2 * kv_head);
            const uint8_t *values = kv_row_block<QUANT>(a.kv, frame, a.layer, 1, 2 * kv_head);
            const float *turn = a.turn + (size_t)g * I_RATIO * 2 * A_TURN + lane;
            uint2 kb[I_RATIO][2], vb[I_RATIO][2];
#pragma unroll
            for (int r = 0; r < I_RATIO; r++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    kb[r][h] = kv_load<QUANT>(keys + h * kv_block(QUANT), r0 + r, lane);
                    vb[r][h] = kv_load<QUANT>(values + h * kv_block(QUANT), r0 + r, lane);
                }
            float w[A_SHARE][I_RATIO];
#pragma unroll
            for (int r = 0; r < I_RATIO; r++) {
                float k[8];
                kv_unpack<QUANT>(kb[r][0], k), kv_unpack<QUANT>(kb[r][1], k + 4);
                const float cosine = turn[r * 2 * A_TURN], sine = turn[r * 2 * A_TURN + A_TURN];
#pragma unroll
                for (int s = 0; s < A_SHARE; s++) {
                    float v = __fmaf_rn(cb[s], sine, ca[s] * cosine);
#pragma unroll
                    for (int i = 0; i < 8; i++) v = __fmaf_rn(q[s][i], k[i], v);
                    w[s][r] = v;
                }
            }
#pragma unroll
            for (int s = 0; s < A_SHARE; s++) {
                float high = top[s];
#pragma unroll
                for (int r = 0; r < I_RATIO; r++) {
                    const float score = warp_sum(w[s][r]) * 0.0625f; /* 1 / sqrt(256) */
                    w[s][r] = r < used ? score : -INFINITY;
                    high = fmaxf(high, w[s][r]);
                }
                const float f = expf(top[s] - high);
                top[s] = high, total[s] *= f;
#pragma unroll
                for (int i = 0; i < 8; i++) acc[s][i] *= f;
#pragma unroll
                for (int r = 0; r < I_RATIO; r++) w[s][r] = expf(w[s][r] - high), total[s] += w[s][r];
            }
#pragma unroll
            for (int r = 0; r < I_RATIO; r++) {
                if (r >= used) break;
                float x[8];
                kv_unpack<QUANT>(vb[r][0], x), kv_unpack<QUANT>(vb[r][1], x + 4);
#pragma unroll
                for (int s = 0; s < A_SHARE; s++)
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[s][i] = __fmaf_rn(w[s][r], x[i], acc[s][i]);
            }
        }
        /* the four warps of a block join their shares, a head at a time */
        __shared__ float2 stat[BLOCK / 32][A_SHARE];
        __shared__ float4 mine[BLOCK / 32][2][32];
        const int warp = threadIdx.x >> 5;
        if (lane == 0)
#pragma unroll
            for (int s = 0; s < A_SHARE; s++) stat[warp][s] = make_float2(top[s], total[s]);
        __syncthreads();
#pragma unroll
        for (int s = 0; s < A_SHARE; s++) {
            float high = -INFINITY, sum = 0;
#pragma unroll
            for (int w = 0; w < BLOCK / 32; w++) high = fmaxf(high, stat[w][s].x);
#pragma unroll
            for (int w = 0; w < BLOCK / 32; w++) sum += stat[w][s].y > 0 ? expf(stat[w][s].x - high) * stat[w][s].y : 0.0f;
            const float f = total[s] > 0 ? expf(top[s] - high) : 0.0f; /* an empty share has no largest score */
            mine[warp][0][lane] = make_float4(acc[s][0] * f, acc[s][1] * f, acc[s][2] * f, acc[s][3] * f);
            mine[warp][1][lane] = make_float4(acc[s][4] * f, acc[s][5] * f, acc[s][6] * f, acc[s][7] * f);
            __syncthreads();
            if (warp < 2) {
                const float4 u = mine[0][warp][lane], v = mine[1][warp][lane], x = mine[2][warp][lane], y = mine[3][warp][lane];
                const size_t to = ((size_t)t * A_HEADS + kv_head * A_SHARE + s) * A_JOIN + part / (BLOCK / 32);
                ((float4 *)(a.part + to * A_DIM))[warp * 32 + lane] =
                    make_float4((u.x + v.x) + (x.x + y.x), (u.y + v.y) + (x.y + y.y), (u.z + v.z) + (x.z + y.z), (u.w + v.w) + (x.w + y.w));
                if (threadIdx.x == 0) a.stat[to] = make_float2(high, sum);
            }
            __syncthreads();
        }
        const int kv0 = b * (BLOCK / 32) / A_PARTS % A_KV, t0 = b * (BLOCK / 32) / A_PARTS / A_KV; /* of the whole block */
        if (fused && last_block(&a.flags[t0].part[kv0], A_JOIN)) raise_flag(&a.flags[t0].att_ready[kv0], a.epoch);
        return;
    }
    if (fused) b -= attend;
    const int t = b % a.k, head = b / a.k, me = threadIdx.x;
    if (fused) wait_for(&a.flags[t].att_ready[head / A_SHARE], a.epoch);
    const size_t from = ((size_t)t * A_HEADS + head) * A_JOIN;
    __shared__ float factor[A_JOIN];
    float total = 0, x[2] = {0, 0};
    static_assert(A_JOIN == 32, "a lane per share");
    {
        const float2 s = a.stat[from + lane];
        const float top = warp_max(s.x); /* by all lanes, also those of empty shares */
        const float f = s.y > 0 ? expf(s.x - top) : 0.0f;
        if (me < A_JOIN) factor[me] = f;
        total = warp_sum(f * s.y);
    }
    __syncthreads();
#pragma unroll 8
    for (int p = 0; p < A_JOIN; p++)
#pragma unroll
        for (int i = 0; i < 2; i++) x[i] = __fmaf_rn(factor[p], a.part[(from + p) * A_DIM + i * BLOCK + me], x[i]);
    /* The runner projects queries and gates separately from K, V and the indexer. */
    const float *gate = a.y + (size_t)t * (ROLE == QSA_FLOW ? A_ROWS : 2 * A_HEADS * A_DIM) + (2 * head + 1) * A_DIM + me;
    float *out = a.out + ((size_t)t * A_HEADS + head) * A_DIM + me;
#pragma unroll
    for (int i = 0; i < 2; i++) out[i * BLOCK] = x[i] / total / (1.0f + expf(-gate[i * BLOCK]));
    __syncthreads();
    if (me < 64) {
        act_args next = {};
        next.k = a.k, next.groups = A_HEADS * A_DIM / NABI_COLS, next.variants = 1, next.hadamard = 1, next.qmax = NABI3_QMAX;
        next.in = a.out, next.out = a.out, next.weight = a.ones, next.stride = a.code_stride;
        act_group<SRC_RESIDUAL>(next, a.codes, 2 * head + (me >> 5), t, 0, lane);
    }
}
__global__ void qsa_gather_kernel(qsa_args a, int first) { qsa_gather<QSA_FLOW>(a, blockIdx.x + first); }
template <int ROLE, int QUANT = NABI_CUDA_KV_Q4>
__global__ void qsa_gather_contiguous_kernel(qsa_args a) { qsa_gather<ROLE, QUANT>(a, blockIdx.x); }

} /* namespace */

#endif
