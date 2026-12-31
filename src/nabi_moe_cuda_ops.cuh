/*
 * nabi_moe_cuda_ops.cuh - the mixture of experts of version 4 files, for src/nabi_cuda_engine.cu.
 *
 * A layer runs in three launches where a dense one has two:
 *
 *     router_kernel        h -> route[k]: the chosen experts and their weights
 *     moe_kernel<UP>       [gate, up][k][top_k * inter], every chosen expert at its place ("slot")
 *     moe_kernel<DOWN>     [k][hidden]
 *
 * Side by side, the outputs of the chosen experts look like one dense MLP of width top_k * inter, so act_kernel
 * makes the codes for DOWN as it does for a dense model; with SRC_MOE it also multiplies their scales by the
 * weight of the expert. DOWN is then one product over all slots, whose sum over the input groups is
 * the sum over the experts too.
 *
 * Every token has blocks of its own and reads its own experts, so its bits do not depend on the batch.
 */
#ifndef NABI_MOE_CUDA_OPS_CUH
#define NABI_MOE_CUDA_OPS_CUH

#include "nabi3_cuda_ops.cuh"

namespace {

/* ---- router --------------------------------------------------------------------------- */

struct router_args {
    const uint16_t *router; /* [experts][128 * groups] BF16 */
    const float *x;         /* [k][128 * groups], before RMSNorm */
    const float *weight;    /* of the norm */
    float inv_n, eps;
    int32_t k, groups, experts, top_k;
    int32_t stride;         /* router_stride(experts) */
    float *logits;          /* [k][stride] */
    int32_t *arrived;       /* [k], 0 between launches */
    route *routes;          /* [k] */
};

/* Logits of a token fill whole 128-byte lines: the block that ranks them must not find a line in its L1 cache
 * that it read for another token, before these logits were written. */
constexpr int router_stride(int experts) { return (experts + 31) & ~31; }

__device__ __forceinline__ float bf16_low(uint32_t x) { return __int_as_float((int)(x << 16)); }
__device__ __forceinline__ float bf16_high(uint32_t x) { return __int_as_float((int)(x & 0xffff0000u)); }

/* A warp per expert and token. The last block of a token ranks its logits: as in nabi3_moe_route(), equal
 * logits go by the lower id, and a logit that is not finite gives experts 0 .. top_k - 1 and NaN weights. */
__global__ void router_kernel(router_args a) {
    __shared__ float best[NABI_MOE_TOP_K_MAX];
    __shared__ uint32_t id[NABI_MOE_TOP_K_MAX];
    const int per_token = gridDim.x / a.k, t = blockIdx.x / per_token, lane = threadIdx.x & 31;
    const int e = blockIdx.x % per_token * (BLOCK / 32) + (threadIdx.x >> 5), cols = a.groups * NABI_COLS;
    float *logits = a.logits + (size_t)t * a.stride;

    if (e < a.experts) {
        const float4 *x = (const float4 *)(a.x + (size_t)t * cols) + lane, *w = (const float4 *)a.weight + lane;
        const uint2 *row = (const uint2 *)(a.router + (size_t)e * cols) + lane;
        float sum = 0, sq = 0;
        for (int g = 0; g < a.groups; g++) {
            const float4 h = x[g * 32], n = w[g * 32];
            const uint2 r = row[g * 32];
            sum = __fmaf_rn(h.x * n.x, bf16_low(r.x), sum);
            sum = __fmaf_rn(h.y * n.y, bf16_high(r.x), sum);
            sum = __fmaf_rn(h.z * n.z, bf16_low(r.y), sum);
            sum = __fmaf_rn(h.w * n.w, bf16_high(r.y), sum);
            sq = __fmaf_rn(h.x, h.x, sq), sq = __fmaf_rn(h.y, h.y, sq);
            sq = __fmaf_rn(h.z, h.z, sq), sq = __fmaf_rn(h.w, h.w, sq);
        }
        sum = warp_sum(sum), sq = warp_sum(sq);
        if (lane == 0) logits[e] = sum * (1.0f / sqrtf(__fmaf_rn(sq, a.inv_n, a.eps)));
    }
    if (!last_block(&a.arrived[t], per_token)) return;

    bool finite = true;
    for (int i = threadIdx.x; i < a.experts; i += BLOCK) {
        const float mine = logits[i];
        int rank = 0;
        for (int j = 0; j < a.experts; j++) {
            const float v = logits[j];
            finite = finite && fabsf(v) <= FLT_MAX;
            rank += v > mine || (v == mine && j < i);
        }
        if (rank < a.top_k) best[rank] = mine, id[rank] = (uint32_t)i;
    }
    __syncthreads();
    const int s = threadIdx.x;
    if (s >= a.top_k) return; /* top_k <= experts, so the others have seen every logit */
    route *to = a.routes + t;
    if (!finite) {
        to->id[s] = (uint32_t)s, to->weight[s] = NAN;
        return;
    }
    float total = 0;
    for (int i = 0; i < a.top_k; i++) total += expf(best[i] - best[0]);
    to->id[s] = id[s], to->weight[s] = expf(best[s] - best[0]) / total;
}

/* ---- experts --------------------------------------------------------------------------- */

enum { MOE_UP, MOE_DOWN };

/* A bank is [experts][groups of one][outs of one], each expert an ordinary matrix. UP: gate, then up. */
struct moe_args {
    const nabi_panel *bank;
    const route *routes;
    float *y;
    int32_t k, stride;       /* tokens; tokens per group in acts */
    int32_t groups;          /* input groups of a token: those of an expert, DOWN: times top_k */
    int32_t outs;            /* output panels of a token: hidden / 32, UP: 2 * top_k * inter / 32 */
    int32_t expert_groups, expert_outs, top_k;
    float inv_n, eps;        /* as in struct job */
};

/* gemv3_kernel for K = 1 with addresses from the route, and the same bits as that kernel would give for the
 * panels put together. blockIdx counts PANELS output panels at a time, token by token.
 * NEXT != NO_ACT needs k = 1, since the counters of `then` are per group. */
template <int SCALES, int PART, int WARPS, int PANELS, int NEXT>
__global__ void moe_kernel(moe_args a, const act *__restrict__ acts, then_act then) {
    enum { ROWS = 8 / WARPS, SHARES = SPLITS / WARPS, GROUP = NABI_COLS / NABI_ROWS };
    static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4, "a lane has at least two rows");
    static_assert(GROUP % PANELS == 0, "a block is part of one group of 128 outputs");
    __shared__ float part[PANELS][WARPS][NABI_ROWS], part_sq[PANELS][WARPS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int panel = warp / WARPS, member = warp % WARPS, band = lane & 3;
    const int first = (lane >> 2) % WARPS * ROWS, share = (lane >> 2) / WARPS, split = member * SHARES + share;
    const int blocks = a.outs / PANELS, t = blockIdx.x / blocks, o = blockIdx.x % blocks * PANELS + panel;
    const route *r = a.routes + t;
    const panel3<SCALES> *bank = (const panel3<SCALES> *)a.bank;
    const size_t expert = (size_t)a.expert_groups * a.expert_outs; /* panels */

    const int half_outs = a.outs / 2, place = o % half_outs;
    if (PART == MOE_UP) {
        const int each = a.expert_outs / 2; /* output panels of gate, and of up */
        bank += r->id[place / each] * expert + o / half_outs * each + place % each;
    } else {
        bank += o;
    }

    float sum[ROWS][1], sq = 0;
#pragma unroll
    for (int i = 0; i < ROWS; i++) sum[i][0] = 0;
    const int end = a.groups * (split + 1) / SPLITS;
    for (int g = a.groups * split / SPLITS; g < end; g++) {
        const act *__restrict__ in = acts + (size_t)g * a.stride + t;
        const panel3<SCALES> *p = PART == MOE_UP ? bank + (size_t)g * a.expert_outs
            : bank + r->id[g / a.expert_groups] * expert + (size_t)(g % a.expert_groups) * a.expert_outs;
        panel3_add<SCALES, 1, ROWS>(p, band, first, in, sum);
        sq += in->sq;
    }
#pragma unroll
    for (int h = 4 * WARPS; h < 32; h *= 2) {
        sq += __shfl_xor_sync(0xffffffffu, sq, h);
#pragma unroll
        for (int i = 0; i < ROWS; i++) sum[i][0] += __shfl_xor_sync(0xffffffffu, sum[i][0], h);
    }

    float *out = a.y + (PART == MOE_UP ? ((size_t)(o / half_outs * a.k + t) * half_outs + place)
                                       : ((size_t)t * a.outs + o)) * NABI_ROWS;
    if (WARPS == 1) {
        if (split == 0) {
            const float scale = a.inv_n > 0 ? 1.0f / sqrtf(__fmaf_rn(sq, a.inv_n, a.eps)) : 1.0f;
#pragma unroll
            for (int i = 0; i < ROWS; i++) out[band * 8 + i] = sum[i][0] * scale;
        }
    } else {
        if (share == 0) {
            if (lane == 0) part_sq[panel][member] = sq;
#pragma unroll
            for (int i = 0; i < ROWS; i++) part[panel][member][band * 8 + first + i] = sum[i][0];
        }
        __syncthreads();
        if (member == 0) {
            float s[WARPS], n[WARPS];
#pragma unroll
            for (int w = 0; w < WARPS; w++) s[w] = part[panel][w][lane], n[w] = part_sq[panel][w];
#pragma unroll
            for (int h = WARPS / 2; h > 0; h /= 2)
#pragma unroll
                for (int w = 0; w < h; w++) s[w] = s[2 * w] + s[2 * w + 1], n[w] = n[2 * w] + n[2 * w + 1];
            const float scale = a.inv_n > 0 ? 1.0f / sqrtf(__fmaf_rn(n[0], a.inv_n, a.eps)) : 1.0f;
            out[lane] = s[0] * scale;
        }
    }
    if (NEXT != NO_ACT) {
        const int group = blockIdx.x * PANELS / GROUP % then.next.groups;
        if (last_block(&then.arrived[group], GROUP / PANELS * (PART == MOE_UP ? 2 : 1)) && warp == 0)
            act_group<NEXT == SRC_MOE ? SRC_MOE : SRC_RESIDUAL>(then.next, then.to, group, 0, 0, lane);
    }
}

} /* namespace */

#endif
