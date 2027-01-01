/*
 * The Qwen4 runner's persistent sparse state. A layer owns contiguous Q4 or Q8 frames
 * (QUANT, no page table) and Q8 pooled index keys. Only the current pass is FP32.
 */
#ifndef NABI_QWEN4_PROKV_CUH
#define NABI_QWEN4_PROKV_CUH

#include "nabi_qwen4_moe_fast.cuh"
#include "nabi_qwen4_ops.cuh"
#include <algorithm>

namespace {

enum { Q4_CALIB = 16, Q4_KV_WIDTH = A_KV * A_DIM };
static_assert(A_DIM == 2 * DIM && (int)I_DIM == (int)DIM && PAGE % I_RATIO == 0, "whole KV blocks");
static_assert((int)Q4_GROUP == (int)I_RATIO && (int)Q4_BUDGET == (int)I_BUDGET &&
              (int)Q4_INDEX_DIM == (int)I_DIM && (int)Q4_HEAD_DIM == (int)A_DIM &&
              (int)Q4_KV_HEADS == (int)A_KV && (int)Q4_HEADS == (int)A_HEADS, "Qwen4 attention shape");

struct q4_pro_cache {
    kv_cache kv;
    __half *calib;  /* [Q4_CALIB][2][256], normalized, before rotation */
    float *mean;    /* [2][256], zero until the first Q4_CALIB tokens have been consumed */
    uint8_t *pool;  /* [ceil(groups / PAGE)][KV_Q8_BLOCK] */
};

__host__ inline size_t q4_pro_bytes(int positions, int quant = NABI_CUDA_KV_Q4) {
    return (size_t)((positions + PAGE - 1) / PAGE) * 2 * A_KV * 2 * kv_block(quant);
}
__host__ inline size_t q4_pool_bytes(int positions) {
    return (size_t)((positions / I_RATIO + PAGE - 1) / PAGE) * KV_Q8_BLOCK;
}

template <int QUANT> __device__ __forceinline__ void q4_pro_store(kv_cache kv, const float *rope, int p, int h, int value,
                                               int lane, float x[8]) {
    if (!value) {
        const float *turn = rope + (size_t)p * Q4_ROPE_DIM;
        const float lo = x[0], hi = x[1];
        x[0] = q4_rotate(lo, hi, lane, turn);
        x[1] = q4_rotate(hi, lo, lane + A_TURN, turn);
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
        put_row<QUANT>(kv_row_block<QUANT>(kv, p / PAGE, 0, value, 2 * h + i), p % PAGE, x + 4 * i, lane);
}

/* One block per token and KV head. Normalize before centering or rotating,
 * with the same reduction as the reference. Two warps then pack K and V.
 * The calibration keys use the same precision as the later refit. */
template <int QUANT = NABI_CUDA_KV_Q4> __device__ __forceinline__ void q4_pro_put_block(q4_pro_cache cache, q4_norm_args key, const float *values, int b) {
    __shared__ float normalized[A_DIM];
    const int t = b / A_KV, h = b % A_KV, p = key.pos + t;
    const float *rope = key.rope;
    key.x += b * A_DIM;
    key.y = normalized;
    key.rope = nullptr;
    q4_norm_block(key, 0);
    __syncthreads();
    if (threadIdx.x >= 64) return;
    const int lane = threadIdx.x & 31, value = threadIdx.x >> 5;
    const float *in = value ? values + b * A_DIM : normalized;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int i = h * A_DIM + 32 * j + lane;
        x[j] = in[32 * j + lane];
        if (!value) {
            if (p < Q4_CALIB) {
                const __half v = __float2half_rn(x[j]);
                cache.calib[p * Q4_KV_WIDTH + i] = v;
                x[j] = __half2float(v);
            } else x[j] -= cache.mean[i];
        }
    }
    q4_pro_store<QUANT>(cache.kv, rope, p, h, value, lane, x);
}

/* Called before attending to position 16 (zero based). Even for a 32-token
 * prefill, the first 16 queries have already attended to uncentered keys. */
template <int QUANT = NABI_CUDA_KV_Q4> __global__ void q4_pro_fit_kernel(q4_pro_cache cache, const float *rope) {
    const int h = blockIdx.x, lane = threadIdx.x;
    const __half *from = cache.calib + h * A_DIM + lane;
    float mean[8] = {};
    for (int t = 0; t < Q4_CALIB; t++)
#pragma unroll
        for (int j = 0; j < 8; j++) mean[j] += __half2float(from[t * Q4_KV_WIDTH + j * 32]);
#pragma unroll
    for (int j = 0; j < 8; j++) cache.mean[h * A_DIM + j * 32 + lane] = (mean[j] /= Q4_CALIB);
    for (int t = 0; t < Q4_CALIB; t++) {
        float x[8];
#pragma unroll
        for (int j = 0; j < 8; j++) x[j] = __half2float(from[t * Q4_KV_WIDTH + j * 32]) - mean[j];
        q4_pro_store<QUANT>(cache.kv, rope, t, h, 0, lane, x);
    }
}

/* Pool the four raw keys before RMSNorm and RoPE. A finished group occupies
 * 128 signed bytes and four binary16 scales. The incomplete tail stays FP32. */
__device__ __forceinline__ void q4_pool_q8_block(const q4_index_args &a, uint8_t *pool, int b) {
    __shared__ float part[4];
    const int g = a.pos / I_RATIO + b, i = threadIdx.x;
    const float v = q4_index_key_element<true>(a, g, part);
    uint8_t *block = pool + (size_t)(g / PAGE) * KV_Q8_BLOCK;
    kv_put_q8((int8_t *)block + (g % PAGE) * I_DIM + (i & ~31),
              (__half *)(block + PAGE * I_DIM) + (g % PAGE) * KV_GROUPS + (i >> 5), v, i & 31);
}

/* Cover the entire prefill batch in two launches. K queries share a load of
 * each packed index key. Each tile retains its own causal limit and scratch. */
template <int K, int ROLE>
__global__ void q4_index_q8_kernel(qsa_args a) {
    const int blocks = gridDim.x / (a.k / K), first = blockIdx.x / blocks * K;
    a.k = K, a.seen += first;
    a.iq += first * I_HEADS * I_DIM;
    a.scores += first * a.score_stride, a.cand += first * a.score_stride;
    a.hist += first * I_BINS, a.flags += first, a.pick += first * I_BUDGET;
    qsa_index<K, NABI_CUDA_KV_Q8, ROLE>(a, blocks, blocks / K, blockIdx.x % blocks);
}
template <int K, int ROLE>
inline int q4_index_blocks(int pos, int k) {
    const int groups = (pos + k) / I_RATIO;
    if (ROLE == QSA_SCORE) return k / K * std::max(1, std::min(192, groups / 64));
    return k * std::max(1, std::min(64, groups / 1024));
}

} /* namespace */
#endif
