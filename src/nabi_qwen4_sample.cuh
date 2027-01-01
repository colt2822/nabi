/*
 * nabi_qwen4_sample.cuh - the next token from a row of logits, on the card: the most likely one, or one drawn with temperature,
 * top-k and top-p as src/nabi_sample.c does it. Nothing of a row goes to the host but the token.
 *
 * Drawing takes up to eight short launches. Nothing is sorted:
 *     top          the largest logit m of the row
 *     cut          three times 11, 11 and 10 bits of the distance m - x: a histogram, and the bin in which the k-th token, or
 *                  the wanted share of the probability, falls. First for top-k, then for top-p among what top-k leaves
 *     pick         an exponential race among the tokens up to the cut: the smallest of E / exp(-(m - x) / T) wins, with
 *                  probability proportional to its weight
 * Distances are 32-bit fixed point with 26 binary places and weights are integers, 2^40 for the best token. So sums do not depend
 * on the order of the additions, and a seed gives the same token every time. Logits that are equal at the cut all stay. Distances
 * from 64 on count as equal; such a token weighs less than 2e-14 up to temperature 2.
 *
 * The random number of a token comes from the seed, the position, the attempt and the id, not from a generator with a state.
 * That is what lets drafts be checked against a drawn token: the draw at a position is the same with and without them.
 */
#ifndef NABI_QWEN4_SAMPLE_CUH
#define NABI_QWEN4_SAMPLE_CUH

#include "nabi3_cuda_ops.cuh"

namespace {

enum { PICK_BLOCKS = 64 /* per row */, DRAW_BINS = 2048, DRAW_NOT_FINITE = -1, DRAW_NOTHING = -2 /* instead of a token */ };
struct pick_part { float top; int32_t id; float mass; int32_t pad; };
struct alignas(128) pick_state { pick_part part[PICK_BLOCKS]; int32_t arrived, pad[31]; };
__device__ __forceinline__ void best_of_block(float &best, int &at, float *top, int32_t *id) {
    top[threadIdx.x] = best, id[threadIdx.x] = at;
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int w = 1; w < BLOCK / 32; w++) {
            const float o = top[32 * w + threadIdx.x];
            const int i = id[32 * w + threadIdx.x];
            if (o > best || (o == best && i < at)) best = o, at = i;
        }
#pragma unroll
        for (int h = 1; h < 32; h *= 2) {
            const float o = __shfl_xor_sync(0xffffffffu, best, h);
            const int i = __shfl_xor_sync(0xffffffffu, at, h);
            if (o > best || (o == best && i < at)) best = o, at = i;
        }
        if (threadIdx.x == 0) top[0] = best, id[0] = at;
    }
    __syncthreads();
    best = top[0], at = id[0];
}
/* Brings the best of every block of row t together. True in the one block that has the result. */
__device__ __forceinline__ bool best_of_row(pick_state *state, int b, float &best, int &at, float *top, int32_t *id) {
    best_of_block(best, at, top, id);
    if (threadIdx.x == 0) state->part[b] = {best, at, 0, 0};
    if (!last_block(&state->arrived, PICK_BLOCKS)) return false;
    best = -INFINITY, at = INT32_MAX;
    if (threadIdx.x < PICK_BLOCKS) best = state->part[threadIdx.x].top, at = state->part[threadIdx.x].id;
    best_of_block(best, at, top, id);
    return true;
}

/* The token of each of k rows of logits, as q4_argmax: equal logits go to the lowest id. PICK_BLOCKS blocks per row; the last one compares. */
__global__ void pick_kernel(const float *logits, int vocab, int32_t *token, pick_state *state) {
    __shared__ float top[BLOCK];
    __shared__ int32_t id[BLOCK];
    const int t = blockIdx.x / PICK_BLOCKS, b = blockIdx.x % PICK_BLOCKS;
    const int from = (int)((int64_t)vocab * b / PICK_BLOCKS), end = (int)((int64_t)vocab * (b + 1) / PICK_BLOCKS);
    const float *x = logits + (size_t)t * vocab;
    float best = -INFINITY;
    int at = vocab;
#pragma unroll 8
    for (int i = from + threadIdx.x; i < end; i += BLOCK) if (x[i] > best) best = x[i], at = i;
    if (best_of_row(state + t, b, best, at, top, id) && threadIdx.x == 0) token[t] = at < vocab ? at : 0;
}

/* ---- drawing ---- */

struct draw_state {
    float top;       /* the largest logit */
    uint32_t cut[2]; /* distances up to this one stay: after top-k, after top-p */
    uint32_t prefix; /* of the cut, the bits that are known */
    unsigned long long need; /* tokens or weight still to come before the cut */
    int32_t arrived, pad;
    unsigned long long bin[DRAW_BINS]; /* all 0 between launches */
};
struct draw_args {
    const float *logits; /* [k][vocab] */
    const unsigned long long *key; /* [k], see draw_key() */
    int32_t vocab, k, top_k;
    float top_p, scale;  /* 1 / temperature; 0: the most likely token */
    int32_t *token;
    pick_state *picks;
    draw_state *state;
};

__device__ __host__ __forceinline__ unsigned long long draw_mix(unsigned long long z) { /* splitmix64 */
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ z >> 27) * 0x94D049BB133111EBull;
    return z ^ z >> 31;
}
__host__ __forceinline__ unsigned long long draw_key(unsigned long long seed, unsigned long long position, unsigned long long attempt) {
    return draw_mix(draw_mix(draw_mix(seed) ^ position) ^ attempt);
}
__device__ __forceinline__ uint32_t draw_distance(float top, float x) {
    const float d = (top - x) * 67108864.0f;
    return d < 4294967040.0f ? (uint32_t)d : 0xffffffffu;
}

__global__ void draw_top_kernel(draw_args a) {
    __shared__ float top[BLOCK];
    __shared__ int32_t id[BLOCK];
    const int t = blockIdx.x / PICK_BLOCKS, b = blockIdx.x % PICK_BLOCKS;
    const int from = (int)((int64_t)a.vocab * b / PICK_BLOCKS), end = (int)((int64_t)a.vocab * (b + 1) / PICK_BLOCKS);
    const float *x = a.logits + (size_t)t * a.vocab;
    float best = -INFINITY;
    int at = a.vocab;
    for (int i = from + threadIdx.x; i < end; i += BLOCK) {
        const float v = x[i] < INFINITY ? x[i] : INFINITY; /* NaN counts as infinite */
        if (v > best) best = v, at = i;
    }
    if (best_of_row(a.picks + t, b, best, at, top, id) && threadIdx.x == 0) a.state[t].top = best, a.state[t].cut[0] = a.state[t].cut[1] = 0xffffffffu;
}

/* BY_WEIGHT: top-p; else top-k. Level 0 to 2. */
template <bool BY_WEIGHT> __global__ void draw_cut_kernel(draw_args a, int level) {
    __shared__ unsigned long long sum[BLOCK], mine[DRAW_BINS / BLOCK];
    const int t = blockIdx.x / PICK_BLOCKS, b = blockIdx.x % PICK_BLOCKS;
    const int from = (int)((int64_t)a.vocab * b / PICK_BLOCKS), end = (int)((int64_t)a.vocab * (b + 1) / PICK_BLOCKS);
    const int shift = level == 0 ? 21 : level == 1 ? 10 : 0, above = level == 1 ? 21 : 10, bins = level == 2 ? 1024 : 2048;
    const float *x = a.logits + (size_t)t * a.vocab;
    draw_state *s = a.state + t;
    const float top = s->top;
    const uint32_t most = BY_WEIGHT ? s->cut[0] : 0xffffffffu, prefix = s->prefix;
    if (top < INFINITY && top > -INFINITY)
        for (int i = from + threadIdx.x; i < end; i += BLOCK) {
            if (!(x[i] > -INFINITY)) continue;
            const uint32_t d = draw_distance(top, x[i]);
            if (d > most || (level && d >> above != prefix)) continue;
            unsigned long long v = 1;
            if (BY_WEIGHT && !(v = (unsigned long long)(expf((x[i] - top) * a.scale) * 1099511627776.0f))) continue;
            atomicAdd(&s->bin[d >> shift & (bins - 1)], v);
        }
    if (!last_block(&s->arrived, PICK_BLOCKS)) return;
    enum { EACH = DRAW_BINS / BLOCK };
    unsigned long long *bin = s->bin + threadIdx.x * EACH, v = 0;
#pragma unroll
    for (int i = 0; i < EACH; i++) v += bin[i];
    sum[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long need = s->need, all = 0;
        for (int i = 0; i < BLOCK; i++) all += sum[i];
        if (!level) {
            need = (unsigned long long)a.top_k;
            if (BY_WEIGHT) need = (unsigned long long)ceil((double)a.top_p * (double)all);
            if (need < 1) need = 1;
        }
        int g = 0, i = 0;
        if (need > all) need = all; /* fewer tokens than k */
        while (g < BLOCK - 1 && sum[g] < need) need -= sum[g++];
        for (int j = 0; j < EACH; j++) mine[j] = s->bin[g * EACH + j];
        while (i < EACH - 1 && mine[i] < need) need -= mine[i++];
        const uint32_t at = (level ? prefix << (above - shift) : 0) | (uint32_t)(g * EACH + i);
        s->prefix = at, s->need = need;
        if (level == 2 && all) s->cut[BY_WEIGHT] = at;
        if (level == 2 && all && !BY_WEIGHT) s->cut[1] = at;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < EACH; i++) bin[i] = 0;
}

__global__ void draw_pick_kernel(draw_args a) {
    __shared__ float top[BLOCK];
    __shared__ int32_t id[BLOCK];
    const int t = blockIdx.x / PICK_BLOCKS, b = blockIdx.x % PICK_BLOCKS;
    const int from = (int)((int64_t)a.vocab * b / PICK_BLOCKS), end = (int)((int64_t)a.vocab * (b + 1) / PICK_BLOCKS);
    const float *x = a.logits + (size_t)t * a.vocab, m = a.state[t].top;
    const uint32_t cut = a.state[t].cut[1];
    const unsigned long long key = a.key[t];
    const bool sound = m < INFINITY && m > -INFINITY;
    float best = -INFINITY;
    int at = a.vocab;
    if (sound)
        for (int i = from + threadIdx.x; i < end; i += BLOCK) {
            float v;
            if (a.scale > 0) {
                if (!(x[i] > -INFINITY) || draw_distance(m, x[i]) > cut) continue;
                const float u = ((float)(draw_mix(key + (unsigned long long)i) >> 1) + 0.5f) * 1.0842021724855044e-19f; /* 2^-63; may round up to 1 */
                v = (x[i] - m) * a.scale - logf(-log1pf(u < 0.99999994f ? -u : -0.99999994f));
            } else if (x[i] == m) v = 0;
            else continue;
            if (v > best) best = v, at = i;
        }
    if (best_of_row(a.picks + t, b, best, at, top, id) && threadIdx.x == 0) a.token[t] = sound ? at : m > 0 ? (int)DRAW_NOT_FINITE : (int)DRAW_NOTHING;
}

void draw(const draw_args &a, cudaStream_t s) {
    const int blocks = a.k * PICK_BLOCKS;
    draw_top_kernel<<<blocks, BLOCK, 0, s>>>(a);
    if (a.scale > 0 && a.top_k > 0 && a.top_k < a.vocab)
        for (int level = 0; level < 3; level++) draw_cut_kernel<false><<<blocks, BLOCK, 0, s>>>(a, level);
    if (a.scale > 0 && a.top_p < 1)
        for (int level = 0; level < 3; level++) draw_cut_kernel<true><<<blocks, BLOCK, 0, s>>>(a, level);
    draw_pick_kernel<<<blocks, BLOCK, 0, s>>>(a);
}

/* ---- what a grammar or a penalty does to a row before the draw ---- */
struct logit_bias { uint32_t id; float add; };
__global__ void logits_mask_kernel(float *x, int vocab, const uint32_t *allowed) { /* a bit per token */
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < vocab; i += gridDim.x * BLOCK)
        if (!(allowed[i >> 5] >> (i & 31) & 1)) x[i] = -INFINITY;
}
__global__ void logits_bias_kernel(float *x, const logit_bias *bias, int n) { /* every id once */
    for (int i = blockIdx.x * BLOCK + threadIdx.x; i < n; i += gridDim.x * BLOCK) x[bias[i].id] += bias[i].add;
}

} /* namespace */
#endif
