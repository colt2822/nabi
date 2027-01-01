/*
 * nabi_qwen4_cuda.cu - Qwen4-35B-A3B from a .nabi file of tools/qwen4_export.py, on one GPU.
 *
 *     nabi_qwen4_cuda --nabi MODEL.nabi --ngram MODEL.ngram [--rows ROWS] [--max-seq N] [--kv pro-q4|pro-q8|fp32] [--keep-cached 1] [--flow 0]
 *     nabi_qwen4_cuda --nabi MODEL.nabi --ngram MODEL.ngram_q4 [--prewarm-ngram 1]
 *
 * reads commands from standard input, a line each, and answers each with a line of JSON. tools/qwen4_run.py has the
 * tokenizer and is the front end. Token files are uint32.
 *
 *     gen N GRAPH SPEC FILE         greedy: N tokens after the prompt in FILE. GRAPH: decode with CUDA Graphs.
 *                                   SPEC: 0 none, 1 a token of the draft layer per pass, 2 up to 3 tokens copied from the
 *                                   text, 3 both, up to 3 tokens. The output stays the same
 *     ppl FILE START COUNT WINDOW [OUT]  sum of -log p over COUNT windows, from an empty state each. OUT: FP32 per token
 *     logits FILE PASS OUT          logits of all positions, fed PASS tokens at a time. OUT: FP32 [tokens][vocab]
 *     trace FILE OUT                streams after the embedding and every layer, of up to 32 tokens: FP32 [41][tokens][8192]
 *     prefill FILE                  reads the prompt twice: once timed, once with a clock on every part
 *     force FILE FROM GRAPH [K] [OUT] feeds tokens from FROM on, K at a time (default 1). For K > 1, some wrong tokens
 *                                   are taken back. OUT: FP32 logits of the tokens that stay
 *     profile FILE FROM             the same without a graph, timed part by part
 *     match FILE                    how many tokens of the prompt in FILE `open` would not have to read again
 *     open FILE LOGITS [CUT ..]     reads a prompt and keeps its state for `next` and for later prompts that start the same way.
 *                                   Goes on from what it has of this prompt. CUT: positions worth returning to, such as the
 *                                   end of a message. LOGITS: file for the FP32 logits of the last token, or -
 *     next ID LOGITS                feeds one token. Both answer with the most likely next token
 *     sampler T K P SEED            how `step` and `pick` choose from now on: temperature, top-k (0: off), top-p. T 0: the most likely token
 *     step ID KEEP SPEC [EDIT]      feeds ID with up to 3 drafts (SPEC as for gen) and answers with one to four tokens. KEEP: how many of
 *                                   the tokens of the last answer were right, ID being the last of them. Drafts change the speed, not the tokens
 *     pick KEEP TRY [EDIT]          takes the first KEEP tokens of the last answer as right and chooses the one after them again
 *     keep KEEP                     the last answer ends after KEEP tokens; for the end of a reply
 *                                   EDIT: a file with what to do to the logits first: uint32 n, kind and m, then n pairs of uint32 id and
 *                                   FP32 to add, then m ids: with kind 1 the only ones allowed, with kind 2 those that are not
 *     warm-save FILE                persist the current PRO-KV prefix and recurrent state
 *     warm-load IDS FILE            restore a prefix and write its token IDs to IDS
 *     forget                        the next `open` reads its whole prompt. So do the commands below
 *     cold                          a 2.25-bit expert of every layer: nabi_225bit_cuda.cuh against the kernel of the engine
 *
 * What runs where:
 *     nabi_qwen4_ops.cuh       hyper-connections, DeltaNet, reference sparse attention, n-gram layer, draft fusion
 *     nabi_qwen4_prokv.cuh     Q4 or Q8 KV cache, Q8 index keys, parallel top-512 and sparse gather
 *     nabi_qwen4_moe_fast.cuh  router and the nine experts of a token, 3.25 and 2.25 bits mixed
 *     nabi3_cuda_ops.cuh       the 3.25-bit attention projections, INT8 activations
 *     nabi_qwen4_sample.cuh    the next token from a row of logits; the logits stay on the card
 *     host                     embedding rows and n-gram rows, copied through pinned memory
 *
 * A pass has 1 to 4 tokens or up to 32. No sum depends on the size of the pass, so neither do the results.
 *
 * CUDA Graphs: a decode pass is about 300 launches. Its graph is captured once; only the kernels that know the position
 * get new arguments in every step (`at_position`). Launches that come and go with the position, index keys of a full group
 * and scores beyond the budget, have graphs of their own.
 */
#include "nabi_qwen4_prokv.cuh"
#include "nabi_225bit_cuda.cuh"
#include "nabi_block.h"
#include "nabi_qwen4_sample.cuh"
#include "nabi_qwen4_session.h"
#include "nabi_qwen4_warm.h"
#if !defined(NABI_QWEN4_SM61)
#include "nabi_qwen4_prefill.cuh"
#include "nabi_cublas_load.h"
#define NABI_QWEN4_BULK 1
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>
#include <zlib.h>

/* New glibc headers turn strtol, and atoi, into a function that systems before 2.38 do not have. */
extern "C" long old_strtol(const char *, char **, int) __asm__("strtol");

static void check(cudaError_t e, int line) {
    if (e == cudaSuccess) return;
    fprintf(stderr, "%s:%d: %s\n", __FILE__, line, cudaGetErrorString(e));
    exit(3);
}
#define CHECK(x) check(x, __LINE__)
#define REQUIRE(ok, ...) do { if (!(ok)) { fprintf(stderr, "error: " __VA_ARGS__); fputc('\n', stderr); exit(2); } } while (0)

typedef panel3<2> P3;
enum { FILE_V5 = 5, DTYPE_BANK = 9, DTYPE_I32 = 10, DTYPE_I64 = 11, FULL_EVERY = 4, PLE_LAYER = 1, PLE_KEEP = 9 };
enum { DTYPE_GRAM_Q4 = 12, GRAM_BF16_BYTES = 2 * Q4_GRAM_DIM };

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

/* ---- kernels that only this program needs ------------------------------------------------------------------- */
namespace {

/* A gated residual and what surrounds it, in one launch. The blocks have roles, in this order; each waits for the one before:
 *     norm    4 K   adds the last block's output to the streams (what it owes) and normalizes them
 *     low     65    z and the injection weights of the coming output
 *     mix     64    input x of the coming block; the last of four blocks makes the codes of its 128 values
 *     rows    ..    BF16 products of x: the gates of DeltaNet, or the index of sparse attention
 *     moe     ..    router, experts and down of nabi_qwen4_moe_fast.cuh
 * Waiting is safe for the reasons given there. With --flow 0 every role is a launch: the same bits without that assumption. */
struct alignas(128) flow_flags {
    int normed, low, mixed, pad0[29];
    int group[16], pad1[16];
    int normed_ready, low_ready, x_ready, pad2[29];
};
struct flow_args {
    q4_hc_norm_args norm;
    const uint16_t *down, *up, *inject; /* inject null: the mixture before a head, without codes */
    float *z, *x;
    act *codes;
    const uint16_t *m[2]; /* of `rows` role, [rows[i]][Q4_HIDDEN] */
    float *y[2];          /* [K][rows[i]] */
    int32_t rows[2];
    const float *ones;
    float *weight;
    flow_flags *flags;
    int32_t stride, epoch;
};
enum { FLOW_LOW = Q4_RANK / 4 + 1, FLOW_MIX = Q4_MIX_BLOCKS, FLOW_JOIN = FLOW_MIX / 16 /* blocks that make a group of codes */ };

template <int K, bool MOE>
__global__ void flow_kernel(flow_args a, moe_fast m, int first) {
    int b = blockIdx.x + first;
    flow_flags *f = a.flags;
    if (b < 4 * K) {
        q4_hc_norm_block(a.norm, b);
        if (last_block(&f->normed, 4 * K)) raise_flag(&f->normed_ready, a.epoch);
        return;
    }
    b -= 4 * K;
    if (b < FLOW_LOW) {
        wait_for(&f->normed_ready, a.epoch);
        if (b || a.inject) q4_hc_low_block<K>({a.down, a.inject, q4_fresh(a.norm.n), a.z, a.weight, K}, b);
        if (last_block(&f->low, FLOW_LOW)) raise_flag(&f->low_ready, a.epoch);
        return;
    }
    b -= FLOW_LOW;
    if (b < FLOW_MIX) {
        wait_for(&f->low_ready, a.epoch);
        q4_hc_mix_block<K>({a.up, q4_fresh(a.z), q4_fresh(a.norm.n), a.x, K}, b);
        if (!a.inject || !last_block(&f->group[b / FLOW_JOIN], FLOW_JOIN)) return;
        if ((threadIdx.x >> 5) < K) {
            act_args e = {};
            e.k = K, e.groups = 16, e.variants = 1, e.hadamard = 1, e.qmax = NABI3_QMAX, e.in = a.x, e.out = a.x, e.weight = a.ones, e.stride = a.stride;
            act_group<SRC_RESIDUAL>(e, a.codes, b / FLOW_JOIN, threadIdx.x >> 5, 0, threadIdx.x & 31);
        }
        __syncthreads();
        if (last_block(&f->mixed, 16)) raise_flag(&f->x_ready, a.epoch);
        return;
    }
    b -= FLOW_MIX;
    wait_for(&f->x_ready, a.epoch);
    if (MOE) {
        m.x = q4_fresh(a.x), m.in = q4_fresh(a.codes);
        moe_fast_block<4, 4>(m, b);
        return;
    }
    int r = b * 4 + (threadIdx.x >> 5), i = 0;
    if (r >= a.rows[0]) r -= a.rows[0], i = 1;
    float y[K];
    q4_row_shared<K>(a.m[i] + (size_t)r * Q4_HIDDEN, q4_fresh(a.x), Q4_HIDDEN, y);
    if ((threadIdx.x & 31) == 0)
#pragma unroll
        for (int t = 0; t < K; t++) a.y[i][t * a.rows[i] + r] = y[t];
}

/* The output of DeltaNet and its codes: a warp per head. */
__global__ void gdn_out_codes_kernel(q4_gdn_args a, act_args e, act *codes) {
    q4_gdn_out_block(a, blockIdx.x);
    act_group<SRC_RESIDUAL>(e, codes, blockIdx.x % 8 * 4 + (threadIdx.x >> 5), blockIdx.x / 8, 0, threadIdx.x & 31);
}

/* q4_attn_kernel and the codes of its output, with the same order of every sum but spread over the card: four blocks per token
 * leave most of it idle. Roles as in flow_kernel, per token:
 *     score   2 x n / 64   q.key of 64 positions for the eight query heads of a key head
 *     weigh   16           softmax of a head
 *     sum     16           a key head, one of the four lanes of the sum over positions, half of the channels
 *     join    8            adds the lanes, applies the gates, makes the codes: two heads */
struct alignas(128) attn_flags {
    int scored, weighed, summed, pad0[29];
    int scores_ready, weights_ready, sums_ready, pad1[29];
};
enum { ATTN_MOST = Q4_BUDGET * Q4_GROUP + Q4_GROUP, ATTN_EACH = 64, ATTN_SHARE = Q4_HEADS / Q4_KV_HEADS };
struct attn_flow_args {
    q4_attn_args a;
    float *scores; /* [k][16][ATTN_MOST], then the weights */
    float *sums;   /* [k][2][4][8][256] */
    act_args e;
    act *codes;
    attn_flags *flags; /* [k] */
    int32_t blocks;    /* of score, per token and key head */
    int32_t epoch, first;
};
__global__ void attn_flow_kernel(attn_flow_args c) {
    const q4_attn_args &a = c.a;
    const int id = threadIdx.x, warp = id >> 5, lane = id & 31;
    const int n_score = a.k * 2 * c.blocks, n_weigh = a.k * 16, n_sum = a.k * 16;
    int b = blockIdx.x + c.first, role = 0, each = 2 * c.blocks;
    if (b >= n_score) b -= n_score, role = 1, each = 16;
    if (role == 1 && b >= n_weigh) b -= n_weigh, role = 2;
    if (role == 2 && b >= n_sum) b -= n_sum, role = 3, each = 8;
    const int t = b / each;
    b %= each;
    attn_flags *f = c.flags + t;
    const int seen = a.pos + t + 1, whole = (a.chosen ? __ldg(a.count + t) : seen / Q4_GROUP) * Q4_GROUP, n = whole + seen % Q4_GROUP;
    const int rest = seen / Q4_GROUP * Q4_GROUP - whole; /* entry j >= whole is token j + rest */
    const int32_t *chosen = a.chosen ? a.chosen + (size_t)t * Q4_BUDGET : nullptr;
    float *scores = c.scores + (size_t)t * Q4_HEADS * ATTN_MOST;
    if (role == 0) {
        enum { KEYS = 2, PARTS = Q4_HEAD_DIM / 32 };
        __shared__ float q[ATTN_SHARE][Q4_HEAD_DIM];
        const int kv = b / c.blocks, from = b % c.blocks * ATTN_EACH;
        for (int i = id; i < ATTN_SHARE * Q4_HEAD_DIM; i += BLOCK) q[i / Q4_HEAD_DIM][i % Q4_HEAD_DIM] = a.q[((size_t)t * Q4_HEADS + kv * ATTN_SHARE) * Q4_HEAD_DIM + i];
        __syncthreads();
        for (int j = from + warp; j < from + ATTN_EACH && j < n; j += 4 * KEYS) {
            float v[KEYS][PARTS], sum[KEYS][ATTN_SHARE];
            const float *key[KEYS];
#pragma unroll
            for (int u = 0; u < KEYS; u++) {
                const int e = j + 4 * u < n ? j + 4 * u : j;
                const size_t token = e < whole ? (chosen ? __ldg(chosen + e / Q4_GROUP) : e / Q4_GROUP) * Q4_GROUP + e % Q4_GROUP : e + rest;
                key[u] = a.keys + (token * Q4_KV_HEADS + kv) * Q4_HEAD_DIM + lane;
            }
#pragma unroll
            for (int u = 0; u < KEYS; u++)
#pragma unroll
                for (int i = 0; i < PARTS; i++) v[u][i] = key[u][32 * i];
#pragma unroll
            for (int u = 0; u < KEYS; u++)
#pragma unroll
                for (int h = 0; h < ATTN_SHARE; h++) sum[u][h] = 0;
#pragma unroll
            for (int i = 0; i < PARTS; i++)
#pragma unroll
                for (int h = 0; h < ATTN_SHARE; h++) {
                    const float x = q[h][32 * i + lane];
#pragma unroll
                    for (int u = 0; u < KEYS; u++) sum[u][h] = q4_mul_add(x, v[u][i], sum[u][h]);
                }
#pragma unroll
            for (int u = 0; u < KEYS; u++)
#pragma unroll
                for (int h = 0; h < ATTN_SHARE; h++) {
                    const float x = q4_mul(q4_warp_sum(sum[u][h]), 0.0625f /* 1 / sqrt(256) */);
                    if (lane == h && j + 4 * u < n) scores[(size_t)(kv * ATTN_SHARE + h) * ATTN_MOST + j + 4 * u] = x;
                }
        }
        if (last_block(&f->scored, 2 * c.blocks)) raise_flag(&f->scores_ready, c.epoch);
    } else if (role == 1) { /* 256 lanes: a thread has two */
        __shared__ float part[8], top[4];
        enum { ROWS = ATTN_MOST / 128 + 1 };
        float w[ROWS], m = -INFINITY, sum[2] = {0, 0};
        wait_for(&f->scores_ready, c.epoch);
        float *x = scores + (size_t)b * ATTN_MOST + id;
#pragma unroll
        for (int i = 0; i < ROWS; i++) w[i] = 128 * i + id < n ? x[128 * i] : -INFINITY;
#pragma unroll
        for (int i = 0; i < ROWS; i++) m = fmaxf(m, w[i]);
#pragma unroll
        for (int h = 1; h < 32; h *= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, h));
        if (lane == 0) top[warp] = m;
        __syncthreads();
        m = fmaxf(fmaxf(top[0], top[1]), fmaxf(top[2], top[3]));
#pragma unroll
        for (int i = 0; i < ROWS; i++)
            if (128 * i + id < n) w[i] = q4_exp(q4_add(w[i], -m)), sum[i & 1] = q4_add(sum[i & 1], w[i]);
#pragma unroll
        for (int i = 0; i < 2; i++) {
            sum[i] = q4_warp_sum(sum[i]);
            if (lane == 0) part[4 * i + warp] = sum[i];
        }
        __syncthreads();
        const float total = q4_add(q4_add(q4_add(part[0], part[1]), q4_add(part[2], part[3])), q4_add(q4_add(part[4], part[5]), q4_add(part[6], part[7])));
#pragma unroll
        for (int i = 0; i < ROWS; i++) if (128 * i + id < n) x[128 * i] = __fdiv_rn(w[i], total);
        if (last_block(&f->weighed, 16)) raise_flag(&f->weights_ready, c.epoch);
    } else if (role == 2) {
        enum { MOST = ATTN_MOST / 4, AHEAD = 16 };
        __shared__ float w[ATTN_SHARE][MOST];
        __shared__ int32_t token[MOST];
        const int kv = b / 8, part = b % 8 / 2, channel = b % 2 * 128 + id, rows = (n - part + 3) / 4; /* entries part + 4 m */
        for (int m = id; m < rows; m += BLOCK) token[m] = 4 * m + part < whole ? (chosen ? chosen[m] : m) * Q4_GROUP + part : 4 * m + part + rest;
        wait_for(&f->weights_ready, c.epoch);
        for (int i = id; i < ATTN_SHARE * rows; i += BLOCK) w[i / rows][i % rows] = scores[(size_t)(kv * ATTN_SHARE + i / rows) * ATTN_MOST + 4 * (i % rows) + part];
        __syncthreads();
        float sum[ATTN_SHARE];
#pragma unroll
        for (int h = 0; h < ATTN_SHARE; h++) sum[h] = 0;
        const float *values = a.values + kv * Q4_HEAD_DIM + channel;
        for (int m = 0; m < rows; m += AHEAD) {
            float v[AHEAD];
#pragma unroll
            for (int u = 0; u < AHEAD; u++) v[u] = values[(size_t)token[m + u < rows ? m + u : m] * Q4_KV_HEADS * Q4_HEAD_DIM];
#pragma unroll
            for (int u = 0; u < AHEAD; u++)
                if (m + u < rows)
#pragma unroll
                    for (int h = 0; h < ATTN_SHARE; h++) sum[h] = q4_mul_add(w[h][m + u], v[u], sum[h]);
        }
        float *to = c.sums + ((size_t)t * 2 + kv) * 4 * ATTN_SHARE * Q4_HEAD_DIM + (size_t)part * ATTN_SHARE * Q4_HEAD_DIM + channel;
#pragma unroll
        for (int h = 0; h < ATTN_SHARE; h++) to[h * Q4_HEAD_DIM] = sum[h];
        if (last_block(&f->summed, 16)) raise_flag(&f->sums_ready, c.epoch);
    } else {
        wait_for(&f->sums_ready, c.epoch);
        const int group = b * 4 + warp, head = group / 2;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int channel = group % 2 * 128 + 32 * i + lane;
            const float *x = c.sums + ((size_t)t * 2 + head / ATTN_SHARE) * 4 * ATTN_SHARE * Q4_HEAD_DIM + head % ATTN_SHARE * Q4_HEAD_DIM + channel;
            enum { PART = ATTN_SHARE * Q4_HEAD_DIM };
            const float gate = a.raw[(((size_t)t * Q4_HEADS + head) * 2 + 1) * Q4_HEAD_DIM + channel];
            a.y[((size_t)t * Q4_HEADS + head) * Q4_HEAD_DIM + channel] =
                q4_mul(q4_add(q4_add(x[0], x[PART]), q4_add(x[2 * PART], x[3 * PART])), q4_sigmoid(gate));
        }
        act_group<SRC_RESIDUAL>(c.e, c.codes, group, t, 0, lane);
    }
}

/* ---- tokens from logits, see also nabi_qwen4_sample.cuh ---- */

/* The draft layer reads its token off a 2.25-bit copy of the head, a quarter of the bytes. The decoder checks every draft, so
 * an error costs time and never a token. Each warp of the pick then computes its best row again from the exact head. */
__global__ void small_head_kernel(const uint4 *code, const uint16_t *scale, panel2 *to) { /* a block per panel [out][16] */
    __shared__ float weight[2][32][64];
    __shared__ panel2 p;
    const int o = blockIdx.x / F_UP_GROUPS, g = blockIdx.x % F_UP_GROUPS, groups = F_HIDDEN / 32, r = threadIdx.x & 31, half = threadIdx.x >> 5;
    if (half < 2) {
        float mean = 0;
        for (int i = 0; i < 64; i++) {
            const int c = g * 4 + half * 2 + i / 32;
            const uint4 v = code[((size_t)o * groups + c) * 64 + (i % 32 / 16) * 32 + r];
            const uint32_t word[4] = {v.x, v.y, v.z, v.w};
            const float d = __half2float(*(const __half *)&scale[((size_t)o * groups + c) * 32 + r]);
            weight[half][r][i] = (float)(int8_t)(word[i % 16 / 4] >> 8 * (i % 4)) * d, mean += fabsf(weight[half][r][i]) / 64;
        }
        float s = 0.6f * mean;
        for (int n = 0; n < 6; n++) { /* levels for the scale, then the best scale for the levels */
            float a = 0, b = 0;
            for (int i = 0; i < 64; i++) {
                const float v = fabsf(weight[half][r][i]), l = v > 2 * s ? 3.0f : 1.0f;
                a += v * l, b += l * l;
            }
            s = a / b;
        }
        const __half h = __float2half_rn(s);
        p.scale[half][r] = *(const uint16_t *)&h;
        for (int w = 0; w < 4; w++) { /* word = 2 * chunk + parity */
            uint32_t bits = 0;
            for (int octet = 0; octet < 4; octet++) for (int i = 0; i < 4; i++) {
                const float v = weight[half][r][32 * (w >> 1) + 8 * octet + 2 * i + (w & 1)];
                const int level = (fabsf(v) > 2 * s ? 3 : 1) * (v < 0 ? -1 : 1);
                bits |= (uint32_t)((level - 1) / 2 - (level < 0 && (level - 1) % 2) & 3) << (8 * octet + 6 - 2 * i);
            }
            p.code[half][r & 7][r >> 3][w] = bits;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < (int)(sizeof p / 4); i += BLOCK) ((uint32_t *)(to + blockIdx.x))[i] = ((const uint32_t *)&p)[i];
}
/* logits of 128 rows per block; codes of x without a Hadamard transform, [16][stride] */
__global__ void small_logits_kernel(const panel2 *panels, const act *codes, int stride, float *logits) {
    const int o = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31, band = lane & 3, share = lane >> 2;
    float sum[8];
#pragma unroll
    for (int i = 0; i < 8; i++) sum[i] = 0;
#pragma unroll
    for (int g = 2 * share; g < 2 * share + 2; g++) panel2_add<8>(panels + (size_t)o * F_UP_GROUPS + g, band, 0, codes + (size_t)g * stride, sum);
#pragma unroll
    for (int h = 4; h < 32; h *= 2)
#pragma unroll
        for (int i = 0; i < 8; i++) sum[i] += __shfl_xor_sync(0xffffffffu, sum[i], h);
    if (share == 0)
#pragma unroll
        for (int i = 0; i < 8; i++) logits[o * 32 + band * 8 + i] = sum[i];
}
__global__ void small_pick_kernel(const float *logits, int vocab, const uint4 *code, const uint16_t *scale, const float *x, int32_t *token, float *chance, pick_state *state) {
    __shared__ float top[BLOCK];
    __shared__ int32_t id[BLOCK];
    const int b = blockIdx.x, lane = threadIdx.x & 31, groups = F_HIDDEN / 32;
    const int from = (int)((int64_t)vocab * b / PICK_BLOCKS), end = (int)((int64_t)vocab * (b + 1) / PICK_BLOCKS);
    float best = -INFINITY, mass = 0;
    int at = from;
#pragma unroll 8
    for (int i = from + threadIdx.x; i < end; i += BLOCK) if (logits[i] > best) best = logits[i], at = i;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float o = __shfl_xor_sync(0xffffffffu, best, h);
        const int i = __shfl_xor_sync(0xffffffffu, at, h);
        if (o > best || (o == best && i < at)) best = o, at = i;
    }
    const float rough = best;
    for (int i = from + threadIdx.x; i < end; i += BLOCK) mass += expf(logits[i] - rough);
    mass = warp_sum(mass) - 1; /* the others of this warp */
    const size_t base = (size_t)(at >> 5) * groups;
    float sum = 0;
#pragma unroll 8
    for (int i = lane; i < 2 * groups; i += 32) { /* a lane has 16 inputs of a row at a time */
        const uint4 v = code[(base * 2 + i) * 32 + (at & 31)];
        const uint32_t word[4] = {v.x, v.y, v.z, v.w};
        const float d = __half2float(*(const __half *)&scale[(base + i / 2) * 32 + (at & 31)]);
        float part = 0;
#pragma unroll
        for (int w = 0; w < 4; w++) {
            const float4 f = ((const float4 *)x)[4 * i + w];
            part += f.x * (float)(int8_t)word[w] + f.y * (float)(int8_t)(word[w] >> 8) + f.z * (float)(int8_t)(word[w] >> 16) + f.w * (float)(int8_t)(word[w] >> 24);
        }
        sum += part * d;
    }
    best = warp_sum(sum);
    /* mass relative to the exact logit of this warp */
    mass = 1 + mass * expf(rough - best);
    __shared__ float each[4];
    if (lane == 0) each[threadIdx.x >> 5] = mass;
    const float mine = best;
    best_of_block(best, at, top, id);
    mass = lane ? 0 : each[threadIdx.x >> 5] * expf(mine - best);
    __syncthreads();
    if (lane == 0) each[threadIdx.x >> 5] = mass;
    __syncthreads();
    if (threadIdx.x == 0) state->part[b] = {best, at, each[0] + each[1] + each[2] + each[3], 0};
    if (!last_block(&state->arrived, PICK_BLOCKS)) return;
    best = -INFINITY, at = vocab, mass = 0;
    pick_part p = {};
    if (threadIdx.x < PICK_BLOCKS) p = state->part[threadIdx.x], best = p.top, at = p.id;
    best_of_block(best, at, top, id);
    if (threadIdx.x < PICK_BLOCKS) mass = p.mass * expf(p.top - best);
    mass = warp_sum(mass);
    if (lane == 0) each[threadIdx.x >> 5] = mass;
    __syncthreads();
    if (threadIdx.x == 0) token[0] = at < vocab ? at : 0, chance[0] = 1.0f / (each[0] + each[1] + each[2] + each[3]);
}

/* What sparse attention does before it can score: independent blocks of 128 threads. */
static_assert(Q4_RING >= WIDE + Q4_GROUP - 1, "ring writes must not alias the unfinished group");
struct sparse_put_args {
    q4_norm_args q, key, iq;
    q4_index_args index;
    const float *value;
    float *values;
    q4_pro_cache cache;
};
template <int QUANT> __global__ void sparse_put_kernel(sparse_put_args a) { /* QUANT 0: the FP32 reference */
    constexpr bool PRO = QUANT != 0;
    const int k = a.index.k;
    int b = blockIdx.x;
    if (b < 16 * k) return q4_norm_block(a.q, b);
    if ((b -= 16 * k) < 2 * k) {
        if (PRO) return q4_pro_put_block<PRO ? QUANT : (int)NABI_CUDA_KV_Q4>(a.cache, a.key, a.value, b);
        return q4_norm_block(a.key, b);
    }
    if ((b -= 2 * k) < 4 * k) return q4_norm_block(a.iq, b);
    if ((b -= 4 * k) < k) {
        q4_ring_put(a.index, b);
        if (!PRO) for (int i = threadIdx.x; i < 512; i += 128) a.values[b * 512 + i] = a.value[b * 512 + i];
        return;
    }
    if (PRO) q4_pool_q8_block(a.index, a.cache.pool, b - k);
    else q4_index_key_block<true>(a.index, b - k);
}

/* A block per row: -log softmax(logits)[target] and the largest logit. */
__global__ void nll_kernel(const float *all, int vocab, const int32_t *target, double *nll, int32_t *best) {
    __shared__ double part[256];
    __shared__ float top[256];
    __shared__ int id[256];
    const float *x = all + (size_t)blockIdx.x * vocab;
    float m = -INFINITY;
    int at = vocab;
    for (int i = threadIdx.x; i < vocab; i += 256) if (x[i] > m) m = x[i], at = i;
    top[threadIdx.x] = m, id[threadIdx.x] = at;
    __syncthreads();
    for (int i = 0; i < 256; i++) if (top[i] > m || (top[i] == m && id[i] < at)) m = top[i], at = id[i];
    __syncthreads();
    double sum = 0;
    for (int i = threadIdx.x; i < vocab; i += 256) sum += exp((double)x[i] - m);
    part[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x) return;
    for (int i = 1; i < 256; i++) sum += part[i];
    nll[blockIdx.x] = log(sum) + m - (double)x[target[blockIdx.x]];
    best[blockIdx.x] = at;
}

} /* namespace */

/* ---- file ---------------------------------------------------------------------------------------------------- */

struct model_file {
    int fd = -1;
    const uint8_t *base = nullptr;
    size_t bytes = 0;
    const nabi_file_header *h = nullptr;
    std::map<std::string, const nabi_file_tensor *> t;

    explicit model_file(const char *path) {
        fd = open(path, O_RDONLY);
        struct stat st;
        REQUIRE(fd >= 0 && !fstat(fd, &st) && st.st_size > 256, "%s: cannot read", path);
        bytes = st.st_size;
        base = (const uint8_t *)mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
        REQUIRE(base != MAP_FAILED, "%s: cannot map", path);
        h = (const nabi_file_header *)base;
        REQUIRE(!memcmp(h->magic, NABI_FILE_MAGIC, 8) && h->version == FILE_V5 && h->file_bytes == bytes && h->endian == NABI_FILE_ENDIAN &&
                h->tensor_bytes == sizeof(nabi_file_tensor) && h->data_offset <= bytes && 256 + (uint64_t)h->n_tensors * 128 <= h->data_offset,
                "%s: not a complete version 5 file", path);
        REQUIRE(h->hidden == Q4_HIDDEN && h->n_layers == 40 && h->num_experts == F_EXPERTS && h->num_experts_per_tok == F_TOP_K &&
                h->moe_intermediate == F_INTER && h->heads == Q4_HEADS && h->kv_heads == Q4_KV_HEADS && h->head_dim == Q4_HEAD_DIM &&
                h->vocab % 128 == 0 && h->panel_bytes == sizeof(P3), "%s: not the shape of Qwen4-35B-A3B", path);
        const nabi_file_tensor *e = (const nabi_file_tensor *)(base + 256);
        for (uint32_t i = 0; i < h->n_tensors; i++) {
            REQUIRE(!e[i].name[63] && e[i].offset % 64 == 0 && e[i].offset <= bytes && e[i].bytes <= bytes - e[i].offset, "%s: bad tensor %u", path, i);
            t[e[i].name] = e + i;
        }
    }
    const nabi_file_tensor *find(const std::string &name, uint32_t dtype, uint64_t want) const {
        auto it = t.find(name);
        REQUIRE(it != t.end(), "no tensor %s", name.c_str());
        REQUIRE(it->second->dtype == dtype && it->second->bytes == want, "%s: dtype %u, %llu bytes", name.c_str(), it->second->dtype, (unsigned long long)it->second->bytes);
        return it->second;
    }
};

/* Gathered rows are BF16 and only valid with a BF16 table. Never let such a
 * cache substitute unquantized values for some or all of a Q4 evaluation. */
struct gram_table {
    const uint8_t *base = nullptr, *data = nullptr;
    uint64_t rows = 0;
    size_t page = sysconf(_SC_PAGESIZE), bytes = 0, stride = GRAM_BF16_BYTES;
    bool q4 = false, warmed = false;
    const uint64_t *ids = nullptr;
    const uint8_t *values = nullptr;
    uint64_t n = 0, asked = 0, mapped = 0;
    double seconds = 0;

    static const uint8_t *map(const char *path, size_t *size) {
        const int fd = open(path, O_RDONLY);
        struct stat st;
        REQUIRE(fd >= 0 && !fstat(fd, &st) && st.st_size > 16, "%s: cannot read", path);
        void *p = mmap(nullptr, *size = st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        REQUIRE(p != MAP_FAILED, "%s: cannot map", path);
        close(fd);
        return (const uint8_t *)p;
    }
    gram_table(const char *path, const char *gathered) {
        if (path) {
            base = map(path, &bytes);
            struct head { char magic[8]; uint32_t version, parts, dim, dtype; uint64_t rows, each, at; } h;
            static_assert(sizeof(h) == 48);
            REQUIRE(bytes >= 4096, "%s: short n-gram header", path);
            memcpy(&h, base, sizeof h);
            const size_t end = sizeof h + 128 * sizeof(uint32_t);
            uint32_t crc;
            memcpy(&crc, base + end, sizeof crc);
            REQUIRE(crc == crc32(0, base, end), "%s: bad n-gram header CRC", path);
            q4 = !memcmp(h.magic, "NABINGQ4", 8) && h.dtype == DTYPE_GRAM_Q4;
            stride = q4 ? (size_t)Q4_GRAM_INT4_BYTES : (size_t)GRAM_BF16_BYTES;
            REQUIRE((q4 || (!memcmp(h.magic, "NABINGR1", 8) && h.dtype == NABI_DTYPE_BF16)) &&
                    h.version == 1 && h.parts == 128 && h.dim == Q4_GRAM_DIM && h.at == 4096 &&
                    h.rows && h.rows % h.parts == 0 && h.rows / h.parts == h.each &&
                    (bytes - h.at) % stride == 0 && (bytes - h.at) / stride == h.rows,
                    "%s: not a complete n-gram table", path);
            rows = h.rows, data = base + h.at;
        }
        if (gathered) {
            REQUIRE(!q4, "--rows contains BF16 values and cannot be used with a Q4 n-gram table");
            size_t size;
            const uint8_t *p = map(gathered, &size);
            memcpy(&n, p, 8);
            REQUIRE((size - 8) % 264 == 0 && (size - 8) / 264 == n, "%s: wrong size", gathered);
            ids = (const uint64_t *)(p + 8), values = p + 8 + 8 * n;
        }
        REQUIRE(data || ids, "--ngram or --rows is needed");
    }

    /* Fault pages in synchronously, with normal sequential readahead. WILLNEED
     * alone can return after scheduling just the first few MiB of a large file. */
    void touch(const void *ptr, size_t length) const {
        const volatile uint8_t *p = (const volatile uint8_t *)ptr;
        for (size_t i = 0; i < length; i += page) (void)p[i];
        (void)p[length - 1];  // the embedding tensor need not start on a page boundary
    }
    size_t prewarm(const uint16_t *embed, size_t embed_bytes) {
        REQUIRE(base, "--prewarm-ngram requires --ngram");
        touch(embed, embed_bytes);
        touch(base, bytes);
        std::vector<unsigned char> state((bytes + page - 1) / page);
        auto count_resident = [&] {
            REQUIRE(!mincore((void *)base, bytes, state.data()), "cannot measure n-gram residency");
            size_t n = 0;
            for (auto b : state) n += b & 1;
            return n;
        };
        size_t resident = count_resident();
        // The first scan can evict its own early pages while the model file is
        // still cached. Retry once if the missing pages and embeddings fit.
        const long available = sysconf(_SC_AVPHYS_PAGES);
        if (q4 && resident < state.size() && available > 0 &&
            (size_t)available > state.size() - resident + (embed_bytes + page - 1) / page) {
            touch(embed, embed_bytes);
            touch(base, bytes);
            resident = count_resident();
        }
        warmed = resident == state.size();
        if (!warmed) fprintf(stderr, "warning: only %zu/%zu n-gram pages resident after prewarm\n", resident, state.size());
        return resident;
    }
    void get(const int64_t *want, int count, uint8_t *to) {
        const double t = now();
        int rest[WIDE * Q4_GRAM_HEADS], missing = 0;
        for (int i = 0; i < count; i++) {
            const uint64_t row = want[i];
            if (ids) {
                const uint64_t *at = std::lower_bound(ids, ids + n, row);
                if (at != ids + n && *at == row) {
                    memcpy(to + i * stride, values + (at - ids) * stride, GRAM_BF16_BYTES);
                    continue;
                }
            }
            REQUIRE(data, "n-gram row %lld was not gathered and there is no table", (long long)want[i]);
            REQUIRE(row < rows, "n-gram row out of range");
            const uint8_t *src = data + row * stride;
            if (warmed) {
                memcpy(to + i * stride, src, stride);
            } else {
                // Issue the reads together. A 66-byte record may span two pages.
                const size_t offset = (uintptr_t)src % page;
                madvise((void *)(src - offset), offset + stride, MADV_WILLNEED);
                rest[missing++] = i;
            }
            mapped++;
        }
        for (int j = 0; j < missing; j++) {
            const int i = rest[j];
            memcpy(to + i * stride, data + want[i] * stride, stride);
        }
        asked += count, seconds += now() - t;
    }
};

/* ---- engine --------------------------------------------------------------------------------------------------- */

struct mixer { const float *norm; const uint16_t *down, *up, *inject; };
struct layer {
    bool full;
    mixer hc[2];
    const P3 *in[3], *out;
    const uint8_t *bank;
    const uint32_t *refs;
    const uint16_t *router;
    /* DeltaNet */
    const uint16_t *a, *b;
    const float *conv, *rate, *bias, *norm;
    float *state, *log, *past; /* past: [3 + WIDE][8192] inputs of the convolution */
    /* sparse attention */
    const float *nq, *nk, *niq, *nik;
    const uint16_t *index;
    float *tail, *qk;
    q4_pro_cache cache;
    float *keys, *values, *pooled; /* only for --kv fp32 */
};

struct engine {
    const model_file &f;
    gram_table &grams;
    cudaStream_t s;
    int max_seq, vocab;
    bool keep_cached, prokv;
    int quant; /* of the PRO-KV cache: NABI_CUDA_KV_Q4 or _Q8; 0: FP32 */
    size_t weight_bytes = 0, state_bytes = 0, bank_bytes = 0;
    size_t kv_bytes = 0, index_bytes = 0;
    layer L[41]; /* 40: the draft layer */
    mixer last, draft_last;
    const uint16_t *ple_key, *ple_value, *fc_embedding, *fc_hidden;
    const float *ple_nk, *ple_nq, *ple_nc, *ple_conv, *nd_embedding, *nd_hidden;
    const uint4 *head_code;
    const uint16_t *head_scale;
    const panel2 *small_head; /* [vocab / 32][16] */
    pick_state *picks;
    const uint16_t *embed;
    q4_ple_args ple = {};
    /* work */
    float *X, *D, *e, *n, *z, *x, *w, *o, *g, *ones, *turn, *iq, *raw, *gates, *ga, *gb, *big, *ple_in, *logits, *scores, *spare, *h;
    int32_t *chosen, *count, *token, *target, *best;
    double *nll;
    float *chance;
    q4_kept *kept;
    act *codes;
    moe_fast moe = {};
    moe_flags *flags, *graph_flags;
    flow_flags *flow_state, *graph_flow; /* a graph has one per launch, cleared at the start of every replay */
    attn_flags *attn_state, *graph_attn;
    float *attn_scores, *attn_sums;
    int flow_epoch = 0, flow_at = 0, attn_epoch = 0;
    bool one_launch = true;
    qsa_flags *graph_qsa;
    qsa_args sparse_work = {}; /* shared by all sparse layers, including the draft */
    /* host, pinned */
    float *h_embed;
    uint8_t *h_rows;
    int32_t *h_token;
    float *h_chance;
    q4_kept *h_kept;
    /* drawing tokens */
    draw_state *draws;
    unsigned long long *draw_keys, *h_draw_keys;
    uint32_t *edit, *h_edit; /* [vocab] biases, then the mask */
    /* state */
    int pos = 0, dpos = 0;
    int32_t before[2];
    /* tracing */
    std::vector<float> *trace = nullptr;

    template <class T> T *dev(size_t count, size_t *tally) {
        void *p;
        CHECK(cudaMalloc(&p, count * sizeof(T)));
        CHECK(cudaMemset(p, 0, count * sizeof(T)));
        *tally += count * sizeof(T);
        return (T *)p;
    }
    template <class T> T *work(size_t count) { return dev<T>(count, &state_bytes); }

    uint8_t *staging = nullptr;
    enum : size_t { STAGE = 64u << 20 };
    template <class T> const T *load(const std::string &name, uint32_t dtype, uint64_t bytes) {
        const nabi_file_tensor *t = f.find(name, dtype, bytes);
        T *p = (T *)dev<uint8_t>(bytes, &weight_bytes);
        for (size_t at = 0; at < bytes; at += STAGE) {
            const size_t n = std::min<size_t>(STAGE, bytes - at);
            size_t done = 0;
            while (done < n) {
                const ssize_t got = pread(f.fd, staging + done, n - done, t->offset + at + done);
                REQUIRE(got > 0, "short read");
                done += got;
            }
            CHECK(cudaMemcpy((uint8_t *)p + at, staging, n, cudaMemcpyHostToDevice));
        }
        if (!keep_cached) posix_fadvise(f.fd, t->offset, bytes, POSIX_FADV_DONTNEED); /* the memory is of more use to the n-gram table */
        return p;
    }
    const float *f32(const std::string &n, size_t c) { return load<float>(n, NABI_DTYPE_F32, c * 4); }
    const uint16_t *bf16(const std::string &n, size_t c) { return load<uint16_t>(n, NABI_DTYPE_BF16, c * 2); }
    const P3 *panels(const std::string &n, size_t rows, size_t cols) { return load<P3>(n + ".nabi_panels", NABI_DTYPE_P3250, rows * cols / 4096 * sizeof(P3)); }

    mixer load_mixer(const std::string &p, bool inject) {
        mixer m = {};
        m.norm = f32(p + "hc_norm.weight", Q4_WIDE);
        m.down = bf16(p + "input_mix_weight_down.weight", (size_t)Q4_RANK * Q4_WIDE);
        m.up = bf16(p + "input_mix_weight_up.weight", (size_t)Q4_RANK * Q4_WIDE);
        if (inject) m.inject = bf16(p + "block_inject_weight.weight", 4 * Q4_WIDE);
        return m;
    }
    layer load_layer(const std::string &p, bool full) {
        layer l = {};
        l.full = full;
        l.hc[0] = load_mixer(p + "attn_hyper_connection.", true), l.hc[1] = load_mixer(p + "mlp_hyper_connection.", true);
        if (full) {
            const std::string a = p + "self_attn.";
            l.in[0] = panels(a + "q_proj", 8192, 2048), l.in[1] = panels(a + "k_proj", 512, 2048), l.in[2] = panels(a + "v_proj", 512, 2048);
            l.out = panels(a + "o_proj", 2048, 4096);
            l.nq = f32(a + "q_norm.weight", 256), l.nk = f32(a + "k_norm.weight", 256);
            l.niq = f32(a + "indexer.q_layernorm.weight", 128), l.nik = f32(a + "indexer.k_layernorm.weight", 128);
            l.index = bf16(a + "indexer.index_qk_proj.weight", 640 * 2048);
            l.tail = work<float>(Q4_RING * Q4_INDEX_DIM), l.qk = work<float>(WIDE * Q4_INDEX_WIDE);
            if (prokv) {
                auto &c = l.cache;
                c.kv = {work<uint16_t>(q4_pro_bytes(max_seq, quant) / 2), q4_pro_bytes(PAGE, quant) / 2, 2 * A_KV, 2 * A_HEADS, quant};
                c.calib = work<__half>(Q4_CALIB * Q4_KV_WIDTH), c.mean = work<float>(Q4_KV_WIDTH);
                c.pool = work<uint8_t>(q4_pool_bytes(max_seq));
                kv_bytes += q4_pro_bytes(max_seq, quant), index_bytes += q4_pool_bytes(max_seq);
            } else {
                l.keys = work<float>((size_t)max_seq * Q4_KV_WIDTH), l.values = work<float>((size_t)max_seq * Q4_KV_WIDTH);
                l.pooled = work<float>((size_t)(max_seq / Q4_GROUP) * Q4_INDEX_DIM);
                kv_bytes += (size_t)max_seq * Q4_KV_WIDTH * 2 * sizeof(float);
                index_bytes += (size_t)(max_seq / Q4_GROUP) * Q4_INDEX_DIM * sizeof(float);
            }
        } else {
            const std::string a = p + "linear_attn.";
            l.in[0] = panels(a + "in_proj_qkv", 8192, 2048), l.in[1] = panels(a + "in_proj_z", 4096, 2048), l.out = panels(a + "out_proj", 2048, 4096);
            l.a = bf16(a + "in_proj_a.weight", 32 * 2048), l.b = bf16(a + "in_proj_b.weight", 32 * 2048);
            l.conv = f32(a + "conv1d.weight", 4 * Q4_LINEAR_WIDE), l.rate = f32(a + "rate", 32), l.bias = f32(a + "dt_bias", 32), l.norm = f32(a + "norm.weight", 128);
            l.state = work<float>(32 * 128 * 128), l.log = work<float>(Q4_SHARE * 64 * Q4_LOG);
            l.past = work<float>((3 + WIDE) * Q4_LINEAR_WIDE);
        }
        l.router = bf16(p + "mlp.router", F_ROWS * F_HIDDEN);
        l.refs = load<uint32_t>(p + "mlp.refs", DTYPE_I32, F_ROWS * 4);
        auto it = f.t.find(p + "mlp.bank");
        REQUIRE(it != f.t.end(), "no bank in %s", p.c_str());
        const uint32_t *refs = (const uint32_t *)(f.base + f.t.at(p + "mlp.refs")->offset);
        for (int i = 0; i < F_ROWS; i++)
            REQUIRE((uint64_t)(refs[i] & ~REF_2BIT) * 64 + F_EXPERT_PANELS * (refs[i] & REF_2BIT ? (size_t)P2250_BYTES : (size_t)NABI_P3250_BYTES) <= it->second->bytes, "expert out of bounds");
        l.bank = load<uint8_t>(p + "mlp.bank", DTYPE_BANK, it->second->bytes);
        bank_bytes += it->second->bytes;
        return l;
    }

    void load_head() { /* as upload_head() of nabi_cuda_engine.cu */
        const size_t groups = Q4_HIDDEN / 32, tile = 32 * groups, tiles = vocab / 32;
        const uint8_t *rows = f.base + f.find("lm_head.weight", NABI_DTYPE_Q8_0, (size_t)vocab * groups * 34)->offset;
        uint4 *code = (uint4 *)dev<uint8_t>((size_t)vocab * Q4_HIDDEN, &weight_bytes);
        uint16_t *scale = dev<uint16_t>((size_t)vocab * groups, &weight_bytes);
        const size_t per = STAGE / (tile * 34);
        for (size_t t = 0; t < tiles; t += per) {
            const size_t n = std::min(per, tiles - t);
            uint8_t *p = staging, *scales = p + n * tile * 32;
            for (size_t i = 0; i < n * 32; i++) for (size_t g = 0; g < groups; g++) {
                const uint8_t *block = rows + ((t * 32 + i) * groups + g) * 34;
                const size_t at = (i / 32 * groups + g) * 32;
                memcpy(p + (2 * at + i % 32) * 16, block + 2, 16);
                memcpy(p + (2 * at + 32 + i % 32) * 16, block + 18, 16);
                memcpy(scales + (at + i % 32) * 2, block, 2);
            }
            CHECK(cudaMemcpy(code + 2 * t * tile, p, n * tile * 32, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(scale + t * tile, scales, n * tile * 2, cudaMemcpyHostToDevice));
        }
        head_code = code, head_scale = scale;
        panel2 *small = (panel2 *)dev<uint8_t>((size_t)tiles * F_UP_GROUPS * sizeof(panel2), &weight_bytes);
        small_head_kernel<<<(int)tiles * F_UP_GROUPS, BLOCK, 0, s>>>(code, scale, small);
        small_head = small;
    }

    engine(const model_file &f_, gram_table &g_, int max_seq_, bool keep_cached_, int quant_)
        : f(f_), grams(g_), max_seq(max_seq_), vocab((int)f_.h->vocab), keep_cached(keep_cached_), prokv(quant_ != 0), quant(quant_) {
        CHECK(cudaStreamCreate(&s));
        CHECK(cudaMallocHost(&staging, STAGE));
        for (int i = 0; i < 40; i++) L[i] = load_layer("layers." + std::to_string(i) + ".", i % FULL_EVERY == FULL_EVERY - 1);
        L[40] = load_layer("mtp.layers.0.", true);
        last = load_mixer("hyper_connection_mixer.", false), draft_last = load_mixer("mtp.hyper_connection_mixer.", false);
        ple_key = bf16("ple.key_proj.weight", (size_t)Q4_WIDE * 2048), ple_value = bf16("ple.value_proj.weight", 2048 * 2048);
        ple_nk = f32("ple.norm_key.weight", Q4_WIDE), ple_nq = f32("ple.norm_query.weight", Q4_WIDE), ple_nc = f32("ple.norm_conv.weight", Q4_WIDE);
        ple_conv = f32("ple.conv1d.weight", 4 * Q4_WIDE);
        fc_embedding = bf16("mtp.fc_embedding.weight", 2048 * 2048), fc_hidden = bf16("mtp.fc_hidden.weight", 2048 * 2048);
        nd_embedding = f32("mtp.pre_fc_norm_embedding.weight", 2048), nd_hidden = f32("mtp.pre_fc_norm_hidden.weight", Q4_WIDE);
        load_head();
        embed = (const uint16_t *)(f.base + f.find("embed_tokens.weight", NABI_DTYPE_BF16, (size_t)vocab * 4096)->offset);
        memcpy(ple.factor, f.base + f.find("ngram.factor", DTYPE_I64, sizeof ple.factor)->offset, sizeof ple.factor);
        memcpy(ple.size, f.base + f.find("ngram.size", DTYPE_I64, sizeof ple.size)->offset, sizeof ple.size);
        memcpy(ple.offset, f.base + f.find("ngram.offset", DTYPE_I64, sizeof ple.offset)->offset, sizeof ple.offset);
        ple.eos = 248044, ple.staged = 1;

        X = work<float>(WIDE * Q4_WIDE), D = work<float>(WIDE * Q4_WIDE), e = work<float>(WIDE * 2048), n = work<float>(WIDE * Q4_WIDE);
        z = work<float>(WIDE * Q4_RANK), x = work<float>(WIDE * 2048), w = work<float>(WIDE * 4), o = work<float>(WIDE * 2048), h = work<float>(WIDE * 2048);
        g = work<float>(WIDE * 4096), iq = work<float>(WIDE * 512), raw = work<float>(WIDE * 12288), gates = work<float>(WIDE * 64);
        ga = work<float>(WIDE * 32), gb = work<float>(WIDE * 32), big = work<float>(WIDE * Q4_LINEAR_WIDE), spare = work<float>(WIDE * Q4_WIDE);
        ple_in = work<float>((PLE_KEEP + WIDE) * Q4_WIDE), logits = work<float>((size_t)KMAX * vocab), scores = work<float>((size_t)WIDE * (max_seq / 4 + 1));
        chosen = work<int32_t>(WIDE * Q4_BUDGET), count = work<int32_t>(WIDE), token = work<int32_t>(WIDE), target = work<int32_t>(WIDE), best = work<int32_t>(WIDE);
        nll = work<double>(WIDE), codes = work<act>(32 * WIDE);
        moe.logits = work<float>(WIDE * F_LOGITS_STRIDE), moe.routes = work<moe_route>(WIDE), moe.mid = work<float>(2 * WIDE * F_MID);
        moe.codes = work<act>(WIDE * F_CODES_STRIDE), moe.y = o, flags = work<moe_flags>(WIDE), graph_flags = work<moe_flags>(41 * KMAX);
        picks = work<pick_state>(KMAX), draws = work<draw_state>(KMAX), draw_keys = work<unsigned long long>(KMAX), edit = work<uint32_t>(edit_words());
        flow_state = work<flow_flags>(1), graph_flow = work<flow_flags>(FLOWS), kept = work<q4_kept>(1), chance = work<float>(KMAX);
        std::vector<float> t(4096, 1.0f);
        ones = work<float>(4096);
        CHECK(cudaMemcpy(ones, t.data(), 4096 * 4, cudaMemcpyHostToDevice));
        if (prokv) {
            auto &a = sparse_work;
            a.iq = iq, a.scores = scores, a.score_stride = max_seq / Q4_GROUP + 1;
            a.hist = work<uint32_t>(WIDE * I_BINS), a.cand = work<int32_t>((size_t)WIDE * a.score_stride);
            a.flags = work<qsa_flags>(WIDE), graph_qsa = work<qsa_flags>(11 * KMAX);
            a.part = work<float>(WIDE * A_HEADS * A_JOIN * A_DIM), a.stat = work<float2>(WIDE * A_HEADS * A_JOIN);
            a.ones = ones;
        } else {
            attn_state = work<attn_flags>(WIDE), graph_attn = work<attn_flags>(11 * KMAX);
            attn_scores = work<float>((size_t)WIDE * 16 * ATTN_MOST), attn_sums = work<float>(WIDE * 16384);
        }
        /* Gather loads a full final group even for a partial tail. The draft
         * uses the same table starting one row later. */
        const int last = (max_seq + Q4_GROUP - 1) / Q4_GROUP * Q4_GROUP;
        t.resize((size_t)(last + 1) * Q4_ROPE_DIM);
        float frequency[32];
        for (int i = 0; i < 32; i++) frequency[i] = 1.0f / powf((float)f.h->rope_theta, (float)(2 * i) / 64.0f);
        for (int p = 0; p <= last; p++) for (int i = 0; i < 32; i++) {
            const float a = (float)p * frequency[i];
            t[p * 64 + i] = cosf(a), t[p * 64 + 32 + i] = sinf(a);
        }
        turn = work<float>(t.size());
        CHECK(cudaMemcpy(turn, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
        CHECK(cudaMallocHost(&h_embed, WIDE * 2048 * 4)), CHECK(cudaMallocHost(&h_rows, WIDE * Q4_GRAM_HEADS * grams.stride)), CHECK(cudaMallocHost(&h_token, WIDE * 4));
        CHECK(cudaMallocHost(&h_chance, KMAX * 4)), CHECK(cudaMallocHost(&h_kept, sizeof *h_kept));
        CHECK(cudaMallocHost(&h_draw_keys, KMAX * sizeof *h_draw_keys)), CHECK(cudaMallocHost(&h_edit, edit_words() * 4));
        ple.table = (const uint16_t *)h_rows;
        CHECK(cudaFreeHost(staging)), staging = nullptr;
        reset();
    }

    void reset() {
        for (layer &l : L) {
            if (l.full) {
                CHECK(cudaMemsetAsync(l.tail, 0, Q4_RING * Q4_INDEX_DIM * sizeof(float), s));
                if (prokv) CHECK(cudaMemsetAsync(l.cache.mean, 0, Q4_KV_WIDTH * sizeof(float), s));
            } else CHECK(cudaMemsetAsync(l.state, 0, 32 * 128 * 128 * 4, s)), CHECK(cudaMemsetAsync(l.past, 0, 3 * Q4_LINEAR_WIDE * 4, s));
        }
        CHECK(cudaMemsetAsync(ple_in, 0, PLE_KEEP * Q4_WIDE * 4, s));
        CHECK(cudaStreamSynchronize(s));
        next_kept = {0, 0}, owed = Q4_OWE_NOTHING;
        max_nodes = 0;
        pos = dpos = 0, before[0] = before[1] = ple.eos;
        unseen.clear(), decoded = false;
    }

    /* ---- CUDA Graphs ---- */
    struct graph {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        std::vector<std::function<void(cudaGraphExec_t, int)>> moves;
        size_t nodes = 0;
    };
    enum { FLOWS = 2 * 41 + 1 };
    std::map<std::tuple<int, int, int, int>, graph> graphs;
    graph *capture = nullptr;
    size_t max_nodes = 0;  /* largest graph launched since reset, excluding idle cached graphs */
    double capture_seconds = 0;

    /* A launch whose arguments depend on the position p: make(p) gives them and the number of blocks. */
    template <class A, class F> void at_position(void (*kernel)(A), int block, int p, F make) {
        std::pair<A, int> c = make(p);
        kernel<<<c.second, block, 0, s>>>(c.first);
        if (!capture) return;
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t *deps;
        size_t n_deps;
        CHECK(cudaStreamGetCaptureInfo_v2(s, &status, nullptr, nullptr, &deps, &n_deps));
        REQUIRE(status == cudaStreamCaptureStatusActive && n_deps == 1, "unexpected capture state");
        const cudaGraphNode_t node = deps[0];
        cudaKernelNodeParams q;
        CHECK(cudaGraphKernelNodeGetParams(node, &q));
        capture->moves.push_back([=](cudaGraphExec_t exec, int p) {
            std::pair<A, int> c = make(p);
            void *args[] = {&c.first};
            cudaKernelNodeParams now = q;
            now.kernelParams = args, now.extra = nullptr, now.gridDim = dim3(c.second);
            CHECK(cudaGraphExecKernelNodeSetParams(exec, node, &now));
        });
    }

    /* Runs `body`, which starts at position p with k tokens, directly or from its graph. */
    template <class F> void run(int kind, int k, int p, bool with_graph, F body) {
        /* A pass can straddle the one-time calibration boundary. Only replay
         * the steady state so the first 16 positions never reuse a fitted mean. */
        if (!with_graph || (prokv && p <= Q4_CALIB)) return body();
        const auto key = std::make_tuple(kind, k, (p + k) / 4 - p / 4, (int)((p + k) / 4 > Q4_BUDGET));
        graph &c = graphs[key];
        if (!c.exec) {
            const double t = now();
            capture = &c;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
            body();
            CHECK(cudaStreamEndCapture(s, &c.g));
            capture = nullptr;
            CHECK(cudaGraphInstantiate(&c.exec, c.g, 0));
            CHECK(cudaGraphGetNodes(c.g, nullptr, &c.nodes));
            CHECK(cudaGraphUpload(c.exec, s));
            capture_seconds += now() - t;
        } else for (auto &m : c.moves) m(c.exec, p);
        CHECK(cudaGraphLaunch(c.exec, s));
        max_nodes = std::max(max_nodes, c.nodes);
    }

    /* Profile: with a clock, every part waits for the card, which costs a few microseconds each. */
    std::map<std::string, std::pair<double, int>> *profile = nullptr;
    double mark = 0;
    void part(const char *name) {
        if (!profile || capture) return;
        CHECK(cudaStreamSynchronize(s));
        const double t = now();
        if (name) (*profile)[name].first += t - mark, (*profile)[name].second++;
        mark = t;
    }

    /* ---- parts of a pass ---- */
    void norm(const float *in, const float *weight, float *y, int k) { /* of four streams */
        q4_norm_args a = {in, weight, y, nullptr, k, 4, 2048, 4, Q4_WIDE, 2048, Q4_WIDE, 0, 1e-6f};
        q4_norm(a, s);
    }
    void mv(const uint16_t *m, const float *in, float *y, int k, int rows, int cols, int post = Q4_PLAIN) { q4_mv_shared({m, in, y, k, rows, cols, post}, s); }

    /* The streams lack the output `o` of the last block with its weights `w`, or the embedding: the next flow adds it. */
    int owed = Q4_OWE_NOTHING;
    const float *debt = nullptr;
    void pay(float *streams, int k) {
        if (owed == Q4_OWE_FIRST) CHECK(cudaMemsetAsync(streams, 0, (size_t)k * Q4_WIDE * 4, s));
        if (owed) q4_inject(streams, debt, owed == Q4_OWE_WEIGHTED ? w : nullptr, k, s);
        owed = Q4_OWE_NOTHING;
    }

    struct rows_role { const uint16_t *m[2]; float *y[2]; int rows[2]; };
    template <int K, bool MOE> void launch_flow(const flow_args &a, const moe_fast &m, int more) {
        const int role[4] = {4 * K, FLOW_LOW, FLOW_MIX, more};
        const moe_shape n = moe_blocks<1, 1>(K);
        int first = 0;
        for (int blocks : role) first += blocks;
        if (one_launch) return flow_kernel<K, MOE><<<first, BLOCK, 0, s>>>(a, m, 0);
        first = 0;
        static const char *const names[] = {"role: residual, norm", "role: low", "role: mix, codes", "role: router", "role: gate, up", "role: down"};
        for (int i = 0; i < 3; i++) flow_kernel<K, MOE><<<role[i], BLOCK, 0, s>>>(a, m, first), first += role[i], part(names[i]);
        if (!MOE && more) flow_kernel<K, MOE><<<more, BLOCK, 0, s>>>(a, m, first), part("role: small products");
        int i = 3;
        if (MOE) for (int blocks : {n.router, n.up, n.down}) flow_kernel<K, MOE><<<blocks, BLOCK, 0, s>>>(a, m, first), first += blocks, part(names[i++]);
    }
    /* Streams of k tokens to the input `to` of a block and its codes, then `more`, then the experts of `moe_of`. */
    void flow(const mixer &m, float *streams, int k, float *to, const rows_role &more = {}, const layer *moe_of = nullptr) {
        REQUIRE(!moe_of || k <= KMAX, "a wide pass has its experts apart");
        for (int t = 0; t < k; t += Q4_SHARE) {
            flow_args a = {};
            a.norm = {streams + (size_t)t * Q4_WIDE, owed ? debt + (size_t)t * 2048 : nullptr, w + t * 4, m.norm, n + (size_t)t * Q4_WIDE, owed};
            a.down = m.down, a.up = m.up, a.inject = m.inject, a.z = z + t * Q4_RANK, a.x = to + (size_t)t * 2048, a.codes = codes + t, a.weight = w + t * 4;
            for (int i = 0; i < 2; i++) a.m[i] = more.m[i], a.rows[i] = more.rows[i], a.y[i] = more.y[i] + (size_t)t * more.rows[i];
            a.ones = ones, a.stride = stride(k);
            if (capture) {
                REQUIRE(flow_at < FLOWS, "too many flows in a graph");
                a.flags = graph_flow + flow_at++, a.epoch = 1;
            } else a.flags = flow_state, a.epoch = ++flow_epoch;
            moe_fast e = {};
            int blocks = (more.rows[0] + more.rows[1]) / 4;
            const int now = std::min<int>(Q4_SHARE, k - t);
            if (moe_of) {
                const moe_shape c = moe_blocks<1, 1>(k);
                e = expert_args(*moe_of, k), blocks = c.router + c.up + c.down;
                if (capture) e.epoch = 1; else e.epoch = ++moe.epoch;
            }
            switch (now * 2 + (moe_of != nullptr)) {
            case 2: launch_flow<1, false>(a, e, blocks); break;
            case 3: launch_flow<1, true>(a, e, blocks); break;
            case 4: launch_flow<2, false>(a, e, blocks); break;
            case 5: launch_flow<2, true>(a, e, blocks); break;
            case 6: launch_flow<3, false>(a, e, blocks); break;
            case 7: launch_flow<3, true>(a, e, blocks); break;
            case 8: launch_flow<4, false>(a, e, blocks); break;
            default: launch_flow<4, true>(a, e, blocks);
            }
        }
        owed = Q4_OWE_NOTHING;
    }

    static int width(int k) { return k <= KMAX ? k : WIDE; } /* tokens of the products: 5 to 31 use the wide kernel too */
    static int stride(int k) { return k <= KMAX ? (int)KMAX : (int)WIDE; }
    act_args encoding(float *in, int groups, int k) const { /* `out` gets what `in` has */
        act_args a = {};
        a.k = k, a.groups = groups, a.variants = 1, a.hadamard = 1, a.qmax = NABI3_QMAX, a.in = in, a.out = in, a.weight = ones, a.stride = stride(k);
        return a;
    }
    void encode(float *in, int groups, int k) {
        const act_args a = encoding(in, groups, k);
        act_kernel<SRC_RESIDUAL><<<(k * groups + 3) / 4, BLOCK, 0, s>>>(a, codes);
    }
    /* y: [matrix][width(k)][rows] */
    void dense(std::initializer_list<std::pair<const P3 *, int>> ms, int cols, int k, float *y) {
        job j = {};
        for (auto &m : ms) j.m[j.mats].panels = (const nabi_panel *)m.first, j.m[j.mats].outs = m.second / NABI_ROWS, j.outs += m.second / NABI_ROWS, j.mats++;
        j.groups = cols / NABI_COLS;
        gemv_args a = {};
        a.y = y;
        const then_act none = {};
        switch (k) {
        case 1: gemv3_kernel<2, 1, OUT_PLAIN, 4, 1, NO_ACT><<<j.outs, 128, 0, s>>>(j, a, codes, none); break;
        case 2: gemv3_kernel<2, 2, OUT_PLAIN, 2, 2, NO_ACT><<<(j.outs + 1) / 2, 128, 0, s>>>(j, a, codes, none); break;
        case 3: gemv3_kernel<2, 3, OUT_PLAIN, 2, 2, NO_ACT><<<(j.outs + 1) / 2, 128, 0, s>>>(j, a, codes, none); break;
        case 4: gemv3_kernel<2, 4, OUT_PLAIN, 2, 2, NO_ACT><<<(j.outs + 1) / 2, 128, 0, s>>>(j, a, codes, none); break;
        default:
#if defined(NABI_QWEN4_SM61)
            gemv3_shared_kernel<2, WIDE, 4, 2><<<(j.outs + 1) / 2, 512, 0, s>>>(j, codes, y, 0x10101010u);
#else
            gemv3_wide_kernel<2, WIDE, 8, 2, 1><<<j.outs, 256, 0, s>>>(j, codes, y, 0x10101010u);
#endif
        }
    }

    void linear(const layer &l, int k, bool settled) { /* x and its codes -> o */
        const float *qkv = raw, *gate = raw + (size_t)width(k) * Q4_LINEAR_WIDE;
        dense({{l.in[0], 8192}, {l.in[1], 4096}}, 2048, k, raw);
        part("linear: projections in");
        const q4_gdn_next_args a = {qkv, l.past, l.conv, ga, gb, l.rate, l.bias, big, gates, l.state, g, l.log, kept, k, settled};
        q4_gdn_in(a, s);
        part("linear: convolution, norms");
        q4_gdn_step(a, s);
        part("linear: recurrence");
        q4_gdn_args b = {};
        b.y = g, b.z = gate, b.weight = l.norm, b.k = k, b.eps = 1e-6f;
        gdn_out_codes_kernel<<<k * 8, 128, 0, s>>>(b, encoding(g, 32, k), codes);
        dense({{l.out, 2048}}, 4096, k, o);
        part("linear: projection out");
    }

    q4_index_args index_args(const layer &l, const float *rope, int p, int k) const {
        return {l.qk, iq, l.tail, l.pooled, l.nik, rope, scores, chosen, count, p, k, max_seq / 4 + 1, 1e-6f};
    }
    template <int K, int ROLE> void scan(const qsa_args &a) {
        at_position(q4_index_q8_kernel<K, ROLE>, BLOCK, a.seen, [=](int p) {
            qsa_args step = a;
            step.seen = p;
            return std::make_pair(step, q4_index_blocks<K, ROLE>(p, a.k));
        });
    }
    template <int K> void select(const qsa_args &a) {
        scan<K, QSA_SCORE>(a);
        scan<K, QSA_COLLECT>(a);
    }
    /* Both formats share the query norms, index projections and position-keyed
     * ring. A rejected draft is overwritten before it can enter a later group. */
    template <int QUANT> void sparse_put(const layer &l, int k, int p, const float *rope, const float *rk, const float *rv, int from) {
        constexpr bool PRO = QUANT != 0;
        at_position(sparse_put_kernel<QUANT>, 128, p, [=](int p) {
            q4_index_args index = index_args(l, rope, p, k);
            index.qk += from * Q4_INDEX_WIDE;
            const sparse_put_args a = {
                {raw + from * 8192, l.nq, g, rope, k, 16, 256, 1, 8192, 512, 4096, p, 1e-6f},
                {rk + from * Q4_KV_WIDTH, l.nk, PRO ? nullptr : l.keys + (size_t)p * Q4_KV_WIDTH, rope, k, 2, 256, 1, 512, 256, 512, p, 1e-6f},
                {index.qk, l.niq, iq, rope, k, 4, 128, 1, 640, 128, 512, p, 1e-6f},
                index, rv + from * Q4_KV_WIDTH, PRO ? nullptr : l.values + (size_t)p * Q4_KV_WIDTH, l.cache};
            return std::make_pair(a, k * 23 + (p + k) / Q4_GROUP - p / Q4_GROUP);
        });
    }
    template <int QUANT> void compressed(const layer &l, int k, int p, const float *rope, const float *rk, const float *rv) {
        qsa_args a = sparse_work;
        a.pool = l.cache.pool, a.pick = chosen, a.kv = l.cache.kv, a.mean = l.cache.mean;
        a.turn = rope, a.code_stride = stride(k), a.q = g;
        if (capture) a.flags = graph_qsa + (&l - L) / FULL_EVERY * KMAX;
        /* A wide prefill can cross the calibration boundary. Consume the first
         * 16 queries with the original keys, then refit before the next query.
         * Both pieces write codes in the original projection layout. */
        for (int from = 0; from < k; from += a.k) {
            const int at = p + from;
            if (at == Q4_CALIB) q4_pro_fit_kernel<QUANT><<<A_KV, 32, 0, s>>>(l.cache, rope);
            a.seen = at, a.k = at < Q4_CALIB ? std::min(k - from, Q4_CALIB - at) : k - from;
            sparse_put<QUANT>(l, a.k, at, rope, rk, rv, from);
            if ((at + a.k) / I_RATIO > I_BUDGET) {
                if (a.k % 4 == 0) select<4>(a);
                else if (a.k % 2 == 0) select<2>(a);
                else select<1>(a);
            }
            part("sparse: norms, index");
            a.y = raw + from * 2 * A_HEADS * A_DIM, a.out = spare + from * A_HEADS * A_DIM, a.codes = codes + from;
            const bool fused = one_launch && k <= KMAX;
            a.epoch = capture ? 1 : ++attn_epoch;
            at_position(fused ? qsa_gather_contiguous_kernel<QSA_CONTIG_FLOW, QUANT> : qsa_gather_contiguous_kernel<QSA_ATTEND, QUANT>, BLOCK, at, [=](int p) {
                qsa_args step = a;
                step.seen = p;
                return std::make_pair(step, a.k * (A_KV * A_JOIN + (fused ? A_HEADS : 0)));
            });
            if (!fused) qsa_gather_contiguous_kernel<QSA_JOIN, QUANT><<<a.k * A_HEADS, BLOCK, 0, s>>>(a);
        }
        part("sparse: attention");
    }
    void uncompressed(const layer &l, int k, int p, const float *rope, const float *rk, const float *rv) {
        sparse_put<0>(l, k, p, rope, rk, rv, 0);
        const bool choose = (p + k) / 4 > Q4_BUDGET;
        if (choose) {
            at_position(q4_index_score_kernel, 256, p, [=](int p) { return std::make_pair(index_args(l, rope, p, k), k * (((p + k) / 4 + Q4_SCORED - 1) / Q4_SCORED)); });
            at_position(q4_index_select_kernel, 256, p, [=](int p) { return std::make_pair(index_args(l, rope, p, k), k); });
        }
        part("sparse: norms, index");
        attn_flags *flags = capture ? graph_attn + (&l - L) / FULL_EVERY * KMAX : attn_state;
        const int epoch = capture ? 1 : ++attn_epoch, roles = one_launch ? 1 : 4;
        for (int i = 0; i < roles; i++)
            at_position(attn_flow_kernel, BLOCK, p, [=](int p) {
                const int most = std::min<int>((p + k) / 4, Q4_BUDGET) * 4 + 3, blocks = (most + ATTN_EACH - 1) / ATTN_EACH;
                const int n[4] = {k * 2 * blocks, k * 16, k * 16, k * 8};
                attn_flow_args a = {{g, raw, l.keys, l.values, choose ? chosen : nullptr, count, spare, p, k}, attn_scores, attn_sums, encoding(spare, 32, k), codes, flags, blocks, epoch, 0};
                for (int j = 0; j < i; j++) a.first += n[j];
                return std::make_pair(a, roles == 1 ? n[0] + n[1] + n[2] + n[3] : n[i]);
            });
        part("sparse: attention");
    }
    void sparse(const layer &l, int k, int p, const float *rope) { /* x, its codes and l.qk -> o */
        dense({{l.in[0], 8192}, {l.in[1], 512}, {l.in[2], 512}}, 2048, k, raw);
        const float *rk = raw + (size_t)width(k) * 8192, *rv = rk + (size_t)width(k) * 512;
        part("sparse: projections in");
        if (quant == NABI_CUDA_KV_Q8) compressed<NABI_CUDA_KV_Q8>(l, k, p, rope, rk, rv);
        else if (prokv) compressed<NABI_CUDA_KV_Q4>(l, k, p, rope, rk, rv);
        else uncompressed(l, k, p, rope, rk, rv);
        dense({{l.out, 2048}}, 4096, k, o);
        part("sparse: projection out");
    }

    moe_fast expert_args(const layer &l, int k) const {
        moe_fast a = moe;
        a.bank = l.bank, a.refs = l.refs, a.router = l.router, a.x = x, a.in = codes, a.in_stride = stride(k), a.k = k;
        a.flags = capture ? graph_flags + (&l - L) * KMAX : flags;
        return a;
    }
    void experts(const layer &l, int k) { /* x and its codes -> o, outside of a flow and of a graph */
        moe_fast a = expert_args(l, k);
        launch_moe_fast<4, 4>(a, s, k <= KMAX && one_launch);
        moe.epoch = a.epoch;
    }

    void block(const layer &l, float *streams, int k, int p, const float *rope, bool settled) {
        if (l.full) flow(l.hc[0], streams, k, x, {{l.index, nullptr}, {l.qk, nullptr}, {640, 0}});
        else flow(l.hc[0], streams, k, x, {{l.a, l.b}, {ga, gb}, {32, 32}});
        part("residual, norm, mix, codes, small projections");
        if (l.full) sparse(l, k, p, rope); else linear(l, k, settled);
        debt = o, owed = Q4_OWE_WEIGHTED;
        if (k <= KMAX) flow(l.hc[1], streams, k, x, {}, &l);
        else flow(l.hc[1], streams, k, x), experts(l, k);
        part("residual, norm, mix, codes, experts");
        debt = o, owed = Q4_OWE_WEIGHTED;
    }

    void gram_layer(int k) {
        ple.k = k, ple.ids = nullptr, ple.tokens = nullptr, ple.y = x;
        pay(X, k);
        if (grams.q4) q4_ple_int4(ple, s);
        else q4_ple_lookup(ple, s);
        mv(ple_key, x, n, k, Q4_WIDE, 2048);
        norm(n, ple_nk, spare, k), norm(X, ple_nq, n, k);
        mv(ple_value, x, o, k, 2048, 2048);
        q4_ple_gate({spare, n, o, big, k}, s);
        norm(big, ple_nc, n, k);
        q4_conv_next({n, ple_in, ple_conv, big, X, kept, k, Q4_WIDE, 3}, s);
        part("n-gram layer on the card");
    }

    void head(const float *in, int k) { /* k <= KMAX rows of logits */
        const int blocks = vocab / 128;
        switch (k) {
        case 1: head_kernel<1><<<blocks, 128, 0, s>>>(head_code, head_scale, in, 2048, vocab, logits); break;
        case 2: head_kernel<2><<<blocks, 128, 0, s>>>(head_code, head_scale, in, 2048, vocab, logits); break;
        case 3: head_kernel<3><<<blocks, 128, 0, s>>>(head_code, head_scale, in, 2048, vocab, logits); break;
        default: head_kernel<4><<<blocks, 128, 0, s>>>(head_code, head_scale, in, 2048, vocab, logits);
        }
    }
    void pick(int k) {
        pick_kernel<<<k * PICK_BLOCKS, BLOCK, 0, s>>>(logits, vocab, token, picks);
        CHECK(cudaMemcpyAsync(h_token, token, k * 4, cudaMemcpyDeviceToHost, s));
    }
    /* Chooses again from rows `first` to `first` + k - 1 of the logits, in place of pick(). Row `first` follows the token at `position`. */
    struct sampler { float temperature = 0, top_p = 1; int top_k = 0; unsigned long long seed = 0; } how;
    void choose(int first, int k, long position, int attempt) {
        for (int t = 0; t < k; t++) h_draw_keys[first + t] = draw_key(how.seed, position + t, attempt);
        CHECK(cudaMemcpyAsync(draw_keys + first, h_draw_keys + first, k * sizeof *draw_keys, cudaMemcpyHostToDevice, s));
        const bool best = how.temperature <= 0 || how.top_k == 1;
        draw({logits + (size_t)first * vocab, draw_keys + first, vocab, k, how.top_k, how.top_p, best ? 0 : 1 / how.temperature, token + first, picks + first, draws + first}, s);
        CHECK(cudaMemcpyAsync(h_token + first, token + first, k * 4, cudaMemcpyDeviceToHost, s));
    }
    /* Changes row `row` of the logits as the file says; see EDIT at the top. */
    size_t edit_words() const { return 2 * (size_t)vocab + (vocab + 31) / 32; }
    void change(int row, const std::string &path) {
        FILE *f = fopen(path.c_str(), "rb");
        uint32_t head[3] = {};
        REQUIRE(f && fread(head, 4, 3, f) == 3 && head[0] <= (uint32_t)vocab && head[1] <= 2 && head[2] <= (uint32_t)vocab, "%s: not an edit", path.c_str());
        const uint32_t n = head[0], kind = head[1];
        const size_t words = (vocab + 31) / 32;
        uint32_t *mask = h_edit + 2 * (size_t)vocab;
        wait(); /* the last edit may still be on its way */
        REQUIRE(fread(h_edit, 8, n, f) == n, "%s: too short", path.c_str());
        for (uint32_t i = 0; i < n; i++) REQUIRE(h_edit[2 * i] < (uint32_t)vocab, "%s: bad token", path.c_str());
        std::vector<uint32_t> ids(head[2]);
        REQUIRE(fread(ids.data(), 4, ids.size(), f) == ids.size(), "%s: too short", path.c_str());
        fclose(f);
        std::fill(mask, mask + words, kind == 1 ? 0u : ~0u);
        for (uint32_t i : ids) {
            REQUIRE(i < (uint32_t)vocab, "%s: bad token", path.c_str());
            mask[i >> 5] ^= 1u << (i & 31);
        }
        float *x = logits + (size_t)row * vocab;
        if (kind) {
            CHECK(cudaMemcpyAsync(edit + 2 * (size_t)vocab, mask, words * 4, cudaMemcpyHostToDevice, s));
            logits_mask_kernel<<<PICK_BLOCKS, BLOCK, 0, s>>>(x, vocab, edit + 2 * (size_t)vocab);
        }
        if (n) {
            CHECK(cudaMemcpyAsync(edit, h_edit, (size_t)n * 8, cudaMemcpyHostToDevice, s));
            logits_bias_kernel<<<(int)std::min<uint32_t>(PICK_BLOCKS, (n + BLOCK - 1) / BLOCK), BLOCK, 0, s>>>(x, (const logit_bias *)edit, n);
        }
    }
    void propose(float *in) { /* from the small head */
        act_args a = encoding(in, 16, 1);
        a.hadamard = 0;
        act_kernel<SRC_RESIDUAL><<<4, BLOCK, 0, s>>>(a, codes);
        small_logits_kernel<<<vocab / 128, BLOCK, 0, s>>>(small_head, codes, stride(1), logits);
        small_pick_kernel<<<PICK_BLOCKS, BLOCK, 0, s>>>(logits, vocab, head_code, head_scale, in, token, chance, picks);
        CHECK(cudaMemcpyAsync(h_token, token, 4, cudaMemcpyDeviceToHost, s)), CHECK(cudaMemcpyAsync(h_chance, chance, 4, cudaMemcpyDeviceToHost, s));
    }

    void read_trace(int k) {
        pay(X, k);
        const size_t at = trace->size(), size = (size_t)k * Q4_WIDE;
        trace->resize(at + size);
        CHECK(cudaMemcpyAsync(trace->data() + at, X, size * 4, cudaMemcpyDeviceToHost, s)), CHECK(cudaStreamSynchronize(s));
    }

    enum { ALL_KEPT = 1, UNDECIDED = 2, DRAFT = 3, CHAIN = 4 };
    enum { NO_HEAD, LAST, EVERY };

    void host_embed(const int32_t *ids, int k) {
        for (int t = 0; t < k; t++) {
            REQUIRE(ids[t] >= 0 && ids[t] < vocab, "token id out of range");
            const uint16_t *row = embed + (size_t)ids[t] * 2048;
            uint32_t *to = (uint32_t *)h_embed + (size_t)t * 2048;
            for (int i = 0; i < 2048; i++) to[i] = (uint32_t)row[i] << 16;
        }
    }

    /* Decoder pass: k tokens at `pos`. The streams stay in X, the output of the mixer in h. With `decided` the tokens stay;
     * otherwise settle() says how many do, up to KMAX. The caller synchronizes. */
    void pass(const int32_t *ids, int k, int want, bool decided, bool with_graph) {
        REQUIRE(decided || k <= KMAX, "a pass with drafts has up to 4 tokens");
        REQUIRE(pos + k <= max_seq, "the context is full: --max-seq %d", max_seq);
        host_embed(ids, k);
        *h_kept = next_kept;
        int32_t seen[WIDE + 2] = {before[0], before[1]};
        memcpy(seen + 2, ids, k * sizeof(*ids));
        int64_t rows[WIDE * Q4_GRAM_HEADS];
        for (int t = 0; t < k; t++) for (int h = 0; h < Q4_GRAM_HEADS; h++) rows[t * Q4_GRAM_HEADS + h] = q4_ple_id(ple, seen, t, h);
        grams.get(rows, k * Q4_GRAM_HEADS, h_rows);
        part(nullptr);
        run((decided ? ALL_KEPT : UNDECIDED) * 10 + want, k, pos, with_graph, [&] {
            const int p = pos;
            clear_flags();
            CHECK(cudaMemcpyAsync(kept, h_kept, sizeof *kept, cudaMemcpyHostToDevice, s));
            CHECK(cudaMemcpyAsync(e, h_embed, (size_t)k * 2048 * 4, cudaMemcpyHostToDevice, s));
            debt = e, owed = Q4_OWE_FIRST;
            part("embedding");
            if (trace) read_trace(k);
            for (int i = 0; i < 40; i++) {
                if (i == PLE_LAYER) gram_layer(k);
                block(L[i], X, k, p, turn, decided);
                if (trace) read_trace(k);
            }
            flow(last, X, k, h);
            if (want == LAST) head(h + (size_t)(k - 1) * 2048, 1), pick(1);
            if (want == EVERY) head(h, k), pick(k);
            part("head");
        });
        last_undecided = !decided;
        if (decided) settle(ids, k);
    }
    /* Fit the mean only after all 16 calibration tokens are committed.
     * Otherwise rolling back a draft could change keys of earlier tokens. */
    int verify_room() const {
        const int end = prokv && pos < Q4_CALIB ? Q4_CALIB : max_seq;
        return std::min<int>(KMAX, end - pos);
    }
    bool last_undecided = false;
    /* The first `stay` tokens of the last pass stay. Costs nothing: the next pass finds what it needs in what this one left. */
    void settle(const int32_t *ids, int stay) {
        next_kept = {stay, last_undecided ? stay : 0};
        for (int t = 0; t < stay; t++) before[0] = before[1], before[1] = ids[t];
        pos += stay;
    }
    q4_kept next_kept = {0, 0};
    void clear_flags() {
        if (!capture) return;
        flow_at = 0;
        CHECK(cudaMemsetAsync(graph_flags, 0, 41 * KMAX * sizeof(moe_flags), s)), CHECK(cudaMemsetAsync(graph_flow, 0, FLOWS * sizeof(flow_flags), s));
        if (prokv) CHECK(cudaMemsetAsync(graph_qsa, 0, 11 * KMAX * sizeof(qsa_flags), s));
        else CHECK(cudaMemsetAsync(graph_attn, 0, 11 * KMAX * sizeof(attn_flags), s));
    }

    /* Draft layer: ids[t] follows the token whose streams are from[t]. Entry t of its cache is at position t + 1. The
     * proposed token after the last one goes to h_token, its probability to h_chance. */
    void draft_pass(int kind, const float *from, const int32_t *ids, int k, int at, bool want, bool with_graph) {
        REQUIRE(at + k <= max_seq, "the draft context is full: --max-seq %d", max_seq);
        host_embed(ids, k);
        run(kind, k, at, with_graph, [&] {
            const layer &l = L[40];
            const float *rope = turn + Q4_ROPE_DIM;
            clear_flags();
            CHECK(cudaMemcpyAsync(e, h_embed, (size_t)k * 2048 * 4, cudaMemcpyHostToDevice, s));
            q4_norm({e, nd_embedding, x, nullptr, k, 1, 2048, 1, 2048, 2048, 2048, 0, 1e-6f}, s);
            mv(fc_embedding, x, o, k, 2048, 2048);
            norm(from, nd_hidden, n, k);
            mv(fc_hidden, n, D, 4 * k, 2048, 2048);
            debt = o, owed = Q4_OWE_PLAIN;
            block(l, D, k, at, rope, true);
            if (want) {
                const size_t end = k - 1; /* only the last token goes on */
                if (end) CHECK(cudaMemcpyAsync(w, w + 4 * end, 16, cudaMemcpyDeviceToDevice, s));
                debt = o + end * 2048;
                flow(draft_last, D + end * Q4_WIDE, 1, x);
                propose(x);
            }
            owed = Q4_OWE_NOTHING;
        });
    }
    void draft(const int32_t *ids, int from, int k, bool want, bool with_graph) {
        draft_pass(DRAFT * 10 + want + 2 * (from > 0), X + (size_t)from * Q4_WIDE, ids, k, dpos, want, with_graph && from == 0);
        dpos += k, chain_from = k - 1;
    }
    /* One more proposal after that of draft(), `depth` >= 1 tokens after the last known one. The layer continues from its own
     * streams. These entries of its cache are overwritten once the tokens are known. */
    int chain_from = 0;
    void chain(int32_t id, int depth, bool with_graph) {
        draft_pass(CHAIN * 10 + chain_from, D + (size_t)chain_from * Q4_WIDE, &id, 1, dpos + depth - 1, true, with_graph);
        chain_from = 0;
    }
    void wait() { CHECK(cudaStreamSynchronize(s)); }

    /* Tokens the draft layer has not read. The streams of the token before unseen[t] are in X[unseen_from + t]. The last one is a
     * placeholder until the next token is known. Empty: no token was read, or nobody keeps the draft layer up to date. */
    std::vector<int32_t> unseen;
    int unseen_from = 0;
    bool drafts = true; /* a session keeps it up to date */
    bool decoded = false; /* the last pass was one of decoding */
    void catch_up(int32_t next, bool propose, bool with_graph) {
        unseen.back() = next;
        draft(unseen.data(), unseen_from, (int)unseen.size(), propose, with_graph), wait();
    }

#ifdef NABI_QWEN4_BULK
    /* ---- chunks of a prompt, see nabi_qwen4_prefill.cuh ---- */
    bulk_prefill bulk;
    struct stage { uint16_t *embed = nullptr; uint8_t *rows = nullptr; cudaEvent_t done = nullptr; } stages[2]; /* pinned; one is filled while the card uses the other */
    void start_bulk(int tokens, bool tensor, bool rests) {
        REQUIRE(prokv, "--prefill-chunk needs --kv pro-q4 or pro-q8");
        bulk.tensor = tensor, bulk.rests = rests;
        bulk.start(s, tokens, max_seq);
        state_bytes += bulk.bytes;
        for (stage &t : stages) {
            CHECK(cudaMallocHost(&t.embed, (size_t)(tokens + 1) * 4096)), CHECK(cudaMallocHost(&t.rows, (size_t)tokens * Q4_GRAM_HEADS * grams.stride));
            CHECK(cudaEventCreate(&t.done));
        }
        wait();
    }
    /* A layer over the chunk, as block(). The streams are owed `debt`; afterwards the output o with the weights w. */
    void bulk_block(const layer &l, float *streams, int k, int p, const float *rope, const float *&debt, int &owed, int from) {
        bulk_prefill &B = bulk;
        B.flow(l.hc[0], streams, k, debt, owed, !B.tensor, B.tensor), part("bulk: residual, norm, mix before attention");
        if (l.full) B.sparse(l, k, p, rope), part("bulk: sparse attention");
        else B.linear(l, k, from), part("bulk: DeltaNet");
        debt = B.o, owed = Q4_OWE_WEIGHTED;
        B.flow(l.hc[1], streams, k, debt, owed, true, false), part("bulk: residual, norm, mix before experts");
        B.experts(l, k), part("bulk: experts");
    }
    /* k tokens at `pos`, all of which stay. `drafts`: how many of them have a successor in the prompt, for the draft layer. ids
     * has those too: max(k, drafts + 1) tokens. */
    void bulk_pass(const int32_t *ids, int k, stage &t, bool with_head, int drafts) {
        REQUIRE(pos + k <= max_seq, "the context is full: --max-seq %d", max_seq);
        REQUIRE(!next_kept.late, "a chunk after undecided tokens");
        bulk_prefill &B = bulk;
        const int from = next_kept.past, rows = std::max(k, drafts + 1); /* of embeddings */
        CHECK(cudaEventSynchronize(t.done));
        for (int i = 0; i < rows; i++) {
            REQUIRE(ids[i] >= 0 && ids[i] < vocab, "token id out of range");
            memcpy(t.embed + (size_t)i * 2048, embed + (size_t)ids[i] * 2048, 4096);
        }
        for (int at = 0; at < k; at += WIDE) {
            const int now = std::min<int>(WIDE, k - at);
            int32_t seen[WIDE + 2];
            int64_t want[WIDE * Q4_GRAM_HEADS];
            for (int i = 0; i < now + 2; i++) seen[i] = at + i >= 2 ? ids[at + i - 2] : before[at + i];
            for (int i = 0; i < now; i++) for (int h = 0; h < Q4_GRAM_HEADS; h++) want[i * Q4_GRAM_HEADS + h] = q4_ple_id(ple, seen, i, h);
            grams.get(want, now * Q4_GRAM_HEADS, t.rows + (size_t)at * Q4_GRAM_HEADS * grams.stride);
        }
        part(nullptr);
        CHECK(cudaMemcpyAsync(B.raw, t.embed, (size_t)rows * 4096, cudaMemcpyHostToDevice, s));
        B.to_float((const uint16_t *)B.raw, (size_t)rows * 2048, B.e);
        const float *debt = B.e;
        int owed = Q4_OWE_FIRST;
        part("bulk: embedding");
        for (int i = 0; i < 40; i++) {
            if (i == PLE_LAYER) {
                q4_inject(B.X, debt, B.w, k, s), owed = Q4_OWE_NOTHING;
                q4_ple_args a = ple;
                a.table = (const uint16_t *)t.rows, a.k = k, a.ids = nullptr, a.tokens = nullptr, a.y = B.x;
                if (grams.q4) q4_ple_int4(a, s); else q4_ple_lookup(a, s);
                CHECK(cudaEventRecord(t.done, s)); /* the host may write the next rows */
                B.gram({ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv, ple_in}, k, from);
                part("bulk: n-gram layer");
            }
            bulk_block(L[i], B.X, k, pos, turn, debt, owed, from);
        }
        q4_inject(B.X, debt, B.w, k, s);
        for (int i = std::max(0, k - 2); i < k; i++) before[0] = before[1], before[1] = ids[i];
        pos += k, next_kept = {0, 0};
        this->owed = Q4_OWE_NOTHING;
        if (with_head) { /* the other passes go on from X[0] */
            CHECK(cudaMemcpyAsync(X, B.X + (size_t)(k - 1) * Q4_WIDE, Q4_WIDE * 4, cudaMemcpyDeviceToDevice, s));
            flow(last, X, 1, h), head(h, 1), pick(1);
            part("bulk: head");
        }
        if (drafts) { /* draft_pass() without a proposal: token t + 1 after the streams of token t */
            const layer &l = L[40];
            const float *next = B.e + 2048;
            q4_norm({next, nd_embedding, B.x, nullptr, drafts, 1, 2048, 1, 2048, 2048, 2048, 0, 1e-6f}, s);
            B.narrow(B.x, B.half, B.half_rest, (size_t)drafts * 2048);
            B.to_half(fc_embedding, 2048 * 2048, B.wide16);
            B.gemm2(B.wide16, 2048, 2048, B.half, B.half_rest, BULK_UP, B.o, drafts);
            norm(B.X, nd_hidden, B.big, drafts);
            B.narrow(B.big, B.n, B.n_rest, (size_t)drafts * Q4_WIDE);
            B.to_half(fc_hidden, 2048 * 2048, B.wide16);
            B.gemm2(B.wide16, 2048, 2048, B.n, B.n_rest, BULK_UP, B.D, 4 * drafts);
            debt = B.o, owed = Q4_OWE_PLAIN;
            bulk_block(l, B.D, drafts, dpos, turn + Q4_ROPE_DIM, debt, owed, 0);
            dpos += drafts;
            part("bulk: draft layer");
        }
    }
    int prefill_bulk(const std::vector<int32_t> &ids, bool with_draft) {
        const int all = (int)ids.size();
        for (int at = 0, k, i = 0; at < all; at += k, i ^= 1) {
            k = std::min(bulk.most, all - at);
            bulk_pass(&ids[at], k, stages[i], at + k == all, with_draft ? std::min(k, all - 1 - at) : 0);
        }
        wait();
        return 1;
    }
#endif

    /* Feeds a prompt. Afterwards h_token has the next token, and X[k - 1] of the last pass the streams of the last one. */
    int prefill(const std::vector<int32_t> &ids, bool with_draft) {
        const int all = (int)ids.size();
        int k = 0;
#ifdef NABI_QWEN4_BULK
        if (bulk.most && all > WIDE && !decoded) k = prefill_bulk(ids, with_draft);
        else
#endif
        for (int at = 0; at < all; at += k) {
            /* After decoding, one token alone first: a pass with drafts leaves states behind that it brings up to date. Without
             * drafts too, so that the chunks after it are cut in the same places and give the same bits. */
            if (decoded) {
                decoded = false;
                pass(&ids[at], k = 1, all == 1 ? LAST : NO_HEAD, true, false);
                wait();
                if (all == 1) break;
                if (with_draft) draft(&ids[at + 1], 0, 1, false, false), wait();
                k = prefill(std::vector<int32_t>(ids.begin() + 1, ids.end()), with_draft);
                break;
            }
            k = std::min<int>(WIDE, all - at);
            pass(&ids[at], k, at + k == all ? LAST : NO_HEAD, true, false);
            wait();
            const int known = std::min(k, all - 1 - at); /* tokens whose successor is in the prompt */
            if (with_draft && known) {
                const int32_t next = h_token[0];
                draft(&ids[at + 1], 0, known, false, false), wait();
                h_token[0] = next;
            }
        }
        if (with_draft) unseen.assign(1, 0), unseen_from = k - 1;
        return k;
    }

    /* ---- for nabi_qwen4_session.h ---- */
    /* Keys and values stay where they are: a later token overwrites its position, as after a rejected draft. What no position
     * keeps is copied to the host: the DeltaNet states, the history of the convolutions and the ring of index keys, 64 MB. And for
     * the draft layer, which is a token behind, the streams of the last token. */
    struct saved { int pos, dpos; int32_t before[2]; bool drafts; std::vector<uint8_t> bytes; };
    /* The caches of the first n positions, and of the first `behind` ones of the draft layer. For nabi_qwen4_warm.h. */
    template <class F> void each_cache(int n, int behind, F f) {
        for (int i = 0; i < 41; i++) if (const int have = i < 40 ? n : behind; L[i].full && have) {
            const auto &c = L[i].cache;
            f(c.mean, Q4_KV_WIDTH * sizeof(float));
            f(c.calib, Q4_CALIB * Q4_KV_WIDTH * sizeof(__half));
            f(c.kv.data, q4_pro_bytes(have, quant));
            f(c.pool, q4_pool_bytes(have));
        }
    }
    size_t saved_bytes() {
        size_t size = Q4_WIDE * sizeof(float);
        each_state(0, [&](const float *, size_t n) { size += n; });
        return size;
    }
    template <class F> void each_state(int past, F f) {
        for (int i = 0; i < 41; i++) {
            const layer &l = L[i];
            if (l.full) f(l.tail, Q4_RING * Q4_INDEX_DIM * sizeof(float));
            else f(l.state, 32 * 128 * 128 * sizeof(float)), f(l.past + (size_t)past * Q4_LINEAR_WIDE, 3 * Q4_LINEAR_WIDE * sizeof(float));
        }
        f(ple_in + (size_t)past * Q4_WIDE, PLE_KEEP * Q4_WIDE * sizeof(float));
    }
    void save(saved &to) {
        REQUIRE(!next_kept.late && owed == Q4_OWE_NOTHING, "a state with undecided tokens");
        REQUIRE(unseen.size() <= 1, "a state with tokens the draft layer has not read");
        size_t at = Q4_WIDE * sizeof(float);
        to.bytes.resize(saved_bytes()), to.pos = pos, to.dpos = dpos, to.drafts = !unseen.empty(), to.before[0] = before[0], to.before[1] = before[1];
        wait();
        if (to.drafts) CHECK(cudaMemcpy(to.bytes.data(), X + (size_t)unseen_from * Q4_WIDE, at, cudaMemcpyDeviceToHost));
        each_state(next_kept.past, [&](const float *p, size_t n) { CHECK(cudaMemcpy(to.bytes.data() + at, p, n, cudaMemcpyDeviceToHost)), at += n; });
    }
    void load(const saved &from) {
        size_t at = Q4_WIDE * sizeof(float);
        wait();
        CHECK(cudaMemcpy(X, from.bytes.data(), at, cudaMemcpyHostToDevice));
        each_state(0, [&](float *p, size_t n) { CHECK(cudaMemcpy(p, from.bytes.data() + at, n, cudaMemcpyHostToDevice)), at += n; });
        next_kept = {0, 0}, owed = Q4_OWE_NOTHING;
        pos = from.pos, dpos = from.dpos, before[0] = from.before[0], before[1] = from.before[1];
        unseen.assign(from.drafts, 0), unseen_from = 0, decoded = false;
        /* the draft layer reads its 16th token again and then centers its keys anew */
        if (prokv && dpos < Q4_CALIB) CHECK(cudaMemset(L[40].cache.mean, 0, Q4_KV_WIDTH * sizeof(float)));
    }
    void feed(const int32_t *ids, size_t n) {
        if (drafts && !unseen.empty()) catch_up(ids[0], false, false);
        prefill(std::vector<int32_t>(ids, ids + n), drafts);
    }
};
static_assert((int)qwen4_session<engine>::FIRST_MARK == (int)Q4_CALIB, "a mark must not come before the keys are centered");

/* ---- commands --------------------------------------------------------------------------------------------------- */

static std::vector<int32_t> read_ids(const std::string &path) {
    FILE *f = fopen(path.c_str(), "rb");
    REQUIRE(f, "%s: cannot read", path.c_str());
    std::vector<int32_t> v;
    int32_t b[4096];
    for (size_t n; (n = fread(b, 4, 4096, f));) v.insert(v.end(), b, b + n);
    fclose(f);
    REQUIRE(!v.empty(), "%s: no tokens", path.c_str());
    return v;
}
static bool stops(int id) { return id == 248046 || id == 248044; }

/* What proposes tokens. Whatever it says, the output is that of greedy decoding: a draft counts only if the decoder says the same.
 *     SPEC_MTP     one token of the draft layer in every pass
 *     SPEC_NGRAM   up to 3 tokens that followed the longest earlier copy of the end of the text
 *     SPEC_HYBRID  the draft layer, continued from its own output, or the copy; as many tokens as pay for themselves */
enum { SPEC_OFF, SPEC_MTP, SPEC_NGRAM, SPEC_HYBRID, SPEC_MODES };
struct speculator {
    enum { MOST = KMAX - 1, LONGEST = 16 };
    /* Milliseconds on the P40 at a context of 64: only the ratios matter, and only for how far to draft. */
    static double pass_cost(int k) { static const double ms[KMAX + 1] = {0, 16.0, 18.2, 21.1, 25.1}; return ms[k]; }
    static constexpr double DRAFT_COST = 1.4, CHAIN_COST = 1.3;
    double right[LONGEST + 1], tried[LONGEST + 1]; /* tokens of copies by the length of the match */
    speculator() { for (int i = 0; i <= LONGEST; i++) tried[i] = 4, right[i] = 4 * std::min(0.9, 0.25 + 0.08 * i); }

    /* The latest of the longest matches, two tokens or more. Returns its length and up to MOST tokens. */
    static int copy(const std::vector<int32_t> &text, std::vector<int32_t> &to) {
        const int last = (int)text.size() - 1;
        int longest = 1, at = -1;
        for (int j = last - 1; j >= 1 && longest < LONGEST; j--) {
            if (text[j] != text[last] || text[j - 1] != text[last - 1]) continue;
            int n = 2;
            while (n < LONGEST && n <= j && text[j - n] == text[last - n]) n++;
            if (n > longest) longest = n, at = j;
        }
        to.clear();
        if (at < 0) return 0;
        for (int i = 1; i <= MOST; i++) to.push_back(at + i <= last ? text[at + i] : to[at + i - last - 1]);
        return longest;
    }
    double chance(int length) const { return right[length] / tried[length]; }
    void learn(int length, int proposed, int accepted) { right[length] += accepted, tried[length] += std::min(proposed, accepted + 1); }

    /* Whether one more draft, right with probability `p` if all before it are, makes the pass yield more per second.
     * tokens, ms: expected so far. */
    struct plan { double tokens = 1, ms = 0, all = 1; int k = 1; };
    static bool pays(const plan &a, double p, double extra) {
        const double more = extra + pass_cost(a.k + 1) - pass_cost(a.k);
        return a.k <= MOST && a.all * p * a.ms > a.tokens * more;
    }
    static void add(plan &a, double p, double extra) { a.ms += extra + pass_cost(a.k + 1) - pass_cost(a.k), a.all *= p, a.tokens += a.all, a.k++; }
};

/* One pass of decoding after another: proposes, checks, and says which tokens follow. What was fed beyond the tokens that the
 * caller then keeps costs nothing, see engine::settle(). */
struct stepper {
    engine &E;
    speculator S;
    std::vector<int32_t> ids, said, copied; /* fed by the last pass, until keep(); said[t] is the token after ids[t] */
    long at = 0;                            /* position of ids[0] */
    int length = 0;                         /* of the match, if the drafts were copied */
    double drafting = 0;
    explicit stepper(engine &e) : E(e) {}

    /* After a prompt of n tokens. */
    void begin(size_t n) { ids.clear(), said.assign(1, E.h_token[0]), at = (long)n - 1; }

    /* text: everything so far; its last token was not fed yet. `draw`: by engine::how, else the most likely tokens. */
    void step(const std::vector<int32_t> &text, int spec, bool with_graph, bool ignore_eos, bool draw, const std::string &edit = "") {
        const double t = now();
        const bool layer = spec == SPEC_MTP || spec == SPEC_HYBRID;
        const int room = E.verify_room();
        ids.assign(1, text.back()), length = 0;
        if (!E.unseen.empty()) E.catch_up(text.back(), layer, with_graph);
        REQUIRE(!layer || !E.unseen.empty(), "drafts need a prompt that the draft layer has read");
        if (spec == SPEC_MTP) ids.push_back(E.h_token[0]);
        if (spec == SPEC_NGRAM || spec == SPEC_HYBRID) {
            length = speculator::copy(text, copied);
            const double p = length ? S.chance(length) : 0;
            speculator::plan a;
            a.ms = speculator::pass_cost(1) + (layer ? speculator::DRAFT_COST : 0);
            const int32_t first = layer ? E.h_token[0] : -1;
            const double sure = layer ? E.h_chance[0] : 0;
            /* the copy, if the draft layer agrees or knows less */
            if (length && (!layer || first == copied[0] || p > sure)) {
                double each = layer && first == copied[0] ? std::max(p, sure) : p;
                for (int i = 0; i < speculator::MOST && speculator::pays(a, each, 0); i++, each = p) speculator::add(a, each, 0), ids.push_back(copied[i]);
            } else {
                length = 0;
                if (layer && speculator::pays(a, sure, 0)) {
                    speculator::add(a, sure, 0), ids.push_back(first);
                    /* the next proposal is about as sure as the last one */
                    for (int depth = 1; depth < speculator::MOST && depth + 1 < room && speculator::pays(a, E.h_chance[0], speculator::CHAIN_COST); depth++) {
                        E.chain(ids.back(), depth, with_graph), E.wait();
                        const double p = E.h_chance[0];
                        a.ms += speculator::CHAIN_COST;
                        if (!speculator::pays(a, p, 0)) break;
                        speculator::add(a, p, 0), ids.push_back(E.h_token[0]);
                    }
                }
            }
        }
        if ((int)ids.size() > room) ids.resize(room);
        const int n = (int)ids.size();
        drafting += now() - t;
        at = E.pos;
        E.pass(ids.data(), n, engine::EVERY, n == 1, with_graph), E.decoded = true;
        if (!edit.empty()) E.change(0, edit);
        if (draw) E.choose(0, n, at, 0);
        E.wait();
        int stay = 1;
        while (stay < n && E.h_token[stay - 1] == ids[stay] && (ignore_eos || !stops(ids[stay]))) stay++;
        said.assign(E.h_token, E.h_token + stay);
        if (length && n > 1) S.learn(length, n - 1, stay - 1);
    }
    /* The first `count` tokens of the last answer are right: as many of the fed ones stay. Returns them. */
    std::vector<int32_t> keep(int count) {
        std::vector<int32_t> fed;
        if (ids.empty()) return fed;
        REQUIRE(count >= 1 && count <= (int)said.size(), "the last answer had %zu tokens", said.size());
        if (ids.size() > 1) E.settle(ids.data(), count);
        fed.assign(ids.begin(), ids.begin() + count);
        if (!E.unseen.empty()) E.unseen.assign(said.begin(), said.begin() + count), E.unseen_from = 0;
        ids.clear();
        return fed;
    }
    /* Chooses the token after the first `count` ones of the last answer again. */
    void again(int count, int attempt, const std::string &edit) {
        REQUIRE(count >= 0 && count < (int)said.size(), "the last answer had %zu tokens", said.size());
        if (!edit.empty()) E.change(count, edit);
        E.choose(count, 1, at + count, attempt), E.wait();
        said.resize(count + 1), said[count] = E.h_token[count];
    }
};

static void generate(engine &E, int count, bool with_graph, int spec, const std::vector<int32_t> &prompt, bool ignore_eos) {
    REQUIRE(prompt.size() + count - 1 <= (size_t)E.max_seq, "the context is full: --max-seq %d", E.max_seq);
    E.reset();
    gram_table &G = E.grams;
    const double captured = E.capture_seconds, g0 = G.seconds, t0 = now();
    E.prefill(prompt, spec == SPEC_MTP || spec == SPEC_HYBRID);
    std::vector<int32_t> out = {E.h_token[0]}, text = prompt;
    text.push_back(out[0]);
    const double t1 = now(), g1 = G.seconds;
    const uint64_t rows1 = G.asked, mapped1 = G.mapped;
    int passes = 0, accepted = 0, drafted = 0, sizes[KMAX + 1] = {}, kept[KMAX + 1] = {}, from_copies = 0, right_copies = 0;
    std::vector<double> steps;
    stepper S(E);
    while ((int)out.size() < count && (ignore_eos || !stops(out.back()))) {
        const double t = now();
        S.step(text, spec, with_graph, ignore_eos, false);
        const int n = (int)S.ids.size(), stay = (int)S.said.size();
        out.insert(out.end(), S.said.begin(), S.said.end()), text.insert(text.end(), S.said.begin(), S.said.end());
        S.keep(stay);
        if (S.length && n > 1) from_copies += n - 1, right_copies += stay - 1;
        drafted += n - 1, accepted += stay - 1, sizes[n]++, kept[stay]++, passes++;
        steps.push_back(now() - t);
    }
    const double drafting = S.drafting;
    E.wait();
    const double t2 = now();
    if ((int)out.size() > count) out.resize(count);
    const double wall = t2 - t1, seconds = wall - (E.capture_seconds - captured), grams = G.seconds - g1;
    std::sort(steps.begin(), steps.end());
    printf("{\"prompt\": %zu, \"prefill_s\": %.4f, \"prefill_ngram_s\": %.6f, \"tokens\": %zu, \"passes\": %d, \"drafted\": %d, \"accepted\": %d, \"decode_s\": %.4f, \"ngram_s\": %.6f, "
           "\"wall_decode_s\": %.6f, \"wall_tok_s\": %.2f, "
           "\"tok_s\": %.2f, \"tok_s_without_ngram\": %.2f, \"median_pass_ms\": %.3f, \"draft_ms_per_pass\": %.3f, \"ngram_rows_from_table\": %llu, \"ngram_rows\": %llu, \"graph\": %d, \"mtp\": %d, "
           "\"copied\": [%d, %d], \"pass_sizes\": [%d, %d, %d, %d], \"kept\": [%d, %d, %d, %d], \"graphs\": %zu, \"nodes\": %zu, \"capture_s\": %.3f, \"ids\": [",
           prompt.size(), t1 - t0, g1 - g0, out.size(), passes, drafted, accepted, seconds, grams, wall, wall > 0 ? (out.size() - 1) / wall : 0.,
           (out.size() - 1) / seconds, (out.size() - 1) / (seconds - grams),
           steps.empty() ? 0.0 : steps[steps.size() / 2] * 1e3, passes ? drafting / passes * 1e3 : 0.0, (unsigned long long)(G.mapped - mapped1), (unsigned long long)(G.asked - rows1), with_graph, spec,
           from_copies, right_copies, sizes[1], sizes[2], sizes[3], sizes[4], kept[1], kept[2], kept[3], kept[4], E.graphs.size(), E.max_nodes, E.capture_seconds - captured);
    for (size_t i = 0; i < out.size(); i++) printf("%s%d", i ? ", " : "", out[i]);
    printf("]}\n");
}

static void perplexity(engine &E, const std::vector<int32_t> &ids, size_t start, size_t windows, size_t window, const std::string &out) {
    double total = 0, t = now(), g = E.grams.seconds;
    size_t scored = 0, hits = 0;
    std::vector<float> each;
    for (size_t w = start; w < start + windows && w * window + 1 < ids.size(); w++) {
        const size_t a = w * window, b = std::min(a + window, ids.size() - 1); /* the last target is the next window's first token */
        E.reset();
        for (size_t at = a; at < b; at += WIDE) {
            const int k = (int)std::min<size_t>(WIDE, b - at);
            E.pass(&ids[at], k, engine::NO_HEAD, true, false);
            for (int i = 0; i < k; i += KMAX) {
                const int n = std::min<int>(KMAX, k - i);
                E.head(E.h + (size_t)i * 2048, n);
                CHECK(cudaMemcpyAsync(E.target, &ids[at + i + 1], n * 4, cudaMemcpyHostToDevice, E.s));
                nll_kernel<<<n, 256, 0, E.s>>>(E.logits, E.vocab, E.target, E.nll + i, E.best + i);
            }
            double v[WIDE];
            int32_t top[WIDE];
            CHECK(cudaMemcpyAsync(v, E.nll, sizeof v, cudaMemcpyDeviceToHost, E.s)), CHECK(cudaMemcpyAsync(top, E.best, sizeof top, cudaMemcpyDeviceToHost, E.s));
            E.wait();
            for (int i = 0; i < k; i++) total += v[i], scored++, hits += top[i] == ids[at + i + 1], each.push_back((float)v[i]);
        }
    }
    if (!out.empty()) {
        FILE *f = fopen(out.c_str(), "wb");
        REQUIRE(f && fwrite(each.data(), 4, each.size(), f) == each.size() && !fclose(f), "%s: cannot write", out.c_str());
    }
    t = now() - t, g = E.grams.seconds - g;
    printf("{\"scored\": %zu, \"nll_sum\": %.6f, \"nll\": %.6f, \"ppl\": %.4f, \"top1_hits\": %zu, \"seconds\": %.2f, \"ngram_s\": %.2f, \"tok_s\": %.1f}\n",
           scored, total, total / scored, exp(total / scored), hits, t, g, scored / t);
}

static void write_logits(engine &E, const std::vector<int32_t> &ids, int pass, const std::string &out) {
    REQUIRE(pass >= 1 && pass <= WIDE, "a pass has 1 to 32 tokens");
    FILE *f = fopen(out.c_str(), "wb");
    REQUIRE(f, "%s: cannot write", out.c_str());
    std::vector<float> v((size_t)KMAX * E.vocab);
    E.reset();
    for (size_t at = 0; at < ids.size(); at += pass) {
        const int k = (int)std::min<size_t>(pass, ids.size() - at);
        E.pass(&ids[at], k, engine::NO_HEAD, true, false);
        for (int i = 0; i < k; i += KMAX) {
            const int n = std::min<int>(KMAX, k - i);
            E.head(E.h + (size_t)i * 2048, n), E.wait();
            CHECK(cudaMemcpy(v.data(), E.logits, (size_t)n * E.vocab * 4, cudaMemcpyDeviceToHost));
            REQUIRE(fwrite(v.data(), 4, (size_t)n * E.vocab, f) == (size_t)n * E.vocab, "short write");
        }
    }
    REQUIRE(!fclose(f), "short write");
    printf("{\"tokens\": %zu, \"pass\": %d}\n", ids.size(), pass);
}

static void write_trace(engine &E, const std::vector<int32_t> &ids, const std::string &out) {
    REQUIRE(ids.size() <= WIDE, "a trace has up to 32 tokens");
    std::vector<float> v;
    E.reset();
    E.trace = &v, E.pass(ids.data(), (int)ids.size(), engine::NO_HEAD, true, false), E.wait(), E.trace = nullptr;
    FILE *f = fopen(out.c_str(), "wb");
    REQUIRE(f && fwrite(v.data(), 4, v.size(), f) == v.size() && !fclose(f), "%s: cannot write", out.c_str());
    printf("{\"tokens\": %zu, \"stages\": %zu}\n", ids.size(), v.size() / ids.size() / Q4_WIDE);
}

/* Decode passes over given tokens: the speed without a dependence on what the model says, and the logits of a graph. */
/* k > 1: every pass has up to k tokens, of which the first is right and a changing number of the others wrong, as if drafted:
 * the logits of the tokens that stay must be those of k = 1. */
static void force(engine &E, const std::vector<int32_t> &ids, int from, bool with_graph, int k, const std::string &out) {
    REQUIRE(from > 0 && from < (int)ids.size() && k >= 1 && k <= KMAX, "nothing to feed");
    REQUIRE(ids.size() <= (size_t)E.max_seq, "the context is full: --max-seq %d", E.max_seq);
    std::vector<float> all;
    std::vector<double> steps;
    E.reset();
    E.prefill(std::vector<int32_t>(ids.begin(), ids.begin() + from), false);
    const double captured = E.capture_seconds;
    double grams = E.grams.seconds, total = 0, submit = 0;
    std::vector<float> many((size_t)KMAX * E.vocab);
    size_t fed = 0;
    for (size_t i = from; i < ids.size();) {
        const int n = std::min({k, E.verify_room(), (int)(ids.size() - i)}), stay = k == 1 ? 1 : 1 + (int)((i * 2654435761u >> 7) % n);
        int32_t now_ids[KMAX];
        for (int j = 0; j < n; j++) now_ids[j] = j < stay ? ids[i + j] : (int32_t)((ids[i + j] + 1000u * j + 7) % 200000);
        const double t = now(), c = E.capture_seconds;
        E.pass(now_ids, n, k == 1 ? engine::LAST : engine::EVERY, k == 1, with_graph);
        const double sent = now();
        E.wait();
        if (k > 1) E.settle(now_ids, stay);
        steps.push_back(now() - t - (E.capture_seconds - c)), total += steps.back(), submit += sent - t - (E.capture_seconds - c);
        i += stay, fed += stay;
        if (out.empty()) continue;
        CHECK(cudaMemcpy(many.data(), E.logits, (size_t)stay * E.vocab * 4, cudaMemcpyDeviceToHost));
        all.insert(all.end(), many.begin(), many.begin() + (size_t)stay * E.vocab);
    }
    grams = E.grams.seconds - grams;
    if (!out.empty()) {
        FILE *f = fopen(out.c_str(), "wb");
        REQUIRE(f && fwrite(all.data(), 4, all.size(), f) == all.size() && !fclose(f), "%s: cannot write", out.c_str());
    }
    const size_t n = steps.size();
    std::sort(steps.begin(), steps.end());
    printf("{\"passes\": %zu, \"graph\": %d, \"k\": %d, \"nodes\": %zu, \"tok_s\": %.2f, \"median_ms\": %.3f, \"worst_ms\": %.3f, \"submit_ms\": %.3f, \"ngram_ms\": %.3f, \"capture_s\": %.3f, \"graphs\": %zu}\n",
           n, with_graph, k, E.max_nodes, fed / total, steps[n / 2] * 1e3, steps[n - 1] * 1e3, submit / n * 1e3, grams / n * 1e3, E.capture_seconds - captured, E.graphs.size());
}

/* Forces a cold expert into every layer's route and computes its gate and up with nabi_225bit_cuda.cuh as well. */
static void cold_check(engine &E) {
    long words = 0, wrong = 0, experts = 0;
    std::vector<uint16_t> zero(F_ROWS * F_HIDDEN, 0);
    uint16_t *router;
    float *y;
    CHECK(cudaMalloc(&router, zero.size() * 2)), CHECK(cudaMemcpy(router, zero.data(), zero.size() * 2, cudaMemcpyHostToDevice)), CHECK(cudaMalloc(&y, 1024 * 4));
    std::vector<float> in(2048);
    for (int l = 0; l < 40; l++) {
        const uint32_t *refs = (const uint32_t *)(E.f.base + E.f.t.at("layers." + std::to_string(l) + ".mlp.refs")->offset);
        for (int i = 0; i < 2048; i++) in[i] = sinf(0.37f * i * (l + 1)) * (1 + i % 7);
        CHECK(cudaMemcpy(E.x, in.data(), 2048 * 4, cudaMemcpyHostToDevice));
        layer view = E.L[l];
        view.router = router; /* equal logits: experts 0 to 7 */
        E.encode(E.x, 16, 1), E.experts(view, 1), E.wait();
        std::vector<float> a(1024), b(1024);
        for (int slot = 0; slot < F_TOP_K; slot++) {
            if (!(refs[slot] & REF_2BIT)) continue;
            CHECK(nabi225::gemv_int8((const nabi225::panel *)(E.L[l].bank + (size_t)(refs[slot] & ~REF_2BIT) * 64), E.codes, y, 1024, 2048, KMAX, E.s));
            E.wait();
            CHECK(cudaMemcpy(b.data(), y, 1024 * 4, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(a.data(), E.moe.mid + slot * F_INTER, F_INTER * 4, cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(a.data() + F_INTER, E.moe.mid + F_MID + slot * F_INTER, F_INTER * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < 1024; i++) words++, wrong += memcmp(&a[i], &b[i], 4) != 0;
            experts++;
        }
    }
    CHECK(cudaFree(router)), CHECK(cudaFree(y));
    printf("{\"cold_experts\": %ld, \"words\": %ld, \"mismatches\": %ld}\n", experts, words, wrong);
}

/* The answer to `open` and `next`. */
static void answer(engine &E, size_t cached, size_t fed, double seconds, const std::string &out) {
    static std::vector<float> v;
    if (out != "-") {
        v.resize(E.vocab);
        CHECK(cudaMemcpy(v.data(), E.logits, v.size() * 4, cudaMemcpyDeviceToHost));
        FILE *f = fopen(out.c_str(), "wb");
        REQUIRE(f && fwrite(v.data(), 4, v.size(), f) == v.size() && !fclose(f), "%s: cannot write", out.c_str());
    }
    printf("{\"token\": %d, \"cached\": %zu, \"fed\": %zu, \"seconds\": %.6f}\n", E.h_token[0], cached, fed, seconds);
}

static void answer(const stepper &S, size_t drafted, double seconds) {
    printf("{\"tokens\": [");
    for (size_t i = 0; i < S.said.size(); i++) printf("%s%d", i ? ", " : "", S.said[i]);
    printf("], \"drafted\": %zu, \"seconds\": %.6f}\n", drafted, seconds);
}

/* The cards this program has kernels for; scripts/build_release.sh looks for this text. */
#ifndef NABI_QWEN4_ARCHS
#define NABI_QWEN4_ARCHS ""
#endif
static const char built_for[] = "NABI_QWEN4_ARCHS=" NABI_QWEN4_ARCHS;
static bool runs_on(int major, int minor) {
    std::istringstream in(strchr(built_for, '=') + 1);
    bool any = false;
    for (int a; in >> a; any = true) if (a / 10 == major && a % 10 <= minor) return true;
    return !any;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--archs")) return puts(strchr(built_for, '=') + 1), 0;
    const char *model = nullptr, *table = nullptr, *rows = nullptr;
    int max_seq = 0, keep = 0, one_launch = 1, chunk = -1;
    bool tensor = true, full = false, drafts = true;
    int quant = NABI_CUDA_KV_Q4;
    bool prewarm = false;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string o = argv[i];
        if (o == "--nabi") model = argv[i + 1];
        else if (o == "--ngram") table = argv[i + 1];
        else if (o == "--rows") rows = argv[i + 1];
        else if (o == "--prewarm-ngram") {
            const std::string v = argv[i + 1];
            REQUIRE(v == "0" || v == "1", "--prewarm-ngram expects 0 or 1");
            prewarm = v == "1";
        }
        else if (o == "--max-seq") {
            char *end;
            const long n = old_strtol(argv[i + 1], &end, 10);
            REQUIRE(!*end && n >= 64 && n <= I_MAX_GROUPS * I_RATIO,
                    "--max-seq must be from 64 to %d", I_MAX_GROUPS * I_RATIO);
            max_seq = (int)n;
        } else if (o == "--kv") {
            const std::string mode = argv[i + 1];
            REQUIRE(mode == "pro-q4" || mode == "pro-q8" || mode == "fp32", "--kv must be pro-q4, pro-q8 or fp32");
            quant = mode == "pro-q4" ? NABI_CUDA_KV_Q4 : mode == "pro-q8" ? NABI_CUDA_KV_Q8 : 0;
        }
        else if (o == "--flow") one_launch = (int)old_strtol(argv[i + 1], nullptr, 10);
        else if (o == "--prefill-chunk") {
            char *end;
            const long n = old_strtol(argv[i + 1], &end, 10);
            REQUIRE(!*end && n >= 0 && n <= 2048 && n % 32 == 0, "--prefill-chunk must be 0 (passes of 32) or a multiple of 32 up to 2048");
            chunk = (int)n;
        } else if (o == "--prefill-math") {
            const std::string math = argv[i + 1];
            REQUIRE(math == "gemm" || math == "full" || math == "int", "--prefill-math must be gemm, full or int");
            tensor = math != "int", full = math == "full";
        }
        else if (o == "--drafts") drafts = old_strtol(argv[i + 1], nullptr, 10) != 0; /* 0: `open` leaves the draft layer out, and `step` cannot use it */
        else if (o == "--keep-cached") keep = (int)old_strtol(argv[i + 1], nullptr, 10);
        else REQUIRE(false, "unknown option %s", o.c_str());
    }
    REQUIRE(model && argc % 2, "usage: %s --nabi FILE --ngram FILE [--prewarm-ngram 0|1] [--rows FILE] [--max-seq N] [--kv pro-q4|pro-q8|fp32] [--flow 0|1] [--keep-cached 0|1] [--prefill-chunk N] [--prefill-math gemm|full|int] [--drafts 0|1]", argv[0]);
    const bool prokv = quant != 0;
    if (!max_seq) max_seq = prokv ? 524288 : 8192;
    CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
    CHECK(cudaSetDevice(0));
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
#if defined(NABI_QWEN4_SM61)
    REQUIRE(p.major == 6, "built for sm_61, but the visible device is %s", p.name);
#endif
    REQUIRE(runs_on(p.major, p.minor), "%s is sm_%d%d, and this program has kernels for sm_ %s only. Build it with make -B qwen4-cuda QWEN4_ARCH=%d%d",
            p.name, p.major, p.minor, strchr(built_for, '=') + 1, p.major, p.minor);
    const double t = now();
    model_file f(model);
    gram_table g(table, rows);
    size_t free0, free1, total;
    CHECK(cudaMemGetInfo(&free0, &total));
    engine E(f, g, max_seq, keep, quant);
    E.one_launch = one_launch, E.drafts = drafts;
    std::string blas;
#ifdef NABI_QWEN4_BULK
    if (chunk) blas = nabi_load_cublas();
    if (chunk > WIDE) REQUIRE(!blas.empty(), "--prefill-chunk needs cuBLAS: %s was not found. NABI_CUBLAS can name it", NABI_CUBLAS_SO);
    if (chunk < 0) {
        chunk = prokv && p.major >= 8 ? std::min(1024, (max_seq + 31) / 32 * 32) : 0;
        if (chunk && blas.empty()) {
            chunk = 0;
            fprintf(stderr, "note: %s was not found, so prompts are read 32 tokens at a time, which is slower. `pip install nvidia-cublas-cu%d` adds it\n",
                    NABI_CUBLAS_SO, CUBLAS_VER_MAJOR);
        }
    }
    if (chunk > WIDE) E.start_bulk(chunk, tensor, full || !tensor);
    else chunk = 0;
#else
    REQUIRE(chunk <= WIDE, "--prefill-chunk needs a build without NABI_QWEN4_SM61");
    (void)tensor, (void)full, chunk = 0;
#endif
    CHECK(cudaMemGetInfo(&free1, &total));
    const double warm_start = now();
    const long resident = prewarm ? (long)g.prewarm(E.embed, (size_t)E.vocab * 4096) : -1;
    const double warm_seconds = prewarm ? now() - warm_start : 0.;
    if (g.base) madvise((void *)g.base, g.bytes, MADV_RANDOM);
    printf("{\"ready\": true, \"card\": \"%s\", \"bus\": %d, \"load_s\": %.1f, \"weight_bytes\": %zu, \"weight_gib\": %.3f, \"bank_bytes\": %zu, \"state_and_work_bytes\": %zu, "
           "\"allocated_bytes\": %zu, \"max_seq\": %d, \"kv\": \"%s\", \"index\": \"%s\", \"kv_bytes\": %zu, \"index_bytes\": %zu, \"free_bytes\": %zu, \"total_bytes\": %zu, "
           "\"ngram_format\": \"%s\", \"ngram_bytes\": %zu, \"prewarm_s\": %.3f, \"ngram_resident_pages\": %ld, \"ngram_pages\": %zu, \"prefill_chunk\": %d, \"prefill_math\": \"%s\", "
           "\"drafts\": %s, \"cublas\": \"%s\"}\n",
           p.name, p.pciBusID, now() - t, E.weight_bytes, E.weight_bytes / 1073741824.0, E.bank_bytes, E.state_bytes, free0 - free1, max_seq,
           quant == NABI_CUDA_KV_Q8 ? "pro-q8" : prokv ? "pro-q4" : "fp32", prokv ? "int8" : "fp32", E.kv_bytes, E.index_bytes, free1, total,
           g.q4 ? "q4" : "bf16", g.bytes, warm_seconds, resident, (g.bytes + g.page - 1) / g.page, chunk, !chunk ? "passes of 32" : !tensor ? "int" : full ? "full" : "gemm",
           drafts ? "true" : "false", blas.c_str());
    fflush(stdout);
    char *line = nullptr;
    size_t cap = 0;
    qwen4_session<engine> session;
    stepper S(E);
    auto keep_said = [&](int count) { /* 0: all */
        const std::vector<int32_t> fed = S.keep(count ? count : (int)S.said.size());
        session.fed.insert(session.fed.end(), fed.begin(), fed.end());
    };
    auto edit_of = [](std::istringstream &in) { std::string path; in >> path; return path == "-" ? std::string() : path; };
    while (getline(&line, &cap, stdin) > 0) {
        std::istringstream in(line);
        std::string what, file, out;
        in >> what;
        if (what == "forget") S.ids.clear(), S.said.clear(), session.forget(), printf("{\"cached\": 0}\n");
        else if (what == "match") {
            REQUIRE(in >> file, "match FILE");
            keep_said(0);
            printf("{\"cached\": %zu}\n", session.match(read_ids(file)).from);
        } else if (what == "warm-save" || what == "warm-load") {
            const bool reading = what == "warm-load";
            keep_said(0);
            if (reading) REQUIRE(in >> out, "warm-load IDS FILE");
            REQUIRE(std::getline(in >> std::ws, file) && !file.empty(), "expected a snapshot path");
            FILE *fp = fopen(file.c_str(), reading ? "rb" : "wbx");
            REQUIRE(fp, "cannot open the warm snapshot");
            bool ok = qwen4_warm(fp, reading, E, session, [=](void *dst, const void *src, size_t n) {
                CHECK(cudaMemcpy(dst, src, n, reading ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost));
            });
            REQUIRE(fclose(fp) == 0 && ok, "invalid or incomplete warm snapshot");
            if (reading) {
                S.ids.clear(), S.said.clear(); /* answers to what was there before */
                fp = fopen(out.c_str(), "wb");
                REQUIRE(fp && fwrite(session.fed.data(), sizeof(int32_t), session.fed.size(), fp) == session.fed.size()
                        && fclose(fp) == 0, "cannot write the restored prefix IDs");
            }
            printf("{\"cached\": %zu}\n", session.fed.size());
        } else if (what == "open") {
            REQUIRE(in >> file >> out, "open FILE LOGITS [CUT ..]");
            keep_said(0);
            const std::vector<int32_t> ids = read_ids(file);
            REQUIRE(ids.size() <= (size_t)max_seq, "the context is full: --max-seq %d", max_seq);
            std::vector<size_t> cuts;
            for (size_t cut; in >> cut;) cuts.push_back(cut);
            const double from = now();
            const size_t cached = session.open(E, ids, cuts);
            S.begin(ids.size());
            answer(E, cached, ids.size(), now() - from, out);
        } else if (what == "sampler") {
            engine::sampler to;
            REQUIRE(in >> to.temperature >> to.top_k >> to.top_p >> to.seed && to.temperature >= 0 && to.top_k >= 0 && to.top_p >= 0, "sampler T K P SEED");
            E.how = to;
            printf("{\"temperature\": %g}\n", to.temperature);
        } else if (what == "keep") {
            int count;
            REQUIRE(in >> count && count > 0, "keep KEEP");
            keep_said(count);
            printf("{\"fed\": %zu}\n", session.fed.size());
        } else if (what == "next" || what == "step") {
            int32_t id;
            int count = 0, spec = SPEC_OFF;
            REQUIRE(in >> id && !session.fed.empty(), "%s ID .., after open", what.c_str());
            if (what == "next") REQUIRE(in >> out, "next ID LOGITS");
            else REQUIRE(in >> count >> spec && count > 0 && spec >= 0 && spec < SPEC_MODES, "step ID KEEP SPEC [EDIT]");
            const double from = now();
            keep_said(count);
            session.fed.push_back(id); /* the text, for a moment */
            if (!E.drafts && (spec == SPEC_MTP || spec == SPEC_HYBRID)) spec = SPEC_NGRAM;
            S.step(session.fed, spec, true, false, what == "step", what == "step" ? edit_of(in) : "");
            session.fed.pop_back();
            if (what == "next") answer(E, session.fed.size(), session.fed.size() + 1, now() - from, out);
            else answer(S, S.ids.size() - 1, now() - from);
        } else if (what == "pick") {
            int count, attempt;
            REQUIRE(in >> count >> attempt, "pick KEEP TRY [EDIT]");
            const double from = now();
            S.again(count, attempt, edit_of(in));
            answer(S, 0, now() - from);
        } else if (S.ids.clear(), session.forget(), what == "gen" || what == "bench") { /* bench: does not stop at the end of the text */
            int n, graph, mtp;
            REQUIRE(in >> n >> graph >> mtp >> file && n > 0 && mtp >= 0 && mtp < SPEC_MODES, "gen N GRAPH SPEC FILE");
            generate(E, n, graph, mtp, read_ids(file), what == "bench");
        } else if (what == "ppl") {
            size_t a, n, w;
            REQUIRE(in >> file >> a >> n >> w && w > 1 && w <= (size_t)max_seq, "ppl FILE START COUNT WINDOW [OUT]");
            in >> out;
            perplexity(E, read_ids(file), a, n, w, out);
        } else if (what == "logits") {
            int pass;
            REQUIRE(in >> file >> pass >> out, "logits FILE PASS OUT");
            write_logits(E, read_ids(file), pass, out);
        } else if (what == "trace") {
            REQUIRE(in >> file >> out, "trace FILE OUT");
            write_trace(E, read_ids(file), out);
        } else if (what == "force") {
            int from, graph, k = 1;
            REQUIRE(in >> file >> from >> graph, "force FILE FROM GRAPH [K] [OUT]");
            // Older clients send just the output path after GRAPH. A whole
            // integer selects the pass width, so a path like 42.f32 still works.
            std::string arg;
            if (in >> arg) {
                char *end;
                const long width = old_strtol(arg.c_str(), &end, 10);
                if (*end) out = arg;
                else {
                    REQUIRE(width >= 1 && width <= KMAX, "force K must be from 1 to %d", KMAX);
                    k = (int)width;
                    in >> out;
                }
                REQUIRE(!(in >> arg), "force FILE FROM GRAPH [K] [OUT]");
            }
            force(E, read_ids(file), from, graph, k, out);
        } else if (what == "profile") {
            int from;
            REQUIRE(in >> file >> from, "profile FILE FROM");
            const std::vector<int32_t> ids = read_ids(file);
            REQUIRE(from > 0 && from < (int)ids.size(), "nothing to feed");
            std::map<std::string, std::pair<double, int>> parts;
            E.reset(), E.prefill(std::vector<int32_t>(ids.begin(), ids.begin() + from), false);
            E.profile = &parts;
            for (size_t i = from; i < ids.size(); i++) E.pass(&ids[i], 1, engine::LAST, true, false), E.wait();
            E.profile = nullptr;
            printf("{");
            for (auto &q : parts) printf("%s\"%s\": {\"ms_per_token\": %.3f, \"times\": %.0f}", &q == &*parts.begin() ? "" : ", ", q.first.c_str(),
                                         q.second.first / (ids.size() - from) * 1e3, (double)q.second.second / (ids.size() - from));
            printf("}\n");
        } else if (what == "prefill") { /* seconds for the whole prompt, and where they go when every part waits for the card */
            REQUIRE(in >> file, "prefill FILE");
            const std::vector<int32_t> ids = read_ids(file);
            E.reset(), E.wait();
            const double from = now();
            E.prefill(ids, false), E.wait();
            const double took = now() - from;
            std::map<std::string, std::pair<double, int>> parts;
            E.reset(), E.wait(), E.profile = &parts;
            E.prefill(ids, false), E.wait(), E.profile = nullptr;
            printf("{\"prompt\": %zu, \"prefill_s\": %.4f, \"tok_s\": %.1f, \"us_per_token\": {", ids.size(), took, ids.size() / took);
            for (auto &q : parts) printf("%s\"%s\": %.2f", &q == &*parts.begin() ? "" : ", ", q.first.c_str(), q.second.first / ids.size() * 1e6);
            printf("}}\n");
        } else if (what == "cold") cold_check(E);
        else if (what == "quit") break;
        else REQUIRE(what.empty(), "unknown command %s", what.c_str());
        fflush(stdout);
    }
    free(line);
    CHECK(cudaDeviceSynchronize());
    fflush(stdout);
    _exit(0); /* the driver frees the card's memory */
}
