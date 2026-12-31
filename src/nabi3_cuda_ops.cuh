/*
 * nabi3_cuda_ops.cuh - 3-bit panels and their kernel, for src/nabi_cuda_engine.cu and src/nabi_3bit_cuda.cu.
 *
 * SCALES = 1: one binary16 scale per row and 128 inputs, 3.125 bits (NABI_DTYPE_P3125).
 * SCALES = 2: one per row and 64 inputs, 3.25 bits (NABI_DTYPE_P3250).
 */
#ifndef NABI3_CUDA_OPS_CUH
#define NABI3_CUDA_OPS_CUH

#include "nabi_cuda_ops.cuh"

/* Largest activation code with 3-bit panels. The file does not store it: version 3 means INT8. */
#ifndef NABI3_QMAX
#define NABI3_QMAX 127
#endif

namespace {

/* Weights are scale * {-7, -5, -3, -1, 1, 3, 5, 7}. Level v is stored as (v - 1) / 2 in two's
 * complement, so that a code in the top three bits of a byte, with the next bit set, is 16 v.
 *
 * A panel covers the same 32 rows x 128 inputs as a nabi_panel. Three words hold the weights of one
 * row for 32 inputs. Input b + 8 * octet of those is in byte `octet` of a word, at position
 * i = 4 * (b & 1) + (b >> 1): byte = code[2n] << 5 | code[2n + 1] << 2 | two bits, for word n. The
 * three pairs of spare bits, first word on top, are the byte of a fourth such word with codes 6 and 7.
 *
 * code[v][r][band] is the v-th four of the twelve words of row 8 * band + r. The four bands of a row
 * number are neighbours, so a warp reads whole 64-byte lines. */
template <int SCALES> struct alignas(64) panel3 {
    uint32_t code[3][8][4][4];
    uint16_t scale[SCALES][NABI_ROWS]; /* binary16 */
};
static_assert(sizeof(panel3<1>) == NABI_P3125_BYTES && sizeof(panel3<2>) == NABI_P3250_BYTES, "as in the file");
static_assert(NABI3_QMAX > 0 && NABI3_QMAX <= 127, "activation codes are int8");
static_assert(16LL * NABI_COLS * 7 * NABI3_QMAX < 1LL << 31 && NABI_COLS * 7 * NABI3_QMAX <= 1 << 24,
              "the sum of 16 w q fits int32, and w q is exact in FP32");

/* ROWS neighbouring binary16 scales in one load. */
template <int ROWS> __device__ __forceinline__ void load_scales(const uint16_t *from, float scale[ROWS]) {
    if (ROWS == 8) {
        const uint4 b = *(const uint4 *)from;
        half2_to_float(b.x, scale), half2_to_float(b.y, scale + 2 % ROWS);
        half2_to_float(b.z, scale + 4 % ROWS), half2_to_float(b.w, scale + 6 % ROWS);
    } else if (ROWS == 4) {
        const uint2 b = *(const uint2 *)from;
        half2_to_float(b.x, scale), half2_to_float(b.y, scale + 2 % ROWS);
    } else {
        half2_to_float(*(const uint32_t *)from, scale);
    }
}

/* Adds ROWS of one panel's rows, from 8 * band + first, to sum. The operand bytes are 16 times the
 * weight level; the integer sum is exact, so >> 4 is too. */
template <int SCALES, int K, int ROWS>
__device__ __forceinline__ void panel3_add(const panel3<SCALES> *__restrict__ p, int band, int first,
                                           const act *__restrict__ a, float sum[ROWS][K]) {
    int dot[ROWS][K];
#pragma unroll
    for (int h = 0; h < 2; h++) { /* 64 inputs: six words of each row */
        if (h == 0 || SCALES == 2)
#pragma unroll
            for (int r = 0; r < ROWS; r++)
#pragma unroll
                for (int k = 0; k < K; k++) dot[r][k] = 0;
        int4 q[K][2][2];
#pragma unroll
        for (int k = 0; k < K; k++)
#pragma unroll
            for (int i = 0; i < 4; i++) q[k][i >> 1][i & 1] = ((const int4 *)a[k].q[2 * h + (i >> 1)])[i & 1];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint2 m = load_constant((const uint2 *)p->code[1][first + r][band] + h);
            const uint4 f = load_constant((const uint4 *)p->code[2 * h][first + r][band]);
            const uint32_t word[2][3] = {{h ? m.x : f.x, h ? m.y : f.y, h ? f.x : f.z},
                                         {h ? f.y : f.w, h ? f.z : m.x, h ? f.w : m.y}};
#pragma unroll
            for (int w = 0; w < 2; w++) {
                const uint32_t x = word[w][0], y = word[w][1], z = word[w][2];
                uint32_t s = (x << 6 & 0xc0c0c0c0u) | (y << 4 & 0x3f3f3f3fu); /* spare bits; the last two of a */
                s = (s & 0xf0f0f0f0u) | (z << 2 & 0x0f0f0f0fu);               /* byte are not used */
#pragma unroll
                for (int k = 0; k < K; k++) {
                    const int4 e = q[k][w][0], o = q[k][w][1];
                    int acc = dot[r][k];
                    acc = __dp4a((int)((x & 0xe0e0e0e0u) | 0x10101010u), e.x, acc);
                    acc = __dp4a((int)((x << 3 & 0xe0e0e0e0u) | 0x10101010u), e.y, acc);
                    acc = __dp4a((int)((y & 0xe0e0e0e0u) | 0x10101010u), e.z, acc);
                    acc = __dp4a((int)((y << 3 & 0xe0e0e0e0u) | 0x10101010u), e.w, acc);
                    acc = __dp4a((int)((z & 0xe0e0e0e0u) | 0x10101010u), o.x, acc);
                    acc = __dp4a((int)((z << 3 & 0xe0e0e0e0u) | 0x10101010u), o.y, acc);
                    acc = __dp4a((int)((s & 0xe0e0e0e0u) | 0x10101010u), o.z, acc);
                    acc = __dp4a((int)((s << 3 & 0xe0e0e0e0u) | 0x10101010u), o.w, acc);
                    dot[r][k] = acc;
                }
            }
        }
        if (h == 0 && SCALES == 1) continue;
        float scale[ROWS];
        load_scales<ROWS>(p->scale[SCALES == 2 ? h : 0] + 8 * band + first, scale);
#pragma unroll
        for (int k = 0; k < K; k++)
#pragma unroll
            for (int r = 0; r < ROWS; r++)
                sum[r][k] = __fmaf_rn((float)(dot[r][k] >> 4), scale[r] * a[k].ax, sum[r][k]);
    }
}

/* Counts a block as done with its outputs, which any thread may have written. True, in every thread,
 * in the last of `need` blocks, which then sees the outputs of all. No block waits for another. */
__device__ __forceinline__ bool last_block(int *arrived, int need) {
    __shared__ int last;
    __threadfence(); /* the outputs before the count */
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(arrived, 1) == need - 1;
        if (last) *arrived = 0; /* nobody else comes */
    }
    __syncthreads();
    if (last) __threadfence(); /* the count before the reads */
    return last;
}

struct then_act { act_args next; act *to; int *arrived; };
enum { NO_ACT = -1 };

/* gemv_kernel of nabi_cuda_ops.cuh for 3-bit panels, without overlays, and with WARPS warps per panel.
 *
 * The sums are those of one warp, bit for bit: the groups keep their SPLITS shares, and the shares are
 * added in the same order. Warp w has the shares w * SPLITS / WARPS .. and a lane 8 / WARPS rows of one
 * share. Shuffles add the shares of a warp, shared memory those of different warps. A block has PANELS
 * panels.
 *
 * NEXT = SRC_RESIDUAL or SRC_SWIGLU: the kernel also does the work of act_kernel<NEXT>(next, to). A
 * group of 128 outputs, for SRC_SWIGLU of gate and of up, comes from several blocks, and the last of
 * them makes the codes. */
template <int SCALES, int K, int OUT, int WARPS, int PANELS, int NEXT>
__global__ void gemv3_kernel(job j, gemv_args a, const act *__restrict__ acts, then_act then) {
    enum { ROWS = 8 / WARPS, SHARES = SPLITS / WARPS };
    static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4, "a lane has at least two rows");
    static_assert(OUT != OUT_QKV || PANELS * NABI_ROWS == DIM, "a block makes a head");
    __shared__ float head[OUT == OUT_QKV ? K : 1][DIM];
    __shared__ float part[PANELS][WARPS][WARPS > 1 ? K : 1][NABI_ROWS], part_sq[PANELS][WARPS][K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int panel = warp / WARPS, member = warp % WARPS, band = lane & 3;
    const int first = (lane >> 2) % WARPS * ROWS, share = (lane >> 2) / WARPS, split = member * SHARES + share;
    int o = blockIdx.x * PANELS + panel, mi = 0, before = 0;
    const bool used = o < j.outs; /* always in OUT_QKV: a head is four panels */
    if (WARPS == 1 && !used) return;

    float sum[ROWS][K], sq[K];
#pragma unroll
    for (int k = 0; k < K; k++) {
        sq[k] = 0;
#pragma unroll
        for (int r = 0; r < ROWS; r++) sum[r][k] = 0;
    }
    if (used) {
        while (o - before >= j.m[mi].outs) before += j.m[mi++].outs;
        o -= before;
        const panel3<SCALES> *__restrict__ panels = (const panel3<SCALES> *)j.m[mi].panels + o;
        const int outs = j.m[mi].outs, end = j.groups * (split + 1) / SPLITS;
        for (int g = j.groups * split / SPLITS; g < end; g++) {
            const act *__restrict__ in = acts + g * KMAX;
            panel3_add<SCALES, K, ROWS>(panels + (size_t)g * outs, band, first, in, sum);
#pragma unroll
            for (int k = 0; k < K; k++) sq[k] += in[k].sq;
        }
    }

#pragma unroll
    for (int h = 4 * WARPS; h < 32; h *= 2)
#pragma unroll
        for (int k = 0; k < K; k++) {
            sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], h);
#pragma unroll
            for (int r = 0; r < ROWS; r++) sum[r][k] += __shfl_xor_sync(0xffffffffu, sum[r][k], h);
        }

    if (WARPS == 1) {
        if (split == 0)
#pragma unroll
            for (int k = 0; k < K; k++) {
                const float scale = j.inv_n > 0 ? 1.0f / sqrtf(__fmaf_rn(sq[k], j.inv_n, j.eps)) : 1.0f;
                float *out = OUT == OUT_QKV ? &head[k][warp * NABI_ROWS + band * 8]
                                            : a.y + (size_t)(before * K + k * j.m[mi].outs + o) * NABI_ROWS + band * 8;
#pragma unroll
                for (int r = 0; r < ROWS; r++) out[r] = sum[r][k] * scale;
            }
    } else {
        if (share == 0)
#pragma unroll
            for (int k = 0; k < K; k++) {
                if (lane == 0) part_sq[panel][member][k] = sq[k];
#pragma unroll
                for (int r = 0; r < ROWS; r++) part[panel][member][k % (WARPS > 1 ? K : 1)][band * 8 + first + r] = sum[r][k];
            }
        __syncthreads();
        if (used && member == 0)
#pragma unroll
            for (int k = 0; k < K; k++) {
                float s[WARPS], n[WARPS];
#pragma unroll
                for (int w = 0; w < WARPS; w++) s[w] = part[panel][w][k % (WARPS > 1 ? K : 1)][lane], n[w] = part_sq[panel][w][k];
#pragma unroll
                for (int h = WARPS / 2; h > 0; h /= 2)
#pragma unroll
                    for (int w = 0; w < h; w++) s[w] = s[2 * w] + s[2 * w + 1], n[w] = n[2 * w] + n[2 * w + 1];
                const float scale = j.inv_n > 0 ? 1.0f / sqrtf(__fmaf_rn(n[0], j.inv_n, j.eps)) : 1.0f;
                float *out = OUT == OUT_QKV ? &head[k][panel * NABI_ROWS]
                                            : a.y + (size_t)(before * K + k * j.m[mi].outs + o) * NABI_ROWS;
                out[lane] = s[0] * scale;
            }
    }
    if (OUT == OUT_QKV) {
        __syncthreads();
        if (warp < K) finish_head(a, head[warp], blockIdx.x, warp, lane);
    }
    if (NEXT != NO_ACT) {
        enum { GROUP = NABI_COLS / NABI_ROWS };
        static_assert(NEXT == NO_ACT || (GROUP % PANELS == 0 && WARPS * PANELS >= K), "a block is part of one group, with a warp per token");
        const int group = blockIdx.x * PANELS / GROUP % then.next.groups;
        if (last_block(&then.arrived[group], GROUP / PANELS * j.mats) && warp < K)
            act_group<NEXT == SRC_SWIGLU ? SRC_SWIGLU : SRC_RESIDUAL>(then.next, then.to, group, warp, 0, lane);
    }
}

/* ---- wide passes: prefill --------------------------------------------------------------------------
 *
 * 16 or 32 tokens per pass, for nabi_cuda_prefill(). Every sum has the terms of the kernels above in the
 * same order, so the KV cache gets the same bits. What changes is how often memory is read:
 *
 *   gemv3_wide_kernel      the warps of a block hold different tokens and read the same panels at about the
 *                          same time, so one read from memory serves all of them through the L1 cache.
 *   attention_wide_kernel  the same for the keys and values, for all queries of a page of tokens. */
enum { WIDE = NABI_CUDA_PREFILL_KMAX, CHUNK = PAGE, TEAM = 8 /* queries per warp */ };
static_assert(WIDE % CHUNK == 0 && CHUNK % KMAX == 0, "a wide pass is made of whole pages");
static_assert(16LL * NABI_COLS * 7 * NABI3_QMAX < 1LL << 22, "see DOT_ZERO");

/* The bits of 1.5 * 2^23. An int d with |d| < 2^22 added to them gives the bits of 1.5 * 2^23 + d, so a dot
 * product that starts here is a float after one subtraction, exactly and without a conversion. */
enum { DOT_ZERO = 0x4b400000 };

/* (x & 0xe0e0e0e0) | half in one instruction; nvcc makes two of it. */
__device__ __forceinline__ int code_operand(uint32_t x, uint32_t half) {
#ifdef __CUDA_ARCH__
    int out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(x), "r"(0xe0e0e0e0u), "r"(half));
    return out;
#else
    return (int)((x & 0xe0e0e0e0u) | half);
#endif
}

/* panel3_add() with half as many activation codes in registers at a time. half: 0x10101010, the bit that makes
 * a code 16 times a level. It comes as an argument because (x & mask) | half is one instruction only if the
 * compiler does not know both constants. */
template <int SCALES, int K, int ROWS>
__device__ __forceinline__ void panel3_add_wide(const panel3<SCALES> *__restrict__ p, int band, int first,
                                                const act *__restrict__ a, uint32_t half, float sum[ROWS][K]) {
    int dot[ROWS][K];
    float ax[K];
#pragma unroll
    for (int k = 0; k < K; k++) ax[k] = a[k].ax;
#pragma unroll
    for (int h = 0; h < 2; h++) { /* 64 inputs */
        if (h == 0 || SCALES == 2)
#pragma unroll
            for (int r = 0; r < ROWS; r++)
#pragma unroll
                for (int k = 0; k < K; k++) dot[r][k] = DOT_ZERO;
        uint32_t word[ROWS][2][3];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            const uint2 m = load_constant((const uint2 *)p->code[1][first + r][band] + h);
            const uint4 f = load_constant((const uint4 *)p->code[2 * h][first + r][band]);
            word[r][0][0] = h ? m.x : f.x, word[r][0][1] = h ? m.y : f.y, word[r][0][2] = h ? f.x : f.z;
            word[r][1][0] = h ? f.y : f.w, word[r][1][1] = h ? f.z : m.x, word[r][1][2] = h ? f.w : m.y;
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
                const uint32_t x = word[r][w][0], y = word[r][w][1], z = word[r][w][2];
                uint32_t s = (x << 6 & 0xc0c0c0c0u) | (y << 4 & 0x3f3f3f3fu); /* as in panel3_add() */
                s = (s & 0xf0f0f0f0u) | ((z << 2) & 0x0f0f0f0fu);
                const uint32_t in[4] = {x, y, z, s};
                int c[8];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    c[2 * i] = code_operand(in[i], half);
                    c[2 * i + 1] = code_operand(in[i] << 3, half);
                }
#pragma unroll
                for (int k = 0; k < K; k++) {
                    int acc = dot[r][k];
                    acc = __dp4a(c[0], e[k].x, acc), acc = __dp4a(c[1], e[k].y, acc);
                    acc = __dp4a(c[2], e[k].z, acc), acc = __dp4a(c[3], e[k].w, acc);
                    acc = __dp4a(c[4], o[k].x, acc), acc = __dp4a(c[5], o[k].y, acc);
                    acc = __dp4a(c[6], o[k].z, acc), acc = __dp4a(c[7], o[k].w, acc);
                    dot[r][k] = acc;
                }
            }
        }
        if (h == 0 && SCALES == 1) continue;
        float scale[ROWS];
        load_scales<ROWS>(p->scale[h * (SCALES - 1)] + 8 * band + first, scale);
        /* The 16 of the operands leaves with the scale. A power of two changes no bit of any product, unless
         * scale * ax / 16 is below FLT_MIN: with the smallest scale, if no input of the group reaches 4e-28. */
#pragma unroll
        for (int r = 0; r < ROWS; r++) scale[r] *= 0.0625f;
#pragma unroll
        for (int k = 0; k < K; k++)
#pragma unroll
            for (int r = 0; r < ROWS; r++)
                sum[r][k] = __fmaf_rn(__int_as_float(dot[r][k]) - 12582912.0f, scale[r] * ax[k], sum[r][k]);
    }
}

/* y[matrix][K][32 * its outs] for K tokens, KW of them per warp; acts is [groups][WIDE]. A block has PANELS
 * panels. As in gemv3_kernel, WARPS warps share the SPLITS shares of a panel and its tokens. */
template <int SCALES, int K, int KW, int WARPS, int PANELS>
__global__ void __launch_bounds__(32 * K / KW * WARPS * PANELS)
gemv3_wide_kernel(job j, const act *__restrict__ acts, float *__restrict__ y, uint32_t half) {
    enum { ROWS = 8 / WARPS, SHARES = SPLITS / WARPS, CREWS = K / KW };
    static_assert(K % KW == 0 && K <= WIDE && (WARPS == 1 || WARPS == 2 || WARPS == 4), "shape of the block");
    __shared__ float part[WARPS > 1 ? PANELS * CREWS : 1][WARPS][KW][NABI_ROWS], part_sq[WARPS > 1 ? PANELS * CREWS : 1][WARPS][KW];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int crew = warp % CREWS, member = warp / CREWS % WARPS, panel = warp / CREWS / WARPS, band = lane & 3;
    const int first = (lane >> 2) % WARPS * ROWS, share = (lane >> 2) / WARPS, split = member * SHARES + share;
    const int slot = WARPS > 1 ? panel * CREWS + crew : 0;
    int o = blockIdx.x * PANELS + panel, mi = 0, before = 0;
    const bool used = o < j.outs;

    float sum[ROWS][KW], sq[KW];
#pragma unroll
    for (int k = 0; k < KW; k++) {
        sq[k] = 0;
#pragma unroll
        for (int r = 0; r < ROWS; r++) sum[r][k] = 0;
    }
    if (used) {
        while (o - before >= j.m[mi].outs) before += j.m[mi++].outs;
        o -= before;
        const panel3<SCALES> *__restrict__ panels = (const panel3<SCALES> *)j.m[mi].panels + o;
        const int outs = j.m[mi].outs, end = j.groups * (split + 1) / SPLITS;
        for (int g = j.groups * split / SPLITS; g < end; g++) {
            const act *__restrict__ mine = acts + g * WIDE + crew * KW;
            panel3_add_wide<SCALES, KW, ROWS>(panels + (size_t)g * outs, band, first, mine, half, sum);
#pragma unroll
            for (int k = 0; k < KW; k++) sq[k] += mine[k].sq;
        }
    }
#pragma unroll
    for (int h = 4 * WARPS; h < 32; h *= 2)
#pragma unroll
        for (int k = 0; k < KW; k++) {
            sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], h);
#pragma unroll
            for (int r = 0; r < ROWS; r++) sum[r][k] += __shfl_xor_sync(0xffffffffu, sum[r][k], h);
        }

    float *out = used ? y + (size_t)(before * K + crew * KW * j.m[mi].outs + o) * NABI_ROWS : nullptr;
    const size_t next = used ? (size_t)j.m[mi].outs * NABI_ROWS : 0;
    if (WARPS == 1) {
        if (used && split == 0)
#pragma unroll
            for (int k = 0; k < KW; k++) {
                const float scale = j.inv_n > 0 ? 1.0f / sqrtf(__fmaf_rn(sq[k], j.inv_n, j.eps)) : 1.0f;
#pragma unroll
                for (int r = 0; r < ROWS; r++) out[k * next + band * 8 + r] = sum[r][k] * scale;
            }
        return;
    }
    if (share == 0)
#pragma unroll
        for (int k = 0; k < KW; k++) {
            if (lane == 0) part_sq[slot][member][k] = sq[k];
#pragma unroll
            for (int r = 0; r < ROWS; r++) part[slot][member][k][band * 8 + first + r] = sum[r][k];
        }
    __syncthreads();
    if (used && member == 0)
#pragma unroll
        for (int k = 0; k < KW; k++) {
            float s[WARPS], n[WARPS];
#pragma unroll
            for (int w = 0; w < WARPS; w++) s[w] = part[slot][w][k][lane], n[w] = part_sq[slot][w][k];
#pragma unroll
            for (int h = WARPS / 2; h > 0; h /= 2)
#pragma unroll
                for (int w = 0; w < h; w++) s[w] = s[2 * w] + s[2 * w + 1], n[w] = n[2 * w] + n[2 * w + 1];
            const float scale = j.inv_n > 0 ? 1.0f / sqrtf(__fmaf_rn(n[0], j.inv_n, j.eps)) : 1.0f;
            out[k * next + lane] = s[0] * scale;
        }
}

/* gemv3_wide_kernel for sm_61, bit for bit. A P40 is limited by its instructions, and a 128-bit global load counts as
 * eight clocks of an SM's __dp4a even if it hits the L1 cache; from shared memory it is almost free. So a block copies
 * the activations of a step, one group for each of HALF shares, to shared memory once, and the warps of all its PANELS
 * panels read them there. The next step's are on their way while this one is computed.
 *
 * A warp has KW tokens of one panel, a lane four rows and one share. The shares 0 .. 3 make the first round and 4 .. 7
 * the second, instead of two warps at once: that leaves registers for a second panel. */
template <int SCALES, int K, int KW, int PANELS>
__global__ void __launch_bounds__(32 * K / KW * PANELS)
gemv3_shared_kernel(job j, const act *__restrict__ acts, float *__restrict__ y, uint32_t half) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    enum { ROWS = 4, HALF = SPLITS / 2, CREWS = K / KW, THREADS = 32 * CREWS * PANELS, ACT_WORDS = sizeof(act) / 16,
           WORDS = HALF * K * ACT_WORDS, LOADS = (WORDS + THREADS - 1) / THREADS };
    static_assert(K % KW == 0 && K <= WIDE, "shape of the block");
    __shared__ act held[2][HALF][K];
    __shared__ float kept[PANELS * CREWS][ROWS][KW][8], kept_sq[PANELS * CREWS][KW]; /* the first round's sums */
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, band = lane & 3, corner = lane & 7;
    const int first = (lane >> 2 & 1) * ROWS, share = lane >> 3, crew = warp % CREWS;
    const int slot = blockIdx.x * PANELS + warp / CREWS, steps = (j.groups + SPLITS - 1) / SPLITS;
    const bool used = slot < j.outs;
    auto locate = [&](int &before) { /* twice, which costs less than the registers to remember it */
        int mi = 0;
        before = 0;
        while (used && slot - before >= j.m[mi].outs) before += j.m[mi++].outs;
        return mi;
    };

    int4 ahead[LOADS] = {};
    int turn = 0;
    auto fetch = [&](int round, int i) { /* group i of the round's shares. A share without one may get any */
        if (i == steps) round++, i = 0;
        if (round == 2) return;
#pragma unroll
        for (int l = 0; l < LOADS; l++) {
            const int w = threadIdx.x + l * THREADS, s = round * HALF + w / (K * ACT_WORDS), g = j.groups * s / SPLITS + i;
            if (w < WORDS && g < j.groups) ahead[l] = load_constant((const int4 *)(acts + g * WIDE) + w % (K * ACT_WORDS));
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int l = 0; l < LOADS; l++) {
            const int w = threadIdx.x + l * THREADS;
            if (w < WORDS) ((int4 *)held[turn])[w] = ahead[l];
        }
        __syncthreads(); /* also: nobody reads the other buffer any more */
    };
    fetch(0, 0);
    store();

    float sum[ROWS][KW], sq[KW];
    const panel3<SCALES> *__restrict__ panels = nullptr;
    int outs = 0;
    if (used) {
        int before;
        const int mi = locate(before);
        outs = j.m[mi].outs, panels = (const panel3<SCALES> *)j.m[mi].panels + (slot - before);
    }
    for (int round = 0; round < 2; round++) {
#pragma unroll
        for (int k = 0; k < KW; k++) {
            sq[k] = 0;
#pragma unroll
            for (int r = 0; r < ROWS; r++) sum[r][k] = 0;
        }
        const int split = round * HALF + share, start = j.groups * split / SPLITS, count = j.groups * (split + 1) / SPLITS - start;
        for (int i = 0; i < steps; i++) {
            fetch(round, i + 1);
            if (used && i < count) {
                const act *near = &held[turn][share][crew * KW];
                panel3_add_wide<SCALES, KW, ROWS>(panels + (size_t)(start + i) * outs, band, first, near, half, sum);
#pragma unroll
                for (int k = 0; k < KW; k++) sq[k] += near[k].sq;
            }
            turn ^= 1;
            store();
        }
#pragma unroll
        for (int h = 8; h < 32; h *= 2)
#pragma unroll
            for (int k = 0; k < KW; k++) {
                sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], h);
#pragma unroll
                for (int r = 0; r < ROWS; r++) sum[r][k] += __shfl_xor_sync(0xffffffffu, sum[r][k], h);
            }
        if (round == 0 && share == 0)
#pragma unroll
            for (int k = 0; k < KW; k++) {
                if (corner == 0) kept_sq[warp][k] = sq[k];
#pragma unroll
                for (int r = 0; r < ROWS; r++) kept[warp][r][k][corner] = sum[r][k];
            }
    }
    __syncwarp(); /* kept_sq */
    if (!used || share) return;
    int before;
    locate(before);
    float *out = y + (size_t)(before * K + crew * KW * outs + slot - before) * NABI_ROWS + band * 8 + first;
#pragma unroll
    for (int k = 0; k < KW; k++) {
        const float n = kept_sq[warp][k] + sq[k];
        const float scale = j.inv_n > 0 ? 1.0f / sqrtf(__fmaf_rn(n, j.inv_n, j.eps)) : 1.0f;
#pragma unroll
        for (int r = 0; r < ROWS; r++) out[(size_t)k * outs * NABI_ROWS + r] = (kept[warp][r][k][corner] + sum[r][k]) * scale;
    }
#endif
}

/* finish_head() for the q, k and v products of gemv3_wide_kernel. One warp per head and token; a.step is
 * step_info[k / KMAX]. */
__global__ void heads_kernel(gemv_args a, const float *__restrict__ x, int k) {
    const int unit = blockIdx.x * (BLOCK / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int heads = a.kv.heads, kv_heads = a.kv.kv_heads, all = heads + 2 * kv_heads;
    if (unit >= k * all) return;
    const int head = unit % all, t = unit / all;
    const int first = head < heads ? 0 : head < heads + kv_heads ? heads : heads + kv_heads;
    const int many = head < heads ? heads : kv_heads; /* heads of this matrix */
    a.step += t / KMAX;
    a.q += (size_t)(t / KMAX * KMAX) * heads * DIM;
    if (a.calib) a.calib += (t / KMAX * KMAX) * a.stride;
    finish_head(a, x + ((size_t)first * k + t * many + head - first) * DIM, head, t % KMAX, lane);
}

/* What a warp of attention_wide_kernel keeps of its TEAM queries: SETS sets of SET queries. A lane owns the
 * scores of one query in each set, own = lane / NABI_ATT_ROWS. Slot s of q is query s ^ own of its set. */
enum { SET = 32 / NABI_ATT_ROWS, SETS = TEAM / SET };
struct team {
    float q[SETS][SET][4], top[SETS]; /* top: of the lane's own queries */
    float acc[TEAM][4];               /* in their natural order */
    float total;                      /* of query lane % TEAM */
};
struct alignas(16) team_weights { float w[NABI_ATT_ROWS][TEAM], fade[TEAM]; }; /* shared by the lanes of a warp */

/* nvcc fuses a product and a sum where it likes, and the bits depend on it. These two spell out what it made
 * of attention_kernel: total * f + w is one fma, and acc * f is rounded before w * x is added to it. The
 * emulator of the tests fuses nothing in either kernel. */
#ifdef __CUDACC__
__device__ __forceinline__ float scale_add(float a, float f, float b) { return __fmaf_rn(a, f, b); }
__device__ __forceinline__ float scale_only(float a, float f) { return __fmul_rn(a, f); }
#else
__device__ __forceinline__ float scale_add(float a, float f, float b) { return a * f + b; }
__device__ __forceinline__ float scale_only(float a, float f) { return a * f; }
#endif

/* Scores i .. i + N - 1 of a set, added up over a warp in N - 1 shuffles instead of 5 N. For N = 32, lane l
 * ends with score l = query * ROWS + row. Slot i starts with score i ^ l, so that what a lane keeps never
 * depends on the lane. The terms are added in the order of warp_sum(): distance 1 first. Going depth first
 * keeps few of them in registers. */
template <int N> __device__ __forceinline__ float sum_scores(const float q[SET][4], const float k[NABI_ATT_ROWS][4], int i) {
    if constexpr (N == 1) {
        const float *a = q[i / NABI_ATT_ROWS], *b = k[i % NABI_ATT_ROWS];
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    } else {
        const float a = sum_scores<N / 2>(q, k, i), b = sum_scores<N / 2>(q, k, i + N / 2);
        return a + __shfl_xor_sync(0xffffffffu, b, N / 2);
    }
}

/* kv_unpack(), without a shift and an int to float conversion per value, which both need the integer units: a
 * byte + 128 under the exponent of 2^23 is a float, and so is a nibble + 8 in bits 4 i .. 4 i + 3 under the
 * exponent of 2^(23 - 4 i). Exact, so the bits are the same. */
template <int QUANT> __device__ __forceinline__ void kv_unpack_fast(uint2 b, float x[4]) {
    if (!QUANT) return kv_unpack<QUANT>(b, x);
    const uint16_t h = (uint16_t)b.y;
    const float scale = __half2float(*(const __half *)&h);
    if (QUANT == NABI_CUDA_KV_Q4) {
        const uint32_t v = b.x ^ 0x8888u;
#pragma unroll
        for (int i = 0; i < 4; i++)
            x[i] = scale * (__int_as_float((int)((v & (15u << (4 * i))) | (uint32_t)(150 - 4 * i) << 23)) - (float)((1 << (23 - 4 * i)) + 8));
        return;
    }
    const uint32_t v = b.x ^ 0x80808080u;
#pragma unroll
    for (int i = 0; i < 4; i++) x[i] = scale * (__int_as_float((int)__byte_perm(v, 0x4b000000u, 0x7440 + i)) - 8388736.0f);
}

/* kv_load() in two halves, for values: the scale is fetched late, to save registers. FP16 has none. */
template <int QUANT> __device__ __forceinline__ uint2 kv_load_codes(const uint8_t *block, int r, int lane) {
    if (!QUANT) return kv_load<QUANT>(block, r, lane);
    const int at = r * (DIM / 4) + lane;
    return make_uint2(QUANT == NABI_CUDA_KV_Q4 ? ((const uint16_t *)block)[at] : ((const uint32_t *)block)[at], 0);
}
template <int QUANT> __device__ __forceinline__ void kv_load_scale(const uint8_t *block, int r, int lane, uint2 &b) {
    enum { CODES = QUANT == NABI_CUDA_KV_Q4 ? DIM / 2 : DIM }; /* bytes per row */
    if (QUANT) b.y = ((const uint16_t *)(block + PAGE * CODES))[r * KV_GROUPS + (lane >> 3)];
}

/* One page. LAST: the tokens' own page, of which query n sees rows 0 .. n's token. */
template <int QUANT, bool LAST, bool CENTERED>
__device__ __forceinline__ void attend_page(team &m, team_weights &shared, const uint8_t *keys, const uint8_t *values,
                                            int first, int lane, const mean_lane &mean, const rotation *turn) {
    enum { ROWS = NABI_ATT_ROWS };
    const int own = lane / ROWS, row = lane % ROWS;
    for (int r0 = 0; r0 < PAGE; r0 += ROWS) { /* not unrolled, which would double the registers for loads */
        uint2 kb[ROWS], vb[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; r++) kb[r] = kv_load<QUANT>(keys, r0 + (r ^ row), lane),
            vb[r] = kv_load_codes<QUANT>(values, r0 + r, lane);
        float k[ROWS][4];
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            kv_unpack_fast<QUANT>(kb[r], k[r]);
            if (CENTERED) add_mean(mean, k[r], turn[r0 + (r ^ row)], lane);
        }
#pragma unroll
        for (int b = 0; b < SETS; b++) {
            float score = sum_scores<32>(m.q[b], k, 0) * 0.088388347648318440550f;
            if (LAST && r0 + row > (first + b * SET + own) % CHUNK) score = -INFINITY; /* rows past the end hold anything */
            float high = score;
#pragma unroll
            for (int h = 1; h < ROWS; h *= 2) high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, h));
            high = fmaxf(m.top[b], high);
            if (row == 0) shared.fade[b * SET + own] = expf(m.top[b] - high);
            shared.w[row][b * SET + own] = expf(score - high);
            m.top[b] = high;
        }
        /* Every lane needs every weight. A shuffle moves 16 of them per clock (RTX 3060 Ti), shared memory 32. */
        __syncwarp();
        float fade[TEAM];
#pragma unroll
        for (int n = 0; n < TEAM; n += 4) {
            const float4 f = *(const float4 *)&shared.fade[n];
            fade[n] = f.x, fade[n + 1] = f.y, fade[n + 2] = f.z, fade[n + 3] = f.w;
        }
#pragma unroll
        for (int n = 0; n < TEAM; n++)
#pragma unroll
            for (int i = 0; i < 4; i++) m.acc[n][i] = scale_only(m.acc[n][i], fade[n]);
#pragma unroll
        for (int r = 0; r < ROWS; r++) {
            float x[4], w[TEAM];
            kv_load_scale<QUANT>(values, r0 + r, lane, vb[r]);
            kv_unpack_fast<QUANT>(vb[r], x);
            const float one = shared.w[r][lane % TEAM];
            m.total = r == 0 ? scale_add(m.total, shared.fade[lane % TEAM], one) : m.total + one;
#pragma unroll
            for (int n = 0; n < TEAM; n += 4) {
                const float4 f = *(const float4 *)&shared.w[r][n];
                w[n] = f.x, w[n + 1] = f.y, w[n + 2] = f.z, w[n + 3] = f.w;
            }
#pragma unroll
            for (int n = 0; n < TEAM; n++) {
                if (LAST && r0 + r > (first + n) % CHUNK) continue; /* 0 * NaN */
#pragma unroll
                for (int i = 0; i < 4; i++) m.acc[n][i] += w[n] * x[i];
            }
        }
        __syncwarp(); /* before the next weights */
    }
}

/* attention_kernel for the CHUNK tokens of one page, a.seen .. a.seen + CHUNK - 1. Neighbouring
 * blocks have a share of the pages of one key head, and a warp TEAM of the SHARE * CHUNK queries that read
 * them: query n is head n / CHUNK of token n % CHUNK. The compiler gets as many registers as let blocks of
 * ATT_ON_SM threads in all run on an SM; without that it takes more, and fewer warps run. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
enum { ATT_CREWS = 2, ATT_ON_SM = 320 }; /* 480 makes it spill */
#else
enum { ATT_CREWS = 2, ATT_ON_SM = 480 };
#endif
/* The rotated mean needs two more float4 vectors and the current turn. Give
 * each centered block a single query head so even five-way GQA fits eight warps. */
__host__ __device__ constexpr int attention_crews(int share, bool centered) { return centered ? share : ATT_CREWS; }
constexpr int attention_threads(int share, bool centered) {
    return 32 * share * CHUNK / TEAM / attention_crews(share, centered);
}
template <int SHARE, int QUANT, bool CENTERED = false>
__global__ void __launch_bounds__(attention_threads(SHARE, CENTERED), (CENTERED ? 256 : ATT_ON_SM) / attention_threads(SHARE, CENTERED))
attention_wide_kernel(attention_args a) {
    enum { CREWS = attention_crews(SHARE, CENTERED), WARPS = SHARE * CHUNK / TEAM / CREWS };
    __shared__ team_weights shared[WARPS];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, own = lane / NABI_ATT_ROWS;
    const int unit = blockIdx.x / CREWS, part = unit % a.parts, kv_head = unit / a.parts, pages = a.seen / PAGE + 1;
    const int first = (blockIdx.x % CREWS * WARPS + warp) * TEAM;
    const mean_lane mean = CENTERED ? load_mean(a, kv_head, lane) : mean_lane{};
    auto output = [&](int n) { return (size_t)(n % CHUNK) * a.kv.heads + kv_head * SHARE + n / CHUNK; };
    team m;
    m.total = 0;
#pragma unroll
    for (int b = 0; b < SETS; b++) {
        m.top[b] = -INFINITY;
#pragma unroll
        for (int s = 0; s < SET; s++) {
            const float4 v = ((const float4 *)(a.q + output(first + b * SET + (s ^ own)) * DIM))[lane];
            m.q[b][s][0] = v.x, m.q[b][s][1] = v.y, m.q[b][s][2] = v.z, m.q[b][s][3] = v.w;
        }
    }
#pragma unroll
    for (int n = 0; n < TEAM; n++) m.acc[n][0] = m.acc[n][1] = m.acc[n][2] = m.acc[n][3] = 0;
    const size_t block = kv_block(QUANT);
    const int end = pages * (part + 1) / a.parts;
    for (int v = pages * part / a.parts; v < end; v++) {
        const uint32_t page_id = a.pages[v];
        const uint8_t *keys = (const uint8_t *)(a.kv.data + (uint16_t)page_id * a.kv.frame) +
                              ((size_t)a.layer * 2 * a.kv.kv_heads + kv_head) * block;
        const uint8_t *values = keys + a.kv.kv_heads * block;
        const rotation *turn = CENTERED ? a.turn + (page_id >> 16) * PAGE : nullptr;
        if (v + 1 < pages) attend_page<QUANT, false, CENTERED>(m, shared[warp], keys, values, first, lane, mean, turn);
        else attend_page<QUANT, true, CENTERED>(m, shared[warp], keys, values, first, lane, mean, turn);
    }
#pragma unroll
    for (int n = 0; n < TEAM; n++) {
        const size_t to = output(first + n) * PARTS + part;
        ((float4 *)(a.out + to * DIM))[lane] = make_float4(m.acc[n][0], m.acc[n][1], m.acc[n][2], m.acc[n][3]);
    }
    if (lane < TEAM) a.stat[output(first + lane) * PARTS + part].y = m.total;
#pragma unroll
    for (int b = 0; b < SETS; b++)
        if (lane % NABI_ATT_ROWS == 0) a.stat[output(first + b * SET + own) * PARTS + part].x = m.top[b];
}

} /* namespace */

#endif
