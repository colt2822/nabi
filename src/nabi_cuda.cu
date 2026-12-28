/*
 * nabi_cuda - NABI v1 2.125-bit panels executed with hardware dp4a.
 *
 *   nabi_cuda --test               bit-exact comparison with the C11 scalar reference
 *   nabi_cuda --bench              throughput and roofline ceilings, JSON on stdout
 *   nabi_cuda --bench-model FILE   one weight pass over every matrix of a real .nabi file,
 *                                  k = 1..4 columns, JSON on stdout
 *
 * The GPU reads the same 1088-byte panels as the CPU kernels. There are two kernels:
 *
 *   u16     one thread per row. 32 rows map onto the 32 lanes of one warp, so a warp's
 *           loads cover whole 64-byte lines.
 *   uint4   one thread per 8 rows. A 16-byte load holds one octet of all eight, so a panel
 *           takes 8 times fewer weight loads, and the activations of k columns are loaded
 *           once for eight rows.
 *
 * With code c = s + 2t (bits, 0..3) a weight is 2c - 3, hence
 *
 *     dot = sum (2c - 3) q = 2 * sum c*q - 3 * sum q
 *
 * Each dp4a adds four c*q products. Codes never need a per-weight expansion:
 * interleaving the s and t planes of 32 channels yields two words of 2-bit
 * fields, and (word >> 2i) & 0x03030303 is a ready dp4a operand. That picks
 * channels {0,8,16,24} + 2i + parity, so activations are stored in this order.
 */
#include "nabi.h"
#include "nabi_block.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define DIE(...)                                                                 \
    do {                                                                         \
        fprintf(stderr, "nabi_cuda: " __VA_ARGS__);                              \
        fputc('\n', stderr);                                                     \
        exit(1);                                                                 \
    } while (0)
#define CU(call)                                                                 \
    do {                                                                         \
        cudaError_t e_ = (call);                                                 \
        if (e_ != cudaSuccess) DIE("%s:%d: %s", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    } while (0)

/* One 128-channel activation group in dp4a order. */
struct alignas(16) gpu_act {
    int8_t q[4][2][4][4]; /* [channel / 32][parity][i][octet % 4] */
    int32_t sum;          /* sum of all 128 codes */
    float ax;             /* activation scale */
    int32_t pad[2];
};
static_assert(sizeof(gpu_act) == 144, "nine 16-byte loads");

#ifndef NABI_VERIFY_GROUPS
#define NABI_VERIFY_GROUPS 256 /* override both with -D for a quick run */
#endif
#ifndef NABI_MIN_MS
#define NABI_MIN_MS 40
#endif

/* Columns fused on the GPU: one more than the CPU kernels' NABI_KMAX. */
enum { GPU_KMAX = 4 };

static void build_act(gpu_act *a, const int8_t q[NABI_COLS], float ax) {
    memset(a, 0, sizeof *a);
    for (int c = 0; c < NABI_COLS; c++) {
        a->q[c / 32][c & 1][(c & 7) >> 1][(c / 8) & 3] = q[c];
        a->sum += q[c];
    }
    a->ax = ax;
}

/* ---- device ------------------------------------------------------------- */

/* Same conversion as nabi_f16_to_f32, for finite inputs. */
__device__ __forceinline__ float half_to_float(uint32_t h) {
    uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 31u, man = h & 0x3ffu;
    float tiny = __fmul_rn((float)man, 0x1p-24f);
    return __uint_as_float(sign | (exp ? ((exp + 112) << 23) | (man << 13)
                                       : __float_as_uint(tiny)));
}

/* Exact dot products of row r of one panel with K positions. */
template <int K>
__device__ __forceinline__ void panel_dot(const nabi_panel *p, int r, const gpu_act *act,
                                          int *dot) {
    const uint16_t *st = (const uint16_t *)p->st[r >> 4][0][r & 15]; /* s low, t high */
    int acc[K];
#pragma unroll
    for (int k = 0; k < K; k++) acc[k] = 0;

#pragma unroll
    for (int w = 0; w < 4; w++) { /* 32 channels = 4 octets, 32 bytes apart */
        uint32_t a = st[64 * w] | (uint32_t)st[64 * w + 16] << 16;
        uint32_t b = st[64 * w + 32] | (uint32_t)st[64 * w + 48] << 16;
        uint32_t s = __byte_perm(a, b, 0x6420), t = __byte_perm(a, b, 0x7531);
        uint32_t even = (s & 0x55555555u) | ((t << 1) & 0xaaaaaaaau);
        uint32_t odd = ((s >> 1) & 0x55555555u) | (t & 0xaaaaaaaau);
        uint32_t code[8];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            code[i] = (even >> (2 * i)) & 0x03030303u;
            code[4 + i] = (odd >> (2 * i)) & 0x03030303u;
        }
#pragma unroll
        for (int k = 0; k < K; k++) {
            const int4 *qv = (const int4 *)act[k].q[w];
            int4 e = qv[0], o = qv[1];
            acc[k] = __dp4a((int)code[0], e.x, acc[k]);
            acc[k] = __dp4a((int)code[1], e.y, acc[k]);
            acc[k] = __dp4a((int)code[2], e.z, acc[k]);
            acc[k] = __dp4a((int)code[3], e.w, acc[k]);
            acc[k] = __dp4a((int)code[4], o.x, acc[k]);
            acc[k] = __dp4a((int)code[5], o.y, acc[k]);
            acc[k] = __dp4a((int)code[6], o.z, acc[k]);
            acc[k] = __dp4a((int)code[7], o.w, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < K; k++) dot[k] = 2 * acc[k] - 3 * act[k].sum;
}

/*
 * y[k][32*o + r] += W x for `groups` input groups and `outs` output panels.
 * Each thread owns one output row and visits the groups in order, so the fused
 * roundings happen in the same sequence as in nabi_gemv.
 *
 * Panel (g, o) sits at (g * stride + o) mod count. stride = outs with
 * count = groups * outs is the plain matrix; a small count keeps the weights
 * in L2 for the benchmark.
 *
 * With PER_PANEL, every panel is additionally reported on its own:
 * dots[k][g][o][r], and one[k][g][o][r] = fma(dot, gamma * ax, y at entry).
 */
template <int K, bool PER_PANEL>
__global__ void gemv_kernel(const nabi_panel *__restrict__ panels, const gpu_act *__restrict__ acts,
                            int groups, int outs, int stride, int count, float *__restrict__ y,
                            int16_t *__restrict__ dots, float *__restrict__ one) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, o = tid >> 5, r = tid & 31;
    int rows = outs * NABI_ROWS, at = o % count;
    if (tid >= rows) return;
    float sum[K], entry[K];
#pragma unroll
    for (int k = 0; k < K; k++) entry[k] = sum[k] = y[k * rows + tid];
    for (int g = 0; g < groups; g++) {
        const gpu_act *act = acts + g * GPU_KMAX;
        int dot[K];
        panel_dot<K>(&panels[at], r, act, dot);
        float gamma = half_to_float(panels[at].gamma[r]);
#pragma unroll
        for (int k = 0; k < K; k++) {
            float scale = __fmul_rn(gamma, act[k].ax);
            sum[k] = __fmaf_rn((float)dot[k], scale, sum[k]);
            if (PER_PANEL) {
                size_t i = ((size_t)k * groups + g) * rows + tid;
                dots[i] = (int16_t)dot[k];
                one[i] = __fmaf_rn((float)dot[k], scale, entry[k]);
            }
        }
        at += stride;
        if (at >= count) at -= count;
    }
#pragma unroll
    for (int k = 0; k < K; k++) y[k * rows + tid] = sum[k];
}

/* Exact dot products of rows 8 * band .. 8 * band + 7 of one panel with K positions. */
template <int K>
__device__ __forceinline__ void panel_dot8(const nabi_panel *p, int band, const gpu_act *act,
                                           int dot[8][K]) {
    /* Octets are 32 bytes apart, the halves of a panel 512; band & 1 picks rows 0-7 or 8-15. */
    const uint4 *st = (const uint4 *)p->st + (band >> 1) * 32 + (band & 1);
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int k = 0; k < K; k++) dot[r][k] = 0;

#pragma unroll
    for (int w = 0; w < 4; w++) { /* 32 channels = 4 octets */
        const uint4 o0 = st[8 * w], o1 = st[8 * w + 2], o2 = st[8 * w + 4], o3 = st[8 * w + 6];
        const uint32_t word[4][4] = {{o0.x, o1.x, o2.x, o3.x}, {o0.y, o1.y, o2.y, o3.y},
                                     {o0.z, o1.z, o2.z, o3.z}, {o0.w, o1.w, o2.w, o3.w}};
        int4 e[K], o[K];
#pragma unroll
        for (int k = 0; k < K; k++) {
            const int4 *qv = (const int4 *)act[k].q[w];
            e[k] = qv[0];
            o[k] = qv[1];
        }
#pragma unroll
        for (int r = 0; r < 8; r++) { /* a word is s, t of an even row, then s, t of the odd one */
            const uint32_t *v = word[r >> 1];
            uint32_t a = __byte_perm(v[0], v[1], r & 1 ? 0x7632 : 0x5410);
            uint32_t b = __byte_perm(v[2], v[3], r & 1 ? 0x7632 : 0x5410);
            uint32_t s = __byte_perm(a, b, 0x6420), t = __byte_perm(a, b, 0x7531);
            uint32_t even = (s & 0x55555555u) | ((t << 1) & 0xaaaaaaaau);
            uint32_t odd = ((s >> 1) & 0x55555555u) | (t & 0xaaaaaaaau);
            uint32_t code[8];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                code[i] = (even >> (2 * i)) & 0x03030303u;
                code[4 + i] = (odd >> (2 * i)) & 0x03030303u;
            }
#pragma unroll
            for (int k = 0; k < K; k++) {
                int acc = dot[r][k];
                acc = __dp4a((int)code[0], e[k].x, acc);
                acc = __dp4a((int)code[1], e[k].y, acc);
                acc = __dp4a((int)code[2], e[k].z, acc);
                acc = __dp4a((int)code[3], e[k].w, acc);
                acc = __dp4a((int)code[4], o[k].x, acc);
                acc = __dp4a((int)code[5], o[k].y, acc);
                acc = __dp4a((int)code[6], o[k].z, acc);
                acc = __dp4a((int)code[7], o[k].w, acc);
                dot[r][k] = acc;
            }
        }
    }
#pragma unroll
    for (int k = 0; k < K; k++) {
        int bias = 3 * act[k].sum;
#pragma unroll
        for (int r = 0; r < 8; r++) dot[r][k] = 2 * dot[r][k] - bias;
    }
}

/*
 * gemv_kernel with one thread per 8 rows. Real matrices have few output rows, too few threads
 * to fill a GPU, so the input groups can be cut into `splits` consecutive ranges that run at
 * the same time. Range 0 starts from y and writes y: with splits = 1 the result is gemv_kernel's.
 * Range i > 0 starts from zero and writes part[i - 1][k][row]; add_parts_kernel adds them in order.
 */
template <int K, bool PER_PANEL>
__global__ void gemv8_kernel(const nabi_panel *__restrict__ panels, const gpu_act *__restrict__ acts,
                             int groups, int outs, int stride, int count, int splits,
                             float *__restrict__ y, float *__restrict__ part,
                             int16_t *__restrict__ dots, float *__restrict__ one) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, bands = outs * (NABI_ROWS / 8);
    if (tid >= bands * splits) return;
    int split = tid / bands, row = tid % bands * 8, o = row >> 5, band = (row & 31) >> 3;
    int rows = outs * NABI_ROWS;
    int g = (int)((long long)groups * split / splits), end = (int)((long long)groups * (split + 1) / splits);
    float *out = split ? part + (size_t)(split - 1) * K * rows : y;
    int at = (int)(((long long)g * stride + o) % count);
    float sum[8][K], entry[8][K];
#pragma unroll
    for (int k = 0; k < K; k++)
#pragma unroll
        for (int r = 0; r < 8; r++)
            entry[r][k] = sum[r][k] = split ? 0.0f : y[k * rows + row + r];
    for (; g < end; g++) {
        const gpu_act *act = acts + g * GPU_KMAX;
        const nabi_panel *p = &panels[at];
        int dot[8][K];
        panel_dot8<K>(p, band, act, dot);
        uint4 h = ((const uint4 *)p->gamma)[band];
        const uint32_t half[4] = {h.x, h.y, h.z, h.w};
#pragma unroll
        for (int r = 0; r < 8; r++) {
            float gamma = half_to_float(r & 1 ? half[r >> 1] >> 16 : half[r >> 1] & 0xffffu);
#pragma unroll
            for (int k = 0; k < K; k++) {
                float scale = __fmul_rn(gamma, act[k].ax);
                sum[r][k] = __fmaf_rn((float)dot[r][k], scale, sum[r][k]);
                if (PER_PANEL) {
                    size_t i = ((size_t)k * groups + g) * rows + row + r;
                    dots[i] = (int16_t)dot[r][k];
                    one[i] = __fmaf_rn((float)dot[r][k], scale, entry[r][k]);
                }
            }
        }
        at += stride;
        if (at >= count) at -= count;
    }
#pragma unroll
    for (int k = 0; k < K; k++)
#pragma unroll
        for (int r = 0; r < 8; r++) out[k * rows + row + r] = sum[r][k];
}

/* y[i] += part[0][i], then part[1][i], ... */
__global__ void add_parts_kernel(float *__restrict__ y, const float *__restrict__ part, int parts, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float sum = y[i];
    for (int p = 0; p < parts; p++) sum += part[(size_t)p * n + i];
    y[i] = sum;
}

/*
 * Q8_0 head: y[k][row] = sum over groups of 32 columns of dot(code, q) * (scale * ax).
 * The ggml blocks are rearranged on load, without padding: code[row / 32][2 * group + half][row & 31]
 * holds 16 codes and scale[row / 32][group][row & 31] a binary16, so a warp reads whole lines.
 */
struct alignas(16) head_act {
    int8_t q[32];
    float ax;
    float pad[3];
};
static_assert(sizeof(head_act) == 48, "three 16-byte loads");

template <int K>
__global__ void head_kernel(const uint4 *__restrict__ code, const uint16_t *__restrict__ scale,
                            const head_act *__restrict__ acts, int groups, int rows, float *__restrict__ y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x, lane = row & 31;
    if (row >= rows) return;
    size_t base = (size_t)(row >> 5) * groups * 32;
    float sum[K];
#pragma unroll
    for (int k = 0; k < K; k++) sum[k] = 0;
    for (int g = 0; g < groups; g++) {
        const uint4 a = code[2 * (base + g * 32) + lane], b = code[2 * (base + g * 32) + 32 + lane];
        float d = half_to_float(scale[base + g * 32 + lane]);
#pragma unroll
        for (int k = 0; k < K; k++) {
            const head_act *act = acts + g * GPU_KMAX + k;
            const int4 e = ((const int4 *)act->q)[0], o = ((const int4 *)act->q)[1];
            int acc = __dp4a((int)a.x, e.x, 0);
            acc = __dp4a((int)a.y, e.y, acc);
            acc = __dp4a((int)a.z, e.z, acc);
            acc = __dp4a((int)a.w, e.w, acc);
            acc = __dp4a((int)b.x, o.x, acc);
            acc = __dp4a((int)b.y, o.y, acc);
            acc = __dp4a((int)b.z, o.z, acc);
            acc = __dp4a((int)b.w, o.w, acc);
            sum[k] = __fmaf_rn((float)acc, __fmul_rn(d, act->ax), sum[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < K; k++) y[(size_t)k * rows + row] = sum[k];
}

/* Bandwidth ceiling: the same weight bytes, read as fast as the device can. */
__global__ void read_kernel(const uint4 *__restrict__ p, size_t n, uint32_t *sink) {
    size_t step = (size_t)gridDim.x * blockDim.x;
    uint32_t x = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        uint4 v = p[i];
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (x == 0x9e3779b9u) *sink = x; /* keeps the loads alive */
}

/* Compute ceiling: dp4a accumulation alone, no loads or code extraction. */
enum { PEAK_UNROLL = 128 };
__global__ void peak_kernel(int iters, int a, int b, int *sink) {
    int x = a + threadIdx.x, y = b, acc = 0;
    for (int n = 0; n < iters; n++)
#pragma unroll
        for (int i = 0; i < PEAK_UNROLL; i++) acc = __dp4a(x, y, acc);
    if (acc == 0x7eadbeef) *sink = acc;
}

/* ---- host helpers ------------------------------------------------------- */

static uint64_t next_random(uint64_t *state) { /* splitmix64, as in nabi_verify */
    uint64_t z = (*state += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}
static float random_float(uint64_t *state) {
    return (float)((int32_t)(next_random(state) >> 40) - (1 << 23)) * 0x1p-23f;
}

template <class T> struct device_buffer {
    T *p = nullptr;
    size_t n;
    explicit device_buffer(size_t count) : n(count) { CU(cudaMalloc((void **)&p, n * sizeof(T))); }
    explicit device_buffer(const std::vector<T> &v) : device_buffer(v.size()) { put(v); }
    ~device_buffer() { cudaFree(p); }
    device_buffer(const device_buffer &) = delete;
    device_buffer &operator=(const device_buffer &) = delete;
    void put(const std::vector<T> &v) { CU(cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    void get(std::vector<T> &v) const {
        v.resize(n);
        CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

enum { BLOCK = 256 }; /* 8 warps = 8 output panels */

struct gemv_shape { int groups, outs, stride, count; };

template <bool PER_PANEL>
static void launch(int k, const nabi_panel *p, const gpu_act *a, gemv_shape s, float *y,
                   int16_t *dots, float *one) {
    int blocks = (s.outs * NABI_ROWS + BLOCK - 1) / BLOCK;
    switch (k) {
    case 1: gemv_kernel<1, PER_PANEL><<<blocks, BLOCK>>>(p, a, s.groups, s.outs, s.stride, s.count, y, dots, one); break;
    case 2: gemv_kernel<2, PER_PANEL><<<blocks, BLOCK>>>(p, a, s.groups, s.outs, s.stride, s.count, y, dots, one); break;
    case 3: gemv_kernel<3, PER_PANEL><<<blocks, BLOCK>>>(p, a, s.groups, s.outs, s.stride, s.count, y, dots, one); break;
    case 4: gemv_kernel<4, PER_PANEL><<<blocks, BLOCK>>>(p, a, s.groups, s.outs, s.stride, s.count, y, dots, one); break;
    default: DIE("k out of range");
    }
    CU(cudaGetLastError());
}

enum { BLOCK8 = 64 }; /* 2 warps = 512 rows */

static int blocks_for(size_t threads, int per_block) { return (int)((threads + per_block - 1) / per_block); }

/* part holds splits - 1 partial results of k * rows floats. */
template <bool PER_PANEL>
static void launch8(int k, const nabi_panel *p, const gpu_act *a, gemv_shape s, int splits, float *y,
                    float *part, int16_t *dots, float *one) {
    int blocks = blocks_for((size_t)s.outs * (NABI_ROWS / 8) * splits, BLOCK8);
    switch (k) {
    case 1: gemv8_kernel<1, PER_PANEL><<<blocks, BLOCK8>>>(p, a, s.groups, s.outs, s.stride, s.count, splits, y, part, dots, one); break;
    case 2: gemv8_kernel<2, PER_PANEL><<<blocks, BLOCK8>>>(p, a, s.groups, s.outs, s.stride, s.count, splits, y, part, dots, one); break;
    case 3: gemv8_kernel<3, PER_PANEL><<<blocks, BLOCK8>>>(p, a, s.groups, s.outs, s.stride, s.count, splits, y, part, dots, one); break;
    case 4: gemv8_kernel<4, PER_PANEL><<<blocks, BLOCK8>>>(p, a, s.groups, s.outs, s.stride, s.count, splits, y, part, dots, one); break;
    default: DIE("k out of range");
    }
    if (splits > 1) {
        int n = k * s.outs * NABI_ROWS;
        add_parts_kernel<<<blocks_for(n, BLOCK), BLOCK>>>(y, part, splits - 1, n);
    }
    CU(cudaGetLastError());
}

static void launch_head(int k, const uint4 *code, const uint16_t *scale, const head_act *a, int groups,
                        int rows, float *y) {
    int blocks = blocks_for(rows, BLOCK);
    switch (k) {
    case 1: head_kernel<1><<<blocks, BLOCK>>>(code, scale, a, groups, rows, y); break;
    case 2: head_kernel<2><<<blocks, BLOCK>>>(code, scale, a, groups, rows, y); break;
    case 3: head_kernel<3><<<blocks, BLOCK>>>(code, scale, a, groups, rows, y); break;
    case 4: head_kernel<4><<<blocks, BLOCK>>>(code, scale, a, groups, rows, y); break;
    default: DIE("k out of range");
    }
    CU(cudaGetLastError());
}

/* ---- Q8_0 table ---------------------------------------------------------- */

struct head_table {
    int rows = 0, groups = 0; /* rows as stored, a multiple of 32 */
    std::vector<uint4> code;
    std::vector<uint16_t> scale;
};

/* ggml blocks [rows][cols / 32][34] -> the order head_kernel reads. */
static head_table arrange_head(const uint8_t *blocks, size_t rows, size_t cols) {
    if (rows % 32 || cols % 32) DIE("the head must have a multiple of 32 rows and columns");
    head_table t;
    t.rows = (int)rows;
    t.groups = (int)(cols / 32);
    t.code.resize(rows * t.groups * 2);
    t.scale.resize(rows * t.groups);
    for (size_t r = 0; r < rows; r++)
        for (size_t g = 0; g < (size_t)t.groups; g++, blocks += 34) {
            size_t base = ((r >> 5) * t.groups + g) * 32;
            memcpy(&t.scale[base + (r & 31)], blocks, 2);
            memcpy(&t.code[2 * base + (r & 31)], blocks + 2, 16);
            memcpy(&t.code[2 * base + 32 + (r & 31)], blocks + 18, 16);
        }
    return t;
}

/* ---- verification ------------------------------------------------------- */

struct verify_result {
    uint64_t dots = 0;           /* distinct reference dot products */
    uint64_t compared = 0;       /* GPU results checked, over K = 1..4 and both kernels */
    uint64_t int_mismatches = 0; /* int16 dots */
    uint64_t f32_mismatches = 0; /* per-panel fused outputs, raw bits */
    uint64_t gemv_mismatches = 0;/* accumulated outputs, raw bits */
    uint64_t gemv_rows = 0;
    uint64_t split_mismatches = 0; /* uint4 kernel with cut input groups, raw bits */
    uint64_t head_mismatches = 0;  /* Q8_0 head, raw bits */
    int max_abs_dot = 0;
    bool control = false;        /* a flipped weight bit was caught */
    bool ok() const {
        return !int_mismatches && !f32_mismatches && !gemv_mismatches && !split_mismatches && !head_mismatches &&
               max_abs_dot == NABI_ACC_MAX && control;
    }
};

template <class T>
static uint64_t count_diff(const T *a, const T *b, size_t n) { /* bitwise: -0 != +0 */
    uint64_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return bad;
}

static verify_result verify(uint64_t seed) {
    enum { G = NABI_VERIFY_GROUPS, O = 512, SINGLE_BIT_GROUPS = 8192 / O };
    const size_t rows = O * NABI_ROWS, per_k = (size_t)G * rows;
    uint64_t rng = seed;

    std::vector<nabi_panel> panels((size_t)G * O);
    std::vector<gpu_act> acts(G * GPU_KMAX);
    std::vector<int8_t> q((size_t)G * GPU_KMAX * NABI_COLS);
    std::vector<float> ax(G * GPU_KMAX), y0(GPU_KMAX * rows);
    for (float &v : y0) v = random_float(&rng) * 8;

    for (int g = 0; g < G; g++) {
        /* The first groups hold panels with a single set bit, one for each of
         * the 8192 weight bits; every activation is nonzero there. Of the
         * rest, a quarter use +-31 rails and an eighth the largest dot. */
        bool single = g < SINGLE_BIT_GROUPS, rails = !single && g % 4 == 0;
        bool worst = !single && g % 8 == 0;
        for (int k = 0; k < GPU_KMAX; k++) {
            int8_t *qk = &q[((size_t)g * GPU_KMAX + k) * NABI_COLS];
            for (int i = 0; i < NABI_COLS; i++) {
                uint64_t v = next_random(&rng);
                qk[i] = (int8_t)(single  ? (int)(v % NABI_QMAX + 1) * (v >> 63 ? 1 : -1)
                                 : rails ? (v & 1 ? NABI_QMAX : -NABI_QMAX)
                                         : (int)(v % (2 * NABI_QMAX + 1)) - NABI_QMAX);
            }
            ax[g * GPU_KMAX + k] = random_float(&rng) * 0.25f;
            build_act(&acts[g * GPU_KMAX + k], qk, ax[g * GPU_KMAX + k]);
        }
        const int8_t *q0 = &q[(size_t)g * GPU_KMAX * NABI_COLS];
        for (int o = 0; o < O; o++) {
            nabi_panel *p = &panels[(size_t)g * O + o];
            uint16_t gamma[NABI_ROWS];
            for (uint16_t &h : gamma) h = (uint16_t)(next_random(&rng) % 0x7c00u); /* finite */
            if (worst) {
                uint8_t codes[NABI_ROWS][NABI_COLS];
                for (int r = 0; r < NABI_ROWS; r++)
                    for (int i = 0; i < NABI_COLS; i++)
                        codes[r][i] = (q0[i] > 0) ^ (r & 1) ? 3 : 0;
                nabi_pack_codes(p, codes, gamma);
                continue;
            }
            memset(p, 0, sizeof *p);
            if (single) {
                int bit = g * O + o;
                ((uint8_t *)p)[bit / 8] = (uint8_t)(1u << (bit % 8));
            } else { /* every bit pattern is a valid panel */
                for (size_t at = 0; at < sizeof p->st; at += 8) {
                    uint64_t v = next_random(&rng);
                    memcpy((uint8_t *)p + at, &v, 8);
                }
            }
            memcpy(p->gamma, gamma, sizeof gamma);
        }
    }

    /* Reference: the C11 scalar kernel, one position at a time. */
    verify_result res;
    std::vector<int16_t> ref_dot(GPU_KMAX * per_k), dot;
    std::vector<float> ref_one(GPU_KMAX * per_k), one, ref_y = y0, y;
    for (int k = 0; k < GPU_KMAX; k++)
        for (int g = 0; g < G; g++) {
            nabi_lut lut;
            const nabi_lut *lp = &lut;
            const float *scale = &ax[g * GPU_KMAX + k];
            if (nabi_build_lut_isa(NABI_ISA_SCALAR, &lut, &q[((size_t)g * GPU_KMAX + k) * NABI_COLS]))
                DIE("activation code out of range");
            size_t base = (size_t)k * per_k + (size_t)g * rows;
            for (int o = 0; o < O; o++)
                nabi_panel_dot_isa(NABI_ISA_SCALAR, &panels[(size_t)g * O + o], &lp, 1,
                                   (int16_t(*)[NABI_ROWS])&ref_dot[base + o * NABI_ROWS]);
            memcpy(&ref_one[base], &y0[k * rows], rows * sizeof(float));
            float *single_out = &ref_one[base], *chain_out = &ref_y[k * rows];
            nabi_run_panels_isa(NABI_ISA_SCALAR, &panels[(size_t)g * O], O, &lp, scale, &single_out, 1);
            nabi_run_panels_isa(NABI_ISA_SCALAR, &panels[(size_t)g * O], O, &lp, scale, &chain_out, 1);
        }
    for (int16_t d : ref_dot) res.max_abs_dot = std::max(res.max_abs_dot, std::abs((int)d));
    res.dots = ref_dot.size();

    device_buffer<nabi_panel> dpanels(panels);
    device_buffer<gpu_act> dacts(acts);
    device_buffer<float> dy(GPU_KMAX * rows), done(GPU_KMAX * per_k);
    device_buffer<int16_t> ddot(GPU_KMAX * per_k);
    const gemv_shape shape = {G, O, O, G * O};

    auto check = [&](int k, auto run) {
        /* 0xff fill: an output the kernel fails to write cannot pass. */
        CU(cudaMemset(ddot.p, 0xff, ddot.n * sizeof(int16_t)));
        CU(cudaMemset(done.p, 0xff, done.n * sizeof(float)));
        dy.put(y0);
        run(true);
        ddot.get(dot);
        done.get(one);
        dy.get(y);
        res.int_mismatches += count_diff(dot.data(), ref_dot.data(), k * per_k);
        res.f32_mismatches += count_diff(one.data(), ref_one.data(), k * per_k);
        res.gemv_mismatches += count_diff(y.data(), ref_y.data(), k * rows);

        /* The variant that is benchmarked. */
        dy.put(y0);
        run(false);
        dy.get(y);
        res.gemv_mismatches += count_diff(y.data(), ref_y.data(), k * rows);
        res.compared += k * per_k;
        res.gemv_rows += 2 * k * rows;
    };
    auto run16 = [&](int k, bool per_panel) {
        if (per_panel) launch<true>(k, dpanels.p, dacts.p, shape, dy.p, ddot.p, done.p);
        else launch<false>(k, dpanels.p, dacts.p, shape, dy.p, nullptr, nullptr);
    };
    auto run8 = [&](int k, bool per_panel) {
        if (per_panel) launch8<true>(k, dpanels.p, dacts.p, shape, 1, dy.p, nullptr, ddot.p, done.p);
        else launch8<false>(k, dpanels.p, dacts.p, shape, 1, dy.p, nullptr, nullptr, nullptr);
    };
    for (int k = 1; k <= GPU_KMAX; k++) {
        check(k, [&](bool per_panel) { run16(k, per_panel); });
        check(k, [&](bool per_panel) { run8(k, per_panel); });
    }

    /* Cut input groups: every range is its own chain in the reference as well. 5 does not divide G. */
    enum { SPLITS = 5 };
    std::vector<float> want = y0, range(rows);
    for (int k = 0; k < GPU_KMAX; k++)
        for (int i = 0; i < SPLITS; i++) {
            if (i) std::fill(range.begin(), range.end(), 0.0f);
            float *out = i ? range.data() : &want[k * rows];
            for (int g = G * i / SPLITS; g < G * (i + 1) / SPLITS; g++) {
                nabi_lut lut;
                const nabi_lut *lp = &lut;
                nabi_build_lut_isa(NABI_ISA_SCALAR, &lut, &q[((size_t)g * GPU_KMAX + k) * NABI_COLS]);
                nabi_run_panels_isa(NABI_ISA_SCALAR, &panels[(size_t)g * O], O, &lp, &ax[g * GPU_KMAX + k], &out, 1);
            }
            if (i)
                for (size_t r = 0; r < rows; r++) want[k * rows + r] += range[r];
        }
    device_buffer<float> dpart((SPLITS - 1) * GPU_KMAX * rows);
    for (int k = 1; k <= GPU_KMAX; k++) {
        dy.put(y0);
        launch8<false>(k, dpanels.p, dacts.p, shape, SPLITS, dy.p, dpart.p, nullptr, nullptr);
        dy.get(y);
        res.split_mismatches += count_diff(y.data(), want.data(), k * rows);
    }

    /* Negative control: flip one weight bit on the device only. Exactly that
     * row must differ, once per position, or the comparison proves nothing. */
    nabi_panel bad = panels[7];
    ((uint8_t *)&bad)[100] ^= 1;
    CU(cudaMemcpy(dpanels.p + 7, &bad, sizeof bad, cudaMemcpyHostToDevice));
    res.control = true;
    for (int kernel = 0; kernel < 2; kernel++) {
        dy.put(y0);
        kernel ? run8(GPU_KMAX, true) : run16(GPU_KMAX, true);
        ddot.get(dot);
        res.control &= count_diff(dot.data(), ref_dot.data(), dot.size()) == GPU_KMAX;
    }

    /* The Q8_0 head against plain loops over the ggml blocks. */
    enum { HEAD_ROWS = 256, HEAD_GROUPS = 9 };
    std::vector<uint8_t> blocks((size_t)HEAD_ROWS * HEAD_GROUPS * 34);
    for (size_t i = 0; i < blocks.size(); i += 34) {
        uint16_t h = (uint16_t)(next_random(&rng) % 0x7c00u);
        memcpy(&blocks[i], &h, 2);
        for (int j = 0; j < 32; j++) blocks[i + 2 + j] = (uint8_t)(int8_t)((int)(next_random(&rng) % 255) - 127);
    }
    std::vector<head_act> hacts(HEAD_GROUPS * GPU_KMAX);
    for (head_act &a : hacts) {
        for (int8_t &c : a.q) c = (int8_t)((int)(next_random(&rng) % 255) - 127);
        a.ax = random_float(&rng);
    }
    std::vector<float> head_want(GPU_KMAX * HEAD_ROWS);
    for (int k = 0; k < GPU_KMAX; k++)
        for (int r = 0; r < HEAD_ROWS; r++) {
            float sum = 0;
            for (int g = 0; g < HEAD_GROUPS; g++) {
                const uint8_t *b = &blocks[((size_t)r * HEAD_GROUPS + g) * 34];
                const head_act &a = hacts[g * GPU_KMAX + k];
                uint16_t h;
                memcpy(&h, b, 2);
                int acc = 0;
                for (int j = 0; j < 32; j++) acc += (int)(int8_t)b[2 + j] * a.q[j];
                float scale = nabi_f16_to_f32(h) * a.ax;
                sum = fmaf((float)acc, scale, sum);
            }
            head_want[k * HEAD_ROWS + r] = sum;
        }
    head_table table = arrange_head(blocks.data(), HEAD_ROWS, HEAD_GROUPS * 32);
    device_buffer<uint4> dcode(table.code);
    device_buffer<uint16_t> dscale(table.scale);
    device_buffer<head_act> dhact(hacts);
    device_buffer<float> dhead(GPU_KMAX * HEAD_ROWS);
    for (int k = 1; k <= GPU_KMAX; k++) {
        CU(cudaMemset(dhead.p, 0xff, dhead.n * sizeof(float)));
        launch_head(k, dcode.p, dscale.p, dhact.p, HEAD_GROUPS, HEAD_ROWS, dhead.p);
        dhead.get(y);
        res.head_mismatches += count_diff(y.data(), head_want.data(), k * HEAD_ROWS);
    }
    return res;
}

/* ---- benchmark ---------------------------------------------------------- */

struct rate { double best, median; };

/* Launches are timed from an idle queue to an idle queue and repeated until a
 * trial lasts at least MIN_MS, so launch overhead is included but small. */
template <class F> static rate measure(double units, F launch_once) {
    enum { TRIALS = 15, MIN_MS = NABI_MIN_MS };
    auto seconds = [&](int passes) {
        CU(cudaDeviceSynchronize());
        auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < passes; i++) launch_once();
        CU(cudaDeviceSynchronize());
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    };
    int passes = 1;
    while (seconds(passes) < MIN_MS * 1e-3) passes *= 2;
    for (int i = 0; i < 5; i++) seconds(passes); /* settle clocks */
    std::vector<double> r;
    for (int i = 0; i < TRIALS; i++) r.push_back(units * passes / seconds(passes));
    std::sort(r.begin(), r.end());
    return {r.back(), r[TRIALS / 2]};
}

static void bench(int dev, const cudaDeviceProp &prop, bool comma) {
    verify_result v = verify(1); /* a wrong kernel has no meaningful speed */
    if (!v.ok()) DIE("device %d is not bit-exact; refusing to benchmark", dev);

    enum { G = 120, O = 4096, L2_PANELS = 1024, L2_STRIDE = 389 };
    const size_t count = (size_t)G * O;
    uint64_t rng = 7;
    std::vector<nabi_panel> panels(count);
    for (nabi_panel &p : panels) {
        for (size_t at = 0; at < sizeof p.st; at += 8) {
            uint64_t x = next_random(&rng);
            memcpy((uint8_t *)&p + at, &x, 8);
        }
        for (uint16_t &h : p.gamma) h = nabi_f32_to_f16(0.01f);
    }
    std::vector<gpu_act> acts(G * GPU_KMAX);
    for (gpu_act &a : acts) {
        int8_t q[NABI_COLS];
        for (int8_t &c : q) c = (int8_t)((int)(next_random(&rng) % 63) - 31);
        build_act(&a, q, 1e-3f);
    }
    device_buffer<nabi_panel> dp(panels);
    device_buffer<gpu_act> da(acts);
    device_buffer<float> dy(GPU_KMAX * O * NABI_ROWS);
    device_buffer<int> sink(1);
    CU(cudaMemset(dy.p, 0, dy.n * sizeof(float)));

    const size_t bytes = count * sizeof(nabi_panel);
    int threads = prop.multiProcessorCount * 2048;
    rate read = measure((double)bytes / 1e9, [&] {
        read_kernel<<<threads / BLOCK, BLOCK>>>((const uint4 *)dp.p, bytes / 16, (uint32_t *)sink.p);
    });
    const int iters = 4096;
    rate peak = measure(4.0 * PEAK_UNROLL * iters * threads / 1e9, [&] {
        peak_kernel<<<threads / BLOCK, BLOCK>>>(iters, 0x01020301, 0x1f05e107, sink.p);
    });
    CU(cudaGetLastError());

    printf("%s\n    {\"device\": %d, \"name\": \"%s\", \"arch\": \"sm_%d%d\", \"sms\": %d, "
           "\"boost_mhz\": %d, \"ecc\": %s,\n",
           comma ? "," : "", dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.clockRate / 1000, prop.ECCEnabled ? "true" : "false");
    printf("     \"verify\": {\"dots\": %llu, \"compared\": %llu, \"int_mismatches\": %llu, "
           "\"f32_mismatches\": %llu, \"gemv_mismatches\": %llu, \"split_mismatches\": %llu, "
           "\"head_mismatches\": %llu, \"max_abs_dot\": %d},\n",
           (unsigned long long)v.dots, (unsigned long long)v.compared,
           (unsigned long long)v.int_mismatches, (unsigned long long)v.f32_mismatches,
           (unsigned long long)v.gemv_mismatches, (unsigned long long)v.split_mismatches,
           (unsigned long long)v.head_mismatches, v.max_abs_dot);
    printf("     \"matrix_rows\": %d, \"matrix_cols\": %d, \"weight_bytes\": %zu,\n", O * NABI_ROWS,
           G * NABI_COLS, bytes);
    printf("     \"read_gbs_best\": %.1f, \"read_gbs_median\": %.1f, "
           "\"peak_gmacs\": %.1f, \"peak_gmacs_median\": %.1f,\n     \"points\": [",
           read.best, read.median, peak.best, peak.median);
    /* "points" stays the u16 kernel at k <= 3. */
    for (int uint4_kernel = 0; uint4_kernel < 2; uint4_kernel++) {
        if (uint4_kernel) printf("\n    ],\n     \"points_uint4\": [");
        for (int level = 0; level < 2; level++)
            for (int k = 1; k <= (uint4_kernel ? (int)GPU_KMAX : (int)NABI_KMAX); k++) {
                gemv_shape s = {G, O, O, (int)count};
                if (level == 0) s.stride = L2_STRIDE, s.count = L2_PANELS;
                rate r = measure((double)count * NABI_WEIGHTS * k / 1e9, [&] {
                    if (uint4_kernel) launch8<false>(k, dp.p, da.p, s, 1, dy.p, nullptr, nullptr, nullptr);
                    else launch<false>(k, dp.p, da.p, s, dy.p, nullptr, nullptr);
                });
                double per_byte = (double)NABI_WEIGHTS * k / NABI_PANEL_BYTES;
                printf("%s\n      {\"level\": \"%s\", \"k\": %d, \"macs_per_byte\": %.4f, "
                       "\"gmacs_best\": %.1f, \"gmacs_median\": %.1f, \"weight_gbs_best\": %.1f, "
                       "\"weight_gbs_median\": %.1f}",
                       level || k > 1 ? "," : "", level ? "VRAM" : "L2", k, per_byte, r.best, r.median,
                       r.best / per_byte, r.median / per_byte);
            }
    }
    printf("\n    ]}");
    fflush(stdout);
}

/* ---- a real model --------------------------------------------------------- */

/* Matrices with a common input, fused along their rows: [group][panels of a, panels of b, ...]. */
struct product {
    size_t offset; /* first panel in VRAM */
    gemv_shape shape;
};

static const nabi_panel *find_panels(const nabi_file *f, unsigned layer, const char *part, int *groups, int *outs) {
    char name[64];
    snprintf(name, sizeof name, "model.layers.%u.%s.nabi_panels", layer, part);
    const nabi_file_tensor *t = nabi_file_find(f, name);
    if (!t || t->dtype != NABI_DTYPE_PANELS) DIE("%s is missing", name);
    *groups = (int)(t->cols / NABI_COLS);
    *outs = (int)(t->rows / NABI_ROWS);
    return (const nabi_panel *)nabi_file_data(f, t);
}

/*
 * One weight pass: every projection of every layer and the Q8_0 head, in execution order, on
 * the file's own weights. Activations are random codes prepared in advance. Attention, KV
 * reads, norms, the Hadamard transform and sampling are NOT included, so tok/s is a ceiling.
 */
static void bench_model(const char *path, int dev, const cudaDeviceProp &prop, bool comma) {
    static const char *const parts[4][3] = {{"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"},
                                            {"self_attn.o_proj"},
                                            {"mlp.gate_proj", "mlp.up_proj"},
                                            {"mlp.down_proj"}};
    char err[256] = "";
    nabi_file *f = nabi_file_open(path, err, sizeof err);
    if (!f) DIE("%s", err);
    const nabi_file_header *h = nabi_file_info(f);
    const nabi_file_tensor *head = nabi_file_find(f, "lm_head.weight");
    if (!head || head->dtype != NABI_DTYPE_Q8_0)
        DIE("%s: no Q8_0 lm_head", path);

    std::vector<product> products;
    size_t panels = 0;
    int max_groups = 0, max_outs = 0;
    for (unsigned layer = 0; layer < h->n_layers; layer++)
        for (auto &group : parts) {
            product p = {panels, {0, 0, 0, 0}};
            for (const char *part : group) {
                int groups, outs;
                if (!part) break;
                find_panels(f, layer, part, &groups, &outs);
                if (p.shape.groups && p.shape.groups != groups) DIE("layer %u: %s has another input", layer, part);
                p.shape.groups = groups;
                p.shape.outs += outs;
            }
            p.shape.stride = p.shape.outs;
            p.shape.count = p.shape.groups * p.shape.outs;
            panels += p.shape.count;
            max_groups = std::max(max_groups, p.shape.groups);
            max_outs = std::max(max_outs, p.shape.outs);
            products.push_back(p);
        }

    enum { MAX_SPLITS = 16 };
    const size_t weight_bytes = panels * sizeof(nabi_panel) + head->bytes;
    const size_t need = weight_bytes + (size_t)MAX_SPLITS * GPU_KMAX * max_outs * NABI_ROWS * sizeof(float) +
                        GPU_KMAX * head->rows * sizeof(float) + ((size_t)64 << 20);
    size_t free_bytes, total_bytes;
    CU(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (free_bytes < need)
        DIE("%s (device %d) has %.2f GB free, this model needs %.2f GB: free the card first", prop.name, dev,
            free_bytes / 1e9, need / 1e9);

    verify_result v = verify(1); /* a wrong kernel has no meaningful speed */
    if (!v.ok()) DIE("device %d is not bit-exact; refusing to benchmark", dev);

    device_buffer<nabi_panel> dp(panels);
    std::vector<nabi_panel> staging;
    size_t next = 0;
    for (unsigned layer = 0; layer < h->n_layers; layer++)
        for (auto &group : parts) {
            const product &p = products[next++];
            staging.resize(p.shape.count);
            int first = 0;
            for (const char *part : group) {
                int groups, outs;
                if (!part) break;
                const nabi_panel *src = find_panels(f, layer, part, &groups, &outs);
                for (int g = 0; g < groups; g++)
                    memcpy(&staging[(size_t)g * p.shape.outs + first], src + (size_t)g * outs, outs * sizeof *src);
                first += outs;
            }
            CU(cudaMemcpy(dp.p + p.offset, staging.data(), staging.size() * sizeof(nabi_panel), cudaMemcpyHostToDevice));
        }
    head_table table = arrange_head((const uint8_t *)nabi_file_data(f, head), head->rows, head->cols);
    device_buffer<uint4> dcode(table.code);
    device_buffer<uint16_t> dscale(table.scale);
    unsigned layers = h->n_layers;
    nabi_file_close(f);

    uint64_t rng = 7;
    std::vector<gpu_act> acts((size_t)max_groups * GPU_KMAX);
    for (gpu_act &a : acts) {
        int8_t q[NABI_COLS];
        for (int8_t &c : q) c = (int8_t)((int)(next_random(&rng) % 63) - 31);
        build_act(&a, q, 1e-3f);
    }
    std::vector<head_act> hacts((size_t)table.groups * GPU_KMAX);
    for (head_act &a : hacts) {
        for (int8_t &c : a.q) c = (int8_t)((int)(next_random(&rng) % 255) - 127);
        a.ax = 1e-3f;
    }
    device_buffer<gpu_act> da(acts);
    device_buffer<head_act> dh(hacts);
    size_t rows = std::max((size_t)max_outs * NABI_ROWS, (size_t)table.rows);
    device_buffer<float> dy(GPU_KMAX * rows), part((size_t)(MAX_SPLITS - 1) * GPU_KMAX * max_outs * NABI_ROWS);
    CU(cudaMemset(dy.p, 0, dy.n * sizeof(float)));

    printf("%s\n    {\"device\": %d, \"name\": \"%s\", \"arch\": \"sm_%d%d\", \"layers\": %u, "
           "\"panel_bytes\": %zu, \"head_bytes\": %zu,\n     \"scope\": \"weight pass only: no attention, KV, "
           "norms, Hadamard or sampling\",\n     \"passes\": [",
           comma ? "," : "", dev, prop.name, prop.major, prop.minor, layers, panels * sizeof(nabi_panel),
           weight_bytes - panels * sizeof(nabi_panel));
    for (int uint4_kernel = 0; uint4_kernel < 2; uint4_kernel++)
        for (int k = 1; k <= GPU_KMAX; k++)
            for (int splits = 1; splits <= (uint4_kernel ? (int)MAX_SPLITS : 1); splits *= 2) {
                rate r = measure(1, [&] {
                    for (const product &p : products) {
                        int cut = std::min(splits, p.shape.groups);
                        if (uint4_kernel)
                            launch8<false>(k, dp.p + p.offset, da.p, p.shape, cut, dy.p, part.p, nullptr, nullptr);
                        else launch<false>(k, dp.p + p.offset, da.p, p.shape, dy.p, nullptr, nullptr);
                    }
                    launch_head(k, dcode.p, dscale.p, dh.p, table.groups, table.rows, dy.p);
                });
                printf("%s\n      {\"kernel\": \"%s\", \"k\": %d, \"splits\": %d, \"ms_best\": %.3f, "
                       "\"ms_median\": %.3f, \"passes_per_s\": %.2f, \"columns_per_s\": %.2f, \"weight_gbs\": %.1f}",
                       uint4_kernel || k > 1 || splits > 1 ? "," : "", uint4_kernel ? "uint4" : "u16", k, splits,
                       1e3 / r.best, 1e3 / r.median, r.best, r.best * k, r.best * weight_bytes / 1e9);
            }
    printf("\n    ]}");
    fflush(stdout);
}

int main(int argc, char **argv) {
    bool test = argc == 2 && !strcmp(argv[1], "--test");
    const char *model = argc == 3 && !strcmp(argv[1], "--bench-model") ? argv[2] : nullptr;
    if (!test && !model && !(argc == 2 && !strcmp(argv[1], "--bench")))
        DIE("usage: nabi_cuda --test | --bench | --bench-model FILE.nabi");

    nabi_verify_result cpu; /* the reference itself, against plain integer multiplies */
    if (nabi_verify(1, 2000, &cpu)) DIE("the CPU reference is broken");

    int devices = 0, failed = 0;
    CU(cudaGetDeviceCount(&devices));
    if (!devices) DIE("no CUDA device");
    if (!test) printf("{\n  \"tool\": \"nabi_cuda\",\n  \"devices\": [");
    for (int d = 0; d < devices; d++) {
        cudaDeviceProp prop;
        CU(cudaSetDevice(d));
        CU(cudaGetDeviceProperties(&prop, d));
        if (prop.major * 10 + prop.minor < 61) DIE("%s has no dp4a (needs sm_61)", prop.name);
        if (!test) {
            model ? bench_model(model, d, prop, d > 0) : bench(d, prop, d > 0);
            continue;
        }
        verify_result v = verify(0x4e414249);
        printf("%s (sm_%d%d): %s\n"
               "  %llu reference dot products, %llu GPU results compared (K=1..4, both kernels)\n"
               "  mismatches: int16 %llu, f32 per panel %llu, f32 accumulated %llu of %llu, "
               "split %llu, head %llu\n"
               "  max |dot| %d (limit %d), flipped-bit control %s\n",
               prop.name, prop.major, prop.minor, v.ok() ? "BIT-EXACT" : "FAILED",
               (unsigned long long)v.dots, (unsigned long long)v.compared,
               (unsigned long long)v.int_mismatches, (unsigned long long)v.f32_mismatches,
               (unsigned long long)v.gemv_mismatches, (unsigned long long)v.gemv_rows,
               (unsigned long long)v.split_mismatches, (unsigned long long)v.head_mismatches,
               v.max_abs_dot, NABI_ACC_MAX, v.control ? "caught" : "MISSED");
        failed += !v.ok();
    }
    if (!test) printf("\n  ]\n}\n");
    return failed != 0;
}
