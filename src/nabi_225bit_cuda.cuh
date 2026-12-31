/*
 * Cold routed experts, group size 64. The matrix order is [cols/128][rows/32],
 * just as for panel3<2>. Wire-compatible with panel2 in nabi_qwen4_moe_fast.cuh.
 * Store (level - 1) / 2 as a two-bit signed code. For input 64*h + 32*chunk
 * + 8*octet + 2*i + parity, bits 7-2*i and 6-2*i of byte octet in word
 * 2*chunk + parity hold the code. Groups of four codes line up with act::q.
 * The two rows of binary16 scales apply to channels 0..63 and 64..127.
 *
 * Inputs are already in the weight basis. gemv_fp32 uses unrounded activations.
 * gemv_int8 consumes the engine's act groups and follows gemv3_kernel's FMA
 * and reduction order. Neither entry point changes the .nabi reader.
 */
#ifndef NABI_225BIT_CUDA_CUH
#define NABI_225BIT_CUDA_CUH

#include "nabi_cuda_ops.cuh"

namespace {
namespace nabi225 {

struct alignas(64) panel {
    uint32_t code[2][8][4][4];  // [half][row % 8][row / 8][word]
    __half scale[2][NABI_ROWS];
};
static_assert(offsetof(panel, scale) == 1024 && sizeof(panel) == 1152, "18 bytes per 64 weights");
static_assert(NABI_ROWS == 32 && NABI_COLS == 128 && SPLITS == 8, "NABI panel geometry");

// One lane per output row. Keep both binary32 roundings of a scalar, left-to-right
// dense dot product even when nvcc contracts ordinary multiply-add expressions.
__global__ void gemv_fp32_kernel(const panel *__restrict__ w, const float *__restrict__ x,
                                 float *__restrict__ y, int groups, int outs) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int o = row / NABI_ROWS, r = row % NABI_ROWS;
    if (o >= outs) return;
    float sum = 0;
    for (int g = 0; g < groups; ++g) {
        const panel &p = w[(size_t)g * outs + o];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float scale = __half2float(p.scale[h][r]);
#pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk) {
                const uint32_t *word = p.code[h][r % 8][r / 8] + 2 * chunk;
                const int base = g * NABI_COLS + h * 64 + chunk * 32;
#pragma unroll
                for (int c = 0; c < 32; ++c) {
                    const int shift = 8 * (c / 8) + 6 - (c & 6);
                    const int code = (word[c % 2] >> shift) & 3;
                    const float weight = (2 * (code ^ 2) - 3) * scale;  // exact for a binary16 scale
                    sum = __fadd_rn(sum, __fmul_rn(weight, x[base + c]));
                }
            }
        }
    }
    y[row] = sum;
}

// Top two bits of each byte: 00,01,10,11 -> signed bytes 32,96,-96,-32.
// The factor of 32 is removed once per dot. No activation sum or zero-point
// correction is needed, including for a negative INT8 activation.
__device__ __forceinline__ int levels4(uint32_t codes) {
    return (int)((codes & 0xc0c0c0c0u) | 0x20202020u);
}
static_assert(64 * 3 * 128 * 32 < (1 << 24), "scaled dot fits int32 and is exact in FP32");

__device__ __forceinline__ int dot16(uint32_t codes, int4 q, int acc) {
    acc = __dp4a(levels4(codes), q.x, acc);
    acc = __dp4a(levels4(codes << 2), q.y, acc);
    acc = __dp4a(levels4(codes << 4), q.z, acc);
    return __dp4a(levels4(codes << 6), q.w, acc);
}

// Four adjacent rows per lane. Four consecutive lanes read a 64-byte line.
__device__ __forceinline__ void panel_add(const panel &p, int band, int first,
                                           const act &a, float sum[4]) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int4 *lo = (const int4 *)a.q[2 * h];
        const int4 *hi = (const int4 *)a.q[2 * h + 1];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 v = load_constant((const uint4 *)p.code[h][first + r][band]);
            int dot = dot16(v.x, lo[0], 0);
            dot = dot16(v.y, lo[1], dot);
            dot = dot16(v.z, hi[0], dot);
            dot = dot16(v.w, hi[1], dot);
            const float scale = __half2float(p.scale[h][8 * band + first + r]);
            sum[r] = __fmaf_rn((float)(dot >> 5), __fmul_rn(scale, a.ax), sum[r]);
        }
    }
}

// Two warps per panel, four rows per band per warp. Each warp has eight shares of the
// input groups. All lanes participate, even when there are fewer than 8 groups.
__global__ void gemv_int8_kernel(const panel *__restrict__ w, const act *__restrict__ x,
                                 float *__restrict__ y, int groups, int outs, int stride) {
    const int o = blockIdx.x, lane = threadIdx.x % 32;
    const int split = lane / 4, band = lane % 4, first = 4 * (threadIdx.x / 32);
    float sum[4] = {};
    for (int g = groups * split / SPLITS; g < groups * (split + 1) / SPLITS; ++g)
        panel_add(w[(size_t)g * outs + o], band, first, x[(size_t)g * stride], sum);
#pragma unroll
    for (int offset = 4; offset < 32; offset *= 2)
#pragma unroll
        for (int r = 0; r < 4; ++r)
            sum[r] = __fadd_rn(sum[r], __shfl_xor_sync(0xffffffffu, sum[r], offset));
    if (split == 0)
#pragma unroll
        for (int r = 0; r < 4; ++r) y[NABI_ROWS * o + 8 * band + first + r] = sum[r];
}

#ifdef __CUDACC__
// Launch on the caller's stream. Pointers are device addresses, and stride
// is in act records (e.g. pass acts + token and KMAX for a batched input).
template <typename T>
inline bool valid(const panel *w, const T *x, float *y, int rows, int cols) {
    return w && x && y && (uintptr_t)w % alignof(panel) == 0 &&
           (uintptr_t)x % alignof(T) == 0 && (uintptr_t)y % alignof(float) == 0 &&
           rows > 0 && rows % NABI_ROWS == 0 && cols > 0 && cols % NABI_COLS == 0;
}

inline cudaError_t gemv_fp32(const panel *w, const float *x, float *y, int rows, int cols,
                             cudaStream_t stream = nullptr) {
    if (!valid(w, x, y, rows, cols)) return cudaErrorInvalidValue;
    const int outs = rows / NABI_ROWS;
    gemv_fp32_kernel<<<(outs + 1) / 2, 64, 0, stream>>>(w, x, y, cols / NABI_COLS, outs);
    return cudaGetLastError();
}

inline cudaError_t gemv_int8(const panel *w, const act *x, float *y, int rows, int cols,
                             int stride = 1, cudaStream_t stream = nullptr) {
    if (!valid(w, x, y, rows, cols) || stride <= 0) return cudaErrorInvalidValue;
    const int outs = rows / NABI_ROWS;
    gemv_int8_kernel<<<outs, 64, 0, stream>>>(w, x, y, cols / NABI_COLS, outs, stride);
    return cudaGetLastError();
}
#endif

}  // namespace nabi225
}  // namespace
#endif
