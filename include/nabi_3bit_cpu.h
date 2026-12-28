/*
 * nabi_3bit_cpu.h - 3.125-bit and 3.25-bit panels on the CPU.
 *
 * A panel is the version 3 layout of a .nabi file, the same bytes
 * src/nabi3_cuda_ops.cuh reads: 1536 bytes of codes as uint32_t[3][8][4][4],
 * then one (NABI_DTYPE_P3125) or two (NABI_DTYPE_P3250) binary16 scales for
 * each of 32 rows. Weights are scale * {-7,-5,-3,-1,1,3,5,7}. Activations of
 * a 128-input group are INT8 in [-127, 127].
 *
 * y[k][row] is the sum over input groups of
 *     fmaf(dot, f16(scale) * ax, y)
 * with one fused rounding, matching the CUDA 3-bit epilogue. k is 1..16.
 */
#ifndef NABI_3BIT_CPU_H
#define NABI_3BIT_CPU_H

#include "nabi.h"
#include "nabi_block.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NABI3_QMAX = 127,
    NABI3_KMAX = 16,
    NABI3_CODE_BYTES = 1536
};

/* scales is 1 (3.125-bit) or 2 (3.25-bit). */
int nabi3_panel_bytes(int scales);
int nabi3_scales_of_bytes(int panel_bytes);

/* Symmetric INT8 quantization of one 128-channel group; same rounding as
 * nabi_quantize_activations(), with codes in [-127, 127]. */
float nabi3_quantize_activations(const float x[NABI_COLS], int8_t q[NABI_COLS]);

/* Level of one weight, in {-7,-5,...,7}. */
int nabi3_level(const void *panel, int row, int col);

/* Unpack one panel: levels[32][128], scales[scales][32] as binary16 bits. */
void nabi3_unpack(const void *panel, int scales, int8_t levels[NABI_ROWS][NABI_COLS],
                  uint16_t gamma[][NABI_ROWS]);

/* Scalar reference. panels are [cols/128][rows/32]. x and y are [k][cols] and
 * [k][rows]. Returns 0, or -1 on a bad shape or k. y is overwritten. */
int nabi3_gemm_ref(const void *panels, int scales, size_t rows, size_t cols,
                   const float *x, int k, float *y);

/* Already-quantized activations: q[k][cols], ax[k][cols/128]. */
int nabi3_gemm_q_ref(const void *panels, int scales, size_t rows, size_t cols,
                     const int8_t *q, const float *ax, int k, float *y);

/* Hand-tuned path: AVX2 + FMA + F16C when this CPU has them, else the scalar
 * kernel. threads <= 0 uses every online CPU; 1 stays on the caller. Output
 * panels are sharded with pthreads and no sum crosses a thread. */
int nabi3_gemm(const void *panels, int scales, size_t rows, size_t cols,
               const float *x, int k, float *y, int threads);
int nabi3_gemm_isa(nabi_isa isa, const void *panels, int scales, size_t rows, size_t cols,
                   const float *x, int k, float *y, int threads);
int nabi3_gemm_q(nabi_isa isa, const void *panels, int scales, size_t rows, size_t cols,
                 const int8_t *q, const float *ax, int k, float *y, int threads);

int nabi3_gemv(const void *panels, int scales, size_t rows, size_t cols,
               const float *x, float *y, int threads);

/* 1 if the AVX2 kernel is compiled in and this CPU can run it. */
int nabi3_have_avx2(void);

#ifdef __cplusplus
}
#endif

#endif
