/*
 * nabi.h - NABI v1 2.125-bit weight panels and the kernels that execute them.
 *
 * A panel holds 32 output rows x 128 input channels. Every weight is
 *
 *     w = gamma[row] * (s + 2t),   s,t in {-1,+1}   ->  {-3,-1,+1,+3} * gamma
 *
 * Byte layout (little-endian, 64-byte aligned, 1088 bytes = 17 cache lines):
 *
 *     lines  0-7    rows  0-15 sign planes   st[0][g][j][plane]
 *     lines  8-15   rows 16-31 sign planes   st[1][g][j][plane]
 *     line  16      gamma[32], IEEE binary16
 *
 * For input octet g, each 32-byte vector reads s0 t0 s1 t1 ... s15 t15. Bit b
 * of a byte is input channel 8g+b; a set bit means +1. Keeping s and t of one
 * row in adjacent bytes is what lets vpmaddubsw evaluate 1*T[s] + 2*T[t].
 *
 * (4096 * 2 + 32 * 16) / 4096 = 2.125 bits per weight.
 */
#ifndef NABI_H
#define NABI_H

#include <stddef.h>
#include <stdint.h>

/* C11 header; src/nabi_cuda.cu includes it as C++ to share one panel layout. */
#ifdef __cplusplus
#define _Alignas(n) alignas(n)
#define _Alignof(t) alignof(t)
#define _Static_assert static_assert
extern "C" {
#endif

enum {
    NABI_ROWS = 32,
    NABI_COLS = 128,
    NABI_WEIGHTS = NABI_ROWS * NABI_COLS,
    NABI_PANEL_BYTES = 1088,
    NABI_TABLES = NABI_COLS / 4,
    NABI_QMAX = 31,       /* activation codes live in [-31, 31] */
    NABI_ACC_MAX = 11904, /* 128 * 31 * 3: int16 accumulation never overflows */
    NABI_KMAX = 3         /* positions fused into one weight pass */
};

typedef struct {
    _Alignas(64) uint8_t st[2][16][16][2]; /* [row half][octet][row & 15][s|t] */
    uint16_t gamma[NABI_ROWS];             /* binary16 */
} nabi_panel;

/* Four-input signed-sum tables; each 16-entry table is duplicated into both
 * 128-bit lanes because vpshufb does not cross lanes. */
typedef struct {
    _Alignas(64) int8_t t[NABI_TABLES][32];
} nabi_lut;

_Static_assert(sizeof(nabi_panel) == NABI_PANEL_BYTES, "panel is 17 cache lines");
_Static_assert(_Alignof(nabi_panel) == 64, "panel is cache-line aligned");
_Static_assert(offsetof(nabi_panel, gamma) == 1024, "gamma is line 16");
_Static_assert(sizeof(nabi_lut) == 1024, "activation tables are 1 KiB");

typedef enum { NABI_ISA_SCALAR = 0, NABI_ISA_AVX2 = 1 } nabi_isa;

/* Best implementation this build and this CPU can run. */
nabi_isa nabi_best_isa(void);
const char *nabi_isa_name(nabi_isa isa);

/* ---- binary16 ---------------------------------------------------------- */
float nabi_f16_to_f32(uint16_t h);
uint16_t nabi_f32_to_f16(float f); /* round to nearest, ties to even */

/* ---- packing ------------------------------------------------------------ */

/* Codes: bit 0 = s, bit 1 = t, so 0,1,2,3 -> -3,-1,+1,+3. Only the low two
 * bits are used. */
void nabi_pack_codes(nabi_panel *p, const uint8_t codes[NABI_ROWS][NABI_COLS],
                     const uint16_t gamma[NABI_ROWS]);
void nabi_unpack_codes(const nabi_panel *p, uint8_t codes[NABI_ROWS][NABI_COLS]);

/* Fit gamma per row (alternating least squares) and pack a 32x128 block of
 * floats whose rows are `stride` floats apart. Codes are assigned against the
 * stored binary16 gamma. Returns 0, or -1 if a weight is not finite. */
int nabi_quantize_panel(nabi_panel *p, const float *w, size_t stride);

/* ---- activations -------------------------------------------------------- */

/* Symmetric quantization of one 128-channel group; returns its scale. A group
 * with a non-finite input yields zero codes and a NaN scale, so the NaN
 * reaches the output instead of being hidden. */
float nabi_quantize_activations(const float x[NABI_COLS], int8_t q[NABI_COLS]);

/* Returns 0, or -1 (table untouched) if a code is outside [-31, 31], which
 * would overflow the int8 tables. */
int nabi_build_lut(nabi_lut *lut, const int8_t q[NABI_COLS]);
int nabi_build_lut_isa(nabi_isa isa, nabi_lut *lut, const int8_t q[NABI_COLS]);

/* ---- execution ---------------------------------------------------------- */

/* Exact integer dot products of one panel for k positions (1..NABI_KMAX). */
void nabi_panel_dot_isa(nabi_isa isa, const nabi_panel *p, const nabi_lut *const *lut,
                        int k, int16_t dot[][NABI_ROWS]);

/* Run n consecutive output panels that share one input group:
 *     out[i][32*p + r] += dot * (gamma[r] * ax[i])      (one fused rounding)
 * for positions i < k, 1 <= k <= NABI_KMAX. */
void nabi_run_panels(const nabi_panel *p, size_t n, const nabi_lut *const *lut,
                     const float *ax, float *const *out, int k);
void nabi_run_panels_isa(nabi_isa isa, const nabi_panel *p, size_t n,
                         const nabi_lut *const *lut, const float *ax,
                         float *const *out, int k);

/* y = W x for a matrix stored as panels[input_group][output_panel].
 * Returns 0, or -1 unless rows % 32 == 0 and cols % 128 == 0. */
int nabi_gemv(const nabi_panel *panels, size_t rows, size_t cols, const float *x, float *y);

/* ---- verification ------------------------------------------------------- */

typedef struct {
    uint64_t panels;         /* randomized and adversarial panels checked */
    uint64_t dots;           /* integer dot products compared per kernel */
    uint64_t int_mismatches; /* any kernel vs. the scalar reference */
    uint64_t f32_mismatches; /* compared as raw bits */
    int max_abs_dot;         /* must reach NABI_ACC_MAX: the worst case was hit */
    nabi_isa isa;            /* best ISA exercised */
} nabi_verify_result;

/* Differential test. The reference multiplies unpacked integer codes directly:
 * it shares neither the packed layout nor the lookup tables with the kernels.
 * Returns 0 if every kernel is bit-exact. */
int nabi_verify(uint64_t seed, unsigned cases, nabi_verify_result *result);

#ifdef __cplusplus
}
#undef _Alignas
#undef _Alignof
#undef _Static_assert
#endif

#endif
