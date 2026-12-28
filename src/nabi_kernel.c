#include "nabi.h"

#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* The AVX2 path is compiled through target attributes and picked at run time,
 * so it does not depend on -march. -DNABI_NO_SIMD builds the fallback alone. */
#if defined(__x86_64__) && defined(__GNUC__) && !defined(NABI_NO_SIMD)
#define NABI_X86 1
#include <immintrin.h>
#define AVX2_FN __attribute__((target("avx2,fma,f16c")))
#define AVX2_INLINE static inline __attribute__((always_inline, target("avx2,fma,f16c")))
#else
#define NABI_X86 0
#endif

nabi_isa nabi_best_isa(void) {
#if NABI_X86
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
        __builtin_cpu_supports("f16c"))
        return NABI_ISA_AVX2;
#endif
    return NABI_ISA_SCALAR;
}

const char *nabi_isa_name(nabi_isa isa) { return isa == NABI_ISA_AVX2 ? "avx2" : "scalar"; }

/* ---- binary16 ---------------------------------------------------------- */

static float f32_from_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

float nabi_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 31u, man = h & 0x3ffu;
    if (exp == 31) /* inf, or NaN quieted as vcvtph2ps does */
        return f32_from_bits(sign | 0x7f800000u | (man << 13) | (man ? 0x400000u : 0));
    if (exp == 0) { /* zero or subnormal: man * 2^-24 is exact in binary32 */
        float f = (float)man * 0x1p-24f;
        return sign ? -f : f;
    }
    return f32_from_bits(sign | ((exp + 112) << 23) | (man << 13));
}

uint16_t nabi_f32_to_f16(float f) {
    uint32_t u = f32_bits(f);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    u &= 0x7fffffffu;
    if (u > 0x7f800000u) return (uint16_t)(sign | 0x7e00u | ((u >> 13) & 0x3ffu));
    if (u >= 0x477ff000u) return (uint16_t)(sign | 0x7c00u); /* rounds past 65504 */
    if (u < 0x33000000u) return sign;                        /* below 2^-25 */

    uint32_t exp = u >> 23, man, shift;
    if (exp >= 113) { /* normal half: rebias, then drop 13 bits */
        man = u - (112u << 23);
        shift = 13;
    } else { /* subnormal half */
        man = (u & 0x7fffffu) | 0x800000u;
        shift = 126 - exp;
    }
    uint32_t out = man >> shift;
    uint32_t rest = man & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rest > half || (rest == half && (out & 1))) out++; /* carry into exp is correct */
    return (uint16_t)(sign | out);
}

/* ---- packing ------------------------------------------------------------ */

void nabi_pack_codes(nabi_panel *p, const uint8_t codes[NABI_ROWS][NABI_COLS],
                     const uint16_t gamma[NABI_ROWS]) {
    memset(p, 0, sizeof *p);
    for (unsigned r = 0; r < NABI_ROWS; r++)
        for (unsigned i = 0; i < NABI_COLS; i++) {
            uint8_t *pair = p->st[r >> 4][i >> 3][r & 15];
            pair[0] |= (uint8_t)((codes[r][i] & 1u) << (i & 7));
            pair[1] |= (uint8_t)(((codes[r][i] >> 1) & 1u) << (i & 7));
        }
    memcpy(p->gamma, gamma, sizeof p->gamma);
}

void nabi_unpack_codes(const nabi_panel *p, uint8_t codes[NABI_ROWS][NABI_COLS]) {
    for (unsigned r = 0; r < NABI_ROWS; r++)
        for (unsigned i = 0; i < NABI_COLS; i++) {
            const uint8_t *pair = p->st[r >> 4][i >> 3][r & 15];
            unsigned s = (pair[0] >> (i & 7)) & 1u, t = (pair[1] >> (i & 7)) & 1u;
            codes[r][i] = (uint8_t)(s | (t << 1));
        }
}

/* Nearest of {-3,-1,1,3}*gamma, as a code. Decision points are -2g, 0, 2g. */
static uint8_t nearest_code(float w, float gamma) {
    if (w >= 0) return w > 2 * gamma ? 3 : 2;
    return w < -2 * gamma ? 0 : 1;
}

static int code_value(unsigned c) { return 2 * (int)(c & 3u) - 3; }

int nabi_quantize_panel(nabi_panel *p, const float *w, size_t stride) {
    uint8_t codes[NABI_ROWS][NABI_COLS];
    uint16_t gamma[NABI_ROWS];

    for (unsigned r = 0; r < NABI_ROWS; r++) {
        const float *row = w + r * stride;
        double energy = 0;
        for (unsigned i = 0; i < NABI_COLS; i++) {
            if (!isfinite(row[i])) return -1;
            energy += (double)row[i] * row[i];
        }
        /* Uniformly used codes have mean square 5. */
        double g = sqrt(energy / NABI_COLS / 5.0);
        for (int iter = 0; iter < 16; iter++) {
            double num = 0, den = 0;
            for (unsigned i = 0; i < NABI_COLS; i++) {
                int c = code_value(nearest_code(row[i], (float)g));
                num += (double)row[i] * c;
                den += c * c;
            }
            double next = num / den;
            if (next == g) break;
            g = next;
        }
        gamma[r] = nabi_f32_to_f16(g > 65504.0 ? 65504.0f : (float)g);
        float stored = nabi_f16_to_f32(gamma[r]);
        for (unsigned i = 0; i < NABI_COLS; i++) codes[r][i] = nearest_code(row[i], stored);
    }
    nabi_pack_codes(p, (const uint8_t(*)[NABI_COLS])codes, gamma);
    return 0;
}

/* ---- activations -------------------------------------------------------- */

float nabi_quantize_activations(const float x[NABI_COLS], int8_t q[NABI_COLS]) {
    float max = 0;
    int finite = 1;
    for (unsigned i = 0; i < NABI_COLS; i++) {
        float a = fabsf(x[i]);
        finite &= a <= FLT_MAX; /* false for inf and NaN */
        if (a > max) max = a;
    }
    float scale = max / NABI_QMAX;
    if (!finite || scale == 0) {
        memset(q, 0, NABI_COLS);
        return finite ? 1.0f : NAN;
    }
    for (unsigned i = 0; i < NABI_COLS; i++) {
        long v = lrintf(x[i] / scale);
        q[i] = (int8_t)(v > NABI_QMAX ? NABI_QMAX : v < -NABI_QMAX ? -NABI_QMAX : v);
    }
    return scale;
}

static int build_lut_scalar(nabi_lut *lut, const int8_t q[NABI_COLS]) {
    for (unsigned i = 0; i < NABI_COLS; i++)
        if (q[i] > NABI_QMAX || q[i] < -NABI_QMAX) return -1;
    for (unsigned g = 0; g < NABI_TABLES; g++)
        for (unsigned m = 0; m < 16; m++) {
            int sum = 0;
            for (unsigned j = 0; j < 4; j++) sum += (m >> j) & 1u ? q[4 * g + j] : -q[4 * g + j];
            lut->t[g][m] = lut->t[g][m + 16] = (int8_t)sum;
        }
    return 0;
}

#if NABI_X86
AVX2_FN static int build_lut_avx2(nabi_lut *lut, const int8_t q[NABI_COLS]) {
    __m256i max = _mm256_setzero_si256();
    for (unsigned i = 0; i < NABI_COLS; i += 32)
        max = _mm256_max_epu8(
            max, _mm256_abs_epi8(_mm256_loadu_si256((const __m256i *)(const void *)(q + i))));
    __m256i bound = _mm256_set1_epi8(NABI_QMAX);
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(max, bound), bound)) != -1)
        return -1;

    /* Lane-wise sign of input j across the 16 table indices. */
    const __m256i s0 = _mm256_set1_epi16(0x01ff);
    const __m256i s1 = _mm256_set1_epi32(0x0101ffff);
    const __m256i s2 = _mm256_set1_epi64x(0x01010101ffffffffLL);
    const __m256i s3 = _mm256_set_epi64x(0x0101010101010101LL, -1, 0x0101010101010101LL, -1);
    for (unsigned g = 0; g < NABI_TABLES; g++) {
        const int8_t *x = q + 4 * g;
        __m256i a = _mm256_sign_epi8(_mm256_set1_epi8(x[0]), s0);
        __m256i b = _mm256_sign_epi8(_mm256_set1_epi8(x[1]), s1);
        __m256i c = _mm256_sign_epi8(_mm256_set1_epi8(x[2]), s2);
        __m256i d = _mm256_sign_epi8(_mm256_set1_epi8(x[3]), s3);
        _mm256_store_si256((__m256i *)(void *)lut->t[g],
                           _mm256_add_epi8(_mm256_add_epi8(a, b), _mm256_add_epi8(c, d)));
    }
    return 0;
}
#endif

int nabi_build_lut_isa(nabi_isa isa, nabi_lut *lut, const int8_t q[NABI_COLS]) {
#if NABI_X86
    if (isa == NABI_ISA_AVX2) return build_lut_avx2(lut, q);
#endif
    (void)isa;
    return build_lut_scalar(lut, q);
}

int nabi_build_lut(nabi_lut *lut, const int8_t q[NABI_COLS]) {
    return nabi_build_lut_isa(nabi_best_isa(), lut, q);
}

/* ---- portable kernel ---------------------------------------------------- */

static int dot_row_scalar(const nabi_panel *p, unsigned r, const nabi_lut *lut) {
    int sum = 0;
    for (unsigned g = 0; g < 16; g++) {
        const uint8_t *pair = p->st[r >> 4][g][r & 15];
        const int8_t *lo = lut->t[2 * g], *hi = lut->t[2 * g + 1];
        sum += lo[pair[0] & 15] + hi[pair[0] >> 4];
        sum += 2 * (lo[pair[1] & 15] + hi[pair[1] >> 4]);
    }
    return sum;
}

static void run_scalar(const nabi_panel *p, size_t n, const nabi_lut *const *lut,
                       const float *ax, float *const *out, int k) {
    for (size_t i = 0; i < n; i++)
        for (int c = 0; c < k; c++)
            for (unsigned r = 0; r < NABI_ROWS; r++) {
                float scale = nabi_f16_to_f32(p[i].gamma[r]) * ax[c];
                float *y = &out[c][i * NABI_ROWS + r];
                *y = fmaf((float)dot_row_scalar(&p[i], r, lut[c]), scale, *y);
            }
}

/* ---- AVX2 kernel -------------------------------------------------------- */

#if NABI_X86
/* GCC otherwise re-associates the exact integer sums into a wide tree that
 * needs more than 16 registers and spills most of them. */
#define KEEP_ORDER(v) __asm__("" : "+x"(v))

/*
 * Accumulate 16 rows for N positions. N is a compile-time constant at every
 * call site, so the position loops unroll and N=3 fits in 16 ymm registers.
 *
 * Per 32 weight bytes (128 weights): load, shift and two masks are shared;
 * each position adds two table loads, two vpshufb (p5), two vpmaddubsw (p01)
 * and two vpaddw. The [1,2] vector must be the unsigned (first) operand of
 * vpmaddubsw: table entries are signed. |pair| <= 372 and |acc| <= 11904, so
 * neither the saturating multiply-add nor the int16 sum can overflow.
 */
AVX2_INLINE void half_avx2(const nabi_panel *p, int h, const nabi_lut *const *lut, const int N,
                           __m256i *acc) {
    const __m256i mask = _mm256_set1_epi8(0x0f);
    const __m256i coeff = _mm256_set1_epi16(0x0201);
    for (int c = 0; c < N; c++) acc[c] = _mm256_setzero_si256();

#pragma GCC unroll 16
    for (int g = 0; g < 16; g++) {
        __m256i w = _mm256_load_si256((const __m256i *)(const void *)p->st[h][g]);
        __m256i lo = _mm256_and_si256(w, mask);
        __m256i hi = _mm256_and_si256(_mm256_srli_epi16(w, 4), mask);
        for (int c = 0; c < N; c++) {
            const __m256i *t = (const __m256i *)(const void *)lut[c]->t[2 * g];
            __m256i a = _mm256_shuffle_epi8(_mm256_load_si256(t), lo);
            __m256i b = _mm256_shuffle_epi8(_mm256_load_si256(t + 1), hi);
            acc[c] = _mm256_add_epi16(acc[c], _mm256_maddubs_epi16(coeff, a));
            KEEP_ORDER(acc[c]);
            acc[c] = _mm256_add_epi16(acc[c], _mm256_maddubs_epi16(coeff, b));
            KEEP_ORDER(acc[c]);
        }
    }
}

AVX2_INLINE void epilogue8(__m128i dot16, const uint16_t *gamma, __m256 ax, float *y) {
    __m256 dot = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(dot16));
    __m256 g = _mm256_cvtph_ps(_mm_load_si128((const __m128i *)(const void *)gamma));
    _mm256_storeu_ps(y, _mm256_fmadd_ps(dot, _mm256_mul_ps(g, ax), _mm256_loadu_ps(y)));
}

AVX2_INLINE void run_avx2_n(const nabi_panel *p, size_t n, const nabi_lut *const *lut,
                            const float *ax, float *const *out, const int N) {
    for (size_t i = 0; i < n; i++)
        for (int h = 0; h < 2; h++) {
            __m256i acc[NABI_KMAX];
            half_avx2(&p[i], h, lut, N, acc);
            for (int c = 0; c < N; c++) {
                float *y = out[c] + i * NABI_ROWS + 16 * h;
                const uint16_t *gamma = p[i].gamma + 16 * h;
                __m256 scale = _mm256_set1_ps(ax[c]);
                epilogue8(_mm256_castsi256_si128(acc[c]), gamma, scale, y);
                epilogue8(_mm256_extracti128_si256(acc[c], 1), gamma + 8, scale, y + 8);
            }
        }
}

AVX2_FN static void run_avx2(const nabi_panel *p, size_t n, const nabi_lut *const *lut,
                             const float *ax, float *const *out, int k) {
    switch (k) {
    case 1: run_avx2_n(p, n, lut, ax, out, 1); break;
    case 2: run_avx2_n(p, n, lut, ax, out, 2); break;
    case 3: run_avx2_n(p, n, lut, ax, out, 3); break;
    }
}

AVX2_FN static void dot_avx2(const nabi_panel *p, const nabi_lut *const *lut, int k,
                             int16_t dot[][NABI_ROWS]) {
    for (int h = 0; h < 2; h++) {
        __m256i acc[NABI_KMAX];
        switch (k) {
        case 1: half_avx2(p, h, lut, 1, acc); break;
        case 2: half_avx2(p, h, lut, 2, acc); break;
        default: half_avx2(p, h, lut, 3, acc); break;
        }
        for (int c = 0; c < k; c++)
            _mm256_storeu_si256((__m256i *)(void *)&dot[c][16 * h], acc[c]);
    }
}
#endif

/* ---- dispatch ----------------------------------------------------------- */

void nabi_panel_dot_isa(nabi_isa isa, const nabi_panel *p, const nabi_lut *const *lut, int k,
                        int16_t dot[][NABI_ROWS]) {
    assert(k >= 1 && k <= NABI_KMAX);
#if NABI_X86
    if (isa == NABI_ISA_AVX2) {
        dot_avx2(p, lut, k, dot);
        return;
    }
#endif
    (void)isa;
    for (int c = 0; c < k; c++)
        for (unsigned r = 0; r < NABI_ROWS; r++) dot[c][r] = (int16_t)dot_row_scalar(p, r, lut[c]);
}

void nabi_run_panels_isa(nabi_isa isa, const nabi_panel *p, size_t n, const nabi_lut *const *lut,
                         const float *ax, float *const *out, int k) {
    assert(k >= 1 && k <= NABI_KMAX);
#if NABI_X86
    if (isa == NABI_ISA_AVX2) {
        run_avx2(p, n, lut, ax, out, k);
        return;
    }
#endif
    (void)isa;
    run_scalar(p, n, lut, ax, out, k);
}

void nabi_run_panels(const nabi_panel *p, size_t n, const nabi_lut *const *lut, const float *ax,
                     float *const *out, int k) {
    nabi_run_panels_isa(nabi_best_isa(), p, n, lut, ax, out, k);
}

int nabi_gemv(const nabi_panel *panels, size_t rows, size_t cols, const float *x, float *y) {
    if (rows % NABI_ROWS || cols % NABI_COLS) return -1;
    size_t per_group = rows / NABI_ROWS;
    memset(y, 0, rows * sizeof *y);
    for (size_t g = 0; g < cols / NABI_COLS; g++) {
        int8_t q[NABI_COLS];
        nabi_lut lut;
        const nabi_lut *lp = &lut;
        float ax = nabi_quantize_activations(x + g * NABI_COLS, q);
        nabi_build_lut(&lut, q); /* cannot fail: the quantizer bounds q */
        nabi_run_panels(panels + g * per_group, per_group, &lp, &ax, &y, 1);
    }
    return 0;
}

/* ---- differential verification ------------------------------------------ */

static uint64_t next_random(uint64_t *state) { /* splitmix64 */
    uint64_t z = (*state += 0x9e3779b97f4a7c15u);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

static float random_float(uint64_t *state) { /* [-1, 1) */
    return (float)((int32_t)(next_random(state) >> 40) - (1 << 23)) * 0x1p-23f;
}

int nabi_verify(uint64_t seed, unsigned cases, nabi_verify_result *result) {
    nabi_verify_result res = {.isa = nabi_best_isa()};
    uint64_t rng = seed;

    for (unsigned n = 0; n < cases; n++) {
        uint8_t codes[NABI_ROWS][NABI_COLS];
        int8_t q[NABI_KMAX][NABI_COLS];
        uint16_t gamma[NABI_ROWS];
        float ax[NABI_KMAX], start[NABI_KMAX][NABI_ROWS];
        nabi_panel panel;

        /* Every fourth case drives activations to the +-31 rails, and every
         * eighth aligns weight signs with them for the largest possible dot. */
        int rails = n % 4 == 0, worst = n % 8 == 0;
        for (int c = 0; c < NABI_KMAX; c++) {
            for (unsigned i = 0; i < NABI_COLS; i++) {
                uint64_t v = next_random(&rng);
                q[c][i] = (int8_t)(rails ? (v & 1 ? NABI_QMAX : -NABI_QMAX)
                                         : (int)(v % (2 * NABI_QMAX + 1)) - NABI_QMAX);
            }
            ax[c] = random_float(&rng) * 0.25f;
            for (unsigned r = 0; r < NABI_ROWS; r++) start[c][r] = random_float(&rng) * 8;
        }
        for (unsigned r = 0; r < NABI_ROWS; r++) {
            gamma[r] = (uint16_t)(next_random(&rng) % 0x7c00u); /* any finite gamma >= 0 */
            for (unsigned i = 0; i < NABI_COLS; i++) {
                int positive = (q[0][i] > 0) ^ (r & 1);
                codes[r][i] = (uint8_t)(worst ? (positive ? 3 : 0) : next_random(&rng) & 3);
            }
        }
        nabi_pack_codes(&panel, (const uint8_t(*)[NABI_COLS])codes, gamma);

        /* Reference: plain integer multiply over the unpacked codes. */
        int ref[NABI_KMAX][NABI_ROWS];
        float ref_out[NABI_KMAX][NABI_ROWS];
        for (int c = 0; c < NABI_KMAX; c++)
            for (unsigned r = 0; r < NABI_ROWS; r++) {
                int sum = 0;
                for (unsigned i = 0; i < NABI_COLS; i++) sum += code_value(codes[r][i]) * q[c][i];
                ref[c][r] = sum;
                if (abs(sum) > res.max_abs_dot) res.max_abs_dot = abs(sum);
                float scale = nabi_f16_to_f32(gamma[r]) * ax[c];
                ref_out[c][r] = fmaf((float)sum, scale, start[c][r]);
            }

        for (int isa = NABI_ISA_SCALAR; isa <= (int)res.isa; isa++) {
            nabi_lut lut[NABI_KMAX];
            const nabi_lut *lp[NABI_KMAX];
            for (int c = 0; c < NABI_KMAX; c++) {
                lp[c] = &lut[c];
                if (nabi_build_lut_isa((nabi_isa)isa, &lut[c], q[c])) res.int_mismatches++;
            }
            for (int k = 1; k <= NABI_KMAX; k++) {
                int16_t dot[NABI_KMAX][NABI_ROWS];
                float out[NABI_KMAX][NABI_ROWS];
                float *op[NABI_KMAX] = {out[0], out[1], out[2]};
                memcpy(out, start, sizeof out);
                nabi_panel_dot_isa((nabi_isa)isa, &panel, lp, k, dot);
                nabi_run_panels_isa((nabi_isa)isa, &panel, 1, lp, ax, op, k);
                for (int c = 0; c < k; c++)
                    for (unsigned r = 0; r < NABI_ROWS; r++) {
                        res.int_mismatches += dot[c][r] != ref[c][r];
                        res.f32_mismatches += f32_bits(out[c][r]) != f32_bits(ref_out[c][r]);
                        res.dots += isa == NABI_ISA_SCALAR;
                    }
            }
        }
        res.panels++;
    }
    if (result) *result = res;
    return res.int_mismatches || res.f32_mismatches ? -1 : 0;
}
