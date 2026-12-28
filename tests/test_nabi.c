/* Unit tests for the NABI v1 packer and kernels. Exits non-zero on failure. */
#include "nabi.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

static float rnd(void) { return (float)rand() / (float)RAND_MAX * 2 - 1; }

/* Each code must land in exactly the bytes the layout names. */
static void test_layout(void) {
    static uint8_t codes[NABI_ROWS][NABI_COLS], back[NABI_ROWS][NABI_COLS];
    uint16_t gamma[NABI_ROWS] = {0};
    nabi_panel p;
    CHECK(sizeof p == 17 * 64 && sizeof p * 8 == 4096 * 2.125);
    for (unsigned r = 0; r < NABI_ROWS; r++)
        for (unsigned i = 0; i < NABI_COLS; i++) {
            size_t at = 512 * (r / 16) + 32 * (i / 8) + 2 * (r % 16);
            uint8_t want[NABI_PANEL_BYTES] = {0};
            codes[r][i] = 3;
            want[at] = want[at + 1] = (uint8_t)(1u << (i % 8));
            nabi_pack_codes(&p, (const uint8_t(*)[NABI_COLS])codes, gamma);
            CHECK(!memcmp(&p, want, sizeof want));
            codes[r][i] = 1; /* s only: first byte of the pair */
            want[at + 1] = 0;
            nabi_pack_codes(&p, (const uint8_t(*)[NABI_COLS])codes, gamma);
            CHECK(!memcmp(&p, want, sizeof want));
            codes[r][i] = 0;
        }
    for (unsigned n = 0; n < NABI_WEIGHTS; n++) codes[n / 128][n % 128] = (uint8_t)(rand() & 3);
    for (unsigned r = 0; r < NABI_ROWS; r++) gamma[r] = (uint16_t)(0x3c00 + r);
    nabi_pack_codes(&p, (const uint8_t(*)[NABI_COLS])codes, gamma);
    nabi_unpack_codes(&p, back);
    CHECK(!memcmp(codes, back, sizeof codes));
    CHECK(!memcmp((const char *)&p + 1024, gamma, 64));
}

static void test_half(void) {
    for (uint32_t h = 0; h < 0x10000; h++) {
        float f = nabi_f16_to_f32((uint16_t)h);
        if ((h & 0x7fff) > 0x7c00) CHECK(isnan(f) && isnan(nabi_f16_to_f32(nabi_f32_to_f16(f))));
        else CHECK(nabi_f32_to_f16(f) == h);
        if ((h & 0x7fff) >= 0x7bff) continue;
        /* Between neighbours: ties go to even, anything past the tie rounds away. */
        float next = nabi_f16_to_f32((uint16_t)(h + 1)), mid = (f + next) / 2;
        CHECK(nabi_f32_to_f16(mid) == (h & 1 ? h + 1 : h));
        CHECK(nabi_f32_to_f16(nextafterf(mid, f)) == h);
        CHECK(nabi_f32_to_f16(nextafterf(mid, next)) == h + 1);
    }
    CHECK(nabi_f16_to_f32(0x3c00) == 1.0f && nabi_f16_to_f32(0x7bff) == 65504.0f);
    CHECK(nabi_f16_to_f32(0x0001) == 0x1p-24f && nabi_f32_to_f16(1e6f) == 0x7c00);
    CHECK(nabi_f32_to_f16(65519.99f) == 0x7bff && nabi_f32_to_f16(65520.0f) == 0x7c00);
}

static void test_quantizer(void) {
    static float w[NABI_ROWS][NABI_COLS + 3]; /* padded rows exercise the stride */
    uint8_t codes[NABI_ROWS][NABI_COLS];
    nabi_panel p;

    /* Weights already on the grid come back exactly. */
    for (unsigned r = 0; r < NABI_ROWS; r++)
        for (unsigned i = 0; i < NABI_COLS; i++)
            w[r][i] = 0.25f * (float)(2 * (int)((i * 7 + r) % 4) - 3);
    CHECK(!nabi_quantize_panel(&p, &w[0][0], NABI_COLS + 3));
    nabi_unpack_codes(&p, codes);
    for (unsigned r = 0; r < NABI_ROWS; r++) {
        CHECK(nabi_f16_to_f32(p.gamma[r]) == 0.25f);
        for (unsigned i = 0; i < NABI_COLS; i++) CHECK(codes[r][i] == (i * 7 + r) % 4);
    }

    /* Every code is the nearest level under the stored gamma. */
    for (unsigned r = 0; r < NABI_ROWS; r++)
        for (unsigned i = 0; i < NABI_COLS; i++) w[r][i] = rnd() * rnd() * (float)(r + 1);
    CHECK(!nabi_quantize_panel(&p, &w[0][0], NABI_COLS + 3));
    nabi_unpack_codes(&p, codes);
    for (unsigned r = 0; r < NABI_ROWS; r++) {
        float g = nabi_f16_to_f32(p.gamma[r]);
        CHECK(g > 0);
        for (unsigned i = 0; i < NABI_COLS; i++) {
            float err = fabsf(w[r][i] - g * (float)(2 * codes[r][i] - 3));
            for (int c = -3; c <= 3; c += 2) CHECK(err <= fabsf(w[r][i] - g * (float)c) + 1e-6f);
        }
    }

    memset(w, 0, sizeof w);
    CHECK(!nabi_quantize_panel(&p, &w[0][0], NABI_COLS + 3) && p.gamma[0] == 0);
    w[31][127] = NAN;
    CHECK(nabi_quantize_panel(&p, &w[0][0], NABI_COLS + 3) == -1);
}

static void test_activations(void) {
    float x[NABI_COLS] = {0};
    int8_t q[NABI_COLS];
    nabi_lut a, b;
    CHECK(nabi_quantize_activations(x, q) == 1.0f && q[0] == 0);
    for (unsigned i = 0; i < NABI_COLS; i++) x[i] = rnd() * 5;
    x[9] = -6.2f;
    float scale = nabi_quantize_activations(x, q);
    CHECK(q[9] == -31 && fabsf(scale - 0.2f) < 1e-6f);
    for (unsigned i = 0; i < NABI_COLS; i++)
        CHECK(abs(q[i]) <= 31 && fabsf(x[i] - scale * q[i]) <= scale * 0.5001f);
    x[3] = INFINITY;
    CHECK(isnan(nabi_quantize_activations(x, q)) && q[9] == 0);
    x[3] = NAN;
    CHECK(isnan(nabi_quantize_activations(x, q)));

    /* Tables agree across ISAs; any out-of-range code is rejected untouched. */
    for (unsigned i = 0; i < NABI_COLS; i++) q[i] = (int8_t)(rand() % 63 - 31);
    for (int isa = 0; isa <= (int)nabi_best_isa(); isa++) {
        CHECK(!nabi_build_lut_isa(NABI_ISA_SCALAR, &a, q));
        CHECK(!nabi_build_lut_isa((nabi_isa)isa, &b, q) && !memcmp(&a, &b, sizeof a));
        static const int bad[] = {32, -32, 127, -128};
        for (unsigned i = 0; i < NABI_COLS; i++) {
            int8_t keep = q[i];
            q[i] = (int8_t)bad[i % 4];
            CHECK(nabi_build_lut_isa((nabi_isa)isa, &b, q) == -1 && !memcmp(&a, &b, sizeof a));
            q[i] = keep;
        }
    }
}

/* Multi-panel runs index panels and outputs correctly and stay in bounds. */
static void test_panel_runs(void) {
    enum { N = 5 };
    static nabi_panel p[N];
    static float w[NABI_WEIGHTS], got[NABI_KMAX][N * NABI_ROWS + 1], want[N * NABI_ROWS];
    nabi_lut lut[NABI_KMAX];
    const nabi_lut *lp[NABI_KMAX];
    float *out[NABI_KMAX], ax[NABI_KMAX] = {0.5f, -0.25f, 3.0f};
    int8_t q[NABI_COLS];
    for (int n = 0; n < N; n++) {
        for (int i = 0; i < NABI_WEIGHTS; i++) w[i] = rnd();
        CHECK(!nabi_quantize_panel(&p[n], w, NABI_COLS));
    }
    for (int c = 0; c < NABI_KMAX; c++) {
        for (int i = 0; i < NABI_COLS; i++) q[i] = (int8_t)(rand() % 63 - 31);
        CHECK(!nabi_build_lut(&lut[c], q));
        lp[c] = &lut[c];
        out[c] = got[c];
    }
    for (int k = 1; k <= NABI_KMAX; k++) {
        memset(got, 0, sizeof got);
        for (int c = 0; c < NABI_KMAX; c++) got[c][N * NABI_ROWS] = 42;
        nabi_run_panels(p, N, lp, ax, out, k);
        for (int c = 0; c < NABI_KMAX; c++) {
            memset(want, 0, sizeof want);
            float *one = want;
            if (c < k) nabi_run_panels_isa(NABI_ISA_SCALAR, p, N, &lp[c], &ax[c], &one, 1);
            CHECK(!memcmp(want, got[c], sizeof want) && got[c][N * NABI_ROWS] == 42);
        }
    }
}

/* Packed W*x equals the same product over the dequantized dense matrix. */
static void test_gemv(void) {
    enum { ROWS = 96, COLS = 384, PER = ROWS / NABI_ROWS };
    static float w[ROWS][COLS], x[COLS], y[ROWS];
    static nabi_panel p[COLS / NABI_COLS * PER];
    for (int r = 0; r < ROWS; r++)
        for (int i = 0; i < COLS; i++) w[r][i] = rnd();
    for (int i = 0; i < COLS; i++) x[i] = rnd();
    for (int g = 0; g < COLS / NABI_COLS; g++)
        for (int o = 0; o < PER; o++)
            CHECK(!nabi_quantize_panel(&p[g * PER + o], &w[o * NABI_ROWS][g * NABI_COLS], COLS));
    CHECK(!nabi_gemv(p, ROWS, COLS, x, y));
    for (int r = 0; r < ROWS; r++) {
        double want = 0;
        for (int g = 0; g < COLS / NABI_COLS; g++) {
            uint8_t codes[NABI_ROWS][NABI_COLS];
            int8_t q[NABI_COLS];
            const nabi_panel *pp = &p[g * PER + r / NABI_ROWS];
            double scale = nabi_quantize_activations(x + g * NABI_COLS, q);
            nabi_unpack_codes(pp, codes);
            for (int i = 0; i < NABI_COLS; i++)
                want += scale * q[i] * nabi_f16_to_f32(pp->gamma[r % 32]) *
                        (2 * codes[r % 32][i] - 3);
        }
        CHECK(fabs(want - y[r]) < 1e-3);
    }
    CHECK(nabi_gemv(p, 33, 128, x, y) == -1 && nabi_gemv(p, 32, 127, x, y) == -1);
}

/* One flipped weight bit must change exactly its own row, by 2q or 4q. */
static void test_sensitivity(void) {
    static uint8_t codes[NABI_ROWS][NABI_COLS];
    uint16_t gamma[NABI_ROWS] = {0};
    int8_t q[NABI_COLS];
    int16_t a[1][NABI_ROWS], b[1][NABI_ROWS];
    nabi_lut lut;
    const nabi_lut *lp = &lut;
    nabi_panel p;
    for (int i = 0; i < NABI_COLS; i++) q[i] = (int8_t)(i % 31 + 1);
    CHECK(!nabi_build_lut(&lut, q));
    nabi_pack_codes(&p, (const uint8_t(*)[NABI_COLS])codes, gamma);
    nabi_panel_dot_isa(nabi_best_isa(), &p, &lp, 1, a);
    for (int bit = 0; bit < 8192; bit++) {
        uint8_t *byte = (uint8_t *)&p + bit / 8;
        int at = bit / 8, row = at / 512 * 16 + at % 32 / 2, col = at % 512 / 32 * 8 + bit % 8;
        *byte ^= (uint8_t)(1u << (bit % 8));
        nabi_panel_dot_isa(nabi_best_isa(), &p, &lp, 1, b);
        for (int r = 0; r < NABI_ROWS; r++)
            CHECK(b[0][r] - a[0][r] == (r == row ? (at & 1 ? 4 : 2) * q[col] : 0));
        *byte ^= (uint8_t)(1u << (bit % 8));
    }
}

static void test_differential(void) {
    nabi_verify_result v;
    CHECK(!nabi_verify(0x4e414249, 20000, &v));
    CHECK(v.panels == 20000 && v.max_abs_dot == NABI_ACC_MAX);
    printf("nabi: %llu dot products bit-exact against the scalar reference (%s%s)\n",
           (unsigned long long)v.dots, v.isa == NABI_ISA_AVX2 ? "scalar fallback + " : "",
           v.isa == NABI_ISA_AVX2 ? "avx2" : "scalar fallback only");
}

int main(void) {
    srand(1);
    test_layout();
    test_half();
    test_quantizer();
    test_activations();
    test_panel_runs();
    test_gemv();
    test_sensitivity();
    test_differential();
    puts("nabi: all unit tests passed");
    return 0;
}
