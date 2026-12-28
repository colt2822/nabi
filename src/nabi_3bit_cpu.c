/* 3.125-bit and 3.25-bit GEMV/GEMM for version 3 .nabi panels.
 *
 * AVX2 path: transpose eight rows and unpack unsigned codes in registers.
 * Each 32-input chunk is reused across the batch. Correct the integer dot
 * for the weight bias before applying the original scale and FMA order.
 * Groups walk output panels so a shard streams contiguous panel bytes.
 * Output panels are split over a pthread pool pinned with
 * sched_setaffinity; every thread writes its own rows, so the bits do not
 * depend on the thread count.
 *
 * The scalar path is the reference: it unpacks one weight at a time and
 * uses the same fmaf epilogue. -DNABI_NO_SIMD builds only that path. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "nabi_3bit_cpu.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(NABI_NO_SIMD)
#define NABI_X86 1
#include <immintrin.h>
#define AVX2_FN __attribute__((target("avx2,fma,f16c")))
#define AVX2_INLINE static inline __attribute__((always_inline, target("avx2,fma,f16c")))
#else
#define NABI_X86 0
#endif

int nabi3_panel_bytes(int scales) {
    return scales == 1 ? NABI_P3125_BYTES : scales == 2 ? NABI_P3250_BYTES : 0;
}

int nabi3_scales_of_bytes(int panel_bytes) {
    return panel_bytes == NABI_P3125_BYTES ? 1 : panel_bytes == NABI_P3250_BYTES ? 2 : 0;
}

int nabi3_have_avx2(void) {
#if NABI_X86
    return nabi_best_isa() == NABI_ISA_AVX2;
#else
    return 0;
#endif
}

/* ---- packing, as nabi3_get() in src/nabi_3bit_cuda.cu -------------------- */

static uint32_t load_u32(const void *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static uint16_t load_u16(const void *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

/* Word n of row r: code[n>>2][r&7][r>>3][n&3], stored little-endian. */
static uint32_t panel_word(const uint8_t *p, int r, int n) {
    const size_t at = 512 * (size_t)(n >> 2) + 64 * (size_t)(r & 7) + 16 * (size_t)(r >> 3) +
                      4 * (size_t)(n & 3);
    return load_u32(p + at);
}

int nabi3_level(const void *panel, int row, int col) {
    const uint8_t *p = panel;
    const int b = col & 7;
    const int n0 = (col / 32) * 3;
    const int i = 4 * (b & 1) + (b >> 1);
    const int shift = 8 * ((col >> 3) & 3);
    int code = 0;
    for (int bit = 0; bit < 3; bit++) {
        int n, at;
        if (i < 6) {
            n = n0 + i / 2;
            at = shift + ((i & 1) ? 4 : 7) - bit;
        } else {
            const int spare = 3 * (i - 6) + bit;
            n = n0 + spare / 2;
            at = shift + 1 - spare % 2;
        }
        code = 2 * code + (int)(panel_word(p, row, n) >> at & 1u);
    }
    return 2 * (code < 4 ? code : code - 8) + 1;
}

void nabi3_unpack(const void *panel, int scales, int8_t levels[NABI_ROWS][NABI_COLS],
                  uint16_t gamma[][NABI_ROWS]) {
    const uint8_t *p = panel;
    for (int r = 0; r < NABI_ROWS; r++)
        for (int c = 0; c < NABI_COLS; c++) levels[r][c] = (int8_t)nabi3_level(p, r, c);
    for (int h = 0; h < scales; h++)
        for (int r = 0; r < NABI_ROWS; r++)
            gamma[h][r] = load_u16(p + NABI3_CODE_BYTES + 2 * (h * NABI_ROWS + r));
}

float nabi3_quantize_activations(const float x[NABI_COLS], int8_t q[NABI_COLS]) {
    float max = 0;
    int finite = 1;
    for (unsigned i = 0; i < NABI_COLS; i++) {
        float a = fabsf(x[i]);
        finite &= a <= FLT_MAX;
        if (a > max) max = a;
    }
    float scale = max / (float)NABI3_QMAX;
    if (!finite || scale == 0) {
        memset(q, 0, NABI_COLS);
        return finite ? 1.0f : NAN;
    }
    for (unsigned i = 0; i < NABI_COLS; i++) {
        long v = lrintf(x[i] / scale);
        q[i] = (int8_t)(v > NABI3_QMAX ? NABI3_QMAX : v < -NABI3_QMAX ? -NABI3_QMAX : v);
    }
    return scale;
}

/* 32 levels of one row from three packed words. The three pairs of spare bits
 * become a fourth word, matching the CUDA decoder. A code in the top three
 * bits of a byte, with bit 4 set, is 16 times the level. */
static void levels32(const uint8_t *p, int r, int chunk, int8_t out[32]) {
    const uint32_t x = panel_word(p, r, 3 * chunk);
    const uint32_t y = panel_word(p, r, 3 * chunk + 1);
    const uint32_t z = panel_word(p, r, 3 * chunk + 2);
    uint32_t s = (x << 6 & 0xc0c0c0c0u) | (y << 4 & 0x3f3f3f3fu);
    s = (s & 0xf0f0f0f0u) | (z << 2 & 0x0f0f0f0fu);
    const uint32_t words[4] = {x, y, z, s};
    for (int b = 0; b < 32; b++) {
        const int bit = b & 7;
        const int i = 4 * (bit & 1) + (bit >> 1);
        const uint8_t byte = (uint8_t)(words[i >> 1] >> (8 * (b >> 3)));
        const int8_t packed = (i & 1) ? (int8_t)(((byte << 3) & 0xe0u) | 0x10u)
                                      : (int8_t)((byte & 0xe0u) | 0x10u);
        out[b] = (int8_t)(packed >> 4);
    }
}

static void decode_panel(const uint8_t *p, int8_t w[NABI_ROWS][NABI_COLS]) {
    for (int r = 0; r < NABI_ROWS; r++)
        for (int t = 0; t < 4; t++) levels32(p, r, t, w[r] + 32 * t);
}

/* ---- scalar reference --------------------------------------------------- */

static void gemm_panel_scalar(const uint8_t *p, int scales, const int8_t *q, const float *ax, int k,
                              float *y, size_t ystride) {
    int8_t w[NABI_ROWS][NABI_COLS];
    decode_panel(p, w);
    const int span = NABI_COLS / scales;
    for (int t = 0; t < k; t++)
        for (int r = 0; r < NABI_ROWS; r++)
            for (int h = 0; h < scales; h++) {
                int32_t dot = 0;
                const int8_t *wt = w[r] + h * span;
                const int8_t *qt = q + t * NABI_COLS + h * span;
                for (int i = 0; i < span; i++) dot += (int32_t)wt[i] * qt[i];
                const uint16_t gamma = load_u16(p + NABI3_CODE_BYTES + 2 * (h * NABI_ROWS + r));
                float *out = y + (size_t)t * ystride + r;
                *out = fmaf((float)dot, nabi_f16_to_f32(gamma) * ax[t], *out);
            }
}

/* ---- AVX2 kernel -------------------------------------------------------- */

#if NABI_X86
/* Transpose four consecutive words of eight rows. Each dword lane now
 * corresponds to one output, with the four octets of a chunk in its bytes. */
AVX2_INLINE void load_words8(const uint8_t *p, __m256i w[4]) {
    __m256i v[4];
    for (int i = 0; i < 4; i++) {
        const uint8_t *a = p + 64 * i;
        v[i] = _mm256_set_m128i(_mm_loadu_si128((const __m128i *)(a + 256)),
                                _mm_loadu_si128((const __m128i *)a));
    }
    const __m256i a = _mm256_unpacklo_epi32(v[0], v[1]);
    const __m256i b = _mm256_unpacklo_epi32(v[2], v[3]);
    const __m256i c = _mm256_unpackhi_epi32(v[0], v[1]);
    const __m256i d = _mm256_unpackhi_epi32(v[2], v[3]);
    w[0] = _mm256_unpacklo_epi64(a, b);
    w[1] = _mm256_unpackhi_epi64(a, b);
    w[2] = _mm256_unpacklo_epi64(c, d);
    w[3] = _mm256_unpackhi_epi64(c, d);
}

/* Flip the sign bits to map levels to unsigned (level + 7) / 2.
 * The bottom two bits of x,y,z concatenate to form the last two codes. */
AVX2_INLINE void unpack8(__m256i x, __m256i y, __m256i z, __m256i u[8]) {
    const __m256i mask = _mm256_set1_epi8(7);
    x = _mm256_xor_si256(x, _mm256_set1_epi8((char)0x92));
    y = _mm256_xor_si256(y, _mm256_set1_epi8((char)0x91));
    z = _mm256_xor_si256(z, _mm256_set1_epi8((char)0x90));
    u[0] = _mm256_and_si256(_mm256_srli_epi16(x, 5), mask);
    u[1] = _mm256_and_si256(_mm256_srli_epi16(x, 2), mask);
    u[2] = _mm256_and_si256(_mm256_srli_epi16(y, 5), mask);
    u[3] = _mm256_and_si256(_mm256_srli_epi16(y, 2), mask);
    u[4] = _mm256_and_si256(_mm256_srli_epi16(z, 5), mask);
    u[5] = _mm256_and_si256(_mm256_srli_epi16(z, 2), mask);
    u[6] = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(x, 1), _mm256_set1_epi8(6)),
                           _mm256_and_si256(_mm256_srli_epi16(y, 1), _mm256_set1_epi8(1)));
    u[7] = _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi16(y, 2), _mm256_set1_epi8(4)),
                           _mm256_and_si256(z, _mm256_set1_epi8(3)));
}

typedef struct {
    __m256i q[32];
    int bias[2];
} activation8;

/* Arrange q once per group, shared by all output panels in the shard.
 * Gather the same position from four octets, in the order used by unpack8. */
AVX2_FN static void prepare_q(activation8 *a, const int8_t *q, int scales) {
    const __m128i order = _mm_setr_epi8(0, 8, 2, 10, 4, 12, 6, 14, 1, 9, 3, 11, 5, 13, 7, 15);
    a->bias[0] = a->bias[1] = 0;
    for (int c = 0; c < 4; c++) {
        const __m128i x = _mm_loadu_si128((const __m128i *)(q + 32 * c));
        const __m128i y = _mm_loadu_si128((const __m128i *)(q + 32 * c + 16));
        const __m128i l = _mm_shuffle_epi8(x, order);
        const __m128i h = _mm_shuffle_epi8(y, order);
        const __m128i pairs[2] = {_mm_unpacklo_epi16(l, h), _mm_unpackhi_epi16(l, h)};
        for (int i = 0; i < 2; i++) {
            __m128i v = pairs[i];
            for (int j = 0; j < 4; j++) {
                a->q[8 * c + 4 * i + j] = _mm256_broadcastd_epi32(v);
                v = _mm_srli_si128(v, 4);
            }
        }
        /* level = 2 * u - 7, so subtract 7 * sum(q) once per scale. */
        const __m128i seven = _mm_set1_epi8(7);
        __m128i sum = _mm_add_epi16(_mm_maddubs_epi16(seven, x), _mm_maddubs_epi16(seven, y));
        sum = _mm_madd_epi16(sum, _mm_set1_epi16(1));
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
        a->bias[c * scales / 4] += _mm_cvtsi128_si32(sum);
    }
}

/* Each int16 lane covers at most 16 pairs: 32 * 7 * 127 < 32768.
 * maddwd doubles the unsigned dot and combines the two lanes per row. */
AVX2_INLINE __m256i dot32(const __m256i *u, const __m256i *q) {
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < 8; i++)
        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(u[i], q[i]));
    return sum;
}

AVX2_INLINE void panel8(const uint8_t *p, int scales, const activation8 *a, const float *ax,
                        int k, float *y, size_t stride) {
    for (int r = 0; r < NABI_ROWS; r += 8) {
        __m256i w[12], u[8], partial[NABI3_KMAX], lower[NABI3_KMAX];
        /* Each block of eight rows starts one 16-byte slot later. */
        for (int i = 0; i < 3; i++) load_words8(p + 512 * i + 2 * r, w + 4 * i);
        for (int h = 0; h < 2; h++) {
            const int i = 6 * h;
            unpack8(w[i], w[i + 1], w[i + 2], u);
            for (int t = 0; t < k; t++)
                partial[t] = dot32(u, a[t].q + 16 * h);
            unpack8(w[i + 3], w[i + 4], w[i + 5], u);
            const int scale_index = scales == 2 ? h : 0;
            const uint8_t *g = p + NABI3_CODE_BYTES + 2 * r + 64 * scale_index;
            const __m256 gamma = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)g));
            for (int t = 0; t < k; t++) {
                __m256i dot = _mm256_add_epi16(partial[t], dot32(u, a[t].q + 16 * h + 8));
                dot = _mm256_madd_epi16(dot, _mm256_set1_epi16(2));
                /* Combine halves only for a shared scale. Otherwise apply
                 * the two FMAs in the same order as the scalar reference. */
                if (scales == 1) {
                    if (!h) {
                        lower[t] = dot;
                        continue;
                    }
                    dot = _mm256_add_epi32(dot, lower[t]);
                }
                dot = _mm256_sub_epi32(dot, _mm256_set1_epi32(a[t].bias[scale_index]));
                float *out = y + (size_t)t * stride + r;
                const __m256 scale = _mm256_mul_ps(gamma, _mm256_set1_ps(ax[t]));
                _mm256_storeu_ps(out, _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), scale,
                                                       _mm256_loadu_ps(out)));
            }
        }
    }
}

AVX2_FN static void gemm_panel_avx2(const uint8_t *p, int scales, const activation8 *a,
                                    const float *ax, int k, float *y, size_t stride) {
    /* Specialize decode so the compiler can eliminate the batch scratch. */
    if (k == 1) panel8(p, scales, a, ax, 1, y, stride);
    else panel8(p, scales, a, ax, k, y, stride);
}
#endif

/* ---- shards and the pthread pool ---------------------------------------- */

typedef struct {
    const uint8_t *panels;
    int scales, k, avx2, panel_bytes;
    size_t rows, outs, groups;
    const int8_t *q; /* [k][groups * 128] */
    const float *ax; /* [k][groups] */
    float *y;        /* [k][rows] */
} gemm_job;

static void pin_cpu(int id) {
    /* Worker IDs are bounded by online_cpus() at pool creation. */
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(id, &set);
    sched_setaffinity(0, sizeof set, &set);
}

/* Groups outer, output panels inner: a shard streams contiguous panel bytes
 * and keeps the k activations of one 128-input group in L1. y is written in
 * place, so a k-token prefill does not bounce 32-row tiles through a copy. */
static void run_shard(const gemm_job *j, size_t first, size_t last) {
    const size_t pb = (size_t)j->panel_bytes;
    const size_t cols = j->groups * NABI_COLS;
    const size_t shard_bytes = (last - first) * NABI_ROWS * sizeof(*j->y);
    for (int t = 0; t < j->k; t++)
        memset(j->y + (size_t)t * j->rows + first * NABI_ROWS, 0, shard_bytes);
    for (size_t g = 0; g < j->groups; g++) {
        _Alignas(32) int8_t tile[NABI3_KMAX][NABI_COLS];
#if NABI_X86
        activation8 a[NABI3_KMAX];
#endif
        float axk[NABI3_KMAX];
        for (int t = 0; t < j->k; t++) {
            const int8_t *q = j->q + (size_t)t * cols + g * NABI_COLS;
#if NABI_X86
            if (j->avx2) prepare_q(a + t, q, j->scales);
            else
#endif
                memcpy(tile[t], q, NABI_COLS);
            axk[t] = j->ax[(size_t)t * j->groups + g];
        }
        if (g + 1 < j->groups)
            __builtin_prefetch(j->panels + ((g + 1) * j->outs + first) * pb, 0, 3);
        for (size_t o = first; o < last; o++) {
            const uint8_t *p = j->panels + (g * j->outs + o) * pb;
            if (o + 1 < last) __builtin_prefetch(j->panels + (g * j->outs + o + 1) * pb, 0, 3);
            float *yo = j->y + o * NABI_ROWS;
#if NABI_X86
            if (j->avx2) gemm_panel_avx2(p, j->scales, a, axk, j->k, yo, j->rows);
            else
#endif
                gemm_panel_scalar(p, j->scales, &tile[0][0], axk, j->k, yo, j->rows);
        }
    }
}

enum { POOL_MAX = 256 };

static struct {
    pthread_mutex_t mu;
    pthread_cond_t work, done;
    pthread_t th[POOL_MAX];
    int n, started, stop, left, generation, shards;
    gemm_job job;
} pool = {.mu = PTHREAD_MUTEX_INITIALIZER,
          .work = PTHREAD_COND_INITIALIZER,
          .done = PTHREAD_COND_INITIALIZER};

static void shard_bounds(size_t outs, int shards, int id, size_t *first, size_t *last) {
    *first = outs * (size_t)id / (size_t)shards;
    *last = outs * (size_t)(id + 1) / (size_t)shards;
}

static void *worker(void *arg) {
    const int id = (int)(intptr_t)arg;
    int seen = 0;
    pin_cpu(id);
    for (;;) {
        pthread_mutex_lock(&pool.mu);
        while (!pool.stop && pool.generation == seen) pthread_cond_wait(&pool.work, &pool.mu);
        if (pool.stop) {
            pthread_mutex_unlock(&pool.mu);
            return NULL;
        }
        seen = pool.generation;
        const gemm_job job = pool.job;
        const int shards = pool.shards;
        pthread_mutex_unlock(&pool.mu);

        /* Workers past the requested count sit this job out. Bits stay
         * independent of the count: each output panel still has one owner. */
        if (id < shards) {
            size_t first, last;
            shard_bounds(job.outs, shards, id, &first, &last);
            run_shard(&job, first, last);

            pthread_mutex_lock(&pool.mu);
            if (--pool.left == 0) pthread_cond_signal(&pool.done);
            pthread_mutex_unlock(&pool.mu);
        }
    }
}

static int online_cpus(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    if (n > POOL_MAX) n = POOL_MAX;
    return (int)n;
}

static pthread_mutex_t pool_start = PTHREAD_MUTEX_INITIALIZER;

static void pool_ensure(int target) {
    pthread_mutex_lock(&pool_start);
    if (!pool.started) {
        /* Only count live workers, with contiguous IDs for shard_bounds. */
        for (int i = 0; i < target; i++) {
            if (pthread_create(&pool.th[i], NULL, worker, (void *)(intptr_t)i)) break;
            pool.n++;
        }
        pool.started = 1;
    }
    pthread_mutex_unlock(&pool_start);
}

static int gemm_q_run(nabi_isa isa, const void *panels, int scales, size_t rows, size_t cols,
                      const int8_t *q, const float *ax, int k, float *y, int threads) {
    if (!panels || !q || !ax || !y || (scales != 1 && scales != 2) || k < 1 || k > NABI3_KMAX ||
        rows % NABI_ROWS || cols % NABI_COLS || !rows || !cols)
        return -1;
    gemm_job job = {.panels = panels,
                    .scales = scales,
                    .k = k,
                    .panel_bytes = nabi3_panel_bytes(scales),
                    .rows = rows,
                    .outs = rows / NABI_ROWS,
                    .groups = cols / NABI_COLS,
                    .q = q,
                    .ax = ax,
                    .y = y};
#if NABI_X86
    job.avx2 = isa == NABI_ISA_AVX2 && nabi3_have_avx2();
#else
    (void)isa;
    job.avx2 = 0;
#endif
    if (threads > 0) pin_cpu(0);
    const int cpus = (threads == 1 || job.outs == 1) ? 1 : online_cpus();
    if (threads <= 0 || threads > cpus) threads = cpus;
    if ((size_t)threads > job.outs) threads = (int)job.outs;
    if (threads > 1) {
        pool_ensure(cpus);
        if (threads > pool.n) threads = pool.n;
    }
    if (threads <= 1) {
        run_shard(&job, 0, job.outs);
        return 0;
    }
    /* One caller at a time: the runner projects on a single thread, and the
     * pool itself does the sharding. */
    pthread_mutex_lock(&pool.mu);
    pool.job = job;
    pool.shards = threads;
    pool.left = threads;
    pool.generation++;
    pthread_cond_broadcast(&pool.work);
    while (pool.left) pthread_cond_wait(&pool.done, &pool.mu);
    pthread_mutex_unlock(&pool.mu);
    return 0;
}

static int quantize_x(const float *x, size_t cols, int k, int8_t *q, float *ax) {
    const size_t groups = cols / NABI_COLS;
    for (int t = 0; t < k; t++)
        for (size_t g = 0; g < groups; g++)
            ax[(size_t)t * groups + g] = nabi3_quantize_activations(
                x + (size_t)t * cols + g * NABI_COLS, q + (size_t)t * cols + g * NABI_COLS);
    return 0;
}

int nabi3_gemm_q_ref(const void *panels, int scales, size_t rows, size_t cols, const int8_t *q,
                     const float *ax, int k, float *y) {
    return gemm_q_run(NABI_ISA_SCALAR, panels, scales, rows, cols, q, ax, k, y, 1);
}

int nabi3_gemm_q(nabi_isa isa, const void *panels, int scales, size_t rows, size_t cols,
                 const int8_t *q, const float *ax, int k, float *y, int threads) {
    return gemm_q_run(isa, panels, scales, rows, cols, q, ax, k, y, threads);
}

int nabi3_gemm_ref(const void *panels, int scales, size_t rows, size_t cols, const float *x, int k,
                   float *y) {
    if (k < 1 || k > NABI3_KMAX || cols % NABI_COLS || !x) return -1;
    int8_t *q = malloc((size_t)k * cols);
    float *ax = malloc((size_t)k * (cols / NABI_COLS) * sizeof(float));
    if (!q || !ax) {
        free(q);
        free(ax);
        return -1;
    }
    quantize_x(x, cols, k, q, ax);
    const int rc = nabi3_gemm_q_ref(panels, scales, rows, cols, q, ax, k, y);
    free(q);
    free(ax);
    return rc;
}

int nabi3_gemm_isa(nabi_isa isa, const void *panels, int scales, size_t rows, size_t cols,
                   const float *x, int k, float *y, int threads) {
    if (k < 1 || k > NABI3_KMAX || cols % NABI_COLS || !x) return -1;
    int8_t *q = malloc((size_t)k * cols);
    float *ax = malloc((size_t)k * (cols / NABI_COLS) * sizeof(float));
    if (!q || !ax) {
        free(q);
        free(ax);
        return -1;
    }
    quantize_x(x, cols, k, q, ax);
    const int rc = nabi3_gemm_q(isa, panels, scales, rows, cols, q, ax, k, y, threads);
    free(q);
    free(ax);
    return rc;
}

int nabi3_gemm(const void *panels, int scales, size_t rows, size_t cols, const float *x, int k,
               float *y, int threads) {
    return nabi3_gemm_isa(nabi_best_isa(), panels, scales, rows, cols, x, k, y, threads);
}

int nabi3_gemv(const void *panels, int scales, size_t rows, size_t cols, const float *x, float *y,
               int threads) {
    return nabi3_gemm(panels, scales, rows, cols, x, 1, y, threads);
}
