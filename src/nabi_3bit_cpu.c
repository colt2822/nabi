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

/* Work of `items` independent pieces: run(ctx, first, last) does the pieces first .. last - 1. */
typedef void (*pool_fn)(const void *ctx, size_t first, size_t last);
typedef struct {
    pool_fn run;
    const void *ctx;
    size_t items;
} pool_job;

static struct {
    pthread_mutex_t mu;
    pthread_cond_t work, done;
    pthread_t th[POOL_MAX];
    int n, started, stop, left, generation, shards;
    pool_job job;
} pool = {.mu = PTHREAD_MUTEX_INITIALIZER,
          .work = PTHREAD_COND_INITIALIZER,
          .done = PTHREAD_COND_INITIALIZER};

static void shard_bounds(size_t items, int shards, int id, size_t *first, size_t *last) {
    *first = items * (size_t)id / (size_t)shards;
    *last = items * (size_t)(id + 1) / (size_t)shards;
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
        const pool_job job = pool.job;
        const int shards = pool.shards;
        pthread_mutex_unlock(&pool.mu);

        /* Workers past the requested count sit this job out. Bits stay
         * independent of the count: each piece still has one owner. */
        if (id < shards) {
            size_t first, last;
            shard_bounds(job.items, shards, id, &first, &last);
            job.run(job.ctx, first, last);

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

/* threads as in nabi3_gemm(). Returns when every piece is done. */
static void pool_run(pool_fn run, const void *ctx, size_t items, int threads) {
    if (threads > 0) pin_cpu(0);
    const int cpus = (threads == 1 || items == 1) ? 1 : online_cpus();
    if (threads <= 0 || threads > cpus) threads = cpus;
    if ((size_t)threads > items) threads = (int)items;
    if (threads > 1) {
        pool_ensure(cpus);
        if (threads > pool.n) threads = pool.n;
    }
    if (threads <= 1) {
        run(ctx, 0, items);
        return;
    }
    /* One caller at a time: the runner projects on a single thread, and the
     * pool itself does the sharding. */
    pthread_mutex_lock(&pool.mu);
    pool.job = (pool_job){run, ctx, items};
    pool.shards = threads;
    pool.left = threads;
    pool.generation++;
    pthread_cond_broadcast(&pool.work);
    while (pool.left) pthread_cond_wait(&pool.done, &pool.mu);
    pthread_mutex_unlock(&pool.mu);
}

static void run_gemm(const void *ctx, size_t first, size_t last) { run_shard(ctx, first, last); }

static int use_avx2(nabi_isa isa) {
#if NABI_X86
    return isa == NABI_ISA_AVX2 && nabi3_have_avx2();
#else
    (void)isa;
    return 0;
#endif
}

static int gemm_q_run(nabi_isa isa, const void *panels, int scales, size_t rows, size_t cols,
                      const int8_t *q, const float *ax, int k, float *y, int threads) {
    if (!panels || !q || !ax || !y || (scales != 1 && scales != 2) || k < 1 || k > NABI3_KMAX ||
        rows % NABI_ROWS || cols % NABI_COLS || !rows || !cols)
        return -1;
    const gemm_job job = {.panels = panels,
                          .scales = scales,
                          .k = k,
                          .avx2 = use_avx2(isa),
                          .panel_bytes = nabi3_panel_bytes(scales),
                          .rows = rows,
                          .outs = rows / NABI_ROWS,
                          .groups = cols / NABI_COLS,
                          .q = q,
                          .ax = ax,
                          .y = y};
    pool_run(run_gemm, &job, job.outs, threads);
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

/* ---- mixture of experts --------------------------------------------------- */

enum { MOE_LANES = 32, MOE_PAIRS = NABI3_KMAX * NABI_MOE_TOP_K_MAX };

static float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Router row . x. The order of the sums is fixed, 32 lanes and then halves, so that both versions give the
 * same bits: a last bit can decide which of two close experts is chosen. */
static float router_dot_scalar(const uint16_t *w, const float *x, size_t n) {
    float s[MOE_LANES] = {0};
    for (size_t i = 0; i < n; i += MOE_LANES)
        for (size_t l = 0; l < MOE_LANES; l++) s[l] = fmaf(bf16_to_f32(w[i + l]), x[i + l], s[l]);
    for (size_t half = MOE_LANES / 2; half; half /= 2)
        for (size_t l = 0; l < half; l++) s[l] += s[l + half];
    return s[0];
}

#if NABI_X86
AVX2_FN static float router_dot_avx2(const uint16_t *w, const float *x, size_t n) {
    __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (size_t i = 0; i < n; i += MOE_LANES)
        for (size_t v = 0; v < 4; v++) {
            const __m128i h = _mm_loadu_si128((const __m128i *)(const void *)(w + i + 8 * v));
            const __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            s[v] = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + i + 8 * v), s[v]);
        }
    const __m256 t = _mm256_add_ps(_mm256_add_ps(s[0], s[2]), _mm256_add_ps(s[1], s[3]));
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
    q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    return _mm_cvtss_f32(_mm_add_ss(q, _mm_movehdup_ps(q)));
}
#endif

static int moe_valid(const nabi3_moe *m, int k) {
    return m && k >= 1 && k <= NABI3_KMAX && m->hidden && m->inter && m->hidden % NABI_COLS == 0 &&
           m->inter % NABI_COLS == 0 && m->hidden <= 1u << 24 && m->inter <= 1u << 24 && m->experts &&
           m->experts <= NABI_MOE_EXPERTS_MAX && m->top_k && m->top_k <= NABI_MOE_TOP_K_MAX &&
           m->top_k <= m->experts && (m->scales == 1 || m->scales == 2);
}

typedef struct {
    const nabi3_moe *m;
    const float *x;
    float *logits;
    int k, avx2;
} router_job;

static void run_router(const void *ctx, size_t first, size_t last) {
    const router_job *j = ctx;
    const size_t H = j->m->hidden;
    for (size_t e = first; e < last; e++)
        for (int t = 0; t < j->k; t++) {
            const uint16_t *w = j->m->router + e * H;
            const float *x = j->x + (size_t)t * H;
            float *to = j->logits + (size_t)t * j->m->experts + e;
#if NABI_X86
            if (j->avx2) *to = router_dot_avx2(w, x, H);
            else
#endif
                *to = router_dot_scalar(w, x, H);
        }
}

static void choose_experts(const float *logits, uint32_t experts, uint32_t top_k, nabi3_route *r) {
    float best[NABI_MOE_TOP_K_MAX];
    uint32_t n = 0;
    int finite = 1;
    memset(r, 0, sizeof *r);
    for (uint32_t e = 0; e < experts; e++) {
        const float v = logits[e];
        finite &= isfinite(v) != 0;
        if (n == top_k && !(v > best[n - 1])) continue; /* an equal one with a lower id stays */
        uint32_t at = n < top_k ? n++ : n - 1;
        for (; at && v > best[at - 1]; at--) best[at] = best[at - 1], r->id[at] = r->id[at - 1];
        best[at] = v, r->id[at] = e;
    }
    float total = 0;
    for (uint32_t s = 0; finite && s < top_k; s++) total += r->weight[s] = expf(best[s] - best[0]);
    for (uint32_t s = 0; s < top_k; s++) {
        if (!finite) r->id[s] = s;
        r->weight[s] = finite ? r->weight[s] / total : NAN;
    }
}

int nabi3_moe_route(nabi_isa isa, const nabi3_moe *m, const float *x, int k, float *logits, nabi3_route *routes,
                    int threads) {
    if (!moe_valid(m, k) || !m->router || !x || !logits || !routes) return -1;
    const router_job job = {m, x, logits, k, use_avx2(isa)};
    pool_run(run_router, &job, m->experts, threads);
    for (int t = 0; t < k; t++) choose_experts(logits + (size_t)t * m->experts, m->experts, m->top_k, &routes[t]);
    return 0;
}

/* Orthonormal Walsh-Hadamard transform in Sylvester order, as in nabi_run.c. */
static void hadamard128(float z[NABI_COLS]) {
    for (size_t half = 1; half < NABI_COLS; half *= 2)
        for (size_t i = 0; i < NABI_COLS; i += 2 * half) {
            float *restrict lo = z + i, *restrict hi = z + i + half;
            for (size_t j = 0; j < half; j++) {
                const float a = lo[j], b = hi[j];
                lo[j] = a + b;
                hi[j] = a - b;
            }
        }
    for (size_t i = 0; i < NABI_COLS; i++) z[i] *= 0.088388347648318440550f; /* 1 / sqrt(128) */
}

static void encode(const float *x, size_t cols, int hadamard, float weight, int8_t *q, float *ax) {
    for (size_t g = 0; g < cols / NABI_COLS; g++) {
        float z[NABI_COLS];
        memcpy(z, x + g * NABI_COLS, sizeof z);
        if (hadamard) hadamard128(z);
        ax[g] = nabi3_quantize_activations(z, q + g * NABI_COLS) * weight;
    }
}

/* A pair is one expert of one token. Pairs are sorted by expert, so that the tokens of an expert are
 * neighbours and make one product. */
typedef struct {
    uint32_t expert;
    uint16_t token, slot;
} moe_pair;

typedef struct {
    const nabi3_moe *m;
    int k;
    nabi3_route *routes;
    float *logits;    /* [k][experts] */
    int8_t *code;     /* [k][hidden]: the input */
    float *ax;        /* [k][hidden / 128] */
    int8_t *in_code;  /* [pairs][hidden], [pairs][inter] below: inputs of the products */
    float *in_ax;
    float *gate_up;   /* [pairs][2 * inter] */
    int8_t *mid_code;
    float *mid_ax;
    float *out;       /* [pairs][hidden] */
    moe_pair pair[MOE_PAIRS];
    size_t pairs;
    gemm_job job[MOE_PAIRS]; /* one per expert that was chosen */
    size_t jobs;
} moe_state;

static size_t moe_place(moe_state *s, uint8_t *base) {
    const size_t k = (size_t)s->k, pairs = k * s->m->top_k, H = s->m->hidden, I = s->m->inter, f = sizeof(float);
    size_t used = 0;
#define TAKE(p, bytes) (s->p = base ? (void *)(base + used) : NULL, used += ((bytes) + 63) & ~(size_t)63)
    TAKE(routes, k * sizeof *s->routes); /* first, see the header */
    TAKE(logits, k * s->m->experts * f);
    TAKE(code, k * H);
    TAKE(ax, k * (H / NABI_COLS) * f);
    TAKE(in_code, pairs * H);
    TAKE(in_ax, pairs * (H / NABI_COLS) * f);
    TAKE(gate_up, pairs * 2 * I * f);
    TAKE(mid_code, pairs * I);
    TAKE(mid_ax, pairs * (I / NABI_COLS) * f);
    TAKE(out, pairs * H * f);
#undef TAKE
    return used;
}

size_t nabi3_moe_scratch(const nabi3_moe *m, int k) {
    if (!moe_valid(m, k)) return 0;
    moe_state s = {.m = m, .k = k};
    return moe_place(&s, NULL);
}

/* The output panels of all jobs, one after another. All jobs have the same number of them. */
static void run_experts(const void *ctx, size_t first, size_t last) {
    const moe_state *s = ctx;
    const size_t outs = s->job[0].outs;
    while (first < last) {
        const size_t i = first / outs, end = (i + 1) * outs < last ? (i + 1) * outs : last;
        run_shard(&s->job[i], first - i * outs, end - i * outs);
        first = end;
    }
}

static void run_middle(const void *ctx, size_t first, size_t last) {
    const moe_state *s = ctx;
    const size_t I = s->m->inter;
    for (size_t p = first; p < last; p++) {
        const float *g = s->gate_up + p * 2 * I;
        float *u = s->gate_up + p * 2 * I + I;
        for (size_t i = 0; i < I; i++) u[i] *= g[i] / (1.0f + expf(-g[i]));
        encode(u, I, s->m->hadamard, s->routes[s->pair[p].token].weight[s->pair[p].slot], s->mid_code + p * I,
               s->mid_ax + p * (I / NABI_COLS));
    }
}

/* One product per chosen expert; pair p has its input and output at place p. */
static void experts_product(moe_state *s, int avx2, const uint8_t *bank, size_t rows, size_t cols, const int8_t *q,
                            const float *ax, float *y, int threads) {
    const int bytes = nabi3_panel_bytes(s->m->scales);
    const size_t stride = rows / NABI_ROWS * (cols / NABI_COLS) * (size_t)bytes;
    s->jobs = 0;
    for (size_t p = 0, n; p < s->pairs; p += n) {
        for (n = 1; p + n < s->pairs && s->pair[p + n].expert == s->pair[p].expert;) n++;
        s->job[s->jobs++] = (gemm_job){.panels = bank + s->pair[p].expert * stride,
                                       .scales = s->m->scales,
                                       .k = (int)n, /* <= k: a token chooses an expert once */
                                       .avx2 = avx2,
                                       .panel_bytes = bytes,
                                       .rows = rows,
                                       .outs = rows / NABI_ROWS,
                                       .groups = cols / NABI_COLS,
                                       .q = q + p * cols,
                                       .ax = ax + p * (cols / NABI_COLS),
                                       .y = y + p * rows};
    }
    pool_run(run_experts, s, s->jobs * (rows / NABI_ROWS), threads);
}

int nabi3_moe_ffn(nabi_isa isa, const nabi3_moe *m, const float *x, int k, float *y, void *scratch, int8_t *trace,
                  int threads) {
    if (!moe_valid(m, k) || !m->gate_up || !m->down || !x || !y || !scratch) return -1;
    moe_state s;
    s.m = m, s.k = k, s.pairs = 0, s.jobs = 0;
    moe_place(&s, scratch);
    if (nabi3_moe_route(isa, m, x, k, s.logits, s.routes, threads)) return -1;

    const size_t H = m->hidden, I = m->inter, groups = H / NABI_COLS;
    size_t place[NABI3_KMAX][NABI_MOE_TOP_K_MAX];
    for (int t = 0; t < k; t++) {
        encode(x + (size_t)t * H, H, m->hadamard, 1.0f, s.code + (size_t)t * H, s.ax + (size_t)t * groups);
        for (uint32_t i = 0; i < m->top_k; i++) { /* insertion sort by expert; stable, so by token too */
            const moe_pair new = {s.routes[t].id[i], (uint16_t)t, (uint16_t)i};
            size_t at = s.pairs++;
            for (; at && s.pair[at - 1].expert > new.expert; at--) s.pair[at] = s.pair[at - 1];
            s.pair[at] = new;
        }
    }
    for (size_t p = 0; p < s.pairs; p++) {
        const size_t t = s.pair[p].token;
        place[t][s.pair[p].slot] = p;
        memcpy(s.in_code + p * H, s.code + t * H, H);
        memcpy(s.in_ax + p * groups, s.ax + t * groups, groups * sizeof(float));
    }

    const int avx2 = use_avx2(isa);
    experts_product(&s, avx2, m->gate_up, 2 * I, H, s.in_code, s.in_ax, s.gate_up, threads);
    pool_run(run_middle, &s, s.pairs, threads);
    experts_product(&s, avx2, m->down, H, I, s.mid_code, s.mid_ax, s.out, threads);

    for (int t = 0; t < k; t++) {
        float *to = y + (size_t)t * H;
        memcpy(to, s.out + place[t][0] * H, H * sizeof(float));
        for (uint32_t i = 1; i < m->top_k; i++) {
            const float *from = s.out + place[t][i] * H;
            for (size_t c = 0; c < H; c++) to[c] += from[c];
        }
        if (!trace) continue;
        memcpy(trace + (size_t)t * H, s.code + (size_t)t * H, H);
        for (uint32_t i = 0; i < m->top_k; i++)
            memcpy(trace + (size_t)k * H + ((size_t)t * m->top_k + i) * I, s.mid_code + place[t][i] * I, I);
    }
    return 0;
}
