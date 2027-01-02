/* Streaming Qwen3 decode with a paged KV cache. See include/nabi_run.h.
 *
 * Work is split over OpenMP threads by output rows or by attention heads. No sum crosses a
 * thread boundary, so the result does not depend on the thread count. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE /* CPU_SET, sched_setaffinity */
#endif
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "nabi_run.h"
#include "nabi_kv_vault.h"
#include "nabi_kv_quant.h"
#include "nabi_tiered.h"
#include "nabi_3bit_cpu.h"
#include "nabi_ngram.h"
#include "nabi_rope.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#define PRAGMA(x) _Pragma(#x)
#define PARALLEL_FOR(n) PRAGMA(omp parallel for schedule(static) num_threads(n))
#define PARALLEL_FOR_OR(n, flag) PRAGMA(omp parallel for schedule(static) num_threads(n) reduction(|:flag))
#define PARALLEL_UNEVEN(n) PRAGMA(omp parallel for schedule(dynamic) num_threads(n))
#else
#define PARALLEL_FOR(n) (void)(n);
#define PARALLEL_FOR_OR(n, flag) (void)(n);
#define PARALLEL_UNEVEN(n) (void)(n);
#endif

#if defined(__x86_64__) && defined(__GNUC__) && !defined(NABI_NO_SIMD)
#define NABI_X86 1
#include <immintrin.h>
#define AVX2_FN __attribute__((target("avx2,fma,f16c")))
#else
#define NABI_X86 0
#endif

enum { PAGE = NABI_KV_PAGE_TOKENS, BLOCK = 32, MAX_PARTS = 3, PRO = NABI_KVQ_MEAN_TOKENS };
_Static_assert(PRO > 0 && (int)PRO <= PAGE, "PRO-KV rewrites its window in the first page");

static void set_error(char *err, size_t len, const char *fmt, ...) {
    if (!err || !len) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, len, fmt, ap);
    va_end(ap);
}

/* ---- vector helpers -------------------------------------------------------- */

typedef struct {
    float (*dot)(const float *, const float *, size_t);
    void (*axpy)(float, const float *, float *, size_t);
    float (*dot16)(const float *, const uint16_t *, size_t);
    void (*axpy16)(float, const uint16_t *, float *, size_t);
    void (*store16)(const float *, uint16_t *, size_t);
    float (*dot_q8)(const float *, const uint8_t *, size_t);
} vector_ops;

static uint16_t load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static float dot_scalar(const float *a, const float *b, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static void axpy_scalar(float s, const float *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] += s * x[i];
}

static float dot16_scalar(const float *a, const uint16_t *b, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; i++) sum += a[i] * nabi_f16_to_f32(b[i]);
    return sum;
}

static void axpy16_scalar(float s, const uint16_t *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] += s * nabi_f16_to_f32(x[i]);
}

static void store16_scalar(const float *x, uint16_t *y, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] = nabi_f32_to_f16(x[i]);
}

/* x . one row of Q8_0 blocks */
static float dot_q8_scalar(const float *x, const uint8_t *row, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; i += BLOCK, row += 34) {
        float part = 0;
        for (size_t j = 0; j < BLOCK; j++) part += x[i + j] * (float)(int8_t)row[2 + j];
        sum += part * nabi_f16_to_f32(load_u16(row));
    }
    return sum;
}

static const vector_ops scalar_ops = {dot_scalar,    axpy_scalar,    dot16_scalar,
                                      axpy16_scalar, store16_scalar, dot_q8_scalar};

#if NABI_X86
AVX2_FN static float sum8(__m256 s) {
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    return _mm_cvtss_f32(_mm_add_ss(q, _mm_movehdup_ps(q)));
}

/* The operation order of dot and axpy is that of nabi_block_runner.c. */
AVX2_FN static float dot_avx2(const float *a, const float *b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    float sum = sum8(_mm256_add_ps(s0, s1));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

AVX2_FN static void axpy_avx2(float s, const float *x, float *y, size_t n) {
    const __m256 v = _mm256_set1_ps(s);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(v, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] += s * x[i];
}

AVX2_FN static __m256 load16(const uint16_t *p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)p));
}

AVX2_FN static float dot16_avx2(const float *a, const uint16_t *b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), load16(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), load16(b + i + 8), s1);
    }
    return sum8(_mm256_add_ps(s0, s1)) + dot16_scalar(a + i, b + i, n - i);
}

AVX2_FN static void axpy16_avx2(float s, const uint16_t *x, float *y, size_t n) {
    const __m256 v = _mm256_set1_ps(s);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(v, load16(x + i), _mm256_loadu_ps(y + i)));
    axpy16_scalar(s, x + i, y + i, n - i);
}

AVX2_FN static void store16_avx2(const float *x, uint16_t *y, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i *)(void *)(y + i),
                         _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
    store16_scalar(x + i, y + i, n - i);
}

AVX2_FN static float dot_q8_avx2(const float *x, const uint8_t *row, size_t n) {
    __m256 sum = _mm256_setzero_ps();
    for (size_t i = 0; i < n; i += BLOCK, row += 34) {
        __m256 part = _mm256_setzero_ps();
        for (size_t j = 0; j < BLOCK; j += 8) {
            __m128i c = _mm_loadl_epi64((const __m128i *)(const void *)(row + 2 + j));
            part = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + j),
                                   _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)), part);
        }
        sum = _mm256_fmadd_ps(part, _mm256_set1_ps(_cvtsh_ss(load_u16(row))), sum);
    }
    return sum8(sum);
}

static const vector_ops avx2_ops = {dot_avx2,    axpy_avx2,    dot16_avx2,
                                    axpy16_avx2, store16_avx2, dot_q8_avx2};
#endif

/* ---- embedding and head tables ----------------------------------------------- */

/* Bytes of one row, or 0 if the dtype cannot store it. */
static uint64_t row_bytes(uint32_t dtype, uint64_t cols) {
    switch (dtype) {
    case NABI_DTYPE_F32: return cols * 4;
    case NABI_DTYPE_F16:
    case NABI_DTYPE_BF16: return cols * 2;
    case NABI_DTYPE_Q4_0: return cols % BLOCK ? 0 : cols / BLOCK * 18;
    case NABI_DTYPE_Q8_0: return cols % BLOCK ? 0 : cols / BLOCK * 34;
    default: return 0;
    }
}

static void decode_row(uint32_t dtype, const uint8_t *p, size_t cols, float *y) {
    switch (dtype) {
    case NABI_DTYPE_F32: memcpy(y, p, cols * 4); return;
    case NABI_DTYPE_F16:
        for (size_t i = 0; i < cols; i++) y[i] = nabi_f16_to_f32(load_u16(p + 2 * i));
        return;
    case NABI_DTYPE_BF16:
        for (size_t i = 0; i < cols; i++) {
            uint32_t u = (uint32_t)load_u16(p + 2 * i) << 16;
            memcpy(y + i, &u, 4);
        }
        return;
    case NABI_DTYPE_Q4_0:
        for (size_t i = 0; i < cols; i += BLOCK, p += 18) {
            float d = nabi_f16_to_f32(load_u16(p));
            for (size_t j = 0; j < 16; j++) {
                y[i + j] = (float)((p[2 + j] & 15) - 8) * d;
                y[i + j + 16] = (float)((p[2 + j] >> 4) - 8) * d;
            }
        }
        return;
    case NABI_DTYPE_Q8_0:
        for (size_t i = 0; i < cols; i += BLOCK, p += 34) {
            float d = nabi_f16_to_f32(load_u16(p));
            for (size_t j = 0; j < BLOCK; j++) y[i + j] = (float)(int8_t)p[2 + j] * d;
        }
    }
}

typedef struct {
    const uint8_t *data;
    uint32_t dtype;
    uint64_t row; /* bytes */
    void *map;    /* NULL if it lives in the .nabi file */
    size_t map_len;
} table;

/* ---- engine state -------------------------------------------------------------- */

enum { Q, K, V, O, GATE, UP, DOWN, N_PROJ };
enum { NORM_IN, NORM_POST, NORM_Q, NORM_K, N_NORM };

typedef struct {
    const void *p[N_PROJ];
    const float *norm[N_NORM]; /* NORM_Q and NORM_K are NULL without QK norms */
    nabi3_moe moe;             /* experts != 0: instead of GATE, UP and DOWN, which are NULL */
} layer;

typedef struct {
    int32_t frame; /* -1: not resident */
    uint8_t *host;
} page_slot;

struct nabi_run {
    nabi_file *file;
    table embed, head;
    nabi_run_shape s;
    nabi_run_memory mem;
    nabi_run_stats stats;
    char err[256];
    int failed;

    size_t hidden, inter, heads, kv_heads, dim, att, kv, max_seq, max_pages, kv_row;
    float eps;
    int hadamard, threads, host_tier, three, scales, pro;
    unsigned sketch_layer;
    nabi_isa isa;
    const vector_ops *ops;
    nabi_kv_hook hook;
    void *user;
    void *backend_lib;
    nabi_run_backend backend;

    size_t pos, pages, resident, tokens; /* tokens = positions attention can see */
    uint8_t *frames;                     /* [kv_frames][kv_page] */
    char *model_path;
    uint32_t *history;                   /* token id at each decoded position */
    uint8_t digest[32];
    int digest_ready;

    void *arena; /* everything below */
    layer *layers;
    const float *final_norm;
    page_slot *slot;
    nabi_kv_page *info;
    int32_t *free_frame;     /* stack of kv_frames - resident entries */
    uint32_t *visible;       /* resident pages in position order */
    float *score, *page_sum; /* [heads][kv_tokens], [heads][kv_frames] */
    nabi_lut *lut;
    int8_t *codes;
    float *ax, *inv_freq, *cos, *sin, *x, *h, *n, *qv, *kvec, *vvec, *out, *g, *u;
    float mscale, grow;         /* factors of cos and sin, and of the queries at this position */
    float *key_sum, *query_sum; /* [kv] for the sketches */
    /* PRO-KV. While pos < PRO rows are not centered; the token that fills the window fits the
     * mean of each layer and stores the window again. Going back below PRO undoes that, so
     * the cache depends only on the tokens in it, not on batches, drafts or rewinds. */
    float *key_mean;  /* [layers][kv], zeros while pos < PRO */
    uint16_t *calib;  /* [PRO][layers][kv]: keys before RoPE */
    float *turn;      /* [max_seq][dim]: cos, sin of each position */
    float *probe;     /* [heads][dim] */
    struct candidate { float logit; uint32_t id; } *cand;
    float *logits;
    /* Version 3 prefill batch, k <= NABI3_KMAX. */
    int pk;
    void *prefill;
    float *bx, *bh, *bn, *bqv, *bkv, *bvv, *bout, *bg, *bu, *bax;
    int8_t *bcodes;
    void *moe_scratch; /* for nabi3_moe_ffn() with up to pk tokens, or NULL */
    nabi_lut *blut; /* [pk][widest/128] activation tables for a version 1 batch */
};

/* Sizes saturate at UINT64_MAX, which configure() rejects. */
static uint64_t add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
static uint64_t mul(uint64_t a, uint64_t b) { return a && b > UINT64_MAX / a ? UINT64_MAX : a * b; }

/* With base == NULL only the offsets are advanced, which measures the arena. */
static void *take(uint8_t *base, uint64_t *used, uint64_t bytes) {
    void *p = base ? base + *used : NULL;
    *used = add(*used, bytes > UINT64_MAX - 63 ? UINT64_MAX : (bytes + 63) & ~(uint64_t)63);
    return p;
}

/* configure() bounds every factor, so that no product here exceeds 2^49. */
static uint64_t place(nabi_run *r, uint8_t *base) {
    const uint64_t f = sizeof(float), frames = r->mem.kv_frames;
    size_t widest = r->inter > r->hidden ? r->inter : r->hidden;
    uint64_t used = 0;
    if (r->att > widest) widest = r->att;
    r->layers = take(base, &used, r->s.n_layers * sizeof(layer));
    r->slot = take(base, &used, r->max_pages * sizeof(page_slot));
    r->info = take(base, &used, r->max_pages * sizeof(nabi_kv_page));
    r->free_frame = take(base, &used, frames * sizeof(int32_t));
    r->visible = take(base, &used, frames * sizeof(uint32_t));
    r->score = take(base, &used, r->heads * frames * PAGE * f);
    r->page_sum = take(base, &used, r->heads * frames * f);
    r->lut = take(base, &used, widest / NABI_COLS * sizeof(nabi_lut));
    r->codes = take(base, &used, widest);
    r->ax = take(base, &used, widest / NABI_COLS * f);
    r->inv_freq = take(base, &used, r->dim / 2 * f);
    r->cos = take(base, &used, r->dim / 2 * f);
    r->sin = take(base, &used, r->dim / 2 * f);
    r->x = take(base, &used, r->hidden * f);
    r->h = take(base, &used, r->hidden * f);
    r->n = take(base, &used, r->hidden * f);
    r->qv = take(base, &used, r->att * f);
    r->kvec = take(base, &used, r->kv * f);
    r->vvec = take(base, &used, r->kv * f);
    r->out = take(base, &used, r->att * f);
    r->g = take(base, &used, r->inter * f);
    r->u = take(base, &used, r->inter * f);
    r->key_sum = take(base, &used, r->kv * f);
    r->query_sum = take(base, &used, r->kv * f);
    if (r->pro) {
        r->key_mean = take(base, &used, r->s.n_layers * r->kv * f);
        r->calib = take(base, &used, PRO * r->s.n_layers * r->kv * sizeof(uint16_t));
        r->turn = take(base, &used, r->max_seq * r->dim * f);
        r->probe = take(base, &used, r->heads * r->dim * f);
    }
    r->cand = take(base, &used, r->s.vocab * sizeof *r->cand);
    r->logits = take(base, &used, r->s.vocab * f);
    return used;
}

/* Panels of all layers. */
static uint64_t panel_count(const nabi_run_shape *s) {
    const uint64_t H = s->hidden, att = (uint64_t)s->heads * s->head_dim, kv = (uint64_t)s->kv_heads * s->head_dim;
    const uint64_t mlp = s->num_experts ? mul(3 * H * s->moe_intermediate / NABI_WEIGHTS, s->num_experts)
                                        : 3 * H * s->intermediate / NABI_WEIGHTS;
    return mul(add(H * (2 * att + 2 * kv) / NABI_WEIGHTS, mlp), s->n_layers);
}

static uint64_t device_bytes(const nabi_run_memory *m) {
    return add(add(add(add(m->panels, m->routers), m->norms), add(m->host ? 0 : m->embed, m->head)),
               add(m->kv, m->scratch));
}

/* Fills r's dimensions and r->mem from the shape. Returns NULL or what is wrong. A budget
 * below one page is not an error here: kv_frames is 0. */
static const char *configure(nabi_run *r, const nabi_run_shape *s) {
    const uint32_t cap = 1u << 24;
    if (!s->n_layers || !s->hidden || !s->intermediate || !s->heads || !s->kv_heads || !s->head_dim ||
        !s->vocab || s->n_layers > 1u << 16 || s->hidden > cap || s->intermediate > cap ||
        s->vocab > cap || s->heads > cap || s->head_dim > cap || (uint64_t)s->heads * s->head_dim > cap ||
        s->heads % s->kv_heads || s->head_dim % 2 || s->hidden % NABI_COLS || s->intermediate % NABI_COLS ||
        s->heads * s->head_dim % NABI_COLS || s->kv_heads * s->head_dim % NABI_ROWS)
        return "unsupported dimensions";
    if (s->num_experts || s->num_experts_per_tok || s->moe_intermediate) {
        if (!s->num_experts || s->num_experts > NABI_MOE_EXPERTS_MAX || !s->num_experts_per_tok ||
            s->num_experts_per_tok > NABI_MOE_TOP_K_MAX || s->num_experts_per_tok > s->num_experts ||
            !s->moe_intermediate || s->moe_intermediate % NABI_COLS ||
            (uint64_t)s->num_experts_per_tok * s->moe_intermediate != s->intermediate)
            return "unsupported experts";
    }
    if (s->kv_dtype != NABI_DTYPE_F16 && s->kv_dtype != NABI_DTYPE_F32 && s->kv_dtype != NABI_DTYPE_Q8_0 &&
        s->kv_dtype != NABI_DTYPE_Q4_0)
        return "unsupported KV dtype";
    if (s->pro_kv && s->kv_dtype != NABI_DTYPE_Q4_0 && s->kv_dtype != NABI_DTYPE_Q8_0)
        return "PRO-KV needs a Q8_0 or Q4_0 KV cache";
    if ((s->kv_dtype == NABI_DTYPE_Q8_0 || s->kv_dtype == NABI_DTYPE_Q4_0) &&
        (s->head_dim % BLOCK || s->head_dim > 512))
        return "quantized KV needs head_dim a multiple of 32, at most 512";
    const uint64_t embed = row_bytes(s->embed_dtype, s->hidden) * s->vocab;
    const uint64_t head = s->head_dtype ? row_bytes(s->head_dtype, s->hidden) * s->vocab : 0;
    if (!embed || (s->head_dtype && !head)) return "unsupported embedding or head dtype";
    if (s->max_seq > (uint64_t)NABI_KV_MAX_PAGES * PAGE) return "max_seq is too large";
    if (s->max_positions && s->max_seq > s->max_positions)
        return "max_seq is above the max_positions of the model";

    r->s = *s;
    r->pro = s->pro_kv != 0;
    if (!s->head_dtype) r->s.embed_on_host = 0; /* a tied table is also the head */
    r->hidden = s->hidden;
    r->inter = s->intermediate;
    r->heads = s->heads;
    r->kv_heads = s->kv_heads;
    r->dim = s->head_dim;
    r->att = r->heads * r->dim;
    r->kv = r->kv_heads * r->dim;
    r->kv_row = s->kv_dtype == NABI_DTYPE_Q4_0   ? nabi_q4_0_row_bytes(r->dim)
                : s->kv_dtype == NABI_DTYPE_Q8_0 ? nabi_q8_0_row_bytes(r->dim)
                : r->dim * (s->kv_dtype == NABI_DTYPE_F16 ? 2 : 4);
    if (!r->kv_row) return "unsupported KV dtype";

    nabi_run_memory *m = &r->mem;
    /* Experts exist in 3-bit files only. nabi_run_open() corrects this for the panels of its file. */
    m->panels = mul(panel_count(s), s->num_experts ? NABI_P3250_BYTES : NABI_PANEL_BYTES);
    m->routers = mul((uint64_t)s->num_experts * r->hidden * sizeof(uint16_t), s->n_layers);
    m->norms = (s->n_layers * (2 * (uint64_t)r->hidden + (s->no_qk_norm ? 0 : 2 * r->dim)) + r->hidden) * sizeof(float);
    m->embed = embed;
    m->head = head;
    m->kv_page = (uint64_t)PAGE * s->n_layers * 2 * r->kv_heads * r->kv_row;
    m->kv_frames = s->kv_budget_bytes / m->kv_page;
    if (m->kv_frames > NABI_KV_MAX_PAGES) m->kv_frames = NABI_KV_MAX_PAGES;
    r->max_seq = (size_t)(s->max_seq ? s->max_seq : m->kv_frames * PAGE);
    if (s->max_positions && r->max_seq > s->max_positions) r->max_seq = s->max_positions;
    r->max_pages = (r->max_seq + PAGE - 1) / PAGE;
    if (m->kv_frames > r->max_pages) m->kv_frames = r->max_pages; /* never usable */
    m->kv = mul(m->kv_frames, m->kv_page);
    m->kv_tokens = m->kv_frames * PAGE;
    m->scratch = place(r, NULL);
    m->host = r->s.embed_on_host ? embed : 0;
    m->device = device_bytes(m);
    if (add(m->device, m->host) > INT64_MAX || m->kv > PTRDIFF_MAX || m->scratch > PTRDIFF_MAX)
        return "the model or the KV cache is too large";
    return NULL;
}

int nabi_run_plan(const nabi_run_shape *shape, nabi_run_memory *out) {
    nabi_run r;
    memset(&r, 0, sizeof r);
    if (configure(&r, shape)) return -1;
    *out = r.mem;
    return r.mem.kv_frames ? 0 : NABI_RUN_KV_FULL;
}

/* ---- forward pass ---------------------------------------------------------------- */

static int fail(nabi_run *r, const char *what);
static int open_page(nabi_run *r);
static int run_hook(nabi_run *r);
static void compute_logits(nabi_run *r, float *logits);

static int fail(nabi_run *r, const char *what) {
    set_error(r->err, sizeof r->err, "%s", what);
    r->failed = 1;
    return NABI_RUN_ERROR;
}

/* Orthonormal Walsh-Hadamard transform in Sylvester order, as in nabi_block_runner.c. */
static void hadamard128(float z[NABI_COLS]) {
    for (size_t half = 1; half < NABI_COLS; half *= 2)
        for (size_t i = 0; i < NABI_COLS; i += 2 * half) {
            float *restrict lo = z + i, *restrict hi = z + i + half;
            for (size_t j = 0; j < half; j++) {
                float a = lo[j], b = hi[j];
                lo[j] = a + b;
                hi[j] = a - b;
            }
        }
    for (size_t i = 0; i < NABI_COLS; i++) z[i] *= 0.088388347648318440550f; /* 1 / sqrt(128) */
}

/* y[i] = W[i] x for n matrices with the same `cols` inputs. */
static int project(nabi_run *r, const float *x, size_t cols, nabi_run_matrix *m, int n) {
    const size_t groups = cols / NABI_COLS;
    for (size_t g = 0; g < groups; g++) {
        float z[NABI_COLS];
        int8_t *code = r->codes + g * NABI_COLS;
        memcpy(z, x + g * NABI_COLS, sizeof z);
        if (r->hadamard) hadamard128(z);
        if (r->three) r->ax[g] = nabi3_quantize_activations(z, code);
        else {
            r->ax[g] = nabi_quantize_activations(z, code);
            if (!r->backend.project) nabi_build_lut_isa(r->isa, &r->lut[g], code); /* codes are bounded */
        }
    }
    for (int i = 0; i < n; i++) m[i].groups = (uint32_t)groups;
    if (r->backend.project)
        return r->backend.project(r->backend.ctx, m, n, r->codes, r->ax)
                   ? fail(r, "the weight backend failed")
                   : NABI_RUN_OK;

    if (r->three) {
        for (int i = 0; i < n; i++)
            if (nabi3_gemm_q(r->isa, m[i].panels, r->scales, (size_t)m[i].outs * NABI_ROWS, cols,
                             r->codes, r->ax, 1, m[i].y, r->threads))
                return fail(r, "the 3-bit kernel rejected a matrix");
        return NABI_RUN_OK;
    }

    enum { CHUNK = 8 }; /* output panels per task: 1 KB of y, which stays in L1 */
    for (int i = 0; i < n; i++) {
        const nabi_run_matrix *a = &m[i];
        const long chunks = (a->outs + CHUNK - 1) / CHUNK;
        PARALLEL_FOR(r->threads)
        for (long c = 0; c < chunks; c++) {
            const size_t first = (size_t)c * CHUNK;
            const size_t count = a->outs - first < CHUNK ? a->outs - first : CHUNK;
            float *y = a->y + first * NABI_ROWS;
            memset(y, 0, count * NABI_ROWS * sizeof *y);
            for (size_t g = 0; g < groups; g++) {
                const nabi_lut *lut = &r->lut[g];
                nabi_run_panels_isa(r->isa, a->panels + g * a->outs + first, count, &lut, &r->ax[g], &y, 1);
            }
        }
    }
    return NABI_RUN_OK;
}

static void rms_norm(const float *x, const float *weight, size_t n, float eps, float *y) {
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += (double)x[i] * x[i];
    float scale = 1.0f / sqrtf((float)(sum / (double)n) + eps);
    for (size_t i = 0; i < n; i++) y[i] = x[i] * scale * weight[i];
}

/* Hugging Face convention: channel i pairs with i + head_dim/2. */
static void rope(const nabi_run *r, float *x) {
    size_t half = r->dim / 2;
    for (size_t i = 0; i < half; i++) {
        float lo = x[i], hi = x[i + half];
        x[i] = lo * r->cos[i] - hi * r->sin[i];
        x[i + half] = hi * r->cos[i] + lo * r->sin[i];
    }
}

/* What depends on the position alone: the rotation, and the scale of the queries. */
static void turn(nabi_run *r) {
    for (size_t i = 0; i < r->dim / 2; i++) {
        float angle = (float)r->pos * r->inv_freq[i];
        r->cos[i] = cosf(angle) * r->mscale;
        r->sin[i] = sinf(angle) * r->mscale;
    }
    r->grow = nabi_file_query_scale(nabi_file_info(r->file), r->pos);
}

static uint64_t mix64(uint64_t x) { /* splitmix64 */
    x += 0x9e3779b97f4a7c15u;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9u;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebu;
    return x ^ (x >> 31);
}

/* 64-bit SimHash: bit b is the side of the b-th random +-1 hyperplane. */
static uint64_t simhash(const float *x, size_t n) {
    float side[64] = {0};
    for (size_t i = 0; i < n; i++) {
        const uint64_t sign = mix64(i);
        for (int b = 0; b < 64; b++) side[b] += sign >> b & 1 ? x[i] : -x[i];
    }
    uint64_t h = 0;
    for (int b = 0; b < 64; b++) h |= (uint64_t)(side[b] >= 0) << b;
    return h;
}

/* Frame layout: [layer][key, value][kv_head][PAGE][kv_row bytes] */
static size_t kv_offset(const nabi_run *r, unsigned l, int value, size_t head) {
    return (((size_t)l * 2 + (size_t)value) * r->kv_heads + head) * PAGE * r->kv_row;
}

static int kv_store(const nabi_run *r, size_t pos, size_t offset, const float *x) {
    /* The page of pos, which is not always pages-1: a later token in the same
     * batch may already have opened the next page. */
    const size_t page = pos / PAGE;
    uint8_t *dst = r->frames + (size_t)r->slot[page].frame * r->mem.kv_page + offset +
                   pos % PAGE * r->kv_row;
    if (r->s.kv_dtype == NABI_DTYPE_Q4_0) return nabi_q4_0_quantize(x, r->dim, dst);
    if (r->s.kv_dtype == NABI_DTYPE_Q8_0) return nabi_q8_0_quantize(x, r->dim, dst);
    if (r->s.kv_dtype == NABI_DTYPE_F16) r->ops->store16(x, (uint16_t *)(void *)dst, r->dim);
    else memcpy(dst, x, r->dim * sizeof *x);
    return 0;
}

static uint16_t *calib_of(const nabi_run *r, size_t t, unsigned l) {
    return r->calib + (t * r->s.n_layers + l) * r->kv;
}

/* Store the first n <= PRO keys of a layer again, centered or not. */
static int pro_encode(const nabi_run *r, unsigned l, size_t n, int centered) {
    float key[512]; /* configure() bounds dim for quantized KV */
    for (size_t t = 0; t < n; t++)
        for (size_t j = 0; j < r->kv_heads; j++) {
            const uint16_t *from = calib_of(r, t, l) + j * r->dim;
            for (size_t i = 0; i < r->dim; i++) key[i] = nabi_f16_to_f32(from[i]);
            if (centered) nabi_kvq_mean_remove(r->dim, r->key_mean + (l * r->kv_heads + j) * r->dim, key);
            nabi_kvq_rotate(r->dim, r->turn + t * r->dim, key);
            if (kv_store(r, t, kv_offset(r, l, 0, j), key)) return -1;
        }
    return 0;
}

static int pro_fit(nabi_run *r, unsigned l) {
    for (size_t j = 0; j < r->kv_heads; j++)
        if (nabi_kvq_mean_fit(r->dim, PRO, calib_of(r, 0, l) + j * r->dim, r->s.n_layers * r->kv,
                              r->key_mean + (l * r->kv_heads + j) * r->dim)) return -1;
    return pro_encode(r, l, PRO, 1);
}

/* The cache now holds n < PRO positions of one that was centered. */
static int pro_undo(nabi_run *r, size_t n) {
    for (unsigned l = 0; l < r->s.n_layers; l++)
        if (pro_encode(r, l, n, 0)) return -1;
    memset(r->key_mean, 0, r->s.n_layers * r->kv * sizeof(float));
    return 0;
}

/* One query head over the resident pages, itself included. */
static int attend(const nabi_run *r, unsigned l, size_t j) {
    const size_t d = r->dim, group = j / (r->heads / r->kv_heads), row = r->kv_row;
    const size_t key = kv_offset(r, l, 0, group), value = kv_offset(r, l, 1, group);
    const float scale = 1.0f / sqrtf((float)d);
    const int half = r->s.kv_dtype == NABI_DTYPE_F16;
    const int q8 = r->s.kv_dtype == NABI_DTYPE_Q8_0, q4 = r->s.kv_dtype == NABI_DTYPE_Q4_0;
    const float *query = r->qv + j * d;
    float *out = r->out + j * d, *score = r->score + j * r->mem.kv_tokens;
    float *page_sum = r->page_sum + j * r->mem.kv_frames;
    uint8_t qrow[34 * 16];
    if ((q8 || q4) && nabi_q8_0_quantize(query, d, qrow)) return -1;
    const float *probe = r->pro && r->pos >= PRO ? r->probe + j * d : NULL;
    if (probe) nabi_kvq_mean_probe(d, r->key_mean + (l * r->kv_heads + group) * d, query, r->probe + j * d);

    float max = -INFINITY, total = 0;
    size_t t = 0;
    const size_t last = r->pos / PAGE; /* later pages of this batch are not visible yet */
    for (size_t v = 0; v < r->resident; v++) {
        const size_t page = r->visible[v];
        if (page > last) continue;
        const uint8_t *frame = r->frames + (size_t)r->slot[page].frame * r->mem.kv_page;
        const size_t used = page == last ? r->pos % PAGE + 1 : PAGE;
        for (size_t i = 0; i < used; i++, t++) {
            const uint8_t *k = frame + key + i * row;
            float dot = q4   ? nabi_q4_0_dot(r->isa, qrow, k, d)
                        : q8 ? nabi_q8_0_dot(r->isa, qrow, k, d)
                        : half ? r->ops->dot16(query, (const uint16_t *)(const void *)k, d)
                               : r->ops->dot(query, (const float *)(const void *)k, d);
            if (probe) dot += nabi_kvq_mean_score(d, probe, r->turn + (page * PAGE + i) * d);
            score[t] = dot * scale;
            if (score[t] > max) max = score[t];
        }
    }
    const size_t n = t;
    for (t = 0; t < n; t++) total += score[t] = expf(score[t] - max);
    memset(out, 0, d * sizeof *out);
    t = 0;
    for (size_t v = 0; v < r->resident; v++) {
        const size_t page = r->visible[v];
        if (page > last) continue;
        const uint8_t *frame = r->frames + (size_t)r->slot[page].frame * r->mem.kv_page;
        const size_t used = page == last ? r->pos % PAGE + 1 : PAGE;
        const size_t end = t + used;
        float share = 0;
        for (size_t i = 0; t < end; i++, t++) {
            const uint8_t *val = frame + value + i * row;
            const float w = score[t] / total;
            if (q4) nabi_q4_0_axpy(r->isa, w, val, d, out);
            else if (q8) nabi_q8_0_axpy(r->isa, w, val, d, out);
            else if (half) r->ops->axpy16(w, (const uint16_t *)(const void *)val, out, d);
            else r->ops->axpy(w, (const float *)(const void *)val, out, d);
            share += w;
        }
        page_sum[v] = share;
    }
    return 0;
}

static int attention(nabi_run *r, unsigned l) {
    const size_t d = r->dim, share = r->heads / r->kv_heads;
    const layer *w = &r->layers[l];
    const int sketch = r->hook && l == r->sketch_layer;
    if (sketch) memset(r->query_sum, 0, r->kv * sizeof(float));

    for (size_t j = 0; j < r->kv_heads; j++) {
        float *key = r->kvec + j * d;
        if (w->norm[NORM_K]) rms_norm(key, w->norm[NORM_K], d, r->eps, key);
        if (sketch) axpy_scalar(1, key, r->key_sum + j * d, d);
        if (r->pro && r->pos < PRO) { /* what pro_encode() will read */
            uint16_t *half = calib_of(r, r->pos, l) + j * d;
            r->ops->store16(key, half, d);
            for (size_t i = 0; i < d; i++) key[i] = nabi_f16_to_f32(half[i]);
        } else if (r->pro) {
            nabi_kvq_mean_remove(d, r->key_mean + (l * r->kv_heads + j) * d, key);
        }
        rope(r, key);
        if (kv_store(r, r->pos, kv_offset(r, l, 0, j), key) ||
            kv_store(r, r->pos, kv_offset(r, l, 1, j), r->vvec + j * d))
            return fail(r, "non-finite key or value");
    }
    for (size_t j = 0; j < r->heads; j++) {
        float *query = r->qv + j * d;
        if (w->norm[NORM_Q]) rms_norm(query, w->norm[NORM_Q], d, r->eps, query);
        if (sketch) axpy_scalar(1, query, r->query_sum + j / share * d, d);
        rope(r, query);
        if (r->grow != 1) for (size_t i = 0; i < d; i++) query[i] *= r->grow;
    }
    int bad_query = 0;
    PARALLEL_FOR_OR(r->threads, bad_query)
    for (long j = 0; j < (long)r->heads; j++) bad_query |= attend(r, l, (size_t)j);
    if (bad_query) return fail(r, "non-finite query");
    if (r->pro && r->pos + 1 == PRO && pro_fit(r, l)) return fail(r, "non-finite key");

    if (!r->hook) return 0;
    const float part = 1.0f / (float)(r->heads * r->s.n_layers);
    for (size_t j = 0; j < r->heads; j++)
        for (size_t v = 0; v < r->resident; v++)
            r->info[r->visible[v]].mass += part * r->page_sum[j * r->mem.kv_frames + v];
    return 0;
}

static int block(nabi_run *r, unsigned l, float *x) {
    const layer *w = &r->layers[l];
    const uint32_t hid = (uint32_t)(r->hidden / NABI_ROWS), att = (uint32_t)(r->att / NABI_ROWS);
    const uint32_t kv = (uint32_t)(r->kv / NABI_ROWS), inter = (uint32_t)(r->inter / NABI_ROWS);
    nabi_run_matrix qkv[] = {{w->p[Q], 0, att, r->qv}, {w->p[K], 0, kv, r->kvec}, {w->p[V], 0, kv, r->vvec}};
    nabi_run_matrix o[] = {{w->p[O], 0, hid, r->n}};
    nabi_run_matrix gu[] = {{w->p[GATE], 0, inter, r->g}, {w->p[UP], 0, inter, r->u}};
    nabi_run_matrix down[] = {{w->p[DOWN], 0, hid, r->n}};

    rms_norm(x, w->norm[NORM_IN], r->hidden, r->eps, r->n);
    if (project(r, r->n, r->hidden, qkv, 3)) return NABI_RUN_ERROR;
    if (attention(r, l)) return NABI_RUN_ERROR;
    if (project(r, r->out, r->att, o, 1)) return NABI_RUN_ERROR;
    for (size_t i = 0; i < r->hidden; i++) r->h[i] = x[i] + r->n[i];

    rms_norm(r->h, w->norm[NORM_POST], r->hidden, r->eps, r->n);
    if (w->moe.experts) { /* n is overwritten only after it has been read */
        if (nabi3_moe_ffn(r->isa, &w->moe, r->n, 1, r->n, r->moe_scratch, NULL, r->threads))
            return fail(r, "the MoE kernel rejected a layer");
    } else {
        if (project(r, r->n, r->hidden, gu, 2)) return NABI_RUN_ERROR;
        PARALLEL_FOR(r->threads)
        for (long i = 0; i < (long)r->inter; i++) r->u[i] *= r->g[i] / (1.0f + expf(-r->g[i]));
        if (project(r, r->u, r->inter, down, 1)) return NABI_RUN_ERROR;
    }
    for (size_t i = 0; i < r->hidden; i++) x[i] = r->h[i] + r->n[i];
    return NABI_RUN_OK;
}

static void pin_omp_threads(int threads) {
    if (threads <= 1) return;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
#ifdef _OPENMP
    PARALLEL_FOR(threads)
    for (int i = 0; i < threads; i++) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET((int)((unsigned)i % (unsigned)n), &set);
        sched_setaffinity(0, sizeof set, &set);
    }
#else
    (void)n;
#endif
}

/* Quantize k already-normed rows and run one or more matrices. y of each
 * matrix is [k][rows]. Version 3 is one GEMM; version 1 fuses NABI_KMAX rows. */
static int project_k(nabi_run *r, const float *x, size_t cols, nabi_run_matrix *m, int n, int k) {
    const size_t groups = cols / NABI_COLS;
    for (int t = 0; t < k; t++)
        for (size_t g = 0; g < groups; g++) {
            float z[NABI_COLS];
            int8_t *code = r->bcodes + ((size_t)t * groups + g) * NABI_COLS;
            memcpy(z, x + (size_t)t * cols + g * NABI_COLS, sizeof z);
            if (r->hadamard) hadamard128(z);
            if (r->three) {
                r->bax[(size_t)t * groups + g] = nabi3_quantize_activations(z, code);
            } else {
                r->bax[(size_t)t * groups + g] = nabi_quantize_activations(z, code);
                nabi_build_lut_isa(r->isa, &r->blut[(size_t)t * groups + g], code);
            }
        }
    for (int i = 0; i < n; i++) m[i].groups = (uint32_t)groups;
    if (r->three) {
        for (int i = 0; i < n; i++)
            if (nabi3_gemm_q(r->isa, m[i].panels, r->scales, (size_t)m[i].outs * NABI_ROWS, cols,
                             r->bcodes, r->bax, k, m[i].y, r->threads))
                return fail(r, "the 3-bit kernel rejected a matrix");
        return NABI_RUN_OK;
    }

    enum { CHUNK = 8 };
    for (int i = 0; i < n; i++) {
        const nabi_run_matrix *a = &m[i];
        const size_t rows = (size_t)a->outs * NABI_ROWS;
        memset(a->y, 0, (size_t)k * rows * sizeof(float));
        const long chunks = (a->outs + CHUNK - 1) / CHUNK;
        PARALLEL_FOR(r->threads)
        for (long c = 0; c < chunks; c++) {
            const size_t first = (size_t)c * CHUNK;
            const size_t count = a->outs - first < CHUNK ? a->outs - first : CHUNK;
            for (size_t g = 0; g < groups; g++) {
                for (int t0 = 0; t0 < k; t0 += NABI_KMAX) {
                    const int tk = k - t0 < NABI_KMAX ? k - t0 : NABI_KMAX;
                    const nabi_lut *lut[NABI_KMAX];
                    float ax[NABI_KMAX];
                    float *out[NABI_KMAX];
                    for (int t = 0; t < tk; t++) {
                        lut[t] = &r->blut[(size_t)(t0 + t) * groups + g];
                        ax[t] = r->bax[(size_t)(t0 + t) * groups + g];
                        out[t] = a->y + (size_t)(t0 + t) * rows + first * NABI_ROWS;
                    }
                    nabi_run_panels_isa(r->isa, a->panels + g * a->outs + first, count, lut, ax, out, tk);
                }
            }
        }
    }
    return NABI_RUN_OK;
}

static int begin_token(nabi_run *r) {
    if (r->pos >= r->max_seq) return NABI_RUN_KV_FULL;
    if (r->pos % PAGE == 0 && open_page(r)) return NABI_RUN_KV_FULL;
    turn(r);
    for (size_t p = 0; p < r->pages; p++) r->info[p].mass = 0;
    return NABI_RUN_OK;
}

static int end_token(nabi_run *r) {
    if (++r->pos % PAGE == 0) {
        const size_t page = r->pos / PAGE - 1;
        r->info[page].complete = 1;
        if (r->hook) r->info[page].sketch = simhash(r->key_sum, r->kv);
    }
    return r->hook ? run_hook(r) : NABI_RUN_OK;
}

/* Run k tokens through every layer. Weights are read once per matrix on version 3,
 * and once per NABI_KMAX tokens on version 1. Attention stays causal and sequential.
 * Hidden states of every row stay in r->bx; r->x is the last token.
 * all_logits: logits is [k][vocab]; otherwise only the last row is written. */
static int run_k(nabi_run *r, const uint32_t *tokens, int k, float *logits, int all_logits) {
    if (!r->prefill || k < 1 || k > r->pk) return fail(r, "prefill batch is not available");
    const size_t base = r->pos;
    for (int t = 0; t < k; t++) {
        if (tokens[t] >= r->s.vocab) {
            set_error(r->err, sizeof r->err, "token %u is outside the vocabulary of %u", tokens[t],
                      r->s.vocab);
            return NABI_RUN_ERROR;
        }
        decode_row(r->embed.dtype, r->embed.data + tokens[t] * r->embed.row, r->hidden,
                   r->bx + (size_t)t * r->hidden);
    }
    for (unsigned l = 0; l < r->s.n_layers; l++) {
        const layer *w = &r->layers[l];
        const uint32_t hid = (uint32_t)(r->hidden / NABI_ROWS), att = (uint32_t)(r->att / NABI_ROWS);
        const uint32_t kv = (uint32_t)(r->kv / NABI_ROWS), inter = (uint32_t)(r->inter / NABI_ROWS);
        nabi_run_matrix qkv[] = {{w->p[Q], 0, att, r->bqv}, {w->p[K], 0, kv, r->bkv}, {w->p[V], 0, kv, r->bvv}};
        nabi_run_matrix o[] = {{w->p[O], 0, hid, r->bn}};
        nabi_run_matrix gu[] = {{w->p[GATE], 0, inter, r->bg}, {w->p[UP], 0, inter, r->bu}};
        nabi_run_matrix down[] = {{w->p[DOWN], 0, hid, r->bn}};

        for (int t = 0; t < k; t++)
            rms_norm(r->bx + (size_t)t * r->hidden, w->norm[NORM_IN], r->hidden, r->eps,
                     r->bn + (size_t)t * r->hidden);
        if (project_k(r, r->bn, r->hidden, qkv, 3, k)) return NABI_RUN_ERROR;
        for (int t = 0; t < k; t++) {
            r->pos = base + (size_t)t;
            if (l == 0) {
                const int rc = begin_token(r);
                if (rc) return rc;
                r->history[r->pos] = tokens[t];
            } else {
                turn(r);
            }
            memcpy(r->qv, r->bqv + (size_t)t * r->att, r->att * sizeof(float));
            memcpy(r->kvec, r->bkv + (size_t)t * r->kv, r->kv * sizeof(float));
            memcpy(r->vvec, r->bvv + (size_t)t * r->kv, r->kv * sizeof(float));
            if (attention(r, l)) return NABI_RUN_ERROR;
            memcpy(r->bout + (size_t)t * r->att, r->out, r->att * sizeof(float));
        }
        r->pos = base;
        if (project_k(r, r->bout, r->att, o, 1, k)) return NABI_RUN_ERROR;
        for (int t = 0; t < k; t++)
            for (size_t i = 0; i < r->hidden; i++)
                r->bh[(size_t)t * r->hidden + i] =
                    r->bx[(size_t)t * r->hidden + i] + r->bn[(size_t)t * r->hidden + i];

        for (int t = 0; t < k; t++)
            rms_norm(r->bh + (size_t)t * r->hidden, w->norm[NORM_POST], r->hidden, r->eps,
                     r->bn + (size_t)t * r->hidden);
        if (w->moe.experts) {
            if (nabi3_moe_ffn(r->isa, &w->moe, r->bn, k, r->bn, r->moe_scratch, NULL, r->threads))
                return fail(r, "the MoE kernel rejected a layer");
        } else {
            if (project_k(r, r->bn, r->hidden, gu, 2, k)) return NABI_RUN_ERROR;
            PARALLEL_FOR(r->threads)
            for (long i = 0; i < (long)k * (long)r->inter; i++)
                r->bu[i] *= r->bg[i] / (1.0f + expf(-r->bg[i]));
            if (project_k(r, r->bu, r->inter, down, 1, k)) return NABI_RUN_ERROR;
        }
        for (int t = 0; t < k; t++)
            for (size_t i = 0; i < r->hidden; i++)
                r->bx[(size_t)t * r->hidden + i] =
                    r->bh[(size_t)t * r->hidden + i] + r->bn[(size_t)t * r->hidden + i];
    }
    memcpy(r->x, r->bx + (size_t)(k - 1) * r->hidden, r->hidden * sizeof(float));
    if (logits && all_logits) {
        for (int t = 0; t < k; t++) {
            memcpy(r->x, r->bx + (size_t)t * r->hidden, r->hidden * sizeof(float));
            compute_logits(r, logits + (size_t)t * r->s.vocab);
        }
        memcpy(r->x, r->bx + (size_t)(k - 1) * r->hidden, r->hidden * sizeof(float));
    } else if (logits) {
        compute_logits(r, logits);
    }
    for (int t = 0; t < k; t++) {
        r->pos = base + (size_t)t;
        const int rc = end_token(r);
        if (rc) return rc;
    }
    return NABI_RUN_OK;
}

static int prefill_k(nabi_run *r, const uint32_t *tokens, int k, float *logits) {
    return run_k(r, tokens, k, logits, 0);
}

static void compute_logits(nabi_run *r, float *logits) {
    const table *t = &r->head;
    rms_norm(r->x, r->final_norm, r->hidden, r->eps, r->n);
    PARALLEL_FOR(r->threads)
    for (long v = 0; v < (long)r->s.vocab; v++) {
        const uint8_t *row = t->data + (uint64_t)v * t->row;
        if (t->dtype == NABI_DTYPE_Q8_0) {
            logits[v] = r->ops->dot_q8(r->n, row, r->hidden);
        } else {
            float sum = 0, w[256]; /* decoded in pieces: no per-thread row buffer */
            for (size_t i = 0; i < r->hidden; i += 256) {
                const size_t n = r->hidden - i < 256 ? r->hidden - i : 256;
                decode_row(t->dtype, row + row_bytes(t->dtype, i), n, w);
                sum += r->ops->dot(r->n + i, w, n);
            }
            logits[v] = sum;
        }
    }
}

/* ---- KV pages ---------------------------------------------------------------------- */

static uint8_t *frame_of(const nabi_run *r, size_t page) {
    return r->frames + (size_t)r->slot[page].frame * r->mem.kv_page;
}

static void list_visible(nabi_run *r) {
    size_t n = 0;
    for (size_t p = 0; p < r->pages; p++)
        if (r->info[p].resident) r->visible[n++] = (uint32_t)p;
}

static int open_page(nabi_run *r) {
    if (r->pages == r->max_pages || r->resident == r->mem.kv_frames) return NABI_RUN_KV_FULL;
    const size_t p = r->pages++;
    r->slot[p].frame = r->free_frame[r->mem.kv_frames - ++r->resident];
    r->slot[p].host = NULL;
    r->info[p] = (nabi_kv_page){.resident = 1};
    memset(r->key_sum, 0, r->kv * sizeof(float));
    list_visible(r);
    return NABI_RUN_OK;
}

static int evict_page(nabi_run *r, size_t p) {
    if (p >= r->pages || !r->info[p].resident || !r->info[p].complete)
        return fail(r, "the KV hook evicted a page that is not a complete resident page");
    if (r->host_tier && !r->slot[p].host) { /* complete pages never change: copy once */
        if (!(r->slot[p].host = malloc(r->mem.kv_page))) return fail(r, "out of host memory for KV pages");
        memcpy(r->slot[p].host, frame_of(r, p), r->mem.kv_page);
        r->info[p].in_host = 1;
        r->stats.host_bytes += r->mem.kv_page;
    }
    r->free_frame[r->mem.kv_frames - r->resident--] = r->slot[p].frame;
    r->slot[p].frame = -1;
    r->info[p].resident = 0;
    r->stats.evicted++;
    return NABI_RUN_OK;
}

static int prefetch_page(nabi_run *r, size_t p) {
    if (p >= r->pages || r->info[p].resident || !r->info[p].in_host)
        return fail(r, "the KV hook prefetched a page that is not in host memory");
    if (r->resident == r->mem.kv_frames) return fail(r, "the KV hook exceeded the KV budget");
    r->slot[p].frame = r->free_frame[r->mem.kv_frames - ++r->resident];
    memcpy(frame_of(r, p), r->slot[p].host, r->mem.kv_page);
    r->info[p].resident = 1;
    r->stats.prefetched++;
    return NABI_RUN_OK;
}

static int run_hook(nabi_run *r) {
    nabi_kv_view view = {.pages = (uint32_t)r->pages, .resident = (uint32_t)r->resident,
                         .frames = (uint32_t)r->mem.kv_frames, .host_tier = (uint32_t)r->host_tier,
                         .pos = r->pos, .query = simhash(r->query_sum, r->kv), .page = r->info};
    nabi_kv_plan plan;
    memset(&plan, 0, sizeof plan);
    r->stats.hook_calls++;
    if (r->hook(r->user, &view, &plan)) return fail(r, "the KV hook failed");
    if (plan.evicted > NABI_KV_MAX_MOVES || plan.prefetched > NABI_KV_MAX_MOVES)
        return fail(r, "the KV hook planned too many moves");
    for (uint32_t i = 0; i < plan.evicted; i++)
        if (evict_page(r, plan.evict[i])) return NABI_RUN_ERROR;
    for (uint32_t i = 0; i < plan.prefetched; i++)
        if (prefetch_page(r, plan.prefetch[i])) return NABI_RUN_ERROR;
    if (plan.evicted || plan.prefetched) list_visible(r);
    return NABI_RUN_OK;
}

static int step_layers(nabi_run *r, uint32_t token, float *logits, const uint8_t *keep) {
    if (r->failed) return NABI_RUN_ERROR;
    if (token >= r->s.vocab) {
        set_error(r->err, sizeof r->err, "token %u is outside the vocabulary of %u", token, r->s.vocab);
        return NABI_RUN_ERROR; /* nothing was changed */
    }
    if (r->pos >= r->max_seq) return NABI_RUN_KV_FULL;
    if (r->pos % PAGE == 0 && open_page(r)) return NABI_RUN_KV_FULL;
    r->history[r->pos] = token;

    turn(r);
    for (size_t p = 0; p < r->pages; p++) r->info[p].mass = 0;
    decode_row(r->embed.dtype, r->embed.data + token * r->embed.row, r->hidden, r->x);
    for (unsigned l = 0; l < r->s.n_layers; l++)
        if ((!keep || keep[l]) && block(r, l, r->x)) return NABI_RUN_ERROR;
    if (logits) compute_logits(r, logits);

    if (++r->pos % PAGE == 0) {
        const size_t page = r->pos / PAGE - 1;
        r->info[page].complete = 1;
        if (r->hook) r->info[page].sketch = simhash(r->key_sum, r->kv);
    }
    return r->hook ? run_hook(r) : NABI_RUN_OK;
}

int nabi_run_step(nabi_run *r, uint32_t token, float *logits) {
    return step_layers(r, token, logits, NULL);
}

/* ---- sampling ------------------------------------------------------------------------ */

/* Best first; the lower id wins ties, so the order is total and reproducible. */
static int better(const struct candidate *a, const struct candidate *b) {
    return a->logit != b->logit ? a->logit > b->logit : a->id < b->id;
}

static int compare(const void *a, const void *b) { return better(a, b) ? -1 : better(b, a); }

static void sift_down(struct candidate *h, size_t n, size_t i) { /* worst at the root */
    for (size_t c; (c = 2 * i + 1) < n; i = c) {
        if (c + 1 < n && better(&h[c], &h[c + 1])) c++;
        if (!better(&h[i], &h[c])) return;
        struct candidate t = h[i];
        h[i] = h[c];
        h[c] = t;
    }
}

static int check_sampler(nabi_run *r, const nabi_run_sampler *s) {
    if (isfinite(s->temperature) && !isnan(s->top_p)) return 0;
    set_error(r->err, sizeof r->err, "the temperature must be finite and top_p must not be NaN");
    return -1;
}

long nabi_run_sample(nabi_run *r, const float *logits, nabi_run_sampler *s) {
    const size_t vocab = r->s.vocab;
    size_t best = 0;
    if (check_sampler(r, s)) return -1;
    for (size_t i = 0; i < vocab; i++) {
        if (isnan(logits[i]) || logits[i] == INFINITY) {
            set_error(r->err, sizeof r->err, "the logit of token %zu is %s", i,
                      isnan(logits[i]) ? "NaN" : "+infinity");
            return -1;
        }
        if (logits[i] > logits[best]) best = i;
    }
    /* From here on the best logit is finite, so that every weight below is in [0, 1]. */
    if (!(s->temperature > 0) || logits[best] == -INFINITY) return (long)best;
    if (s->top_k == 1 || s->top_p <= 0) {
        /* The only candidate is already known. Preserve the sampling draw. */
        s->seed++;
        return (long)best;
    }

    struct candidate *c = r->cand;
    size_t n = s->top_k && s->top_k < vocab ? s->top_k : vocab;
    for (size_t i = 0; i < n; i++) c[i] = (struct candidate){logits[i], (uint32_t)i};
    if (n < vocab) {
        for (size_t i = n / 2; i-- > 0;) sift_down(c, n, i);
        for (size_t i = n; i < vocab; i++) {
            struct candidate x = {logits[i], (uint32_t)i};
            if (better(&x, &c[0])) {
                c[0] = x;
                sift_down(c, n, 0);
            }
        }
    }
    qsort(c, n, sizeof *c, compare);

    double total = 0, kept = 0;
    const double top = c[0].logit;
#define WEIGHT(i) exp((c[i].logit - top) / s->temperature)
    for (size_t i = 0; i < n; i++) total += WEIGHT(i);
    if (s->top_p < 1) { /* smallest prefix that reaches top_p, at least one token */
        size_t m = 0;
        do kept += WEIGHT(m); while (++m < n && kept < s->top_p * total);
        n = m;
        total = kept;
    }
    double u = (double)(mix64(s->seed++) >> 11) * 0x1p-53 * total;
    size_t i = 0;
    for (; i + 1 < n; i++)
        if ((u -= WEIGHT(i)) < 0) break;
#undef WEIGHT
    return c[i].id;
}

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

static int generate_prompt(nabi_run *r, const uint32_t *prompt, size_t n_prompt, size_t max_new,
                           nabi_run_sampler *s, nabi_run_on_token on_token, void *user, uint64_t start) {
    if (!n_prompt) {
        set_error(r->err, sizeof r->err, "the prompt is empty");
        return NABI_RUN_ERROR;
    }
    if (max_new && check_sampler(r, s)) return NABI_RUN_ERROR;
    size_t i = 0;
    if (r->three && r->prefill && !r->hook && !r->backend.project) {
        while (i < n_prompt) {
            int k = (int)(n_prompt - i);
            if (k > r->pk) k = r->pk;
            if (k == 1) break;
            const int last = i + (size_t)k == n_prompt;
            int rc = prefill_k(r, prompt + i, k, last && max_new ? r->logits : NULL);
            if (rc) return rc;
            for (int t = 0; t < k; t++) {
                nabi_run_event e = {prompt[i + (size_t)t], 1, i + (size_t)t, now_ns() - start};
                if (on_token && on_token(user, &e)) return NABI_RUN_STOPPED;
            }
            i += (size_t)k;
        }
    }
    for (; i < n_prompt; i++) {
        int rc = nabi_run_step(r, prompt[i], i + 1 == n_prompt && max_new ? r->logits : NULL);
        if (rc) return rc;
        nabi_run_event e = {prompt[i], 1, i, now_ns() - start};
        if (on_token && on_token(user, &e)) return NABI_RUN_STOPPED;
    }
    return NABI_RUN_OK;
}

int nabi_run_generate(nabi_run *r, const uint32_t *prompt, size_t n_prompt, size_t max_new,
                      nabi_run_sampler *s, const uint32_t *eos, size_t n_eos,
                      nabi_run_on_token on_token, void *user) {
    const uint64_t start = now_ns();
    int status = generate_prompt(r, prompt, n_prompt, max_new, s, on_token, user, start);
    if (status) return status;
    for (size_t i = 0; i < max_new; i++) {
        const long id = nabi_run_sample(r, r->logits, s);
        if (id < 0 || r->logits[id] == -INFINITY) return fail(r, "the model produced nonfinite logits");
        nabi_run_event e = {(uint32_t)id, 0, i, now_ns() - start};
        const int stop = on_token && on_token(user, &e);
        for (size_t j = 0; j < n_eos; j++)
            if (eos[j] == (uint32_t)id) return NABI_RUN_EOS;
        if (stop) return NABI_RUN_STOPPED;
        if (i + 1 == max_new) break; /* the last token needs no forward pass */
        int rc = nabi_run_step(r, (uint32_t)id, r->logits);
        if (rc) return rc;
    }
    return NABI_RUN_OK;
}

int nabi_run_rewind(nabi_run *r, uint64_t pos) {
    if (r->failed) return NABI_RUN_ERROR;
    if (r->hook) {
        set_error(r->err, sizeof r->err, "cannot rewind the KV cache with a KV hook");
        return NABI_RUN_ERROR;
    }
    if (pos > r->pos) {
        set_error(r->err, sizeof r->err, "cannot rewind from position %zu to %llu", r->pos,
                  (unsigned long long)pos);
        return NABI_RUN_ERROR;
    }
    return nabi_run_copy_prefix(r, r, pos);
}

static int step_k(nabi_run *r, const uint32_t *tokens, uint32_t k, float *logits, int all_logits) {
    if (r->failed) return NABI_RUN_ERROR;
    if (!tokens || !k || k > (uint32_t)r->pk) {
        set_error(r->err, sizeof r->err, "step_k needs 1 to %d tokens", r->pk);
        return NABI_RUN_ERROR;
    }
    if (k == 1) return nabi_run_step(r, tokens[0], logits);
    for (uint32_t t = 0; t < k; t++)
        if (tokens[t] >= r->s.vocab) {
            set_error(r->err, sizeof r->err, "token %u is outside the vocabulary of %u", tokens[t],
                      r->s.vocab);
            return NABI_RUN_ERROR;
        }
    if (r->pos + k > r->max_seq) return NABI_RUN_KV_FULL;
    {
        const size_t pages = (r->pos + k + PAGE - 1) / PAGE;
        const size_t extra = pages > r->pages ? pages - r->pages : 0;
        if (pages > r->max_pages || r->resident + extra > r->mem.kv_frames) return NABI_RUN_KV_FULL;
    }
    if (!r->prefill || r->hook || r->backend.project) {
        for (uint32_t t = 0; t < k; t++) {
            float *row = logits;
            if (logits && all_logits) row += (size_t)t * r->s.vocab;
            if (!all_logits && t + 1 < k) row = NULL;
            const int rc = nabi_run_step(r, tokens[t], row);
            if (rc) return rc;
        }
        return NABI_RUN_OK;
    }
    return run_k(r, tokens, (int)k, logits, all_logits);
}

int nabi_run_step_k(nabi_run *r, const uint32_t *tokens, uint32_t k, float *logits) {
    return step_k(r, tokens, k, logits, 1);
}

int nabi_run_prefill_k(nabi_run *r, const uint32_t *tokens, uint32_t k, float *logits) {
    return step_k(r, tokens, k, logits, 0);
}

static int is_stop(uint32_t id, const uint32_t *eos, size_t n_eos) {
    for (size_t j = 0; j < n_eos; j++)
        if (eos[j] == id) return 1;
    return 0;
}

static int emit_token(nabi_run *r, nabi_run_sampler *s, const float *logits, uint32_t *id) {
    const long sampled = nabi_run_sample(r, logits, s);
    if (sampled < 0 || logits[sampled] == -INFINITY) return fail(r, "the model produced nonfinite logits");
    *id = (uint32_t)sampled;
    return NABI_RUN_OK;
}

int nabi_run_generate_spec(nabi_run *r, const uint32_t *prompt, size_t n_prompt, size_t max_new,
                           nabi_run_sampler *s, const uint32_t *eos, size_t n_eos,
                           nabi_run_on_token on_token, void *user, nabi_run_spec_stats *stats) {
    return nabi_run_generate_drafted(r, prompt, n_prompt, max_new, s, eos, n_eos, on_token, user, stats, NULL);
}

/* Draft greedily with the selected blocks, without consuming target RNG. The
 * full pass overwrites these temporary KV rows before any token is emitted. */
static int self_draft(nabi_run *r, const uint8_t *layers, uint32_t *tokens, size_t *count) {
    const size_t base = r->pos;
    nabi_run_sampler greedy = {0};
    for (size_t i = 0; i < *count; i++) {
        int rc = step_layers(r, tokens[i], r->logits, layers);
        if (rc == NABI_RUN_KV_FULL) {
            *count = i;
            break;
        }
        if (rc) return rc;
        if (emit_token(r, &greedy, r->logits, &tokens[i + 1])) return NABI_RUN_ERROR;
    }
    return nabi_run_rewind(r, base);
}

int nabi_run_generate_drafted(nabi_run *r, const uint32_t *prompt, size_t n_prompt, size_t max_new,
                               nabi_run_sampler *s, const uint32_t *eos, size_t n_eos,
                               nabi_run_on_token on_token, void *user, nabi_run_spec_stats *stats,
                               const uint8_t *layers) {
    const uint64_t start = now_ns();
    nabi_run_spec_stats local = {0};
    if (stats) *stats = local;
    if (layers && (!r->three || r->backend.project || r->hook)) {
        set_error(r->err, sizeof r->err, "self-speculation requires native CPU v3/v4 without a KV hook");
        return NABI_RUN_ERROR;
    }
    int rc = generate_prompt(r, prompt, n_prompt, max_new, s, on_token, user, start);
    if (rc || !max_new) return rc;

    const size_t limit = 1u << 30;
    if (r->pos > limit || max_new > limit - r->pos) {
        set_error(r->err, sizeof r->err, "the speculative context is too long");
        return NABI_RUN_ERROR;
    }
    /* The first token comes directly from the prompt logits. */
    nabi_ngram *ng = NULL;
    float *rows = NULL;
    if (max_new > 1) {
        nabi_ngram_config cfg = {.capacity = (uint32_t)(r->pos + max_new), .min_match = 1,
                                 .max_draft = NABI_RUN_SPEC_K - 1};
        ng = layers ? NULL : nabi_ngram_new(&cfg);
        rows = malloc((size_t)NABI_RUN_SPEC_K * r->s.vocab * sizeof(float));
        if ((!layers && !ng) || !rows) {
            nabi_ngram_free(ng);
            free(rows);
            return fail(r, "out of memory");
        }
        if (ng && nabi_ngram_append(ng, (const int32_t *)r->history, r->pos)) {
            rc = fail(r, "cannot index the prompt for speculative decoding");
            goto done;
        }
    }

    uint32_t pending = 0;
    {
        rc = emit_token(r, s, r->logits, &pending);
        if (rc) goto done;
        nabi_run_event e = {pending, 0, 0, now_ns() - start};
        const int stop = on_token && on_token(user, &e);
        local.emitted = 1;
        if (ng && nabi_ngram_append(ng, (const int32_t *)&pending, 1)) {
            rc = fail(r, "cannot index a generated token");
            goto done;
        }
        if (is_stop(pending, eos, n_eos)) {
            rc = NABI_RUN_EOS;
            goto done;
        }
        if (stop) {
            rc = NABI_RUN_STOPPED;
            goto done;
        }
        if (max_new == 1) goto done;
    }

    while (local.emitted < max_new) {
        const size_t room = max_new - local.emitted;
        uint32_t tokens[NABI_RUN_SPEC_K] = {pending};
        size_t g = room > 1 ? room - 1 : 0;
        if (g > NABI_RUN_SPEC_K - 1) g = NABI_RUN_SPEC_K - 1;
        if (r->pos >= r->max_seq) {
            rc = NABI_RUN_KV_FULL;
            goto done;
        }
        /* Leave room for the pending token and every draft that still fits. */
        while (g && r->pos + 1 + g > r->max_seq) g--;
        if (r->hook) g = 0; /* hooks cannot rewind */
        if (layers && g) {
            rc = self_draft(r, layers, tokens, &g);
            if (rc) goto done;
        } else if (ng && g) {
            g = nabi_ngram_draft(ng, (int32_t *)(tokens + 1), g, NULL);
        }
        uint32_t k = (uint32_t)g + 1;
        while ((rc = nabi_run_step_k(r, tokens, k, rows)) == NABI_RUN_KV_FULL && k > 1) {
            k--;
            g = k - 1;
        }
        if (rc) goto done;
        local.passes++;
        local.drafted += (uint32_t)g;

        uint32_t out[NABI_RUN_SPEC_K];
        uint32_t keep = 0;
        int finished = 0;
        for (uint32_t t = 0; t < k && local.emitted + keep < max_new; t++) {
            rc = emit_token(r, s, rows + (size_t)t * r->s.vocab, &out[keep]);
            if (rc) goto done;
            const uint32_t id = out[keep++];
            const int matched = t + 1 < k && id == tokens[t + 1];
            local.accepted += matched;
            nabi_run_event e = {id, 0, local.emitted + keep - 1, now_ns() - start};
            const int stop = on_token && on_token(user, &e);
            if (is_stop(id, eos, n_eos)) {
                rc = NABI_RUN_EOS;
                finished = 1;
                break;
            }
            if (stop) {
                rc = NABI_RUN_STOPPED;
                finished = 1;
                break;
            }
            if (!matched) break;
        }
        local.emitted += keep;
        if (ng && nabi_ngram_append(ng, (const int32_t *)out, keep)) {
            rc = fail(r, "cannot index a generated token");
            goto done;
        }
        if (ng && !finished) nabi_ngram_feedback(ng, g, keep - 1);
        pending = out[keep - 1];
        /* The pass wrote k inputs. keep emitted tokens leave keep inputs, last one pending. */
        if (keep < k) {
            const int rolled = nabi_run_rewind(r, r->pos - (k - keep));
            if (rolled) {
                rc = rolled;
                goto done;
            }
        }
        if (finished) goto done;
        rc = NABI_RUN_OK;
    }

done:
    nabi_ngram_free(ng);
    free(rows);
    if (stats) *stats = local;
    return rc;
}

/* ---- open and close --------------------------------------------------------------------- */

/* CRC-32 as in zlib, eight bytes at a time. */
typedef uint32_t crc_table[8][256];

static void crc_init(crc_table t) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c >> 1 ^ (c & 1 ? 0xedb88320u : 0);
        t[0][i] = c;
    }
    for (int k = 1; k < 8; k++)
        for (int i = 0; i < 256; i++) t[k][i] = t[k - 1][i] >> 8 ^ t[0][t[k - 1][i] & 255];
}

static uint32_t crc32_of(const crc_table t, const uint8_t *p, uint64_t n) {
    uint32_t c = ~0u;
    for (; n >= 8; n -= 8, p += 8) {
        c ^= (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
        c = t[7][c & 255] ^ t[6][c >> 8 & 255] ^ t[5][c >> 16 & 255] ^ t[4][c >> 24] ^
            t[3][p[4]] ^ t[2][p[5]] ^ t[1][p[6]] ^ t[0][p[7]];
    }
    for (; n; n--) c = c >> 8 ^ t[0][(c ^ *p++) & 255];
    return ~c;
}

static int by_name(const void *a, const void *b) {
    return strcmp((*(const nabi_file_tensor *const *)a)->name, (*(const nabi_file_tensor *const *)b)->name);
}

static int by_offset(const void *a, const void *b) {
    const uint64_t x = (*(const nabi_file_tensor *const *)a)->offset;
    const uint64_t y = (*(const nabi_file_tensor *const *)b)->offset;
    return (x > y) - (x < y);
}

/* What nabi_file_open() leaves to its caller: header values that it lets through, the
 * checksums, and tensors that share a name or bytes. It has checked all bounds. */
static int verify_file(const nabi_run *r, int threads, char *err, size_t len) {
    const nabi_file_header *h = nabi_file_info(r->file);
    const nabi_file_tensor *toc = (const void *)(h + 1);
    const long n = (long)h->n_tensors;
    /* Used as a float; with 0 an all-zero embedding row would divide by zero. */
    if (!isfinite((float)h->rms_eps) || !((float)h->rms_eps > 0) || !isfinite(h->rope_theta)) {
        set_error(err, len, "the model file has a bad rms_eps (%g) or rope_theta (%g)", h->rms_eps, h->rope_theta);
        return -1;
    }
    crc_table t;
    crc_init(t);
    if (crc32_of(t, (const uint8_t *)toc, (uint64_t)n * sizeof *toc) != h->toc_crc32) {
        set_error(err, len, "the model file is corrupt: checksum mismatch in the tensor table");
        return -1;
    }

    const nabi_file_tensor **sorted = malloc(((size_t)n + 1) * sizeof *sorted);
    uint32_t *crc = malloc(((size_t)n + 1) * sizeof *crc);
    int bad = !sorted || !crc;
    if (bad) {
        set_error(err, len, "out of memory");
        goto done;
    }
    for (long i = 0; i < n; i++) sorted[i] = &toc[i];
    qsort(sorted, (size_t)n, sizeof *sorted, by_name);
    for (long i = 1; i < n && !bad; i++)
        if ((bad = !strcmp(sorted[i - 1]->name, sorted[i]->name)))
            set_error(err, len, "the model file has two tensors named %s", sorted[i]->name);
    if (bad) goto done;
    qsort(sorted, (size_t)n, sizeof *sorted, by_offset);
    for (long i = 1; i < n && !bad; i++)
        if ((bad = sorted[i]->offset - sorted[i - 1]->offset < sorted[i - 1]->bytes))
            set_error(err, len, "the tensors %s and %s overlap", sorted[i - 1]->name, sorted[i]->name);
    if (bad) goto done;

    PARALLEL_UNEVEN(threads)
    for (long i = 0; i < n; i++) crc[i] = crc32_of(t, nabi_file_data(r->file, &toc[i]), toc[i].bytes);
    for (long i = 0; i < n && !bad; i++)
        if ((bad = crc[i] != toc[i].crc32))
            set_error(err, len, "the model file is corrupt: checksum mismatch in %s", toc[i].name);
done:
    free(sorted);
    free(crc);
    return bad ? -1 : 0;
}

static int open_table(const nabi_run *r, const char *name, const nabi_run_table *ext, table *t,
                      char *err, size_t len) {
    const nabi_file_header *h = nabi_file_info(r->file);
    if (!ext->path) {
        const nabi_file_tensor *e = nabi_file_find(r->file, name);
        if (!e || e->rows != h->vocab || e->cols != h->hidden || !row_bytes(e->dtype, e->cols)) {
            set_error(err, len, "%s: %s", name, e ? "wrong dtype or shape"
                      : "not in the .nabi file; give a table file");
            return -1;
        }
        *t = (table){nabi_file_data(r->file, e), e->dtype, row_bytes(e->dtype, e->cols), NULL, 0};
        return 0;
    }
    const uint64_t row = row_bytes(ext->dtype, h->hidden);
    if (!row || ext->bytes != row * h->vocab) {
        set_error(err, len, "%s: %s: wrong size for [%u][%u]", name, ext->path, h->vocab, h->hidden);
        return -1;
    }
    struct stat st;
    const int fd = open(ext->path, O_RDONLY | O_CLOEXEC);
    void *map = MAP_FAILED;
    if (fd >= 0 && !fstat(fd, &st) && (uint64_t)st.st_size >= ext->offset &&
        (uint64_t)st.st_size - ext->offset >= ext->bytes)
        map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (fd >= 0) close(fd);
    if (map == MAP_FAILED) {
        set_error(err, len, "%s: %s: cannot map the table", name, ext->path);
        return -1;
    }
    *t = (table){(const uint8_t *)map + ext->offset, ext->dtype, row, map, (size_t)st.st_size};
    return 0;
}

static const void *find(const nabi_run *r, const char *name, uint32_t dtype, size_t rows, size_t cols,
                        char *err, size_t len) {
    const nabi_file_tensor *t = nabi_file_find(r->file, name);
    if (t && t->dtype == dtype && t->rows == rows && t->cols == cols) return nabi_file_data(r->file, t);
    set_error(err, len, "%s: %s", name, t ? "wrong dtype or shape" : "missing");
    return NULL;
}

static int find_layers(nabi_run *r, char *err, size_t len) {
    const size_t H = r->hidden, I = r->inter, A = r->att, C = r->kv, D = r->dim;
    const struct { const char *name; size_t rows, cols; } proj[N_PROJ] = {
        [Q] = {"self_attn.q_proj", A, H}, [K] = {"self_attn.k_proj", C, H},
        [V] = {"self_attn.v_proj", C, H}, [O] = {"self_attn.o_proj", H, A},
        [GATE] = {"mlp.gate_proj", I, H}, [UP] = {"mlp.up_proj", I, H}, [DOWN] = {"mlp.down_proj", H, I}};
    const struct { const char *name; size_t n; } norm[N_NORM] = {
        [NORM_IN] = {"input_layernorm", H}, [NORM_POST] = {"post_attention_layernorm", H},
        [NORM_Q] = {"self_attn.q_norm", D}, [NORM_K] = {"self_attn.k_norm", D}};
    char name[96];
    const uint32_t panel_dtype = r->three ? (r->scales == 2 ? NABI_DTYPE_P3250 : NABI_DTYPE_P3125)
                                          : NABI_DTYPE_PANELS;
    const size_t E = r->s.num_experts, M = r->s.moe_intermediate;
    for (unsigned l = 0; l < r->s.n_layers; l++) {
        nabi3_moe *moe = &r->layers[l].moe;
        *moe = (nabi3_moe){0};
        if (E) {
            *moe = (nabi3_moe){.hidden = H, .inter = M, .experts = r->s.num_experts, .top_k = r->s.num_experts_per_tok,
                               .scales = r->scales, .hadamard = r->hadamard};
            snprintf(name, sizeof name, "model.layers.%u.mlp.gate.weight", l);
            if (!(moe->router = find(r, name, NABI_DTYPE_BF16, E, H, err, len))) return -1;
            snprintf(name, sizeof name, "model.layers.%u.mlp.experts.gate_up_proj.nabi_panels", l);
            if (!(moe->gate_up = find(r, name, panel_dtype, E * 2 * M, H, err, len))) return -1;
            snprintf(name, sizeof name, "model.layers.%u.mlp.experts.down_proj.nabi_panels", l);
            if (!(moe->down = find(r, name, panel_dtype, E * H, M, err, len))) return -1;
        }
        for (int i = 0; i < N_PROJ; i++) {
            r->layers[l].p[i] = NULL;
            if (E && i >= GATE) continue;
            snprintf(name, sizeof name, "model.layers.%u.%s.nabi_panels", l, proj[i].name);
            r->layers[l].p[i] = find(r, name, panel_dtype, proj[i].rows, proj[i].cols, err, len);
            if (!r->layers[l].p[i]) return -1;
        }
        for (int i = 0; i < N_NORM; i++) {
            r->layers[l].norm[i] = NULL;
            if (r->s.no_qk_norm && (i == NORM_Q || i == NORM_K)) continue;
            snprintf(name, sizeof name, "model.layers.%u.%s.weight", l, norm[i].name);
            r->layers[l].norm[i] = find(r, name, NABI_DTYPE_F32, 1, norm[i].n, err, len);
            if (!r->layers[l].norm[i]) return -1;
        }
    }
    r->final_norm = find(r, "model.norm.weight", NABI_DTYPE_F32, 1, H, err, len);
    return r->final_norm ? 0 : -1;
}

static int open_backend(nabi_run *r, const char *path, char *err, size_t len) {
    r->backend_lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!r->backend_lib) {
        set_error(err, len, "backend: %s", dlerror());
        return -1;
    }
    nabi_run_backend_open init;
    *(void **)&init = dlsym(r->backend_lib, NABI_RUN_BACKEND_SYMBOL);
    if (!init) {
        set_error(err, len, "backend: %s does not export " NABI_RUN_BACKEND_SYMBOL, path);
        return -1;
    }
    set_error(err, len, "backend: %s failed to start", path);
    if (init(r->file, &r->backend, err, len)) {
        memset(&r->backend, 0, sizeof r->backend);
        return -1;
    }
    if (r->backend.project) return 0;
    set_error(err, len, "backend: %s has no project function", path);
    return -1;
}

nabi_run *nabi_run_open(const nabi_run_options *o, char *err, size_t len) {
    nabi_run *r = calloc(1, sizeof *r);
    if (!r) {
        set_error(err, len, "out of memory");
        return NULL;
    }
    if (!o->path || !(r->model_path = strdup(o->path))) {
        set_error(err, len, o->path ? "out of memory" : "the model path is missing");
        goto bad;
    }
    if (!(r->file = nabi_file_open(o->path, err, len))) goto bad;
    const nabi_file_header *h = nabi_file_info(r->file);
    const int tied = (h->flags & NABI_FILE_TIED_EMBED) != 0 && !o->head.path;
    if (open_table(r, "model.embed_tokens.weight", &o->embed, &r->embed, err, len)) goto bad;
    if (tied) {
        r->head = r->embed;
        r->head.map = NULL; /* owned by embed */
    } else if (open_table(r, "lm_head.weight", &o->head, &r->head, err, len)) {
        goto bad;
    }

    const int moe = h->version == NABI_FILE_VERSION_MOE; /* no other version defines the fields */
    if (moe && o->backend) {
        set_error(err, len, "weight backends run 2.125-bit panels only, not a mixture of experts");
        goto bad;
    }
    const nabi_run_shape shape = {
        h->n_layers, h->hidden, h->intermediate, h->heads, h->kv_heads, h->head_dim, h->vocab,
        r->embed.dtype, tied ? 0 : r->head.dtype, o->kv_dtype ? o->kv_dtype : NABI_DTYPE_F16,
        o->embed_on_host != 0, h->max_positions, o->kv_budget_bytes, o->max_seq,
        (h->flags & NABI_FILE_NO_QK_NORM) != 0,
        moe ? h->num_experts : 0, moe ? h->num_experts_per_tok : 0, moe ? h->moe_intermediate : 0, o->pro_kv};
    const char *why = configure(r, &shape);
    if (why) {
        set_error(err, len, "%s", why);
        goto bad;
    }
    r->three = nabi_file_has_3bit(h);
    r->scales = r->three ? nabi3_scales_of_bytes((int)h->panel_bytes) : 0;
    if (r->three && !r->scales) {
        set_error(err, len, "version 3 panel size is not 3.125 or 3.25 bits");
        goto bad;
    }
    if (r->three) {
        r->mem.panels = mul(panel_count(&shape), h->panel_bytes);
        r->mem.device = device_bytes(&r->mem);
        r->pk = NABI3_KMAX;
    } else {
        r->pk = NABI_RUN_SPEC_K;
    }
    if (!r->mem.kv_frames) {
        set_error(err, len, "the KV budget of %llu bytes is smaller than one page (%llu bytes)",
                  (unsigned long long)o->kv_budget_bytes, (unsigned long long)r->mem.kv_page);
        goto bad;
    }
    if (o->kv_hook == nabi_bitrip_hook && r->max_pages > r->mem.kv_frames) {
        if (r->mem.kv_frames < NABI_BITRIP_MIN_FRAMES) {
            set_error(err, len, "Bitrip-KV needs a KV budget of %d pages (%llu bytes) to decode %zu tokens; "
                      "this one holds %llu", NABI_BITRIP_MIN_FRAMES,
                      (unsigned long long)(NABI_BITRIP_MIN_FRAMES * r->mem.kv_page), r->max_seq,
                      (unsigned long long)r->mem.kv_frames);
            goto bad;
        }
    }
    if (o->kv_hook == nabi_bitrip_hook && o->kv_user && r->max_pages > NABI_BITRIP_MAX_PAGES) {
        set_error(err, len, "Bitrip-KV handles at most %d tokens; lower max_seq", NABI_BITRIP_MAX_PAGES * PAGE);
        goto bad;
    }
    r->isa = o->isa < 0 ? nabi_best_isa() : (nabi_isa)o->isa;
    if (r->isa != NABI_ISA_SCALAR && r->isa != nabi_best_isa()) {
        set_error(err, len, "this CPU or build has no such kernel");
        goto bad;
    }
    r->ops = &scalar_ops;
#if NABI_X86
    if (r->isa == NABI_ISA_AVX2) r->ops = &avx2_ops;
#endif
    if (o->sketch_layer >= h->n_layers) {
        set_error(err, len, "sketch_layer is out of range");
        goto bad;
    }
    r->sketch_layer = o->sketch_layer;
    r->eps = (float)h->rms_eps;
    r->hadamard = (h->flags & NABI_FILE_HADAMARD) != 0;
    r->host_tier = o->host_tier != 0;
    r->hook = o->kv_hook;
    r->user = o->kv_user;
    r->threads = 1;
#ifdef _OPENMP
    /* A barrier costs more than a small matrix, and far more on a busy machine. */
    r->threads = o->threads > 0 ? o->threads
                 : r->hidden * r->inter < (size_t)1 << 20 ? 1 : omp_get_max_threads();
#else
    if (o->threads > 0) r->threads = o->threads;
    else if (r->hidden * r->inter >= (size_t)1 << 20) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        r->threads = n > 1 ? (int)n : 1;
    }
#endif
    /* Version 3 shards with pthreads inside the kernel, so a requested count
     * is honoured even when this build has no OpenMP. */
    if (r->three && o->threads > 0) r->threads = o->threads;
    if (r->three && o->threads <= 0 && r->hidden * r->inter >= (size_t)1 << 20) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        r->threads = n > 1 ? (int)n : 1;
    }
    if (o->threads > 0) {
        nabi_cpu_pin_threads(o->threads);
        pin_omp_threads(r->threads);
    }
    if (verify_file(r, r->threads, err, len)) goto bad;

    r->arena = aligned_alloc(64, (size_t)r->mem.scratch);
    r->frames = aligned_alloc(64, ((size_t)r->mem.kv + 63) & ~(size_t)63);
    r->history = calloc(r->max_seq ? r->max_seq : 1, sizeof *r->history);
    if (!r->arena || !r->frames || !r->history) {
        set_error(err, len, "out of memory");
        goto bad;
    }
    place(r, r->arena);
    if (r->pk) {
        const size_t k = (size_t)r->pk;
        size_t widest = r->inter > r->hidden ? r->inter : r->hidden;
        if (r->att > widest) widest = r->att;
        const size_t groups = widest / NABI_COLS;
        const nabi3_moe layer = {.hidden = r->hidden, .inter = r->s.moe_intermediate, .experts = r->s.num_experts,
                                 .top_k = r->s.num_experts_per_tok, .scales = r->scales};
        const size_t moe_bytes = moe ? nabi3_moe_scratch(&layer, r->pk) : 0;
        const size_t bytes = k * (3 * r->hidden + 2 * r->att + 2 * r->kv + 2 * r->inter + groups) *
                                 sizeof(float) +
                             k * widest + k * groups * sizeof(nabi_lut) + 64 + moe_bytes;
        uint8_t *p = r->prefill = aligned_alloc(64, (bytes + 63) & ~(size_t)63);
        if (!p) {
            set_error(err, len, "out of memory");
            goto bad;
        }
        size_t at = 0;
#define TAKE(dst, n)                                                                               \
    do {                                                                                           \
        dst = (void *)(p + at);                                                                    \
        at += ((n) + 63) & ~(size_t)63;                                                            \
    } while (0)
        TAKE(r->bx, k * r->hidden * sizeof(float));
        TAKE(r->bh, k * r->hidden * sizeof(float));
        TAKE(r->bn, k * r->hidden * sizeof(float));
        TAKE(r->bqv, k * r->att * sizeof(float));
        TAKE(r->bout, k * r->att * sizeof(float));
        TAKE(r->bkv, k * r->kv * sizeof(float));
        TAKE(r->bvv, k * r->kv * sizeof(float));
        TAKE(r->bg, k * r->inter * sizeof(float));
        TAKE(r->bu, k * r->inter * sizeof(float));
        TAKE(r->bax, k * groups * sizeof(float));
        TAKE(r->bcodes, k * widest);
        TAKE(r->blut, k * groups * sizeof(nabi_lut));
        if (moe) TAKE(r->moe_scratch, moe_bytes);
#undef TAKE
    }
    r->mscale = nabi_file_rope(h, 0, r->inv_freq);
    for (size_t i = 0; i < r->dim / 2; i++) {
        if (!isfinite(r->inv_freq[i])) {
            set_error(err, len, "the model file has a bad rope_theta (%g)", h->rope_theta);
            goto bad;
        }
    }
    if (r->pro)
        for (size_t p = 0; p < r->max_seq; p++) { /* what turn() does to a key at p */
            nabi_kvq_turn(r->dim, p, r->inv_freq, r->turn + p * r->dim);
            if (r->mscale != 1) for (size_t i = 0; i < r->dim; i++) r->turn[p * r->dim + i] *= r->mscale;
        }
    nabi_run_reset(r);
    if (find_layers(r, err, len)) goto bad;
    if (o->backend && open_backend(r, o->backend, err, len)) goto bad;
    return r;
bad:
    nabi_run_close(r);
    return NULL;
}

void nabi_run_reset(nabi_run *r) {
    for (size_t p = 0; p < r->pages; p++) free(r->slot[p].host);
    r->pos = r->pages = r->resident = 0;
    for (size_t i = 0; i < r->mem.kv_frames; i++)
        r->free_frame[i] = (int32_t)(r->mem.kv_frames - 1 - i); /* frame 0 is handed out first */
    memset(&r->stats, 0, sizeof r->stats);
    memset(r->x, 0, r->hidden * sizeof(float));
    if (r->pro) memset(r->key_mean, 0, r->s.n_layers * r->kv * sizeof(float));
    r->failed = 0;
    r->err[0] = 0;
}

int nabi_run_copy_prefix(nabi_run *dst, const nabi_run *src, uint64_t n) {
    const char *why = NULL;
    if (dst->hook || src->hook) why = "a KV prefix cannot be copied with a KV hook";
    else if (src->failed) why = "the source of the KV prefix has failed";
    else if (n > src->pos) why = "the KV prefix is longer than its source";
    else if (memcmp(nabi_run_info(dst), nabi_run_info(src), sizeof(nabi_file_header)) ||
             dst->s.kv_dtype != src->s.kv_dtype || dst->mem.kv_page != src->mem.kv_page ||
             dst->pro != src->pro)
        why = "the KV prefix belongs to another model or KV format";
    if (why) {
        set_error(dst->err, sizeof dst->err, "%s", why);
        return NABI_RUN_ERROR;
    }
    const size_t pages = (size_t)(n / PAGE + (n % PAGE != 0));
    const int undo = dst->pro && src->pos >= PRO && n < PRO;
    if (n > dst->max_seq || pages > dst->mem.kv_frames || pages > dst->max_pages) return NABI_RUN_KV_FULL;
    if (dst == src) { /* attention ignores the rows after pos until they are overwritten */
        while (dst->pages > pages) {
            const size_t p = --dst->pages;
            free(dst->slot[p].host);
            dst->slot[p].host = NULL;
            if (dst->info[p].in_host) dst->stats.host_bytes -= dst->mem.kv_page;
            dst->free_frame[dst->mem.kv_frames - dst->resident--] = dst->slot[p].frame;
        }
        if (pages && n % PAGE && dst->slot[pages - 1].host) {
            free(dst->slot[pages - 1].host);
            dst->slot[pages - 1].host = NULL;
            dst->info[pages - 1].in_host = 0;
            dst->stats.host_bytes -= dst->mem.kv_page;
        }
        list_visible(dst);
    } else {
        nabi_run_reset(dst);
        memcpy(dst->history, src->history, (size_t)n * sizeof *dst->history);
        for (size_t p = 0; p < pages; p++) {
            open_page(dst); /* cannot fail: the frames were counted */
            memcpy(frame_of(dst, p), frame_of(src, p), dst->mem.kv_page);
        }
        if (dst->pro) {
            memcpy(dst->calib, src->calib, (n < PRO ? (size_t)n : PRO) * dst->s.n_layers * dst->kv * sizeof *dst->calib);
            memcpy(dst->key_mean, src->key_mean, dst->s.n_layers * dst->kv * sizeof *dst->key_mean);
        }
    }
    for (size_t p = 0; p < pages; p++) dst->info[p].complete = (p + 1) * PAGE <= n;
    dst->pos = (size_t)n;
    if (undo && pro_undo(dst, (size_t)n)) return fail(dst, "non-finite key");
    memset(dst->x, 0, dst->hidden * sizeof(float));
    return NABI_RUN_OK;
}

void nabi_run_close(nabi_run *r) {
    if (!r) return;
    if (r->backend.close) r->backend.close(r->backend.ctx);
    if (r->backend_lib) dlclose(r->backend_lib);
    for (size_t p = 0; p < r->pages; p++) free(r->slot[p].host);
    if (r->embed.map) munmap(r->embed.map, r->embed.map_len);
    if (r->head.map) munmap(r->head.map, r->head.map_len);
    nabi_file_close(r->file);
    free(r->frames);
    free(r->arena);
    free(r->prefill);
    free(r->history);
    free(r->model_path);
    free(r);
}

/* ---- CPU KV vault ---------------------------------------------------------- */

enum { VAULT_PAGE = 16, VAULT_DIM = 128 };

static uint32_t rotr32(uint32_t x, int n) { return x >> n | x << (32 - n); }

/* SHA-256 of the model file. CUDA vaults hash the same bytes with OpenSSL. */
static int sha256_file(const char *path, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf[64];
    uint64_t bits = 0;
    size_t fill = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    for (;;) {
        size_t n = fread(buf + fill, 1, sizeof buf - fill, f);
        fill += n;
        bits += (uint64_t)n * 8;
        if (fill < sizeof buf) {
            if (ferror(f)) {
                fclose(f);
                return -1;
            }
            break;
        }
        fill = 0;
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t)buf[4 * i] << 24 | (uint32_t)buf[4 * i + 1] << 16 | (uint32_t)buf[4 * i + 2] << 8 |
                   buf[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ w[i - 15] >> 3;
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ w[i - 2] >> 10;
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f0 = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f0) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g;
            g = f0;
            f0 = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f0;
        h[6] += g;
        h[7] += hh;
    }
    fclose(f);
    buf[fill++] = 0x80;
    if (fill > 56) {
        memset(buf + fill, 0, 64 - fill);
        /* one final padded block, then the length block below */
        uint8_t last[64];
        memcpy(last, buf, 64);
        memset(buf, 0, 64);
        /* process last */
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = (uint32_t)last[4 * i] << 24 | (uint32_t)last[4 * i + 1] << 16 | (uint32_t)last[4 * i + 2] << 8 |
                   last[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ w[i - 15] >> 3;
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ w[i - 2] >> 10;
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f0 = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f0) ^ (~e & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g;
            g = f0;
            f0 = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f0;
        h[6] += g;
        h[7] += hh;
        fill = 0;
    }
    memset(buf + fill, 0, 56 - fill);
    for (int i = 0; i < 8; i++) buf[63 - i] = (uint8_t)(bits >> (8 * i));
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)buf[4 * i] << 24 | (uint32_t)buf[4 * i + 1] << 16 | (uint32_t)buf[4 * i + 2] << 8 | buf[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ w[i - 15] >> 3;
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ w[i - 2] >> 10;
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f0 = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f0) ^ (~e & g);
        uint32_t t1 = hh + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g;
        g = f0;
        f0 = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f0;
    h[6] += g;
    h[7] += hh;
    for (int i = 0; i < 8; i++) {
        out[4 * i] = (uint8_t)(h[i] >> 24);
        out[4 * i + 1] = (uint8_t)(h[i] >> 16);
        out[4 * i + 2] = (uint8_t)(h[i] >> 8);
        out[4 * i + 3] = (uint8_t)h[i];
    }
    return 0;
}

static int vault_quant(const nabi_run *r) {
    return r->s.kv_dtype == NABI_DTYPE_Q4_0 ? 2 : r->s.kv_dtype == NABI_DTYPE_Q8_0 ? 1
           : r->s.kv_dtype == NABI_DTYPE_F16 ? 0 : -1;
}

static size_t vault_block(int quant) {
    return quant == 2 ? (size_t)VAULT_PAGE * (VAULT_DIM / 2 + VAULT_DIM / 32 * 2)
           : quant == 1 ? (size_t)VAULT_PAGE * (VAULT_DIM + VAULT_DIM / 32 * 2)
                        : (size_t)VAULT_PAGE * VAULT_DIM * 2;
}

static int vault_ready(nabi_run *r) {
    if (r->failed) {
        set_error(r->err, sizeof r->err, "KV vault: the engine has failed");
        return -1;
    }
    if (r->dim != VAULT_DIM) {
        set_error(r->err, sizeof r->err, "KV vault needs head_dim 128");
        return -1;
    }
    if (vault_quant(r) < 0) {
        set_error(r->err, sizeof r->err, "KV vault supports FP16, Q8_0 and Q4_0");
        return -1;
    }
    if (!r->digest_ready) {
        if (sha256_file(r->model_path, r->digest)) {
            set_error(r->err, sizeof r->err, "KV vault: model SHA-256 failed");
            return -1;
        }
        r->digest_ready = 1;
    }
    return 0;
}

static void vault_shape(const nabi_run *r, nabi_vault_shape *s) {
    const int quant = vault_quant(r);
    memset(s, 0, sizeof *s);
    memcpy(s->model, r->digest, 32);
    s->layers = r->s.n_layers;
    s->hidden = r->s.hidden;
    s->heads = r->s.heads;
    s->kv_heads = r->s.kv_heads;
    s->dim = (uint32_t)r->dim;
    s->vocab = r->s.vocab;
    s->kv_quant = (uint32_t)quant | (r->pro ? NABI_VAULT_PRO : 0);
    s->page_tokens = VAULT_PAGE;
    s->page_bytes = (uint64_t)r->s.n_layers * 2 * r->kv_heads * vault_block(quant);
    s->mode = (r->hook != NULL) | (r->host_tier ? 2u : 0u);
    s->sketch_layer = r->sketch_layer;
}

/* CPU rows are GGML blocks. A vault block stores every code, then every scale. GGML adds 8 to
 * its 4-bit codes, the vault keeps them signed as the GPU does: flipping bit 3 converts both ways. */
static void pack_q8(const uint8_t *row, uint8_t *codes, uint8_t *scale) {
    for (int g = 0; g < VAULT_DIM / 32; g++, row += 34) {
        memcpy(scale + 2 * g, row, 2);
        memcpy(codes + 32 * g, row + 2, 32);
    }
}

static void unpack_q8(const uint8_t *codes, const uint8_t *scale, uint8_t *row) {
    for (int g = 0; g < VAULT_DIM / 32; g++, row += 34) {
        memcpy(row, scale + 2 * g, 2);
        memcpy(row + 2, codes + 32 * g, 32);
    }
}

static void pack_q4(const uint8_t *row, uint8_t *codes, uint8_t *scale) {
    for (int g = 0; g < VAULT_DIM / 32; g++, row += 18, codes += 16) {
        memcpy(scale + 2 * g, row, 2);
        for (int k = 0; k < 16; k++) {
            const int even = (2 * k) < 16 ? row[2 + 2 * k] & 15 : row[2 + (2 * k - 16)] >> 4;
            const int odd = (2 * k + 1) < 16 ? row[2 + 2 * k + 1] & 15 : row[2 + (2 * k + 1 - 16)] >> 4;
            codes[k] = (uint8_t)((even | odd << 4) ^ 0x88);
        }
    }
}

static void unpack_q4(const uint8_t *codes, const uint8_t *scale, uint8_t *row) {
    for (int g = 0; g < VAULT_DIM / 32; g++, row += 18, codes += 16) {
        uint8_t ch[32];
        memcpy(row, scale + 2 * g, 2);
        for (int k = 0; k < 16; k++) {
            ch[2 * k] = (codes[k] & 15) ^ 8;
            ch[2 * k + 1] = codes[k] >> 4 ^ 8;
        }
        for (int j = 0; j < 16; j++) row[2 + j] = (uint8_t)(ch[j] | ch[j + 16] << 4);
    }
}

static const uint8_t *page_bytes_of(const nabi_run *r, size_t page) {
    return r->info[page].resident ? frame_of(r, page) : r->slot[page].host;
}

static void vault_copy_row(const nabi_run *r, const uint8_t *cpu, size_t token, int quant, uint8_t *block) {
    const size_t local = token % VAULT_PAGE;
    if (!quant) {
        memcpy(block + local * VAULT_DIM * 2, cpu + (token % PAGE) * r->kv_row, VAULT_DIM * 2);
    } else if (quant == 1) {
        pack_q8(cpu + (token % PAGE) * r->kv_row, block + local * VAULT_DIM,
                block + VAULT_PAGE * VAULT_DIM + local * (VAULT_DIM / 32) * 2);
    } else {
        pack_q4(cpu + (token % PAGE) * r->kv_row, block + local * (VAULT_DIM / 2),
                block + VAULT_PAGE * (VAULT_DIM / 2) + local * (VAULT_DIM / 32) * 2);
    }
}

static void cpu_copy_row(nabi_run *r, uint8_t *cpu, size_t token, int quant, const uint8_t *block) {
    const size_t local = token % VAULT_PAGE;
    uint8_t *row = cpu + (token % PAGE) * r->kv_row;
    if (!quant) memcpy(row, block + local * VAULT_DIM * 2, VAULT_DIM * 2);
    else if (quant == 1)
        unpack_q8(block + local * VAULT_DIM, block + VAULT_PAGE * VAULT_DIM + local * (VAULT_DIM / 32) * 2, row);
    else unpack_q4(block + local * (VAULT_DIM / 2), block + VAULT_PAGE * (VAULT_DIM / 2) + local * (VAULT_DIM / 32) * 2, row);
}

static int vault_read(void *ctx, uint32_t index, void *dst) {
    nabi_run *r = ctx;
    const int quant = vault_quant(r);
    const size_t block = vault_block(quant), first = (size_t)index * VAULT_PAGE;
    const size_t live = r->pos - first < VAULT_PAGE ? r->pos - first : VAULT_PAGE;
    const size_t cpu_page = first / PAGE;
    const uint8_t *src = page_bytes_of(r, cpu_page);
    uint8_t *out = dst;
    if (!src || first >= r->pos) return -1;
    const size_t bytes = (size_t)r->s.n_layers * 2 * r->kv_heads * block;
    memset(out, 0, bytes);
    for (unsigned l = 0; l < r->s.n_layers; l++)
        for (int value = 0; value < 2; value++)
            for (size_t head = 0; head < r->kv_heads; head++) {
                uint8_t *dst_block = out + (((size_t)l * 2 + (size_t)value) * r->kv_heads + head) * block;
                const uint8_t *cpu = src + kv_offset(r, l, value, head);
                for (size_t t = 0; t < live; t++) vault_copy_row(r, cpu, first + t, quant, dst_block);
            }
    return 0;
}

static int vault_refuse(nabi_run *r, const char *why) {
    set_error(r->err, sizeof r->err, "%s", why);
    return -1;
}

int nabi_run_vault_save(nabi_run *r, const char *path) {
    if (!path) return vault_refuse(r, "KV vault: missing path");
    if (vault_ready(r)) return -1;
    if (r->pos && !r->history) return vault_refuse(r, "KV vault: missing token history");
    const uint64_t pages = r->pos / VAULT_PAGE + !!(r->pos % VAULT_PAGE);
    if (pages > NABI_KV_MAX_PAGES) return vault_refuse(r, "KV vault: too many pages");
    for (size_t p = 0; p < r->pages; p++)
        if (!r->info[p].resident && !r->info[p].in_host)
            return vault_refuse(r, "KV vault: a dropped page cannot be saved");

    nabi_vault_header h;
    memset(&h, 0, sizeof h);
    vault_shape(r, &h.shape);
    h.pos = r->pos;
    h.query = r->hook ? simhash(r->query_sum, r->kv) : 0;
    h.pages = (uint32_t)pages;
    nabi_kv_page *table = calloc(pages ? pages : 1, sizeof *table);
    if (!table) return vault_refuse(r, "KV vault: out of memory");
    for (uint32_t i = 0; i < h.pages; i++) {
        const size_t cpu = (size_t)i * VAULT_PAGE / PAGE;
        table[i] = r->info[cpu];
        table[i].complete = (uint8_t)(i < r->pos / VAULT_PAGE);
        if (!table[i].complete) {
            table[i].resident = 1;
            table[i].in_host = 0;
        }
        /* 16-token pages do not share the CPU sketch of a 64-token page. */
        if (!table[i].complete || (i + 1) * VAULT_PAGE % PAGE) table[i].sketch = 0;
    }
    const nabi_vault_view v = {.header = &h, .table = table, .key_sum = r->key_sum, .tokens = r->history,
                               .key_mean = r->key_mean, .calib = r->calib};
    const int rc = nabi_vault_save(path, &v, vault_read, r, r->err, sizeof r->err);
    free(table);
    return rc;
}

static int vault_restore(nabi_run *r, const nabi_vault_view *v) {
    const int quant = vault_quant(r);
    const size_t block = vault_block(quant);
    const uint8_t *src = v->payload;
    nabi_run_reset(r);
    for (uint32_t i = 0; i < v->header->pages; i++) {
        const nabi_kv_page *p = v->table + i;
        const size_t first = (size_t)i * VAULT_PAGE;
        if ((first % PAGE) == 0) {
            if (open_page(r)) return -1;
            r->info[r->pages - 1] = *p;
            r->info[r->pages - 1].complete = 0;
            if (p->in_host && !p->resident) {
                /* open_page took a frame; release it and keep a host copy. */
                r->free_frame[r->mem.kv_frames - r->resident--] = r->slot[r->pages - 1].frame;
                r->slot[r->pages - 1].frame = -1;
                r->info[r->pages - 1].resident = 0;
                if (!(r->slot[r->pages - 1].host = malloc(r->mem.kv_page))) return -1;
                memset(r->slot[r->pages - 1].host, 0, r->mem.kv_page);
                r->stats.host_bytes += r->mem.kv_page;
            } else {
                memset(frame_of(r, r->pages - 1), 0, r->mem.kv_page);
                if (p->in_host) {
                    if (!(r->slot[r->pages - 1].host = malloc(r->mem.kv_page))) return -1;
                    r->info[r->pages - 1].in_host = 1;
                    r->stats.host_bytes += r->mem.kv_page;
                }
            }
        }
        if (!p->resident && !p->in_host) return -1;
        uint8_t *dst = p->resident ? frame_of(r, r->pages - 1) : r->slot[r->pages - 1].host;
        const size_t live = v->header->pos - first < VAULT_PAGE ? (size_t)(v->header->pos - first) : VAULT_PAGE;
        for (unsigned l = 0; l < r->s.n_layers; l++)
            for (int value = 0; value < 2; value++)
                for (size_t head = 0; head < r->kv_heads; head++) {
                    const uint8_t *blk = src + (((size_t)l * 2 + (size_t)value) * r->kv_heads + head) * block;
                    uint8_t *cpu = dst + kv_offset(r, l, value, head);
                    for (size_t t = 0; t < live; t++) cpu_copy_row(r, cpu, first + t, quant, blk);
                }
        src += v->header->shape.page_bytes;
        if (p->resident && p->in_host)
            memcpy(r->slot[r->pages - 1].host, frame_of(r, r->pages - 1), r->mem.kv_page);
        if (v->header->pos >= first + VAULT_PAGE && (first + VAULT_PAGE) % PAGE == 0) {
            r->info[r->pages - 1].complete = 1;
            r->info[r->pages - 1].sketch = p->sketch;
            r->info[r->pages - 1].mass = p->mass;
        }
    }
    r->pos = (size_t)v->header->pos;
    if (r->pos) memcpy(r->history, v->tokens, r->pos * sizeof *r->history);
    if (v->key_sum) memcpy(r->key_sum, v->key_sum, r->kv * sizeof(float));
    if (r->pro) {
        memcpy(r->key_mean, v->key_mean, r->s.n_layers * r->kv * sizeof(float));
        memcpy(r->calib, v->calib, v->mean->rows * r->s.n_layers * r->kv * sizeof *r->calib);
    }
    list_visible(r);
    return 0;
}

int nabi_run_vault_load(nabi_run *r, const char *path, const uint32_t *prompt, size_t n, uint64_t *restored) {
    if (!path || !restored) return vault_refuse(r, "KV vault: missing path");
    if (vault_ready(r)) return -1;
    nabi_vault_shape shape;
    vault_shape(r, &shape);
    nabi_vault_view v;
    char err[256];
    const uint32_t frames = (uint32_t)(r->mem.kv_frames * (PAGE / VAULT_PAGE));
    if (nabi_vault_map(path, &shape, r->max_seq, frames, &v, err, sizeof err)) return vault_refuse(r, err);
    if (prompt && (v.header->pos > n || memcmp(prompt, v.tokens, (size_t)v.header->pos * 4))) {
        nabi_vault_unmap(&v);
        return vault_refuse(r, "KV vault: prompt prefix mismatch");
    }
    for (uint32_t i = 0; i < v.header->pages; i++) {
        const nabi_kv_page *p = v.table + i;
        if (i && (i % (PAGE / VAULT_PAGE)) &&
            (p->resident != v.table[i - 1].resident || p->in_host != v.table[i - 1].in_host)) {
            nabi_vault_unmap(&v);
            return vault_refuse(r, "KV vault: a 64-token CPU page is split across residencies");
        }
    }
    if (vault_restore(r, &v)) {
        nabi_vault_unmap(&v);
        return fail(r, "KV vault: restore failed");
    }
    *restored = r->pos;
    nabi_vault_unmap(&v);
    r->err[0] = 0;
    return 0;
}

const char *nabi_run_error(const nabi_run *r) { return r->err; }
const nabi_file_header *nabi_run_info(const nabi_run *r) { return nabi_file_info(r->file); }
uint64_t nabi_run_position(const nabi_run *r) { return r->pos; }
const float *nabi_run_hidden(const nabi_run *r) { return r->x; }
void nabi_run_get_memory(const nabi_run *r, nabi_run_memory *out) { *out = r->mem; }

void nabi_run_get_stats(const nabi_run *r, nabi_run_stats *out) {
    *out = r->stats;
    out->pages = r->pages;
    out->resident = r->resident;
}

/* ---- Bitrip-KV ----------------------------------------------------------------------------- */

/* The binary interface of bitrip/kv_controller/kv_kernel.h. */
typedef struct {
    uint16_t page, mass; /* mass in 1/256 of the step's attention */
} bitrip_hit;

enum { BITRIP_SINK = 1, BITRIP_MAX_PREFETCH = 4 };
#define BITRIP_HIT 0.01f /* smallest share that counts as a hit, as in its training traces */

struct nabi_bitrip {
    void *lib, *state;
    uint32_t pages; /* complete pages the controller knows */
    void (*init)(void *);
    int (*append)(void *, uint64_t, uint8_t);
    void (*step)(void *, uint64_t, const bitrip_hit *, uint32_t, uint32_t, uint32_t, nabi_kv_plan *);
    bitrip_hit hits[NABI_BITRIP_MAX_PAGES];
};

nabi_bitrip *nabi_bitrip_open(const char *library, char *err, size_t len) {
    nabi_bitrip *b = calloc(1, sizeof *b);
    uint32_t (*state_bytes)(void) = NULL;
    if (!b) {
        set_error(err, len, "out of memory");
        return NULL;
    }
    if (!(b->lib = dlopen(library, RTLD_NOW | RTLD_LOCAL))) {
        set_error(err, len, "Bitrip-KV: %s", dlerror());
        goto bad;
    }
    *(void **)&b->init = dlsym(b->lib, "kv_init");
    *(void **)&b->append = dlsym(b->lib, "kv_append");
    *(void **)&b->step = dlsym(b->lib, "kv_step");
    *(void **)&state_bytes = dlsym(b->lib, "kv_state_bytes");
    if (!b->init || !b->append || !b->step || !state_bytes) {
        set_error(err, len, "Bitrip-KV: %s lacks the kv_* functions", library);
        goto bad;
    }
    if (!(b->state = aligned_alloc(64, ((size_t)state_bytes() + 63) & ~(size_t)63))) {
        set_error(err, len, "out of memory");
        goto bad;
    }
    b->init(b->state);
    return b;
bad:
    nabi_bitrip_close(b);
    return NULL;
}

void nabi_bitrip_close(nabi_bitrip *b) {
    if (!b) return;
    free(b->state);
    if (b->lib) dlclose(b->lib);
    free(b);
}

/* The controller sees complete pages only and may keep all frames but one, which belongs to
 * the open page. It never evicts its two newest pages, hence at least four frames. With
 * fewer it cannot page; nabi_run_open() has made sure that it does not need to. */
int nabi_bitrip_hook(void *user, const nabi_kv_view *v, nabi_kv_plan *plan) {
    if (!user) return nabi_tiered_plan(v, NULL, plan);
    nabi_bitrip *b = user;
    const uint32_t complete = v->pages - !v->page[v->pages - 1].complete;
    if (v->frames < NABI_BITRIP_MIN_FRAMES) return 0;
    if (complete > NABI_BITRIP_MAX_PAGES) return -1;
    if (complete < b->pages) { /* nabi_run_reset() */
        b->init(b->state);
        b->pages = 0;
    }
    for (; b->pages < complete; b->pages++)
        if (b->append(b->state, v->page[b->pages].sketch, b->pages ? 0 : BITRIP_SINK) < 0) return -1;
    if (!complete) return 0;

    uint32_t n = 0;
    for (uint32_t p = 0; p < complete; p++)
        if (v->page[p].resident && v->page[p].mass >= BITRIP_HIT) {
            const int mass = (int)(v->page[p].mass * 256);
            b->hits[n++] = (bitrip_hit){(uint16_t)p, (uint16_t)(mass > 255 ? 255 : mass)};
        }
    b->step(b->state, v->query, b->hits, n, v->frames - 1, v->host_tier ? BITRIP_MAX_PREFETCH : 0, plan);
    return 0;
}
