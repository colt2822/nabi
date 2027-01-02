/* Single-token dense decoder block (Qwen3, Llama 3, Mistral, Ministral 3) on NABI panels, run in place from a mapped .nabi file.
 *
 *     h = x + O(attention(Q(n), K(n), V(n)))        n = input_layernorm(x)
 *     y = h + down(silu(gate(m)) * up(m))           m = post_attention_layernorm(h)
 *
 * Projections that share an input (q/k/v, gate/up) share its rotation and tables. In a version 4 file the
 * MLP is a mixture of experts, nabi3_moe_ffn(). */
#include "nabi_block.h"
#include "nabi_3bit_cpu.h"
#include "nabi_rope.h"

#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(NABI_NO_SIMD)
#define NABI_X86 1
#include <immintrin.h>
#define AVX2_FN __attribute__((target("avx2,fma,f16c")))
#else
#define NABI_X86 0
#endif

static void set_error(char *err, size_t len, const char *fmt, ...) {
    if (!err || !len) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, len, fmt, ap);
    va_end(ap);
}

/* ---- file ---------------------------------------------------------------- */

struct nabi_file {
    const uint8_t *base;
    size_t size;
    const nabi_file_header *head;
    const nabi_file_tensor *toc;
};

static const char *check_header(const nabi_file_header *h, uint64_t size) {
    const uint32_t cap = 1u << 24; /* keeps every size product inside 64 bits */
    if (memcmp(h->magic, NABI_FILE_MAGIC, 8)) return "not a .nabi file";
    if (h->endian != NABI_FILE_ENDIAN) return "wrong byte order";
    const int three = nabi_file_has_3bit(h);
    if (h->version != NABI_FILE_VERSION && !three) return "unsupported version";
    if (h->flags & ~(uint32_t)NABI_FILE_FLAGS) return "unknown flags"; /* they may change the forward pass */
    if (h->header_bytes != sizeof *h || h->tensor_bytes != sizeof(nabi_file_tensor) ||
        h->panel_rows != NABI_ROWS || h->panel_cols != NABI_COLS ||
        (three ? h->panel_bytes != NABI_P3125_BYTES && h->panel_bytes != NABI_P3250_BYTES
               : h->panel_bytes != NABI_PANEL_BYTES) || h->align != NABI_FILE_ALIGN)
        return "unexpected record or panel size";
    if (h->file_bytes != size) return "file is truncated or has trailing data";
    if (h->toc_offset != sizeof *h || h->data_offset % NABI_FILE_ALIGN || h->data_offset > size ||
        sizeof *h + (uint64_t)h->n_tensors * sizeof(nabi_file_tensor) > h->data_offset)
        return "bad tensor table";
    if (!h->n_layers || !h->hidden || !h->intermediate || !h->heads || !h->kv_heads ||
        !h->head_dim || h->hidden > cap || h->intermediate > cap || h->heads > cap ||
        h->head_dim > cap || (uint64_t)h->heads * h->head_dim > cap)
        return "bad dimensions";
    if (h->hidden % NABI_COLS || h->intermediate % NABI_COLS ||
        h->heads * h->head_dim % NABI_COLS || h->heads % h->kv_heads || h->head_dim % 2 ||
        h->kv_heads * h->head_dim % NABI_ROWS)
        return "dimensions do not fit 32x128 panels";
    if (!(h->rms_eps >= 0) || !(h->rope_theta > 0)) return "bad rms_eps or rope_theta";
    if (h->flags & NABI_FILE_YARN) {
        if (h->version == NABI_FILE_VERSION_MOE) return "YaRN and experts need the same header fields";
        const double v[] = {h->rope_theta, h->yarn_factor, h->yarn_beta_fast, h->yarn_beta_slow,
                            h->yarn_mscale, h->yarn_mscale_all_dim, h->query_beta};
        for (size_t i = 0; i < sizeof v / sizeof *v; i++)
            if (!(v[i] >= 0) || !isfinite((float)v[i])) return "bad YaRN parameters";
        if (!h->yarn_original || !(h->rope_theta > 1) || !(h->yarn_factor >= 1) || !(h->yarn_beta_slow > 0) ||
            !(h->yarn_beta_fast > h->yarn_beta_slow))
            return "bad YaRN parameters";
    }
    if (h->version == NABI_FILE_VERSION_MOE) { /* other versions never defined these fields */
        if (!h->num_experts || h->num_experts > NABI_MOE_EXPERTS_MAX || !h->num_experts_per_tok ||
            h->num_experts_per_tok > NABI_MOE_TOP_K_MAX || h->num_experts_per_tok > h->num_experts)
            return "bad number of experts";
        if (!h->moe_intermediate || h->moe_intermediate % NABI_COLS ||
            (uint64_t)h->num_experts_per_tok * h->moe_intermediate != h->intermediate)
            return "bad expert size";
        for (size_t i = 0; i < sizeof h->moe_reserved; i++)
            if (h->moe_reserved[i]) return "reserved header bytes are not zero";
    }
    return NULL;
}

static const char *check_tensor(const nabi_file_header *h, const nabi_file_tensor *t) {
    uint64_t want, panel = NABI_PANEL_BYTES;
    if (!memchr(t->name, 0, sizeof t->name)) return "unterminated name";
    if (t->offset % NABI_FILE_ALIGN || t->offset < h->data_offset || t->offset > h->file_bytes ||
        t->bytes > h->file_bytes - t->offset)
        return "data out of bounds or misaligned";
    if (!t->rows || !t->cols || t->rows > UINT32_MAX || t->cols > UINT32_MAX / 4) return "bad shape";
    switch (t->dtype) {
    case NABI_DTYPE_P3125:
    case NABI_DTYPE_P3250:
        panel = t->dtype == NABI_DTYPE_P3125 ? NABI_P3125_BYTES : NABI_P3250_BYTES;
        if (!nabi_file_has_3bit(h) || h->panel_bytes != panel) return "3-bit panels do not match the header";
        /* fall through */
    case NABI_DTYPE_PANELS:
        if (t->rows % NABI_ROWS || t->cols % NABI_COLS) return "shape does not fit panels";
        /* Divided first: the product with the panel size could exceed 64 bits. */
        if (t->bytes % panel) return "size does not match shape";
        return t->bytes / panel == (t->rows / NABI_ROWS) * (t->cols / NABI_COLS)
                   ? NULL
                   : "size does not match shape";
    case NABI_DTYPE_F32: want = t->rows * t->cols * 4; break;
    case NABI_DTYPE_F16:
    case NABI_DTYPE_BF16: want = t->rows * t->cols * 2; break;
    case NABI_DTYPE_Q4_0:
    case NABI_DTYPE_Q8_0:
        if (t->cols % 32) return "shape does not fit blocks of 32";
        want = t->rows * (t->cols / 32) * (t->dtype == NABI_DTYPE_Q4_0 ? 18 : 34);
        break;
    default: return "unknown dtype";
    }
    return want == t->bytes ? NULL : "size does not match shape";
}

nabi_file *nabi_file_open(const char *path, char *err, size_t err_len) {
    struct stat st;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0 || fstat(fd, &st)) {
        set_error(err, err_len, "%s: cannot open", path);
        if (fd >= 0) close(fd);
        return NULL;
    }
    if (st.st_size < (off_t)sizeof(nabi_file_header)) {
        set_error(err, err_len, "%s: not a .nabi file", path);
        close(fd);
        return NULL;
    }
    size_t size = (size_t)st.st_size;
    void *base = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        set_error(err, err_len, "%s: mmap failed", path);
        return NULL;
    }
    const nabi_file_header *h = base;
    const char *why = check_header(h, size);
    if (why) set_error(err, err_len, "%s: %s", path, why);

    const nabi_file_tensor *toc = (const void *)((const uint8_t *)base + sizeof *h);
    for (uint32_t i = 0; !why && i < h->n_tensors; i++)
        if ((why = check_tensor(h, &toc[i])))
            set_error(err, err_len, "%s: tensor %u: %s", path, i, why);

    nabi_file *f = why ? NULL : malloc(sizeof *f);
    if (!f) {
        if (!why) set_error(err, err_len, "out of memory");
        munmap(base, size);
        return NULL;
    }
    *f = (nabi_file){base, size, h, toc};
    return f;
}

void nabi_file_close(nabi_file *f) {
    if (!f) return;
    munmap((void *)(uintptr_t)f->base, f->size);
    free(f);
}

const nabi_file_header *nabi_file_info(const nabi_file *f) { return f->head; }

const nabi_file_tensor *nabi_file_find(const nabi_file *f, const char *name) {
    for (uint32_t i = 0; i < f->head->n_tensors; i++)
        if (!strcmp(f->toc[i].name, name)) return &f->toc[i];
    return NULL;
}

const void *nabi_file_data(const nabi_file *f, const nabi_file_tensor *t) {
    return f->base + t->offset;
}

/* ---- vector helpers -------------------------------------------------------- */

/* y[r] += dot[r] * (gamma[r] * ax), one fused rounding: nabi_run_panels()' epilogue. */
static void add_scaled_scalar(const int16_t *dot, const uint16_t *gamma, float ax, float *y) {
    for (int r = 0; r < NABI_ROWS; r++)
        y[r] = fmaf((float)dot[r], nabi_f16_to_f32(gamma[r]) * ax, y[r]);
}

static float dot_scalar(const float *a, const float *b, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static void axpy_scalar(float s, const float *x, float *y, size_t n) {
    for (size_t i = 0; i < n; i++) y[i] += s * x[i];
}

#if NABI_X86
AVX2_FN static void add_scaled_avx2(const int16_t *dot, const uint16_t *gamma, float ax, float *y) {
    const __m256 scale = _mm256_set1_ps(ax);
    for (int r = 0; r < NABI_ROWS; r += 8) {
        __m128i d16 = _mm_loadu_si128((const __m128i *)(const void *)(dot + r));
        __m128i g16 = _mm_loadu_si128((const __m128i *)(const void *)(gamma + r));
        __m256 d = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(d16));
        __m256 g = _mm256_mul_ps(_mm256_cvtph_ps(g16), scale);
        _mm256_storeu_ps(y + r, _mm256_fmadd_ps(d, g, _mm256_loadu_ps(y + r)));
    }
}

AVX2_FN static float dot_avx2(const float *a, const float *b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    float sum = _mm_cvtss_f32(_mm_add_ss(q, _mm_movehdup_ps(q)));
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

AVX2_FN static int32_t q8_dot32_avx2(const int8_t *a, const int8_t *b) {
    const __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)a));
    const __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(a + 16)));
    const __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)b));
    const __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(b + 16)));
    __m256i s = _mm256_add_epi32(_mm256_madd_epi16(a0, b0), _mm256_madd_epi16(a1, b1));
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4e));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1));
    return _mm_cvtsi128_si32(t);
}

/* Element-wise: no float reduction, and no FMA, so the bits match the scalar axpy. */
AVX2_FN static void q8_axpy32_avx2(float s, const int8_t *code, float *y) {
    const __m256 vs = _mm256_set1_ps(s);
    for (int i = 0; i < 32; i += 8) {
        const __m128i c = _mm_loadl_epi64((const __m128i *)(const void *)(code + i));
        const __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c));
        const __m256 p = _mm256_mul_ps(vs, v);
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), p));
    }
}
#endif

enum { Q8_BLOCK = 32, Q8_BYTES = 34 };

size_t nabi_q8_0_row_bytes(size_t dim) {
    return dim && dim % Q8_BLOCK == 0 ? (dim / Q8_BLOCK) * Q8_BYTES : 0;
}

int nabi_q8_0_quantize(const float *x, size_t dim, void *row) {
    if (!x || !row || !nabi_q8_0_row_bytes(dim)) return -1;
    uint8_t *out = row;
    for (size_t b = 0; b < dim; b += Q8_BLOCK, x += Q8_BLOCK, out += Q8_BYTES) {
        float amax = 0;
        for (int i = 0; i < Q8_BLOCK; i++) {
            const float a = fabsf(x[i]);
            if (!(a <= FLT_MAX)) return -1;
            if (a > amax) amax = a;
        }
        const float scale = amax / 127.0f;
        const uint16_t hs = nabi_f32_to_f16(scale);
        memcpy(out, &hs, 2);
        if (scale == 0) {
            memset(out + 2, 0, Q8_BLOCK);
            continue;
        }
        const float inv = 1.0f / scale;
        for (int i = 0; i < Q8_BLOCK; i++) {
            long v = lrintf(x[i] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            out[2 + i] = (uint8_t)(int8_t)v;
        }
    }
    return 0;
}

static int32_t q8_dot32_scalar(const int8_t *a, const int8_t *b) {
    int32_t s = 0;
    for (int i = 0; i < Q8_BLOCK; i++) s += (int32_t)a[i] * b[i];
    return s;
}

static void q8_axpy32_scalar(float s, const int8_t *code, float *y) {
    for (int i = 0; i < Q8_BLOCK; i++) y[i] += s * (float)code[i];
}

float nabi_q8_0_dot(nabi_isa isa, const void *query, const void *key, size_t dim) {
    const size_t row = nabi_q8_0_row_bytes(dim);
    if (!query || !key || !row) return NAN;
    const uint8_t *q = query, *k = key;
    float sum = 0;
    for (size_t b = 0; b < dim; b += Q8_BLOCK, q += Q8_BYTES, k += Q8_BYTES) {
        uint16_t qs, ks;
        memcpy(&qs, q, 2);
        memcpy(&ks, k, 2);
        int32_t dot;
#if NABI_X86
        if (isa == NABI_ISA_AVX2)
            dot = q8_dot32_avx2((const int8_t *)(q + 2), (const int8_t *)(k + 2));
        else
#endif
            dot = q8_dot32_scalar((const int8_t *)(q + 2), (const int8_t *)(k + 2));
        sum += (nabi_f16_to_f32(qs) * nabi_f16_to_f32(ks)) * (float)dot;
    }
    return sum;
}

void nabi_q8_0_axpy(nabi_isa isa, float weight, const void *value, size_t dim, float *y) {
    const size_t row = nabi_q8_0_row_bytes(dim);
    if (!value || !y || !row) return;
    const uint8_t *v = value;
    for (size_t b = 0; b < dim; b += Q8_BLOCK, v += Q8_BYTES, y += Q8_BLOCK) {
        uint16_t hs;
        memcpy(&hs, v, 2);
        const float s = weight * nabi_f16_to_f32(hs);
#if NABI_X86
        if (isa == NABI_ISA_AVX2) q8_axpy32_avx2(s, (const int8_t *)(v + 2), y);
        else
#endif
            q8_axpy32_scalar(s, (const int8_t *)(v + 2), y);
    }
}

int nabi_q8_0_attend(nabi_isa isa, const float *query, const void *keys, const void *values,
                     size_t n, size_t dim, float *out) {
    const size_t row = nabi_q8_0_row_bytes(dim);
    if (!query || !keys || !values || !out || !n || !row) return -1;
    uint8_t qrow[Q8_BYTES * (512 / Q8_BLOCK)];
    if (dim > 512 || nabi_q8_0_quantize(query, dim, qrow)) return -1;
    float *score = malloc(n * sizeof(float));
    if (!score) return -1;
    const float scale = 1.0f / sqrtf((float)dim);
    const uint8_t *k = keys, *v = values;
    float max = -INFINITY, total = 0;
    for (size_t t = 0; t < n; t++) {
        score[t] = nabi_q8_0_dot(isa, qrow, k + t * row, dim) * scale;
        if (score[t] > max) max = score[t];
    }
    for (size_t t = 0; t < n; t++) total += score[t] = expf(score[t] - max);
    memset(out, 0, dim * sizeof *out);
    for (size_t t = 0; t < n; t++) nabi_q8_0_axpy(isa, score[t] / total, v + t * row, dim, out);
    free(score);
    return 0;
}

enum { Q4_BLOCK = 32, Q4_BYTES = 18 };

size_t nabi_q4_0_row_bytes(size_t dim) {
    return dim && dim % Q4_BLOCK == 0 ? (dim / Q4_BLOCK) * Q4_BYTES : 0;
}

int nabi_q4_0_quantize(const float *x, size_t dim, void *row) {
    if (!x || !row || !nabi_q4_0_row_bytes(dim)) return -1;
    uint8_t *out = row;
    for (size_t b = 0; b < dim; b += Q4_BLOCK, x += Q4_BLOCK, out += Q4_BYTES) {
        float amax = 0, peak = 0;
        for (int i = 0; i < Q4_BLOCK; i++) {
            const float a = fabsf(x[i]);
            if (!(a <= FLT_MAX)) return -1;
            if (a > amax) {
                amax = a;
                peak = x[i];
            }
        }
        const float scale = peak / -8.0f;
        const uint16_t hs = nabi_f32_to_f16(scale);
        memcpy(out, &hs, 2);
        const float d = nabi_f16_to_f32(hs);
        if (d == 0) {
            memset(out + 2, 0x88, Q4_BLOCK / 2); /* nibble 8 decodes to 0 */
            continue;
        }
        const float id = 1.0f / d;
        for (int i = 0; i < Q4_BLOCK / 2; i++) {
            int lo = (int)(x[i] * id + 8.5f);
            int hi = (int)(x[i + Q4_BLOCK / 2] * id + 8.5f);
            if (lo < 0) lo = 0;
            if (lo > 15) lo = 15;
            if (hi < 0) hi = 0;
            if (hi > 15) hi = 15;
            out[2 + i] = (uint8_t)(lo | hi << 4);
        }
    }
    return 0;
}

static int32_t q4_dot32_scalar(const int8_t *q, const uint8_t *qs) {
    int32_t s = 0;
    for (int i = 0; i < Q4_BLOCK / 2; i++) {
        s += (int32_t)q[i] * ((qs[i] & 15) - 8);
        s += (int32_t)q[i + Q4_BLOCK / 2] * ((qs[i] >> 4) - 8);
    }
    return s;
}

static void q4_axpy32_scalar(float s, const uint8_t *qs, float *y) {
    for (int i = 0; i < Q4_BLOCK / 2; i++) {
        y[i] += s * (float)((qs[i] & 15) - 8);
        y[i + Q4_BLOCK / 2] += s * (float)((qs[i] >> 4) - 8);
    }
}

#if NABI_X86
AVX2_FN static int32_t q4_dot32_avx2(const int8_t *q, const uint8_t *qs) {
    const __m128i raw = _mm_loadu_si128((const __m128i *)(const void *)qs);
    const __m128i nib = _mm_set1_epi8(0x0f);
    const __m128i bias = _mm_set1_epi8(8);
    const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, nib), bias);
    const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), nib), bias);
    const __m256i k = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
    const __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)q);
    /* maddubs is unsigned * signed: |k| * sign(q, k), then pairwise to int32. */
    const __m256i ax = _mm256_sign_epi8(k, k);
    const __m256i sy = _mm256_sign_epi8(v, k);
    const __m256i p16 = _mm256_maddubs_epi16(ax, sy);
    __m256i s = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4e));
    t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1));
    return _mm_cvtsi128_si32(t);
}

AVX2_FN static void q4_axpy32_avx2(float s, const uint8_t *qs, float *y) {
    int8_t code[Q4_BLOCK];
    const __m128i raw = _mm_loadu_si128((const __m128i *)(const void *)qs);
    const __m128i nib = _mm_set1_epi8(0x0f);
    const __m128i bias = _mm_set1_epi8(8);
    _mm_storeu_si128((__m128i *)(void *)code, _mm_sub_epi8(_mm_and_si128(raw, nib), bias));
    _mm_storeu_si128((__m128i *)(void *)(code + 16),
                     _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), nib), bias));
    q8_axpy32_avx2(s, code, y);
}
#endif

float nabi_q4_0_dot(nabi_isa isa, const void *query, const void *key, size_t dim) {
    const size_t qrow = nabi_q8_0_row_bytes(dim), krow = nabi_q4_0_row_bytes(dim);
    if (!query || !key || !qrow || !krow) return NAN;
    const uint8_t *q = query, *k = key;
    float sum = 0;
    for (size_t b = 0; b < dim; b += Q4_BLOCK, q += Q8_BYTES, k += Q4_BYTES) {
        uint16_t qs, ks;
        memcpy(&qs, q, 2);
        memcpy(&ks, k, 2);
        int32_t dot;
#if NABI_X86
        if (isa == NABI_ISA_AVX2) dot = q4_dot32_avx2((const int8_t *)(q + 2), k + 2);
        else
#endif
            dot = q4_dot32_scalar((const int8_t *)(q + 2), k + 2);
        sum += (nabi_f16_to_f32(qs) * nabi_f16_to_f32(ks)) * (float)dot;
    }
    return sum;
}

void nabi_q4_0_axpy(nabi_isa isa, float weight, const void *value, size_t dim, float *y) {
    const size_t row = nabi_q4_0_row_bytes(dim);
    if (!value || !y || !row) return;
    const uint8_t *v = value;
    for (size_t b = 0; b < dim; b += Q4_BLOCK, v += Q4_BYTES, y += Q4_BLOCK) {
        uint16_t hs;
        memcpy(&hs, v, 2);
        const float s = weight * nabi_f16_to_f32(hs);
#if NABI_X86
        if (isa == NABI_ISA_AVX2) q4_axpy32_avx2(s, v + 2, y);
        else
#endif
            q4_axpy32_scalar(s, v + 2, y);
    }
}

int nabi_q4_0_attend(nabi_isa isa, const float *query, const void *keys, const void *values,
                     size_t n, size_t dim, float *out) {
    const size_t krow = nabi_q4_0_row_bytes(dim), qbytes = nabi_q8_0_row_bytes(dim);
    if (!query || !keys || !values || !out || !n || !krow) return -1;
    uint8_t qrow[Q8_BYTES * (512 / Q8_BLOCK)];
    if (dim > 512 || nabi_q8_0_quantize(query, dim, qrow) || qbytes == 0) return -1;
    float *score = malloc(n * sizeof(float));
    if (!score) return -1;
    const float scale = 1.0f / sqrtf((float)dim);
    const uint8_t *k = keys, *v = values;
    float max = -INFINITY, total = 0;
    for (size_t t = 0; t < n; t++) {
        score[t] = nabi_q4_0_dot(isa, qrow, k + t * krow, dim) * scale;
        if (score[t] > max) max = score[t];
    }
    for (size_t t = 0; t < n; t++) total += score[t] = expf(score[t] - max);
    memset(out, 0, dim * sizeof *out);
    for (size_t t = 0; t < n; t++) nabi_q4_0_axpy(isa, score[t] / total, v + t * krow, dim, out);
    free(score);
    return 0;
}

void nabi_cpu_pin_threads(int threads) {
    if (threads <= 0) return;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) n = 1;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
    sched_setaffinity(0, sizeof set, &set);
    (void)threads;
}

/* ---- block ----------------------------------------------------------------- */

struct nabi_block {
    size_t hidden, inter, heads, kv_heads, head_dim, max_seq, pos;
    float eps, mscale;           /* mscale: of cos and sin; not 1 only with YaRN */
    const nabi_file_header *head; /* for the scale of the queries */
    int hadamard;
    nabi_isa isa;
    void (*add_scaled)(const int16_t *, const uint16_t *, float, float *);
    float (*dot)(const float *, const float *, size_t);
    void (*axpy)(float, const float *, float *, size_t);

    const void *q, *k, *v, *o, *gate, *up, *down; /* into the mapped file */
    const float *norm_in, *norm_post, *norm_q, *norm_k; /* the last two are NULL without QK norms */
    int three, scales; /* versions 3 and 4: INT8 activations and 3-bit panels */
    nabi3_moe moe;     /* version 4, else experts = 0: replaces gate, up and down */
    void *moe_scratch;

    void *arena; /* everything below */
    nabi_lut *lut;
    int8_t *qcode;                  /* version 3 activation codes */
    float *ax;                      /* activation scale of each input group */
    void *k_cache, *v_cache;        /* [kv_heads][max_seq][kv_row], F32, Q8_0 or Q4_0 */
    size_t kv_row;                  /* bytes of one cached key or value */
    int kv_fmt;                     /* 0 F32, 1 Q8_0, 2 Q4_0 */
    float *inv_freq, *cos, *sin;    /* [head_dim / 2] */
    float *h, *n, *qv, *kv, *vv, *att, *score, *g, *u, *ktmp;
    int8_t *trace, *trace_next;
};

/* Orthonormal Walsh-Hadamard transform in Sylvester order. */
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

/* Rotate and round an input vector, and build its tables. */
static void load_input(nabi_block *b, const float *x, size_t cols) {
    for (size_t g = 0; g < cols / NABI_COLS; g++) {
        float z[NABI_COLS];
        int8_t code[NABI_COLS];
        memcpy(z, x + g * NABI_COLS, sizeof z);
        if (b->hadamard) hadamard128(z);
        if (b->three) {
            b->ax[g] = nabi3_quantize_activations(z, code);
            memcpy(b->qcode + g * NABI_COLS, code, sizeof code);
        } else {
            b->ax[g] = nabi_quantize_activations(z, code);
            nabi_build_lut_isa(b->isa, &b->lut[g], code); /* cannot fail: codes are bounded */
        }
        if (b->trace_next) {
            memcpy(b->trace_next, code, sizeof code);
            b->trace_next += NABI_COLS;
        }
    }
}

/* y = W * (the vector given to load_input) */
static void project(const nabi_block *b, const void *p, size_t rows, size_t cols, float *y) {
    if (b->three) {
        nabi3_gemm_q(b->isa, p, b->scales, rows, cols, b->qcode, b->ax, 1, y, 1);
        return;
    }
    const nabi_panel *panel = p;
    memset(y, 0, rows * sizeof *y);
    for (size_t g = 0; g < cols / NABI_COLS; g++) {
        const nabi_lut *lut = &b->lut[g];
        for (size_t r = 0; r < rows; r += NABI_ROWS, panel++) {
            _Alignas(32) int16_t dot[1][NABI_ROWS];
            nabi_panel_dot_isa(b->isa, panel, &lut, 1, dot);
            b->add_scaled(dot[0], panel->gamma, b->ax[g], y + r);
        }
    }
}

static void rms_norm(const float *x, const float *weight, size_t n, float eps, float *y) {
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += (double)x[i] * x[i];
    float scale = 1.0f / sqrtf((float)(sum / (double)n) + eps);
    for (size_t i = 0; i < n; i++) y[i] = x[i] * scale * weight[i];
}

/* Hugging Face convention: channel i pairs with i + head_dim/2. */
static void rope(const nabi_block *b, float *x) {
    size_t half = b->head_dim / 2;
    for (size_t i = 0; i < half; i++) {
        float lo = x[i], hi = x[i + half];
        x[i] = lo * b->cos[i] - hi * b->sin[i];
        x[i + half] = hi * b->cos[i] + lo * b->sin[i];
    }
}

/* Attention of the current token over positions 0..pos, itself included. */
static int attention(nabi_block *b) {
    const size_t d = b->head_dim, n = b->pos + 1, share = b->heads / b->kv_heads;
    const float scale = 1.0f / sqrtf((float)d), grow = nabi_file_query_scale(b->head, b->pos);
    uint8_t *kc = b->k_cache, *vc = b->v_cache;

    for (size_t i = 0; i < d / 2; i++) {
        float angle = (float)b->pos * b->inv_freq[i];
        b->cos[i] = cosf(angle) * b->mscale;
        b->sin[i] = sinf(angle) * b->mscale;
    }
    for (size_t j = 0; j < b->kv_heads; j++) {
        float *key = b->ktmp;
        if (b->norm_k) rms_norm(b->kv + j * d, b->norm_k, d, b->eps, key);
        else memcpy(key, b->kv + j * d, d * sizeof *key);
        rope(b, key);
        uint8_t *kdst = kc + (j * b->max_seq + b->pos) * b->kv_row;
        uint8_t *vdst = vc + (j * b->max_seq + b->pos) * b->kv_row;
        if (b->kv_fmt == 2) {
            if (nabi_q4_0_quantize(key, d, kdst) || nabi_q4_0_quantize(b->vv + j * d, d, vdst)) return -1;
        } else if (b->kv_fmt == 1) {
            if (nabi_q8_0_quantize(key, d, kdst) || nabi_q8_0_quantize(b->vv + j * d, d, vdst)) return -1;
        } else {
            memcpy(kdst, key, d * sizeof(float));
            memcpy(vdst, b->vv + j * d, d * sizeof(float));
        }
    }
    for (size_t j = 0; j < b->heads; j++) {
        float *query = b->qv + j * d, *out = b->att + j * d;
        const uint8_t *keys = kc + j / share * b->max_seq * b->kv_row;
        const uint8_t *values = vc + j / share * b->max_seq * b->kv_row;
        if (b->norm_q) rms_norm(query, b->norm_q, d, b->eps, query);
        rope(b, query);
        if (grow != 1) for (size_t i = 0; i < d; i++) query[i] *= grow;

        float max = -INFINITY, total = 0;
        uint8_t qrow[34 * 16];
        if (b->kv_fmt && nabi_q8_0_quantize(query, d, qrow)) return -1;
        for (size_t t = 0; t < n; t++) {
            const uint8_t *key = keys + t * b->kv_row;
            float dot = b->kv_fmt == 2   ? nabi_q4_0_dot(b->isa, qrow, key, d)
                        : b->kv_fmt == 1 ? nabi_q8_0_dot(b->isa, qrow, key, d)
                                         : b->dot(query, (const float *)(const void *)key, d);
            b->score[t] = dot * scale;
            if (b->score[t] > max) max = b->score[t];
        }
        for (size_t t = 0; t < n; t++) total += b->score[t] = expf(b->score[t] - max);
        memset(out, 0, d * sizeof *out);
        for (size_t t = 0; t < n; t++) {
            const float w = b->score[t] / total;
            const uint8_t *value = values + t * b->kv_row;
            if (b->kv_fmt == 2) nabi_q4_0_axpy(b->isa, w, value, d, out);
            else if (b->kv_fmt == 1) nabi_q8_0_axpy(b->isa, w, value, d, out);
            else b->axpy(w, (const float *)(const void *)value, out, d);
        }
    }
    return 0;
}

long nabi_block_step(nabi_block *b, const float *x, float *y) {
    if (b->pos >= b->max_seq) return -1;
    const size_t hidden = b->hidden, inter = b->inter;
    const size_t att = b->heads * b->head_dim, kv = b->kv_heads * b->head_dim;
    b->trace_next = b->trace;

    rms_norm(x, b->norm_in, hidden, b->eps, b->n);
    load_input(b, b->n, hidden);
    project(b, b->q, att, hidden, b->qv);
    project(b, b->k, kv, hidden, b->kv);
    project(b, b->v, kv, hidden, b->vv);
    if (attention(b)) return -1;
    load_input(b, b->att, att);
    project(b, b->o, hidden, att, b->n);
    for (size_t i = 0; i < hidden; i++) b->h[i] = x[i] + b->n[i];

    rms_norm(b->h, b->norm_post, hidden, b->eps, b->n);
    if (b->moe.experts) {
        if (nabi3_moe_ffn(b->isa, &b->moe, b->n, 1, b->u, b->moe_scratch, b->trace_next, 1)) return -1;
        for (size_t i = 0; i < hidden; i++) y[i] = b->h[i] + b->u[i];
        return (long)b->pos++;
    }
    load_input(b, b->n, hidden);
    project(b, b->gate, inter, hidden, b->g);
    project(b, b->up, inter, hidden, b->u);
    for (size_t i = 0; i < inter; i++) b->u[i] *= b->g[i] / (1.0f + expf(-b->g[i]));
    load_input(b, b->u, inter);
    project(b, b->down, hidden, inter, b->n);
    for (size_t i = 0; i < hidden; i++) y[i] = b->h[i] + b->n[i];
    return (long)b->pos++;
}

static const void *find(const nabi_file *f, unsigned layer, const char *part, uint32_t dtype,
                        size_t rows, size_t cols, char *err, size_t err_len) {
    char name[64];
    snprintf(name, sizeof name, "model.layers.%u.%s", layer, part);
    const nabi_file_tensor *t = nabi_file_find(f, name);
    if (t && t->dtype == dtype && t->rows == rows && t->cols == cols) return nabi_file_data(f, t);
    set_error(err, err_len, "%s: %s", name, t ? "wrong dtype or shape" : "missing");
    return NULL;
}

/* With base == NULL only the offsets are advanced, which measures the arena. */
static void *take(uint8_t *base, size_t *used, size_t bytes) {
    void *p = base ? base + *used : NULL;
    *used += (bytes + 63) & ~(size_t)63;
    return p;
}

static size_t place(nabi_block *b, uint8_t *base) {
    const size_t f = sizeof(float), d = b->head_dim, att = b->heads * d, kv = b->kv_heads * d;
    size_t widest = b->inter > b->hidden ? b->inter : b->hidden, used = 0;
    if (att > widest) widest = att;
    b->lut = take(base, &used, widest / NABI_COLS * sizeof(nabi_lut));
    b->qcode = take(base, &used, widest);
    b->ax = take(base, &used, widest / NABI_COLS * f);
    b->inv_freq = take(base, &used, d / 2 * f);
    b->cos = take(base, &used, d / 2 * f);
    b->sin = take(base, &used, d / 2 * f);
    b->h = take(base, &used, b->hidden * f);
    b->n = take(base, &used, b->hidden * f);
    b->qv = take(base, &used, att * f);
    b->kv = take(base, &used, kv * f);
    b->vv = take(base, &used, kv * f);
    b->att = take(base, &used, att * f);
    b->g = take(base, &used, b->inter * f);
    b->u = take(base, &used, (b->moe.experts && b->hidden > b->inter ? b->hidden : b->inter) * f);
    b->moe_scratch = b->moe.experts ? take(base, &used, nabi3_moe_scratch(&b->moe, 1)) : NULL;
    b->score = take(base, &used, b->max_seq * f);
    b->ktmp = take(base, &used, d * f);
    b->k_cache = take(base, &used, b->max_seq * b->kv_heads * b->kv_row);
    b->v_cache = take(base, &used, b->max_seq * b->kv_heads * b->kv_row);
    return used;
}

static int find_moe(nabi_block *b, const nabi_file *f, unsigned layer, uint32_t panels, char *err, size_t len) {
    const nabi_file_header *c = f->head;
    const size_t E = c->num_experts, I = c->moe_intermediate, H = b->hidden;
    b->moe = (nabi3_moe){.hidden = H, .inter = I, .experts = c->num_experts, .top_k = c->num_experts_per_tok,
                         .scales = b->scales, .hadamard = b->hadamard};
    return (b->moe.router = find(f, layer, "mlp.gate.weight", NABI_DTYPE_BF16, E, H, err, len)) &&
           (b->moe.gate_up = find(f, layer, "mlp.experts.gate_up_proj.nabi_panels", panels, E * 2 * I, H, err, len)) &&
           (b->moe.down = find(f, layer, "mlp.experts.down_proj.nabi_panels", panels, E * H, I, err, len));
}

nabi_block *nabi_block_new(const nabi_file *f, unsigned layer, size_t max_seq, nabi_isa isa,
                           char *err, size_t err_len) {
    const nabi_file_header *c = f->head;
    if (layer >= c->n_layers || !max_seq || max_seq > 1u << 24) {
        set_error(err, err_len, "layer or max_seq out of range");
        return NULL;
    }
    if (isa != NABI_ISA_SCALAR && isa != nabi_best_isa()) {
        set_error(err, err_len, "this CPU or build has no %s kernel", nabi_isa_name(isa));
        return NULL;
    }
    nabi_block *b = calloc(1, sizeof *b);
    if (!b) {
        set_error(err, err_len, "out of memory");
        return NULL;
    }
    b->hidden = c->hidden;
    b->inter = c->intermediate;
    b->heads = c->heads;
    b->kv_heads = c->kv_heads;
    b->head_dim = c->head_dim;
    b->max_seq = max_seq;
    b->eps = (float)c->rms_eps;
    b->head = c;
    b->hadamard = (c->flags & NABI_FILE_HADAMARD) != 0;
    b->isa = isa;
    b->three = nabi_file_has_3bit(c);
    b->scales = nabi3_scales_of_bytes((int)c->panel_bytes);
    b->kv_fmt = b->head_dim % 32 == 0 && b->head_dim <= 512 ? 1 : 0;
    b->kv_row = b->kv_fmt ? nabi_q8_0_row_bytes(b->head_dim) : b->head_dim * sizeof(float);
    b->add_scaled = add_scaled_scalar;
    b->dot = dot_scalar;
    b->axpy = axpy_scalar;
#if NABI_X86
    if (isa == NABI_ISA_AVX2) {
        b->add_scaled = add_scaled_avx2;
        b->dot = dot_avx2;
        b->axpy = axpy_avx2;
    }
#endif

    const size_t H = b->hidden, I = b->inter, D = b->head_dim, A = b->heads * D,
                 K = b->kv_heads * D;
    const uint32_t panel_dtype = b->three ? (b->scales == 2 ? NABI_DTYPE_P3250 : NABI_DTYPE_P3125)
                                          : NABI_DTYPE_PANELS;
#define PANELS(field, part, rows, cols)                                                       \
    (b->field = find(f, layer, part ".nabi_panels", panel_dtype, rows, cols, err, err_len))
#define DENSE() (PANELS(gate, "mlp.gate_proj", I, H) && PANELS(up, "mlp.up_proj", I, H) && PANELS(down, "mlp.down_proj", H, I))
#define NORM(field, part, n)                                                                  \
    (b->field = find(f, layer, part ".weight", NABI_DTYPE_F32, 1, n, err, err_len))
    if (!(PANELS(q, "self_attn.q_proj", A, H) && PANELS(k, "self_attn.k_proj", K, H) &&
          PANELS(v, "self_attn.v_proj", K, H) && PANELS(o, "self_attn.o_proj", H, A) &&
          (c->version == NABI_FILE_VERSION_MOE ? find_moe(b, f, layer, panel_dtype, err, err_len) : DENSE()) &&
          NORM(norm_in, "input_layernorm", H) &&
          NORM(norm_post, "post_attention_layernorm", H) &&
          (c->flags & NABI_FILE_NO_QK_NORM ||
           (NORM(norm_q, "self_attn.q_norm", D) && NORM(norm_k, "self_attn.k_norm", D))))) {
        free(b);
        return NULL;
    }
#undef PANELS
#undef DENSE
#undef NORM

    b->arena = aligned_alloc(64, place(b, NULL));
    if (!b->arena) {
        set_error(err, err_len, "out of memory");
        free(b);
        return NULL;
    }
    place(b, b->arena);
    b->mscale = nabi_file_rope(c, 0, b->inv_freq);
    return b;
}

void nabi_block_free(nabi_block *b) {
    if (!b) return;
    free(b->arena);
    free(b);
}

void nabi_block_reset(nabi_block *b) { b->pos = 0; }

int nabi_block_set_kv_dtype(nabi_block *b, uint32_t kv_dtype) {
    if (!b || b->pos) return -1;
    if (!kv_dtype) {
        b->kv_fmt = b->head_dim % 32 == 0 && b->head_dim <= 512 ? 1 : 0;
    } else if (kv_dtype == NABI_DTYPE_Q8_0 && nabi_q8_0_row_bytes(b->head_dim) && b->head_dim <= 512) {
        b->kv_fmt = 1;
    } else if (kv_dtype == NABI_DTYPE_Q4_0 && nabi_q4_0_row_bytes(b->head_dim) && b->head_dim <= 512) {
        b->kv_fmt = 2;
    } else if (kv_dtype == NABI_DTYPE_F32) {
        if (b->kv_fmt) {
            /* The default arena only reserves Q8 rows. Grow before changing
             * the live block so allocation failure leaves it usable. */
            nabi_block next = *b;
            next.kv_row = b->head_dim * sizeof(float);
            next.arena = aligned_alloc(64, place(&next, NULL));
            if (!next.arena) return -1;
            place(&next, next.arena);
            memcpy(next.inv_freq, b->inv_freq, b->head_dim / 2 * sizeof(float));
            free(b->arena);
            *b = next;
        }
        b->kv_fmt = 0;
    } else {
        return -1;
    }
    b->kv_row = b->kv_fmt == 2   ? nabi_q4_0_row_bytes(b->head_dim)
                : b->kv_fmt == 1 ? nabi_q8_0_row_bytes(b->head_dim)
                                 : b->head_dim * sizeof(float);
    return 0;
}

size_t nabi_block_trace_len(const nabi_block *b) {
    return 2 * b->hidden + b->heads * b->head_dim + b->inter;
}

void nabi_block_trace(nabi_block *b, int8_t *codes) { b->trace = codes; }
