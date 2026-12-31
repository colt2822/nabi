/* nabi_kv_quant.c - see nabi_kv_quant.h.
 *
 * Only integer sums and element-wise float operations are vectorized, never a float sum
 * across channels, so the two paths agree bit for bit. No fused multiply-add for the same
 * reason. -DNABI_NO_SIMD builds the portable path alone. */
#include "nabi_kv_quant.h"

#include <math.h>
#include <string.h>

#if defined(__x86_64__) && defined(__GNUC__) && !defined(NABI_NO_SIMD)
#include <immintrin.h>
#define HAVE_AVX2 1
#define AVX2_FN __attribute__((target("avx2,f16c")))
#define AVX2_INLINE static inline __attribute__((always_inline, target("avx2,f16c")))
#else
#define HAVE_AVX2 0
#endif

enum { T = NABI_KVQ_TOKENS, B = NABI_KVQ_BLOCK, HALF = B / 2 };

#define F16_MAX 65504.0f

/* ---- binary16 --------------------------------------------------------------- */

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = h >> 10 & 31u, m = h & 1023u;
    uint32_t u;
    float x;
    if (!e) {
        x = (float)m * 0x1p-24f;
        return sign ? -x : x;
    }
    u = sign | (e == 31 ? 0x7f800000u : (e + 112) << 23) | m << 13;
    memcpy(&x, &u, sizeof x);
    return x;
}

/* 0 <= x <= F16_MAX, rounded toward zero or, with up, away from it. */
static uint16_t f16_directed(float x, int up) {
    uint32_t u;
    if (x < 0x1p-14f) {
        const float m = x * 0x1p24f;
        u = (uint32_t)m;
        return (uint16_t)(u + (up && (float)u < m));
    }
    memcpy(&u, &x, sizeof u);
    return (uint16_t)(((u - (112u << 23)) >> 13) + (up && (u & 0x1fffu)));
}

static uint16_t f16_floor(float x) {
    return x < 0 ? (uint16_t)(0x8000u | f16_directed(-x, 1)) : f16_directed(x, 0);
}

/* ---- Page layout ------------------------------------------------------------ */

static int valid(nabi_kvq_format format, size_t dim) {
    return (format == NABI_KVQ_Q4_0 || format == NABI_KVQ_Q8_0) && dim && dim <= NABI_KVQ_MAX_DIM &&
           dim % B == 0;
}

static size_t block_bytes(nabi_kvq_format format) { return format == NABI_KVQ_Q4_0 ? HALF : B; }

/* step[blocks][T], then lo[blocks][T] */
static size_t param_bytes(size_t blocks) { return 2 * blocks * T * sizeof(uint16_t); }

size_t nabi_kvq_page_bytes(nabi_kvq_format format, size_t dim) {
    if (!valid(format, dim)) return 0;
    return param_bytes(dim / B) + T * (dim / B) * block_bytes(format);
}

int nabi_kvq_store(nabi_kvq_format format, size_t dim, void *page, size_t slot, const float *x) {
    if (!valid(format, dim) || slot >= T) return -1;
    for (size_t i = 0; i < dim; i++)
        if (!(x[i] >= -F16_MAX && x[i] <= F16_MAX)) return -1;

    const size_t blocks = dim / B, bytes = block_bytes(format);
    const int top = format == NABI_KVQ_Q4_0 ? 15 : 255;
    uint16_t *step = page, *lo = step + blocks * T;
    uint8_t *out = (uint8_t *)page + param_bytes(blocks) + slot * blocks * bytes;

    for (size_t b = 0; b < blocks; b++, x += B, out += bytes) {
        float min = x[0], max = x[0];
        uint8_t code[B];
        for (int i = 1; i < B; i++) {
            min = x[i] < min ? x[i] : min;
            max = x[i] > max ? x[i] : max;
        }
        const uint16_t lo16 = f16_floor(min);
        const float base = f16_to_f32(lo16);
        const uint16_t step16 = f16_directed((max - base) / (float)top, 1);
        const float inv = step16 ? 1.0f / f16_to_f32(step16) : 0.0f;
        for (int i = 0; i < B; i++) {
            const int c = (int)((x[i] - base) * inv + 0.5f);
            code[i] = (uint8_t)(c > top ? top : c);
        }
        lo[b * T + slot] = lo16;
        step[b * T + slot] = step16;
        if (format == NABI_KVQ_Q8_0)
            memcpy(out, code, B);
        else /* the first 32 channels are the low nibbles */
            for (int i = 0; i < HALF; i++) out[i] = (uint8_t)(code[i] | code[i + HALF] << 4);
    }
    return 0;
}

static int code_at(nabi_kvq_format format, const uint8_t *block, int i) {
    if (format == NABI_KVQ_Q8_0) return block[i];
    return i < HALF ? block[i] & 15 : block[i - HALF] >> 4;
}

int nabi_kvq_load(nabi_kvq_format format, size_t dim, const void *page, size_t slot, float *x) {
    if (!valid(format, dim) || slot >= T) return -1;
    const size_t blocks = dim / B, bytes = block_bytes(format);
    const uint16_t *step = page, *lo = step + blocks * T;
    const uint8_t *in = (const uint8_t *)page + param_bytes(blocks) + slot * blocks * bytes;
    for (size_t b = 0; b < blocks; b++, in += bytes) {
        const float s = f16_to_f32(step[b * T + slot]), base = f16_to_f32(lo[b * T + slot]);
        for (int i = 0; i < B; i++) *x++ = base + s * (float)code_at(format, in, i);
    }
    return 0;
}

int nabi_kvq_query_init(nabi_kvq_query *q, nabi_kvq_format key_format, size_t dim, const float *x) {
    if (!valid(key_format, dim)) return -1;
    for (size_t i = 0; i < dim; i++)
        if (!(x[i] >= -1e30f && x[i] <= 1e30f)) return -1;
    const float top = key_format == NABI_KVQ_Q4_0 ? 127.0f : 32767.0f;
    q->dim = (uint32_t)dim;
    q->format = key_format;
    for (size_t b = 0; b < dim / B; b++, x += B) {
        float max = 0, sum = 0;
        for (int i = 0; i < B; i++) {
            const float a = x[i] < 0 ? -x[i] : x[i];
            max = a > max ? a : max;
            sum += x[i];
        }
        const float inv = max > 1e-30f ? top / max : 0.0f; /* 1 / max must not overflow */
        q->step[b] = max / top;
        q->sum[b] = sum;
        for (int i = 0; i < B; i++) {
            const float v = x[i] * inv;
            const int c = (int)(v < 0 ? v - 0.5f : v + 0.5f);
            if (key_format == NABI_KVQ_Q4_0)
                q->code.q8[b * B + (size_t)i] = (int8_t)c;
            else
                q->code.q16[b * B + (size_t)i] = (int16_t)c;
        }
    }
    return 0;
}

/* ---- Kernels ---------------------------------------------------------------- */

typedef struct {
    /* 16 binary16 values */
    void (*decode)(const uint16_t *h, float *x);
    /* dot[t] = <q, codes of token t> for one block and all t < n; may fill up to T.
     * |dot| <= 64 * 255 * 32767 < 2^31. */
    void (*dot4)(const int8_t *q, const uint8_t *codes, size_t stride, size_t n, int32_t *dot);
    void (*dot8)(const int16_t *q, const uint8_t *codes, size_t stride, size_t n, int32_t *dot);
    /* out[i] += base + sum of c[t] * code[t][i] for one block */
    void (*add)(nabi_kvq_format format, const uint8_t *codes, size_t stride, size_t n, const float *c,
                float base, float *out);
} kernels;

static void decode_scalar(const uint16_t *h, float *x) {
    for (int t = 0; t < T; t++) x[t] = f16_to_f32(h[t]);
}

static void dot4_scalar(const int8_t *q, const uint8_t *codes, size_t stride, size_t n, int32_t *dot) {
    for (size_t t = 0; t < n; t++, codes += stride) {
        int32_t sum = 0;
        for (int i = 0; i < HALF; i++) sum += q[i] * (codes[i] & 15) + q[i + HALF] * (codes[i] >> 4);
        dot[t] = sum;
    }
}

static void dot8_scalar(const int16_t *q, const uint8_t *codes, size_t stride, size_t n, int32_t *dot) {
    for (size_t t = 0; t < n; t++, codes += stride) {
        int32_t sum = 0;
        for (int i = 0; i < B; i++) sum += q[i] * codes[i];
        dot[t] = sum;
    }
}

static void add_scalar(nabi_kvq_format format, const uint8_t *codes, size_t stride, size_t n, const float *c,
                       float base, float *out) {
    float sum[B] = {0};
    for (size_t t = 0; t < n; t++, codes += stride)
        for (int i = 0; i < B; i++) sum[i] += c[t] * (float)code_at(format, codes, i);
    for (int i = 0; i < B; i++) out[i] += base + sum[i];
}

static const kernels scalar_kernels = {decode_scalar, dot4_scalar, dot8_scalar, add_scalar};

#if HAVE_AVX2
AVX2_FN static void decode_avx2(const uint16_t *h, float *x) {
    _mm256_storeu_ps(x, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)h)));
    _mm256_storeu_ps(x + 8, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(h + 8))));
}

/* The four horizontal sums of eight int32 each. */
AVX2_INLINE __m128i sums(const __m256i s[4]) {
    const __m256i x = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
    return _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
}

AVX2_FN static void dot4_avx2(const int8_t *q, const uint8_t *codes, size_t stride, size_t n, int32_t *dot) {
    const __m256i q0 = _mm256_loadu_si256((const __m256i *)(const void *)q);
    const __m256i q1 = _mm256_loadu_si256((const __m256i *)(const void *)(q + HALF));
    const __m256i nibble = _mm256_set1_epi8(15), one = _mm256_set1_epi16(1);
    for (size_t t = 0; t < n; t += 4) {
        __m256i s[4];
        for (int j = 0; j < 4; j++, codes += stride) {
            const __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)codes);
            /* int16 lanes hold at most 4 * 15 * 127 */
            const __m256i a = _mm256_maddubs_epi16(_mm256_and_si256(x, nibble), q0);
            const __m256i b = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), nibble), q1);
            s[j] = _mm256_madd_epi16(_mm256_add_epi16(a, b), one);
        }
        _mm_storeu_si128((__m128i *)(void *)(dot + t), sums(s));
    }
}

/* maddubs would saturate on 8-bit codes, so they are widened first. */
AVX2_FN static void dot8_avx2(const int16_t *q, const uint8_t *codes, size_t stride, size_t n, int32_t *dot) {
    for (size_t t = 0; t < n; t += 4) {
        __m256i s[4];
        for (int j = 0; j < 4; j++, codes += stride) {
            s[j] = _mm256_setzero_si256();
            for (int i = 0; i < B; i += 16) {
                const __m256i x =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(codes + i)));
                const __m256i y = _mm256_loadu_si256((const __m256i *)(const void *)(q + i));
                s[j] = _mm256_add_epi32(s[j], _mm256_madd_epi16(x, y));
            }
        }
        _mm_storeu_si128((__m128i *)(void *)(dot + t), sums(s));
    }
}

/* sum[0..3] += c * the 32 bytes of x */
AVX2_INLINE void add32(__m256 sum[4], __m256i x, __m256 c) {
    const __m128i half[2] = {_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)};
    for (int i = 0; i < 4; i++) {
        const __m128i part = i & 1 ? _mm_unpackhi_epi64(half[i / 2], half[i / 2]) : half[i / 2];
        const __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(part));
        sum[i] = _mm256_add_ps(sum[i], _mm256_mul_ps(c, v));
    }
}

AVX2_FN static void add_avx2(nabi_kvq_format format, const uint8_t *codes, size_t stride, size_t n,
                             const float *c, float base, float *out) {
    const __m256i nibble = _mm256_set1_epi8(15);
    __m256 sum[8];
    for (int i = 0; i < 8; i++) sum[i] = _mm256_setzero_ps();
    for (size_t t = 0; t < n; t++, codes += stride) {
        const __m256 ct = _mm256_set1_ps(c[t]);
        const __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)codes);
        if (format == NABI_KVQ_Q4_0) {
            add32(sum, _mm256_and_si256(x, nibble), ct);
            add32(sum + 4, _mm256_and_si256(_mm256_srli_epi16(x, 4), nibble), ct);
        } else {
            add32(sum, x, ct);
            add32(sum + 4, _mm256_loadu_si256((const __m256i *)(const void *)(codes + HALF)), ct);
        }
    }
    for (int i = 0; i < 8; i++) {
        const __m256 v = _mm256_add_ps(_mm256_set1_ps(base), sum[i]);
        _mm256_storeu_ps(out + 8 * i, _mm256_add_ps(_mm256_loadu_ps(out + 8 * i), v));
    }
}

static const kernels avx2_kernels = {decode_avx2, dot4_avx2, dot8_avx2, add_avx2};
#endif

static const kernels *best(void) {
#if HAVE_AVX2
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) return &avx2_kernels;
#endif
    return &scalar_kernels;
}

int nabi_kvq_score(const nabi_kvq_query *q, const void *page, size_t n, float factor, float *score) {
    if (n > T) return -1;
    const kernels *k = best();
    const size_t blocks = q->dim / B, bytes = block_bytes(q->format), stride = blocks * bytes;
    const uint16_t *step16 = page, *lo16 = step16 + blocks * T;
    const uint8_t *codes = (const uint8_t *)page + param_bytes(blocks);
    float sum[T] = {0};
    for (size_t b = 0; b < blocks; b++) {
        float step[T], lo[T];
        int32_t dot[T] = {0};
        k->decode(step16 + b * T, step);
        k->decode(lo16 + b * T, lo);
        if (q->format == NABI_KVQ_Q4_0)
            k->dot4(q->code.q8 + b * B, codes + b * bytes, stride, n, dot);
        else
            k->dot8(q->code.q16 + b * B, codes + b * bytes, stride, n, dot);
        for (size_t t = 0; t < n; t++) sum[t] += lo[t] * q->sum[b] + step[t] * (q->step[b] * (float)dot[t]);
    }
    for (size_t t = 0; t < n; t++) score[t] = factor * sum[t];
    return 0;
}

int nabi_kvq_accumulate(nabi_kvq_format format, size_t dim, const void *page, size_t n,
                        const float *weight, float *out) {
    if (!valid(format, dim) || n > T) return -1;
    const kernels *k = best();
    const size_t blocks = dim / B, bytes = block_bytes(format), stride = blocks * bytes;
    const uint16_t *step16 = page, *lo16 = step16 + blocks * T;
    const uint8_t *codes = (const uint8_t *)page + param_bytes(blocks);
    for (size_t b = 0; b < blocks; b++) {
        float c[T], lo[T], base = 0;
        k->decode(step16 + b * T, c);
        k->decode(lo16 + b * T, lo);
        for (size_t t = 0; t < n; t++) {
            c[t] *= weight[t];
            base += weight[t] * lo[t];
        }
        k->add(format, codes + b * bytes, stride, n, c, base, out + b * B);
    }
    return 0;
}

/* ---- PRO-KV ------------------------------------------------------------------- */

void nabi_kvq_turn(size_t dim, size_t pos, const float *inv_freq, float *turn) {
    for (size_t i = 0; i < dim / 2; i++) {
        const float angle = (float)pos * inv_freq[i];
        turn[i] = cosf(angle);
        turn[i + dim / 2] = sinf(angle);
    }
}

void nabi_kvq_rotate(size_t dim, const float *turn, float *x) {
    const size_t half = dim / 2;
    for (size_t i = 0; i < half; i++) {
        const float lo = x[i], hi = x[i + half];
        x[i] = lo * turn[i] - hi * turn[i + half];
        x[i + half] = hi * turn[i] + lo * turn[i + half];
    }
}

int nabi_kvq_mean_fit(size_t dim, size_t n, const uint16_t *keys, size_t stride, float *mean) {
    if (!n) return -1;
    memset(mean, 0, dim * sizeof *mean);
    for (size_t t = 0; t < n; t++, keys += stride)
        for (size_t i = 0; i < dim; i++) mean[i] += f16_to_f32(keys[i]);
    for (size_t i = 0; i < dim; i++) {
        mean[i] /= (float)n;
        if (!isfinite(mean[i])) return -1;
    }
    return 0;
}

void nabi_kvq_mean_remove(size_t dim, const float *mean, float *key) {
    for (size_t i = 0; i < dim; i++) key[i] -= mean[i];
}

/* <q, R m> = sum of cos (q0 m0 + q1 m1) + sin (q1 m0 - q0 m1) over the channel pairs. */
void nabi_kvq_mean_probe(size_t dim, const float *mean, const float *query, float *probe) {
    const size_t half = dim / 2;
    for (size_t i = 0; i < half; i++) {
        probe[i] = query[i] * mean[i] + query[i + half] * mean[i + half];
        probe[i + half] = query[i + half] * mean[i] - query[i] * mean[i + half];
    }
}

/* Eight sums, added in a fixed order: a compiler may vectorize this without changing it. */
float nabi_kvq_mean_score(size_t dim, const float *probe, const float *turn) {
    float s[8] = {0};
    size_t i = 0;
    for (; i + 8 <= dim; i += 8)
        for (size_t j = 0; j < 8; j++) s[j] += probe[i + j] * turn[i + j];
    for (; i < dim; i++) s[i % 8] += probe[i] * turn[i];
    return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
}

/* ---- Memory plan ------------------------------------------------------------ */

int nabi_kvq_make_plan(const nabi_kvq_shape *s, uint64_t budget, nabi_kvq_plan *plan) {
    const uint64_t key = nabi_kvq_page_bytes(s->key, s->head_dim);
    const uint64_t value = nabi_kvq_page_bytes(s->value, s->head_dim);
    if (!key || !value || !s->layers || !s->kv_heads || s->layers > 65535 || s->kv_heads > 65535) return -1;
    plan->key_page = key;
    plan->value_page = value;
    plan->frame = (key + value) * s->layers * s->kv_heads;
    plan->frames = budget / plan->frame;
    plan->tokens = plan->frames * T;
    plan->bytes = plan->frames * plan->frame;
    return 0;
}

uint64_t nabi_kvq_offset(const nabi_kvq_shape *s, const nabi_kvq_plan *plan, uint32_t layer, int value,
                         uint32_t head) {
    const uint64_t start = layer * (plan->key_page + plan->value_page) * s->kv_heads;
    return value ? start + plan->key_page * s->kv_heads + head * plan->value_page
                 : start + head * plan->key_page;
}
