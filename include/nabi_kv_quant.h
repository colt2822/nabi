/*
 * nabi_kv_quant.h - KV cache pages in 4 or 8 bits, read by attention without unpacking.
 *
 * A page holds NABI_KVQ_TOKENS vectors (keys or values) of one layer and KV head. Each
 * vector is cut into blocks of 64 channels; a block has its own binary16 minimum and step:
 *
 *     x[i] ~ lo + step * code[i]        code in 0..15 (Q4_0) or 0..255 (Q8_0)
 *
 * The names follow the file formats, but unlike GGML's Q4_0 the codes are asymmetric. lo
 * is rounded down and step up, so nothing is clipped and the error is at most step / 2,
 * apart from float32 rounding. A token can be stored as soon as it exists: there is no
 * staging buffer, and storing one slot does not change another.
 *
 *     page:  step[dim/64][16]  lo[dim/64][16]  codes[16][dim/2 or dim]
 *
 *     dim 128        bytes per page   bits per element   against F16
 *     Q4_0                  1152               4.5            3.56x
 *     Q8_0                  2176               8.5            1.88x
 *
 * Scores are computed on the codes: the query is rounded to 8 bits (Q4_0) or 16 bits
 * (Q8_0) per block and the products are summed as integers. The AVX2 and portable paths
 * give the same bits.
 */
#ifndef NABI_KV_QUANT_H
#define NABI_KV_QUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NABI_KVQ_TOKENS = 16,
    NABI_KVQ_BLOCK = 64,    /* channels that share lo and step */
    NABI_KVQ_MAX_DIM = 512, /* dim is a multiple of NABI_KVQ_BLOCK */
    NABI_KVQ_ALIGN = 64     /* page sizes are multiples of this */
};

typedef enum { NABI_KVQ_Q4_0 = 4, NABI_KVQ_Q8_0 = 8 } nabi_kvq_format;

/* Bytes of one page, or 0 if the format or dim is not supported. Pages need the
 * alignment of uint16_t; NABI_KVQ_ALIGN is faster. */
size_t nabi_kvq_page_bytes(nabi_kvq_format format, size_t dim);

/* Quantize x[dim] into one slot of a page. Returns 0, or -1 with the page unchanged if
 * an argument is invalid or a value is NaN or outside +-65504 (the binary16 range). */
int nabi_kvq_store(nabi_kvq_format format, size_t dim, void *page, size_t slot, const float *x);

/* Dequantize one slot. Returns 0, or -1 if an argument is invalid. */
int nabi_kvq_load(nabi_kvq_format format, size_t dim, const void *page, size_t slot, float *x);

/* A query prepared for the keys of one format; it can be on the stack. */
typedef struct {
    union {
        int8_t q8[NABI_KVQ_MAX_DIM];
        int16_t q16[NABI_KVQ_MAX_DIM];
    } code;
    float step[NABI_KVQ_MAX_DIM / NABI_KVQ_BLOCK], sum[NABI_KVQ_MAX_DIM / NABI_KVQ_BLOCK];
    uint32_t dim;
    nabi_kvq_format format;
} nabi_kvq_query;

/* Returns 0, or -1 if an argument is invalid or a value is NaN or beyond +-1e30. */
int nabi_kvq_query_init(nabi_kvq_query *q, nabi_kvq_format key_format, size_t dim, const float *x);

/* score[t] = factor * <query, key t> for the first n <= NABI_KVQ_TOKENS slots. factor is
 * usually 1 / sqrt(dim). Returns 0, or -1 if n is too large. */
int nabi_kvq_score(const nabi_kvq_query *q, const void *page, size_t n, float factor, float *score);

/* out[dim] += sum of weight[t] * value t over the first n slots, also without unpacking
 * the page. Returns 0, or -1 if an argument is invalid. */
int nabi_kvq_accumulate(nabi_kvq_format format, size_t dim, const void *page, size_t n,
                        const float *weight, float *out);

/* ---- PRO-KV: keys centered before RoPE ------------------------------------- */

/* Keys of one layer and head share a large mean before RoPE. RoPE turns it by an angle that
 * depends on the position, so afterwards it can no longer be seen as a common offset, and it
 * widens the range that the 4-bit codes must span. PRO-KV stores R(p) (k - mean) and gives
 * the score back what was taken out, in floating point:
 *
 *     <q, R(p) k> = <q, R(p) (k - mean)> + <q, R(p) mean>
 *
 * This is exact for any mean, so a poor mean costs precision but never adds a bias. It works
 * with every key format that takes a rotated key. Channel i pairs with i + dim/2.
 *
 * The mean comes from the first NABI_KVQ_MEAN_TOKENS keys, kept as binary16. */
#ifndef NABI_KVQ_MEAN_WINDOW
#define NABI_KVQ_MEAN_WINDOW 16
#endif
enum { NABI_KVQ_MEAN_TOKENS = NABI_KVQ_MEAN_WINDOW };

/* cos then sin of pos * inv_freq[dim/2]. */
void nabi_kvq_turn(size_t dim, size_t pos, const float *inv_freq, float *turn);

/* x[dim] = R(pos) x */
void nabi_kvq_rotate(size_t dim, const float *turn, float *x);

/* mean[dim] of n keys before RoPE, key t at keys + t * stride (in elements). Returns 0, or
 * -1 if n is 0 or the mean is not finite. */
int nabi_kvq_mean_fit(size_t dim, size_t n, const uint16_t *keys, size_t stride, float *mean);

/* key[dim] -= mean[dim], before RoPE */
void nabi_kvq_mean_remove(size_t dim, const float *mean, float *key);

/* A rotated query prepared for nabi_kvq_mean_score(); probe[dim] must not overlap query. */
void nabi_kvq_mean_probe(size_t dim, const float *mean, const float *query, float *probe);

/* <query, R(pos) mean> for the position of turn. Every build gives the same bits. */
float nabi_kvq_mean_score(size_t dim, const float *probe, const float *turn);

/* ---- Memory plan ----------------------------------------------------------- */

typedef struct {
    uint32_t layers, kv_heads, head_dim;
    nabi_kvq_format key, value;
} nabi_kvq_shape;

/* A frame holds the same NABI_KVQ_TOKENS positions of every layer and head. */
typedef struct {
    uint64_t key_page, value_page, frame, frames, tokens, bytes; /* bytes = frames * frame */
} nabi_kvq_plan;

/* What fits in budget bytes. Returns 0, or -1 if the shape is not supported. */
int nabi_kvq_make_plan(const nabi_kvq_shape *s, uint64_t budget, nabi_kvq_plan *plan);

/* Byte offset of a page in a frame: [layer][key, value][kv_head]. */
uint64_t nabi_kvq_offset(const nabi_kvq_shape *s, const nabi_kvq_plan *plan, uint32_t layer,
                         int value, uint32_t head);

#ifdef __cplusplus
}
#endif
#endif
