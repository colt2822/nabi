/* RoPE frequencies, with YaRN (arXiv:2309.00071) if the file declares it (NABI_FILE_YARN) or, in the CUDA engine,
 * above the positions of a model that does not.
 *
 * The same numbers as Hugging Face's _compute_yarn_parameters with
 * the rope_parameters of the model's config or, for a stretched model,
 * {"rope_type": "yarn", "factor": max_seq / original, "original_max_position_embeddings": original}. */
#ifndef NABI_ROPE_H
#define NABI_ROPE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "nabi_block.h"

#define NABI_YARN_BETA_FAST 32.0 /* turns over the original context: channels with more keep their frequency */
#define NABI_YARN_BETA_SLOW 1.0  /* channels with fewer are divided by the whole factor */

/* Positions the model was trained on. Qwen3 declares 40,960: 32,768 and 8,192 reserved for prompts. Its model
 * card scales from 32,768, so 131,072 positions are factor 4. */
static inline uint32_t nabi_rope_original(uint32_t max_positions) {
    return max_positions == 40960 ? 32768 : max_positions;
}

/* The channel that makes `turns` full turns over `original` positions. */
static inline double nabi_yarn_channel(double turns, double theta, size_t dim, double original) {
    return (double)dim * log(original / (turns * 2 * 3.14159265358979323846)) / (2 * log(theta));
}

typedef struct {
    double factor, original;       /* how far positions are stretched, and from how many */
    double beta_fast, beta_slow;   /* turns over the original context, see above */
    double mscale, mscale_all_dim; /* cos and sin are multiplied by the ratio of both; if either is 0, by that for 1 */
} nabi_yarn;

static inline double nabi_yarn_mscale(double factor, double mscale) {
    return factor <= 1 ? 1.0 : 0.1 * mscale * log(factor) + 1;
}

/* Fills inv_freq[dim / 2] and returns the factor of cos and sin (mscale). NULL: plain RoPE and exactly 1. */
static inline float nabi_rope_fill(double theta, size_t dim, const nabi_yarn *y, float *inv_freq) {
    double low = 0, high = 0;
    if (y) {
        low = fmax(floor(nabi_yarn_channel(y->beta_fast, theta, dim, y->original)), 0.0);
        high = fmin(ceil(nabi_yarn_channel(y->beta_slow, theta, dim, y->original)), (double)dim - 1);
        if (low == high) high += 0.001;
    }
    for (size_t i = 0; i < dim / 2; i++) {
        double f = pow(theta, -2.0 * (double)i / (double)dim);
        if (y) {
            const double ramp = fmin(fmax(((double)i - low) / (high - low), 0.0), 1.0); /* 0: as trained, 1: stretched */
            f = f * (1 - ramp) + f / y->factor * ramp;
        }
        inv_freq[i] = (float)f;
    }
    if (!y) return 1.0f;
    if (y->mscale != 0 && y->mscale_all_dim != 0)
        return (float)(nabi_yarn_mscale(y->factor, y->mscale) / nabi_yarn_mscale(y->factor, y->mscale_all_dim));
    return (float)nabi_yarn_mscale(y->factor, 1);
}

/* A model without scaling of its own. With max_seq <= max_positions, or no max_positions, nothing is scaled: plain
 * RoPE, bit for bit, and exactly 1. */
static inline float nabi_rope_init(double theta, size_t dim, uint32_t max_positions, uint64_t max_seq, float *inv_freq) {
    const double original = nabi_rope_original(max_positions);
    const nabi_yarn y = {(double)max_seq / original, original, NABI_YARN_BETA_FAST, NABI_YARN_BETA_SLOW, 1, 0};
    return nabi_rope_fill(theta, dim, max_positions && max_seq > max_positions ? &y : NULL, inv_freq);
}

/* Ministral 3 and Devstral Small 2 multiply the queries, after RoPE, by 1 + beta * ln(1 + floor(position / original)).
 * It is exactly 1 below `original` positions, and with beta = 0. */
static inline float nabi_query_scale(double beta, uint32_t original, uint64_t position) {
    return beta != 0 && original ? (float)(1 + beta * log(1 + (double)(position / original))) : 1.0f;
}

/* What a .nabi file asks for: its own YaRN with NABI_FILE_YARN, whose range max_seq cannot stretch, or as above. */
static inline float nabi_file_rope(const nabi_file_header *h, uint64_t max_seq, float *inv_freq) {
    if (!(h->flags & NABI_FILE_YARN))
        return nabi_rope_init(h->rope_theta, h->head_dim, h->max_positions, max_seq, inv_freq);
    const nabi_yarn y = {h->yarn_factor, (double)h->yarn_original, h->yarn_beta_fast,
                         h->yarn_beta_slow, h->yarn_mscale, h->yarn_mscale_all_dim};
    return nabi_rope_fill(h->rope_theta, h->head_dim, &y, inv_freq);
}
static inline float nabi_file_query_scale(const nabi_file_header *h, uint64_t position) {
    return h->flags & NABI_FILE_YARN ? nabi_query_scale(h->query_beta, h->yarn_original, position) : 1.0f;
}

#endif
