/* RoPE frequencies, with YaRN (arXiv:2309.00071) above the positions of the model.
 *
 * The same numbers as Hugging Face's _compute_yarn_parameters with
 * {"rope_type": "yarn", "factor": max_seq / original, "original_max_position_embeddings": original}. */
#ifndef NABI_ROPE_H
#define NABI_ROPE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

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

/* Fills inv_freq[dim / 2] and returns the factor of cos and sin (mscale). With max_seq <= max_positions, or no
 * max_positions, nothing is scaled: plain RoPE, bit for bit, and exactly 1. */
static inline float nabi_rope_init(double theta, size_t dim, uint32_t max_positions, uint64_t max_seq, float *inv_freq) {
    const int yarn = max_positions && max_seq > max_positions;
    const double original = nabi_rope_original(max_positions);
    const double factor = yarn ? (double)max_seq / original : 1;
    double low = 0, high = 0;
    if (yarn) {
        low = fmax(floor(nabi_yarn_channel(NABI_YARN_BETA_FAST, theta, dim, original)), 0.0);
        high = fmin(ceil(nabi_yarn_channel(NABI_YARN_BETA_SLOW, theta, dim, original)), (double)dim - 1);
        if (low == high) high += 0.001;
    }
    for (size_t i = 0; i < dim / 2; i++) {
        double f = pow(theta, -2.0 * (double)i / (double)dim);
        if (yarn) {
            const double ramp = fmin(fmax(((double)i - low) / (high - low), 0.0), 1.0); /* 0: as trained, 1: stretched */
            f = f * (1 - ramp) + f / factor * ramp;
        }
        inv_freq[i] = (float)f;
    }
    return yarn ? (float)(0.1 * log(factor) + 1) : 1.0f;
}

#endif
