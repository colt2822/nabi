/*
 * nabi_sample.h - logit processors and token sampler; the library never allocates.
 *
 *     nabi_sample_config c = nabi_sample_defaults(vocab);   c.temperature = 0.8f;  c.top_p = 0.95f;
 *     size_t bytes = nabi_sample_bytes(&c);                 (0: invalid config)
 *     nabi_sampler *s = nabi_sample_init(memory, bytes, &c);
 *     for each prompt token:  nabi_sample_accept(s, token);
 *     loop:  t = nabi_sample(s, logits);  if (t < 0) fail;  nabi_sample_accept(s, t);
 *
 * Order: penalties, top-k, temperature softmax, then top-p and min-p, both measured on that
 * softmax, so that their order does not matter. Mirostat v2 replaces the three filters. The
 * lowest id wins ties everywhere. Link with -lm.
 */
#ifndef NABI_SAMPLE_H
#define NABI_SAMPLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- xoshiro256** ---------------------------------------------------------- */

typedef struct {
    uint64_t s[4]; /* not all zero */
} nabi_sample_rng;

void nabi_sample_rng_seed(nabi_sample_rng *rng, uint64_t seed); /* fills the state by splitmix64 */
uint64_t nabi_sample_rng_next(nabi_sample_rng *rng);

/* ---- sampler --------------------------------------------------------------- */

typedef struct {
    uint32_t vocab;          /* 1 .. 2^31 - 1 */
    uint32_t top_k;          /* 0: off */
    float temperature;       /* >= 0; 0: greedy, which ignores the filters and the seed */
    float top_p;             /* 0 .. 1; 1: off. Smallest best-first set reaching this mass,
                                at least one token */
    float min_p;             /* 0 .. 1; 0: off. Drops tokens below min_p * the best probability */
    uint32_t penalty_window; /* accepted tokens the penalties look back on, at most 2^30;
                                required if a penalty is on */
    float repeat_penalty;    /* > 0; 1: off. Seen tokens: positive logits / it, others * it */
    float frequency_penalty; /* 0: off. Subtracted once per occurrence in the window */
    float presence_penalty;  /* 0: off. Subtracted once if the token is in the window */
    uint32_t mirostat;       /* 0: off; 2: v2, which needs temperature > 0 and the filters off */
    float mirostat_tau;      /* > 0; target surprise in bits */
    float mirostat_eta;      /* > 0; learning rate */
    uint32_t reject_neg_inf; /* 0: a logit of -infinity excludes the token, as grammar masks do;
                                else it is an error like NaN and +infinity */
    uint64_t seed;
} nabi_sample_config;

/* Errors; none of them changes the sampler. */
enum {
    NABI_SAMPLE_NAN = -1,     /* a logit is NaN */
    NABI_SAMPLE_INF = -2,     /* a logit is +infinity, or -infinity with reject_neg_inf */
    NABI_SAMPLE_EMPTY = -3,   /* every token is excluded */
    NABI_SAMPLE_INVALID = -4, /* a NULL argument or a token outside the vocabulary */
};

/* One per token stream. Not thread-safe. */
typedef struct nabi_sampler nabi_sampler;

/* Everything off, temperature 1, mirostat tau 5 and eta 0.1, seed 0. */
nabi_sample_config nabi_sample_defaults(uint32_t vocab);

/* Memory a sampler needs: about 16 bytes per candidate (vocab, or top_k if that is smaller; none
 * if greedy), plus 4 per vocabulary entry and 4 per window entry if a penalty is on.
 * 0 if the config is invalid. */
size_t nabi_sample_bytes(const nabi_sample_config *config);

/* Build a sampler inside memory, which must be aligned to 8 bytes and outlive it. There is
 * nothing to free. NULL if the config is invalid or the memory too small or misaligned. */
nabi_sampler *nabi_sample_init(void *memory, size_t bytes, const nabi_sample_config *config);

/* Forget the accepted tokens, restore the initial mirostat state and seed the generator. */
void nabi_sample_reset(nabi_sampler *s, uint64_t seed);

/* Tell the penalties about a prompt or generated token; constant time. nabi_sample() does not do
 * this itself. Returns 0 or NABI_SAMPLE_INVALID. */
int nabi_sample_accept(nabi_sampler *s, uint32_t token);

/* Pick a token from logits[vocab], which is not modified. Returns its id or an error. Every
 * success draws one 64-bit word, or none if greedy, and updates mirostat. */
int32_t nabi_sample(nabi_sampler *s, const float *logits);

/* The distribution nabi_sample() would draw from, e.g. for speculative decoding. Changes nothing.
 * Returns the number of tokens still eligible, or an error with probs[vocab] untouched. */
int32_t nabi_sample_probs(nabi_sampler *s, const float *logits, float *probs);

/* First offending token of the last call that returned NABI_SAMPLE_NAN or _INF. */
uint32_t nabi_sample_bad_token(const nabi_sampler *s);

/* Mirostat's current surprise limit in bits; starts at 2 tau. */
double nabi_sample_mu(const nabi_sampler *s);

#ifdef __cplusplus
}
#endif
#endif
