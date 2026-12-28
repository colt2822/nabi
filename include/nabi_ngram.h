/*
 * nabi_ngram.h - prompt-lookup speculative decoding: drafts are copied from the context.
 *
 * Code edits, JSON and quoted text repeat what the context already holds. The matcher finds
 * the longest earlier occurrence of the newest tokens and proposes what followed it. There is
 * no draft model: everything lives in host memory, and the target only has to score the draft.
 *
 *     nabi_ngram_append(ng, prompt, n);  t = first sampled token;  nabi_ngram_append(ng, &t, 1);
 *     loop:
 *         g = nabi_ngram_draft(ng, draft, room, NULL);
 *         run the target on t, draft[0..g-1]: row i follows the context plus i drafts
 *         k = nabi_ngram_verify(...) or nabi_ngram_verify_sampled(...);   (1..g+1 tokens in out)
 *         drop the target's KV entries of the g + 1 - k rejected drafts
 *         nabi_ngram_append(ng, out, k);  nabi_ngram_feedback(ng, g, k - 1);  t = out[k - 1];
 *
 * An end token can sit inside out: cut there. The draft never changes what is generated, only
 * how many target passes it takes.
 */
#ifndef NABI_NGRAM_H
#define NABI_NGRAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- matcher --------------------------------------------------------------- */

#define NABI_NGRAM_MAX_ORDERS 8

/* A zero field selects the default. Indexed suffix lengths ("orders") are min_match,
 * 2 min_match, 4 min_match, ... up to index_match. */
typedef struct {
    uint32_t capacity;    /* tokens the context can hold; required, at most 2^30 */
    uint32_t min_match;   /* shortest suffix worth drafting from; 2 */
    uint32_t index_match; /* 16, or min_match if that is larger */
    uint32_t max_match;   /* matches are not measured beyond this; 64, or index_match if larger */
    uint32_t max_draft;   /* 16 */
    uint32_t max_probes;  /* earlier positions examined per lookup, all orders together; 8 */
} nabi_ngram_config;

typedef struct {
    uint32_t source; /* position the draft was copied from */
    uint32_t match;  /* suffix tokens equal before it; 0: no match */
} nabi_ngram_match;

/* One per token stream. Not thread-safe. */
typedef struct nabi_ngram nabi_ngram;

nabi_ngram *nabi_ngram_new(const nabi_ngram_config *config); /* NULL: invalid or out of memory */
void nabi_ngram_free(nabi_ngram *ng);
size_t nabi_ngram_bytes(const nabi_ngram *ng); /* host memory in use */
size_t nabi_ngram_size(const nabi_ngram *ng);  /* tokens held */

/* Add tokens, constant time each. Returns 0, or -1 with nothing added if they do not fit or
 * one is negative. */
int nabi_ngram_append(nabi_ngram *ng, const int32_t *tokens, size_t n);

/* Keep the first n tokens (all, if there are fewer). The state is then the same as if the
 * rest had never been added, except for the feedback window. */
void nabi_ngram_truncate(nabi_ngram *ng, size_t n);

/* Propose up to min(room, max_draft, window) tokens and return how many; 0 without a match.
 * The longest match wins, then the most recent. match may be NULL. */
size_t nabi_ngram_draft(const nabi_ngram *ng, int32_t *draft, size_t room, nabi_ngram_match *match);

/* Adapt the window to the last cycle: it doubles when the whole draft was accepted and
 * otherwise shrinks to accepted + 1. Optional; without it the window stays at max_draft. */
void nabi_ngram_feedback(nabi_ngram *ng, size_t drafted, size_t accepted);

/* ---- exact verification ---------------------------------------------------- */

/* A copied draft is a point mass, so speculative sampling reduces to: accept d with
 * probability p(d), otherwise draw from p without d. Both verifiers do exactly that. */

typedef struct {
    uint64_t state; /* splitmix64; same stream as nabi_int_rng */
} nabi_ngram_rng;

/* Rejection sampling on integer weights such as nabi_int_softmax() output. The token is v with
 * probability w[v] / sum(w) exactly, whatever the draft is, given uniform 64-bit words. Accepts
 * iff the result equals draft. draft -1 samples plainly. Returns -1, with rng untouched, if the
 * weights are all zero, vocab is 0 or above 2^31 - 1, or draft is not in [-1, vocab). */
int32_t nabi_ngram_step(nabi_ngram_rng *rng, const uint32_t *w, size_t vocab, int32_t draft);

/* p holds g + 1 rows of vocab weights. Writes the accepted drafts and one more token to
 * out[g + 1] and returns how many, or -1 with rng untouched. Rows after the first rejection
 * are not read. */
int nabi_ngram_verify(nabi_ngram_rng *rng, const uint32_t *p, const int32_t *draft, size_t g,
                      size_t vocab, int32_t *out);

/* The same with the caller's own sampler (greedy, float top-k/top-p, grammar masks, ...).
 * sample(user, i) draws from row i, or returns a negative number on error, which makes this
 * return -1. It is called once per emitted token and in order, so a seeded sampler yields the
 * very tokens that plain decoding with the same seed would, provided the logits are equal. */
typedef int32_t (*nabi_ngram_sampler)(void *user, size_t i);
int nabi_ngram_verify_sampled(nabi_ngram_sampler sample, void *user, const int32_t *draft, size_t g,
                              int32_t *out);

#ifdef __cplusplus
}
#endif
#endif
