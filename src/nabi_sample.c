/* nabi_sample.c - see nabi_sample.h.
 *
 * Nothing is ever sorted in full. Top-k keeps a k-entry heap while the logits are read; top-p
 * pops a heap only until the mass is reached. NaN and infinity are recognized by their bits, so
 * the checks survive -ffast-math. */
#include "nabi_sample.h"

#include <math.h>
#include <string.h>

struct candidate {
    double v; /* logit, later weight relative to the best token */
    uint32_t id;
};

struct nabi_sampler {
    nabi_sample_config c;
    nabi_sample_rng rng;
    double mu;
    uint32_t bad, penalize;
    uint32_t limit;           /* candidate capacity; 0: greedy */
    uint32_t seen, next;      /* tokens in the window, oldest slot once it is full */
    struct candidate *cand;
    uint32_t *count, *window; /* occurrences per token; ring of accepted tokens */
};

/* ---- xoshiro256** (Blackman and Vigna, public domain) -------------------------------- */

static uint64_t rotl(uint64_t x, int k) { return x << k | x >> (64 - k); }

void nabi_sample_rng_seed(nabi_sample_rng *rng, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        uint64_t z = seed += UINT64_C(0x9E3779B97F4A7C15);
        z = (z ^ z >> 30) * UINT64_C(0xBF58476D1CE4E5B9);
        z = (z ^ z >> 27) * UINT64_C(0x94D049BB133111EB);
        rng->s[i] = z ^ z >> 31;
    }
}

uint64_t nabi_sample_rng_next(nabi_sample_rng *rng) {
    uint64_t *s = rng->s;
    const uint64_t result = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
}

/* ---- setup --------------------------------------------------------------------------- */

#define POS_INF UINT32_C(0x7F800000)
#define NEG_INF UINT32_C(0xFF800000)

static uint32_t bits(float x) {
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

static int not_finite(uint32_t b) { return (b & POS_INF) == POS_INF; }

static int penalties_on(const nabi_sample_config *c) {
    return c->repeat_penalty != 1 || c->frequency_penalty != 0 || c->presence_penalty != 0;
}

static int valid(const nabi_sample_config *c) {
    const float f[] = {c->temperature, c->top_p, c->min_p, c->repeat_penalty, c->frequency_penalty,
                       c->presence_penalty, c->mirostat_tau, c->mirostat_eta};
    for (size_t i = 0; i < sizeof f / sizeof *f; i++)
        if (not_finite(bits(f[i]))) return 0;
    if (!c->vocab || c->vocab > INT32_MAX || c->penalty_window > UINT32_C(1) << 30) return 0;
    if (c->temperature < 0 || c->top_p < 0 || c->top_p > 1 || c->min_p < 0 || c->min_p > 1) return 0;
    if (!(c->repeat_penalty > 0) || (penalties_on(c) && !c->penalty_window)) return 0;
    if (!c->mirostat) return 1;
    return c->mirostat == 2 && c->mirostat_tau > 0 && c->mirostat_eta > 0 && c->temperature > 0
        && !c->top_k && c->top_p == 1 && c->min_p == 0;
}

static uint32_t candidate_limit(const nabi_sample_config *c) {
    if (!(c->temperature > 0)) return 0;
    return c->top_k && c->top_k < c->vocab ? c->top_k : c->vocab;
}

nabi_sample_config nabi_sample_defaults(uint32_t vocab) {
    return (nabi_sample_config){.vocab = vocab, .temperature = 1, .top_p = 1, .repeat_penalty = 1,
                                .mirostat_tau = 5, .mirostat_eta = 0.1f};
}

size_t nabi_sample_bytes(const nabi_sample_config *c) {
    if (!c || !valid(c)) return 0;
    uint64_t n = sizeof(nabi_sampler) + (uint64_t)candidate_limit(c) * sizeof(struct candidate);
    if (penalties_on(c)) n += ((uint64_t)c->vocab + c->penalty_window) * sizeof(uint32_t);
    return n > SIZE_MAX ? 0 : (size_t)n;
}

nabi_sampler *nabi_sample_init(void *memory, size_t bytes, const nabi_sample_config *c) {
    const size_t need = nabi_sample_bytes(c);
    if (!memory || !need || bytes < need || (uintptr_t)memory % 8) return NULL;
    nabi_sampler *s = memory;
    memset(s, 0, sizeof *s);
    s->c = *c;
    s->penalize = (uint32_t)penalties_on(c);
    s->limit = candidate_limit(c);
    s->cand = (struct candidate *)(s + 1);
    if (s->penalize) {
        s->count = (uint32_t *)(s->cand + s->limit);
        s->window = s->count + c->vocab;
    }
    nabi_sample_reset(s, c->seed);
    return s;
}

void nabi_sample_reset(nabi_sampler *s, uint64_t seed) {
    nabi_sample_rng_seed(&s->rng, seed);
    s->mu = 2 * (double)s->c.mirostat_tau;
    s->seen = s->next = 0;
    if (s->penalize) memset(s->count, 0, s->c.vocab * sizeof *s->count);
}

int nabi_sample_accept(nabi_sampler *s, uint32_t token) {
    if (!s || token >= s->c.vocab) return NABI_SAMPLE_INVALID;
    if (!s->penalize) return 0;
    if (s->seen == s->c.penalty_window) s->count[s->window[s->next]]--;
    else s->seen++;
    s->window[s->next] = token;
    s->count[token]++;
    if (++s->next == s->c.penalty_window) s->next = 0;
    return 0;
}

uint32_t nabi_sample_bad_token(const nabi_sampler *s) { return s->bad; }
double nabi_sample_mu(const nabi_sampler *s) { return s->mu; }

/* ---- distribution -------------------------------------------------------------------- */

static int better(struct candidate a, struct candidate b) {
    return a.v != b.v ? a.v > b.v : a.id < b.id;
}

/* The root is the best entry if best_first, else the worst. */
static inline void sift_down(struct candidate *h, size_t n, size_t i, int best_first) {
    const struct candidate x = h[i];
    for (size_t c; (c = 2 * i + 1) < n; i = c) {
        if (c + 1 < n && better(h[c + 1], h[c]) == best_first) c++;
        if (better(h[c], x) != best_first) break;
        h[i] = h[c];
    }
    h[i] = x;
}

static inline void heapify(struct candidate *h, size_t n, int best_first) {
    for (size_t i = n / 2; i-- > 0;) sift_down(h, n, i, best_first);
}

/* Check and penalize every logit, find the best one and leave the top-k in s->cand, in any
 * order. In double, finite logits and penalties cannot overflow. Returns their number. */
static int32_t gather(nabi_sampler *s, const float *logits, struct candidate *best) {
    const double repeat = s->c.repeat_penalty, frequency = s->c.frequency_penalty,
                 presence = s->c.presence_penalty;
    const uint32_t vocab = s->c.vocab, limit = s->limit;
    const uint32_t *count = s->penalize ? s->count : NULL;
    struct candidate *cand = s->cand;
    uint32_t n = 0, any = 0;
    for (uint32_t i = 0; i < vocab; i++) {
        const uint32_t b = bits(logits[i]);
        if (not_finite(b)) {
            if (b == NEG_INF && !s->c.reject_neg_inf) continue;
            s->bad = i;
            return b == NEG_INF || b == POS_INF ? NABI_SAMPLE_INF : NABI_SAMPLE_NAN;
        }
        struct candidate x = {logits[i], i};
        if (count && count[i]) {
            x.v = x.v > 0 ? x.v / repeat : x.v * repeat;
            x.v -= count[i] * frequency + presence;
        }
        if (!any || x.v > best->v) *best = x; /* ids ascend, so the first of equals stays */
        any = 1;
        if (n < limit) {
            cand[n++] = x;
            if (n == limit && limit < vocab) heapify(cand, n, 0);
        } else if (limit && x.v > cand[0].v) {
            cand[0] = x;
            sift_down(cand, n, 0, 0);
        }
    }
    return !any ? NABI_SAMPLE_EMPTY : limit ? (int32_t)n : 1;
}

static size_t drop_below(struct candidate *c, size_t n, double least) {
    size_t m = 0;
    for (size_t i = 0; i < n; i++) {
        const struct candidate x = c[i];
        c[m] = x;
        m += x.v >= least;
    }
    return m;
}

static double total(const struct candidate *c, size_t n) {
    double sum = 0;
    while (n) sum += c[--n].v;
    return sum;
}

/* The final candidates *out[0 .. return value), weights in v and their sum in *sum. */
static int32_t distribution(nabi_sampler *s, const float *logits, struct candidate **out, double *sum) {
    struct candidate best = {0, 0}, *c = s->cand;
    const int32_t found = gather(s, logits, &best);
    if (found < 0) return found;
    size_t n = (size_t)found;
    for (size_t i = 0; i < n; i++) c[i].v = exp((c[i].v - best.v) / s->c.temperature);
    best.v = 1;
    *sum = total(c, n);

    if (s->c.mirostat) { /* surprise = log2(sum / v) <= mu */
        n = drop_below(c, n, *sum * exp2(-s->mu));
        if (!n) c[n++] = best;
        *sum = total(c, n);
    }
    const double wanted = s->c.top_p * *sum;
    if (s->c.min_p > 0) n = drop_below(c, n, s->c.min_p);
    if (s->c.top_p < 1) {
        /* All tokens below (1 - top_p) * sum / found together weigh less than what may be cut, so
         * none is needed; the factor covers rounding. The count is the one that sum covers. */
        n = drop_below(c, n, 0.999 * (1 - (double)s->c.top_p) * *sum / found);
        heapify(c, n, 1);
        size_t rest = n;
        double kept = 0;
        do { /* move the best to the end */
            const struct candidate x = c[0];
            c[0] = c[--rest];
            c[rest] = x;
            sift_down(c, rest, 0, 1);
            kept += x.v;
        } while (rest && kept < wanted);
        c += rest;
        n -= rest;
    }
    if (s->c.min_p > 0 || s->c.top_p < 1) *sum = total(c, n);
    *out = c;
    return (int32_t)n;
}

int32_t nabi_sample(nabi_sampler *s, const float *logits) {
    if (!s || !logits) return NABI_SAMPLE_INVALID;
    struct candidate best = {0, 0}, *c;
    if (!s->limit) {
        const int32_t rc = gather(s, logits, &best);
        return rc < 0 ? rc : (int32_t)best.id;
    }
    double sum;
    const int32_t n = distribution(s, logits, &c, &sum);
    if (n < 0) return n;

    double left = (double)(nabi_sample_rng_next(&s->rng) >> 11) * 0x1p-53 * sum;
    struct candidate pick = {0, 0};
    for (size_t i = (size_t)n; i-- > 0;) { /* rounding may exhaust the loop: the last one it is */
        if (!(c[i].v > 0)) continue;
        pick = c[i];
        if ((left -= pick.v) < 0) break;
    }
    if (s->c.mirostat) s->mu -= s->c.mirostat_eta * (-log2(pick.v / sum) - s->c.mirostat_tau);
    return (int32_t)pick.id;
}

int32_t nabi_sample_probs(nabi_sampler *s, const float *logits, float *probs) {
    if (!s || !logits || !probs) return NABI_SAMPLE_INVALID;
    struct candidate best = {0, 0}, *c = &best;
    double sum = 1;
    int32_t n;
    if (s->limit) {
        n = distribution(s, logits, &c, &sum);
    } else {
        n = gather(s, logits, &best);
        best.v = 1;
    }
    if (n < 0) return n;
    memset(probs, 0, s->c.vocab * sizeof *probs);
    for (int32_t i = 0; i < n; i++) probs[c[i].id] = (float)(c[i].v / sum);
    return n;
}
