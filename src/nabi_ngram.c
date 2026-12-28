/* Prompt-lookup drafting and exact verification. See nabi_ngram.h. */
#include "nabi_ngram.h"

#include <limits.h>
#include <stdlib.h>

/* The hash of the last n tokens is the polynomial sum of mix(token) * BASE^age mod 2^64.
 * BASE is odd, so a token can be rolled out again when the context is truncated. */
#define BASE UINT64_C(0xd1342543de82ef95)

typedef struct {
    uint32_t n;
    uint64_t hash;     /* of the last n tokens; fewer while the context is shorter */
    uint64_t out;      /* BASE^n, the weight of the token that leaves */
    uint32_t *newest;  /* [slots] position + 1 of the latest n-gram in this slot, by its last token */
    uint32_t *earlier; /* [capacity] position + 1 of the one before it in the same slot */
} order;

struct nabi_ngram {
    nabi_ngram_config c;
    uint32_t size, orders, window;
    int shift; /* 64 - log2(slots) */
    size_t bytes;
    uint64_t base_inverse;
    int32_t *tokens;
    order o[NABI_NGRAM_MAX_ORDERS];
};

static uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static uint64_t token_hash(int32_t t) { return mix((uint64_t)t + 1); }

/* ---- matcher ------------------------------------------------------------------- */

nabi_ngram *nabi_ngram_new(const nabi_ngram_config *config) {
    if (!config) return NULL;
    nabi_ngram_config c = *config;
    if (!c.min_match) c.min_match = 2;
    if (!c.index_match) c.index_match = c.min_match > 16 ? c.min_match : 16;
    if (!c.max_match) c.max_match = c.index_match > 64 ? c.index_match : 64;
    if (!c.max_draft) c.max_draft = 16;
    if (!c.max_probes) c.max_probes = 8;
    if (!c.capacity || c.capacity > UINT32_C(1) << 30 || c.index_match < c.min_match
        || c.max_match < c.index_match)
        return NULL;

    uint32_t orders = 0, slots = 2;
    for (uint64_t n = c.min_match; n <= c.index_match; n *= 2)
        if (++orders > NABI_NGRAM_MAX_ORDERS) return NULL;
    int shift = 63;
    while (slots < c.capacity) slots *= 2, shift--;

    const uint64_t words = c.capacity + (uint64_t)orders * ((uint64_t)slots + c.capacity);
    if (words > SIZE_MAX / sizeof(uint32_t)) return NULL;
    nabi_ngram *ng = calloc(1, sizeof *ng);
    uint32_t *memory = calloc((size_t)words, sizeof *memory);
    if (!ng || !memory) {
        free(ng);
        free(memory);
        return NULL;
    }
    ng->c = c;
    ng->orders = orders;
    ng->window = c.max_draft;
    ng->shift = shift;
    ng->bytes = sizeof *ng + (size_t)words * sizeof *memory;
    ng->base_inverse = BASE; /* right to 3 bits; each Newton step doubles that */
    for (int i = 0; i < 5; i++) ng->base_inverse *= 2 - BASE * ng->base_inverse;
    ng->tokens = (int32_t *)memory;
    memory += c.capacity;
    for (uint32_t k = 0; k < orders; k++) {
        order *o = &ng->o[k];
        o->n = c.min_match << k;
        o->out = 1;
        for (uint32_t i = 0; i < o->n; i++) o->out *= BASE;
        o->newest = memory;
        o->earlier = memory + slots;
        memory += (size_t)slots + c.capacity;
    }
    return ng;
}

void nabi_ngram_free(nabi_ngram *ng) {
    if (!ng) return;
    free(ng->tokens);
    free(ng);
}

size_t nabi_ngram_bytes(const nabi_ngram *ng) { return ng->bytes; }
size_t nabi_ngram_size(const nabi_ngram *ng) { return ng->size; }

static uint32_t *slot(const nabi_ngram *ng, const order *o) {
    return &o->newest[(o->hash * UINT64_C(0x9e3779b97f4a7c15)) >> ng->shift];
}

int nabi_ngram_append(nabi_ngram *ng, const int32_t *tokens, size_t n) {
    if (n > ng->c.capacity - ng->size) return -1;
    for (size_t i = 0; i < n; i++)
        if (tokens[i] < 0) return -1;
    for (size_t i = 0; i < n; i++) {
        const uint32_t at = ng->size++;
        const uint64_t in = token_hash(tokens[i]);
        ng->tokens[at] = tokens[i];
        for (uint32_t k = 0; k < ng->orders; k++) {
            order *o = &ng->o[k];
            o->hash = o->hash * BASE + in;
            if (at >= o->n) o->hash -= o->out * token_hash(ng->tokens[at - o->n]);
            if (at + 1 < o->n) continue;
            uint32_t *s = slot(ng, o);
            o->earlier[at] = *s;
            *s = at + 1;
        }
    }
    return 0;
}

void nabi_ngram_truncate(nabi_ngram *ng, size_t n) {
    /* Undo the appends, newest first: each n-gram is still at the front of its slot. */
    while (ng->size > n) {
        const uint32_t at = --ng->size;
        const uint64_t in = token_hash(ng->tokens[at]);
        for (uint32_t k = 0; k < ng->orders; k++) {
            order *o = &ng->o[k];
            if (at + 1 >= o->n) {
                *slot(ng, o) = o->earlier[at];
                o->earlier[at] = 0;
            }
            if (at >= o->n) o->hash += o->out * token_hash(ng->tokens[at - o->n]);
            o->hash = (o->hash - in) * ng->base_inverse;
        }
    }
}

size_t nabi_ngram_draft(const nabi_ngram *ng, int32_t *draft, size_t room, nabi_ngram_match *match) {
    const int32_t *t = ng->tokens;
    const uint32_t size = ng->size;
    uint32_t best = 0, source = 0, probes = ng->c.max_probes;

    /* The newest n-gram is already indexed, so its predecessors are one load away. Slots can
     * collide: only the tokens decide. A shorter order cannot beat a match of this order. */
    for (uint32_t k = ng->orders; k-- > 0 && best < ng->c.min_match;) {
        const order *o = &ng->o[k];
        if (size < o->n) continue;
        for (uint32_t p = o->earlier[size - 1]; p && probes; p = o->earlier[p - 1], probes--) {
            const uint32_t limit = p < ng->c.max_match ? p : ng->c.max_match;
            uint32_t m = 0;
            while (m < limit && t[p - 1 - m] == t[size - 1 - m]) m++;
            if (m >= o->n && m > best) {
                best = m;
                source = p;
                if (m == ng->c.max_match) break;
            }
        }
    }
    if (match) *match = (nabi_ngram_match){source, best};
    if (!best) return 0;

    size_t g = room < ng->window ? room : ng->window;
    const size_t known = size - source; /* then the copy goes on from the draft itself */
    for (size_t i = 0; i < g; i++) draft[i] = i < known ? t[source + i] : draft[i - known];
    return g;
}

void nabi_ngram_feedback(nabi_ngram *ng, size_t drafted, size_t accepted) {
    if (!drafted) return;
    const uint32_t max = ng->c.max_draft;
    if (accepted >= drafted) ng->window = ng->window > max / 2 ? max : ng->window * 2;
    else ng->window = accepted + 1 < max ? (uint32_t)accepted + 1 : max;
}

/* ---- exact verification -------------------------------------------------------- */

static uint64_t below(nabi_ngram_rng *rng, uint64_t n) { /* uniform on [0, n) */
    const uint64_t reject = (0 - n) % n; /* 2^64 mod n values would be over-represented */
    uint64_t v;
    do v = mix(rng->state += UINT64_C(0x9e3779b97f4a7c15));
    while (v < reject);
    return v % n;
}

int32_t nabi_ngram_step(nabi_ngram_rng *rng, const uint32_t *w, size_t vocab, int32_t draft) {
    if (!vocab || vocab > INT32_MAX || draft < -1 || (draft >= 0 && (size_t)draft >= vocab)) return -1;
    uint64_t sum = 0;
    for (size_t i = 0; i < vocab; i++) sum += w[i];
    if (!sum) return -1;
    uint64_t u = below(rng, sum);
    if (draft >= 0) {
        if (u < w[draft]) return draft;
        u -= w[draft]; /* now uniform on the weight of the other tokens */
    }
    for (size_t i = 0;; i++) {
        if ((int32_t)i == draft) continue;
        if (u < w[i]) return (int32_t)i;
        u -= w[i];
    }
}

int nabi_ngram_verify(nabi_ngram_rng *rng, const uint32_t *p, const int32_t *draft, size_t g,
                      size_t vocab, int32_t *out) {
    if (g >= INT_MAX) return -1;
    nabi_ngram_rng r = *rng;
    size_t i = 0;
    for (;; i++, p += vocab) {
        if (i < g && draft[i] < 0) return -1; /* -1 means "no draft" to nabi_ngram_step() */
        out[i] = nabi_ngram_step(&r, p, vocab, i < g ? draft[i] : -1);
        if (out[i] < 0) return -1;
        if (i == g || out[i] != draft[i]) break;
    }
    *rng = r;
    return (int)i + 1;
}

int nabi_ngram_verify_sampled(nabi_ngram_sampler sample, void *user, const int32_t *draft, size_t g,
                              int32_t *out) {
    if (g >= INT_MAX) return -1;
    for (size_t i = 0;; i++) {
        out[i] = sample(user, i);
        if (out[i] < 0) return -1;
        if (i == g || out[i] != draft[i]) return (int)i + 1;
    }
}
