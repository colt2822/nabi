#ifndef NABI_TIERED_H
#define NABI_TIERED_H
#include "nabi_run.h"

#include <math.h>
#include <stdint.h>

/* Stateless alternative to the external Bitrip controller. Page IDs, never
 * physical slots. Leave a frame for a step that crosses a page boundary.
 * The optional bonuses are in matching bits, e.g. for recent lexical hits. */
static inline int nabi_tiered_plan(const nabi_kv_view *v, const float *bonus, nabi_kv_plan *out) {
    if (!v->pages || v->frames < 4 || v->pages < v->frames) return 0;
    int cold = -1, victim = -1, second = -1;
    float best = 39, low = 1e30f, next = low;
    for (uint32_t i = 1; i < v->pages; ++i) {
        const nabi_kv_page *p = &v->page[i];
        if (!p->complete) continue;
        float score = 64 - __builtin_popcountll(p->sketch ^ v->query);
        if (bonus) score += bonus[i];
        if (!p->resident) {
            if (v->host_tier && p->in_host && score > best) {
                best = score;
                cold = (int)i;
            }
        } else if (v->pages - i > v->frames / 2) {
            /* One mean page share buys eight matching bits. */
            score += 8 * v->resident * p->mass;
            if (score < low) {
                second = victim;
                next = low;
                victim = (int)i;
                low = score;
            } else if (score < next) {
                second = (int)i;
                next = score;
            }
        }
    }
    uint32_t free_slots = v->frames - v->resident;
    if (!free_slots) {
        if (victim < 0) return -1;
        out->evict[out->evicted++] = (uint16_t)victim;
        victim = second;
        low = next;
        ++free_slots;
    }
    /* Hysteresis limits PCIe traffic on near ties. */
    if (cold >= 0 && (free_slots > 1 || (victim >= 0 && best > low + 4))) {
        if (free_slots == 1) out->evict[out->evicted++] = (uint16_t)victim;
        out->prefetch[out->prefetched++] = (uint16_t)cold;
    }
    return 0;
}

/* ---- page summaries ---------------------------------------------------------------------
 *
 * One box per tracked layer and key head: the smallest and largest value of each channel among the
 * keys of a page, before RoPE. No key of the page can have a larger dot product with a query than
 * nabi_box_bound() says (Quest, arXiv 2406.10774). A 64-bit sketch of the mean key loses a single
 * relevant token among the others of its page; a box keeps its extremes. */
enum { NABI_BOX_DIM = 128 };
typedef struct {
    float scale;
    int8_t lo[NABI_BOX_DIM], hi[NABI_BOX_DIM]; /* rounded outwards, so the bound still holds */
} nabi_box;
typedef struct {
    float scale;
    int16_t pos[NABI_BOX_DIM], neg[NABI_BOX_DIM]; /* codes of max(q, 0) and min(q, 0) */
} nabi_box_query;

static inline void nabi_box_pack(const float *lo, const float *hi, nabi_box *b) {
    float top = 0;
    for (int i = 0; i < NABI_BOX_DIM; ++i) {
        top = fmaxf(top, fabsf(lo[i]));
        top = fmaxf(top, fabsf(hi[i]));
    }
    b->scale = top / 126; /* leaves a code for rounding outwards */
    const float inv = b->scale > 0 ? 1 / b->scale : 0;
    for (int i = 0; i < NABI_BOX_DIM; ++i) {
        b->lo[i] = (int8_t)floorf(lo[i] * inv);
        b->hi[i] = (int8_t)ceilf(hi[i] * inv);
    }
}

static inline void nabi_box_pack_query(const float *q, nabi_box_query *out) {
    float top = 0;
    for (int i = 0; i < NABI_BOX_DIM; ++i) top = fmaxf(top, fabsf(q[i]));
    out->scale = top / 127;
    const float inv = out->scale > 0 ? 1 / out->scale : 0;
    for (int i = 0; i < NABI_BOX_DIM; ++i) {
        const int16_t c = (int16_t)lrintf(q[i] * inv);
        out->pos[i] = c > 0 ? c : 0;
        out->neg[i] = c < 0 ? c : 0;
    }
}

/* Upper bound of q . key over the keys in the box, for q as rounded to 8 bits. */
static inline float nabi_box_bound(const nabi_box *b, const nabi_box_query *q) {
    int32_t high = 0, low = 0; /* two loops: GCC makes multiply-add instructions of each, not of one for both */
    for (int i = 0; i < NABI_BOX_DIM; ++i) high += (int32_t)(int16_t)b->hi[i] * q->pos[i];
    for (int i = 0; i < NABI_BOX_DIM; ++i) low += (int32_t)(int16_t)b->lo[i] * q->neg[i];
    return (float)(high + low) * b->scale * q->scale;
}

/* ---- hot window ----------------------------------------------------------------------------
 *
 * The frames hold three groups: sinks (the first pages), the most recent pages, and the pages
 * that score best against the current query. Attention reads no more than the frames, however long
 * the text is. Whatever else is resident is a cache: it leaves only when a frame is needed, least
 * recently used first. One frame stays free for the page that the next step may open. */
typedef struct {
    uint32_t sinks, recent, top; /* pages; sinks + recent + top == frames - 1 */
    uint32_t recall;             /* pages copied to the device in one step, at most */
} nabi_window;

static inline nabi_window nabi_window_split(uint32_t frames) {
    nabi_window w = {frames >= 64 ? 4u : frames >= 32 ? 2u : 1u, frames / 2, 0, 4};
    if (frames > w.sinks + w.recent + 1) w.top = frames - 1 - w.sinks - w.recent;
    return w;
}

/* Is a the worse one? Of equal scores the older page is better. */
static inline int nabi_page_worse(const float *score, uint16_t a, uint16_t b) {
    return score[a] < score[b] || (score[a] == score[b] && a > b);
}

static inline void nabi_top_sift(const float *score, uint16_t *heap, uint32_t n, uint32_t at) {
    for (uint32_t child; (child = 2 * at + 1) < n; at = child) {
        if (child + 1 < n && nabi_page_worse(score, heap[child + 1], heap[child])) ++child;
        if (!nabi_page_worse(score, heap[child], heap[at])) return;
        const uint16_t x = heap[at];
        heap[at] = heap[child], heap[child] = x;
    }
}

/* The k best pages of [first, last) in out, best first. Skips pages that are open, or neither resident nor
 * in host RAM, and scores that are not finite. Returns how many there are. */
static inline uint32_t nabi_top_pages(const nabi_kv_view *v, const float *score, uint32_t first, uint32_t last,
                                      uint32_t k, uint16_t *out) {
    uint32_t n = 0;
    for (uint32_t i = first; k && i < last; ++i) {
        const nabi_kv_page *p = &v->page[i];
        if (!p->complete || !(p->resident || (v->host_tier && p->in_host)) || !isfinite(score[i])) continue;
        if (n < k) {
            out[n++] = (uint16_t)i;
            if (n == k)
                for (uint32_t j = k / 2; j--;) nabi_top_sift(score, out, k, j);
        } else if (nabi_page_worse(score, out[0], (uint16_t)i)) {
            out[0] = (uint16_t)i;
            nabi_top_sift(score, out, k, 0);
        }
    }
    if (n < k)
        for (uint32_t j = n / 2; j--;) nabi_top_sift(score, out, n, j);
    for (uint32_t end = n; end > 1;) { /* heap sort: the worst goes to the end */
        const uint16_t x = out[0];
        out[0] = out[--end], out[end] = x;
        nabi_top_sift(score, out, end, 0);
    }
    return n;
}

/* The page to evict: least recently used, then lowest score. Pages used at `clock` are pinned. -1: none. */
static inline int nabi_lru_page(const nabi_kv_view *v, const float *score, const uint32_t *used, uint32_t clock,
                                uint32_t first, uint32_t last) {
    int best = -1;
    for (uint32_t i = first; i < last; ++i) {
        if (!v->page[i].resident || !v->page[i].complete || used[i] >= clock) continue;
        if (best < 0 || used[i] < used[best] || (used[i] == used[best] && score[i] < score[best])) best = (int)i;
    }
    return best;
}

/* One step's moves. clock grows by one per step, from 1 on. used[pages] starts at 0 and is updated here.
 * scratch holds w->top page numbers. Returns -1 if no frame can be freed. */
static inline int nabi_window_plan(const nabi_kv_view *v, const nabi_window *w, const float *score, uint32_t *used,
                                   uint32_t clock, uint16_t *scratch, nabi_kv_plan *out) {
    if (v->pages < v->frames || v->frames < 4) return 0;
    const uint32_t first = w->sinks, last = v->pages > w->recent ? v->pages - w->recent : 0;
    for (uint32_t i = last; i < v->pages; ++i) used[i] = clock;
    /* Twice a page's fair share of the real attention also counts as use, but does not pin. */
    for (uint32_t i = first; i < last; ++i)
        if (v->page[i].resident && used[i] + 1 < clock && v->page[i].mass * (float)v->resident > 2) used[i] = clock - 1;

    const uint32_t n = nabi_top_pages(v, score, first, last, w->top, scratch);
    uint32_t missing = 0;
    for (uint32_t i = 0; i < n; ++i) {
        used[scratch[i]] = clock;
        if (!v->page[scratch[i]].resident && missing < w->recall) out->prefetch[missing++] = scratch[i];
    }
    uint32_t spare = v->frames - v->resident;
    while (spare < missing + 1) {
        const int victim = out->evicted < NABI_KV_MAX_MOVES ? nabi_lru_page(v, score, used, clock, first, last) : -1;
        if (victim >= 0) {
            out->evict[out->evicted++] = (uint16_t)victim;
            used[victim] = clock; /* not twice */
            ++spare;
        } else if (missing) {
            --missing;
        } else {
            return -1;
        }
    }
    out->prefetched = missing;
    return 0;
}
#endif
