/* Page summaries, top-K selection, and LRU eviction and recall of nabi_tiered.h. No GPU, no model. */
#include "nabi_tiered.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) \
    do { \
        if (!(x)) { \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            exit(1); \
        } \
    } while (0)

enum { D = NABI_BOX_DIM, ROWS = 16, MANY = 16384 }; /* MANY pages of 16 tokens: 256K */

static uint32_t state = 1;
static uint32_t next_random(void) {
    state ^= state << 13, state ^= state >> 17, state ^= state << 5;
    return state;
}
static float noise(void) { /* roughly normal, variance 1 */
    float s = -6;
    for (int i = 0; i < 12; ++i) s += (float)(next_random() >> 8) / (1 << 24);
    return s;
}

static void box_of(float (*key)[D], int rows, nabi_box *b) {
    float lo[D], hi[D];
    memcpy(lo, key[0], sizeof lo), memcpy(hi, key[0], sizeof hi);
    for (int r = 1; r < rows; ++r)
        for (int i = 0; i < D; ++i) lo[i] = fminf(lo[i], key[r][i]), hi[i] = fmaxf(hi[i], key[r][i]);
    nabi_box_pack(lo, hi, b);
}

/* ---- summaries ------------------------------------------------------------------------- */

/* The query as nabi_box_bound() sees it. */
static float rounded(const nabi_box_query *q, int i) { return (float)(q->pos[i] + q->neg[i]) * q->scale; }

static void test_bound_holds(void) {
    for (int round = 0; round < 500; ++round) {
        const float size = powf(10, (float)(round % 9) - 4);
        float key[ROWS][D], q[D];
        for (int i = 0; i < D; ++i) q[i] = noise() * size;
        for (int r = 0; r < ROWS; ++r)
            for (int i = 0; i < D; ++i) key[r][i] = noise() / size + (i % 7 == 0 ? 3 / size : 0);
        nabi_box b;
        nabi_box_query a;
        box_of(key, ROWS, &b);
        nabi_box_pack_query(q, &a);
        const float bound = nabi_box_bound(&b, &a);
        double exact = 0;
        for (int i = 0; i < D; ++i) {
            float lo = key[0][i], hi = lo;
            for (int r = 1; r < ROWS; ++r) lo = fminf(lo, key[r][i]), hi = fmaxf(hi, key[r][i]);
            exact += fmax((double)rounded(&a, i) * lo, (double)rounded(&a, i) * hi);
            CHECK(fabsf(rounded(&a, i) - q[i]) <= a.scale * 0.501f);
        }
        for (int r = 0; r < ROWS; ++r) {
            double dot = 0;
            for (int i = 0; i < D; ++i) dot += (double)rounded(&a, i) * key[r][i];
            CHECK(dot <= bound + 1e-4 * fabsf(bound));
        }
        CHECK(bound >= exact - 1e-4 * fabs(exact) && bound <= 1.05 * exact); /* and it is tight */
    }
}

static void test_box_edges(void) {
    float zero[1][D] = {{0}}, one[1][D] = {{0}}, q[D] = {0};
    nabi_box b;
    nabi_box_query a;
    box_of(zero, 1, &b);
    q[5] = -2;
    nabi_box_pack_query(q, &a);
    CHECK(nabi_box_bound(&b, &a) == 0);
    one[0][5] = -3; /* a negative channel against a negative query */
    box_of(one, 1, &b);
    CHECK(b.lo[5] >= -127 && fabsf(nabi_box_bound(&b, &a) - 6) < 0.1f);
    memset(q, 0, sizeof q);
    nabi_box_pack_query(q, &a);
    CHECK(nabi_box_bound(&b, &a) == 0);
}

/* One token of one page answers the query. The box must rank that page first; the mean of the page's
 * keys, from which the sketch is made, must not be enough, or the test shows nothing. */
static void test_box_finds_one_token(void) {
    enum { PAGES = 512, TRIALS = 40 };
    static nabi_box box[PAGES];
    int by_box = 0, by_mean = 0;
    for (int trial = 0; trial < TRIALS; ++trial) {
        float q[D], best = -INFINITY, best_mean = -INFINITY;
        const int needle = (int)(next_random() % PAGES);
        int found = -1, found_mean = -1;
        for (int i = 0; i < D; ++i) q[i] = noise();
        nabi_box_query a;
        nabi_box_pack_query(q, &a);
        for (int p = 0; p < PAGES; ++p) {
            float key[ROWS][D], mean = 0;
            for (int r = 0; r < ROWS; ++r)
                for (int i = 0; i < D; ++i) {
                    key[r][i] = 0.4f * noise() + (p == needle && r == 9 ? 1.5f * q[i] : 0);
                    mean += key[r][i] * q[i];
                }
            /* Other pages lean towards the query a little with every token. */
            const float lean = p % 8 == 0 ? 0.15f : 0;
            for (int r = 0; r < ROWS; ++r)
                for (int i = 0; i < D; ++i) key[r][i] += lean * q[i], mean += lean * q[i] * q[i];
            box_of(key, ROWS, &box[p]);
            const float bound = nabi_box_bound(&box[p], &a);
            if (bound > best) best = bound, found = p;
            if (mean > best_mean) best_mean = mean, found_mean = p;
        }
        by_box += found == needle, by_mean += found_mean == needle;
    }
    CHECK(by_box == TRIALS);
    CHECK(by_mean < TRIALS / 2);
}

/* ---- a small model of the engine ---------------------------------------------------------- */

static nabi_kv_page page[MANY];
static float score[MANY];
static uint32_t used[MANY];
static uint16_t scratch[1024];

typedef struct {
    nabi_kv_view v;
    nabi_window w;
    uint32_t clock;
} cache;

static cache make_cache(uint32_t frames) {
    memset(page, 0, sizeof page), memset(score, 0, sizeof score), memset(used, 0, sizeof used);
    cache c = {{0, 0, frames, 1, 0, 0, page}, nabi_window_split(frames), 0};
    CHECK(c.w.sinks + c.w.recent + c.w.top == frames - 1 && c.w.top <= 1024);
    return c;
}

/* Applies a step's plan under the engine's rules. */
static nabi_kv_plan step(cache *c) {
    nabi_kv_plan p = {0};
    CHECK(!nabi_window_plan(&c->v, &c->w, score, used, ++c->clock, scratch, &p));
    CHECK(p.evicted <= NABI_KV_MAX_MOVES && p.prefetched <= c->w.recall);
    for (uint32_t i = 0; i < p.evicted; ++i) {
        nabi_kv_page *x = &page[p.evict[i]];
        CHECK(p.evict[i] < c->v.pages && x->resident && x->complete);
        CHECK(p.evict[i] >= c->w.sinks && p.evict[i] < c->v.pages - c->w.recent);
        x->resident = 0, x->in_host = 1, --c->v.resident;
    }
    for (uint32_t i = 0; i < p.prefetched; ++i) {
        nabi_kv_page *x = &page[p.prefetch[i]];
        CHECK(p.prefetch[i] < c->v.pages && !x->resident && x->in_host);
        x->resident = 1, ++c->v.resident;
    }
    CHECK(c->v.resident <= c->v.frames);
    if (c->v.pages >= c->v.frames) CHECK(c->v.resident < c->v.frames); /* room for the next page */
    return p;
}

static void append(cache *c) { /* a whole page of tokens */
    CHECK(c->v.resident < c->v.frames && c->v.pages < MANY);
    page[c->v.pages++] = (nabi_kv_page){.resident = 1, .complete = 1};
    ++c->v.resident;
}

static void fill(cache *c, uint32_t pages) {
    while (c->v.pages < pages) append(c), step(c);
}

/* ---- selection ------------------------------------------------------------------------------ */

static int by_score(const void *a, const void *b) {
    return nabi_page_worse(score, *(const uint16_t *)a, *(const uint16_t *)b) ? 1 : -1;
}

static void test_top_pages(void) {
    static uint16_t all[MANY], got[1024];
    for (int round = 0; round < 200; ++round) {
        cache c = make_cache(8);
        c.v.pages = 1 + next_random() % 600;
        c.v.host_tier = round % 5 != 0;
        const uint32_t first = next_random() % 5, k = next_random() % 40;
        uint32_t n = 0;
        for (uint32_t i = 0; i < c.v.pages; ++i) {
            page[i] = (nabi_kv_page){.resident = next_random() % 3 == 0, .in_host = next_random() % 4 != 0,
                                     .complete = next_random() % 9 != 0};
            score[i] = i % 50 == 7 ? NAN : (float)(next_random() % 90); /* many ties */
            if (i >= first && page[i].complete && i % 50 != 7 && (page[i].resident || (c.v.host_tier && page[i].in_host)))
                all[n++] = (uint16_t)i;
        }
        qsort(all, n, sizeof *all, by_score);
        const uint32_t m = nabi_top_pages(&c.v, score, first, c.v.pages, k, got);
        CHECK(m == (n < k ? n : k));
        CHECK(!memcmp(got, all, m * sizeof *got));
    }
}

/* ---- window, eviction and recall --------------------------------------------------------------- */

static void test_split(void) {
    for (uint32_t frames = 4; frames <= 1024; ++frames) make_cache(frames);
    const nabi_window w = nabi_window_split(2048 / 16);
    CHECK(w.sinks == 4 && w.recent == 64 && w.top == 59);
}

static void test_nothing_moves_while_it_fits(void) {
    cache c = make_cache(16);
    for (int i = 0; i < 15; ++i) {
        append(&c);
        const nabi_kv_plan p = step(&c);
        CHECK(!p.evicted && !p.prefetched);
    }
}

static void test_lru_order(void) {
    cache c = make_cache(16); /* 1 sink, 8 recent, 6 best */
    fill(&c, 15);
    score[3] = 9, score[1] = 8; /* pinned by their score although they are the oldest */
    c.w.top = 2;
    c.clock = 10;
    used[2] = 7, used[4] = 5, used[5] = 6, used[6] = 8, used[7] = 9;
    append(&c);
    nabi_kv_plan p = step(&c);
    CHECK(p.evicted == 1 && p.evict[0] == 4 && !p.prefetched);
    append(&c);
    p = step(&c);
    CHECK(p.evicted == 1 && p.evict[0] == 5);
    page[2].mass = 0.5f; /* attention really reads page 2, so page 6 is next */
    append(&c);
    p = step(&c);
    CHECK(p.evicted == 1 && p.evict[0] == 6 && page[2].resident && page[1].resident && page[3].resident);
}

static void test_recall(void) {
    cache c = make_cache(32);
    fill(&c, 400);
    const uint16_t want[6] = {50, 60, 70, 80, 90, 100};
    for (int i = 0; i < 6; ++i) {
        CHECK(!page[want[i]].resident && page[want[i]].in_host);
        score[want[i]] = 20 - (float)i;
    }
    nabi_kv_plan p = step(&c); /* the best first, at most w.recall in one step */
    CHECK(c.w.recall == 4 && p.prefetched == 4 && !memcmp(p.prefetch, want, sizeof *want * 4));
    p = step(&c);
    CHECK(p.prefetched == 2 && p.prefetch[0] == 90 && p.prefetch[1] == 100);
    p = step(&c); /* settled: the same query moves nothing */
    CHECK(!p.evicted && !p.prefetched);
    /* No longer among the best, but used last: still cached for a while. */
    for (int i = 0; i < 6; ++i) score[want[i]] = 0;
    c.w.top = 0;
    fill(&c, 403);
    for (int i = 0; i < 6; ++i) CHECK(page[want[i]].resident);
    fill(&c, 440);
    for (int i = 0; i < 6; ++i) CHECK(!page[want[i]].resident);
}

static void test_no_host_tier(void) {
    cache c = make_cache(16);
    c.v.host_tier = 0;
    fill(&c, 60);
    score[20] = 9;
    CHECK(!step(&c).prefetched && !page[20].resident);
}

/* 256K tokens with a new query at every page: the hot set never grows. */
static void test_long_text(void) {
    const uint32_t sizes[] = {4, 6, 16, 128, 256};
    for (int s = 0; s < 5; ++s) {
        cache c = make_cache(sizes[s]);
        while (c.v.pages < (sizes[s] == 128 ? MANY : 1500)) {
            append(&c);
            for (int i = 0; i < 8; ++i) score[next_random() % c.v.pages] = noise();
            step(&c);
            for (uint32_t i = 0; i < c.v.pages && i < c.w.sinks; ++i) CHECK(page[i].resident);
            for (uint32_t i = c.v.pages > c.w.recent ? c.v.pages - c.w.recent : 0; i < c.v.pages; ++i) CHECK(page[i].resident);
        }
        uint32_t resident = 0;
        for (uint32_t i = 0; i < c.v.pages; ++i) {
            resident += page[i].resident;
            CHECK(page[i].resident || page[i].in_host); /* nothing is lost */
        }
        CHECK(resident == c.v.resident);
    }
}

int main(void) {
    test_bound_holds();
    test_box_edges();
    test_box_finds_one_token();
    test_top_pages();
    test_split();
    test_nothing_moves_while_it_fits();
    test_lru_order();
    test_recall();
    test_no_host_tier();
    test_long_text();
    puts("nabi_tiered: all tests passed");
    return 0;
}
