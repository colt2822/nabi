/*
 * nabi_cuda_engine.h - a whole Qwen3 NABI model on one GPU: libnabi_cuda.so.
 *
 * One library runs 2.125-bit files (version 1) and 3.125-bit and 3.25-bit files (version 3). The tensors'
 * dtype selects the kernel and the activation range: [-31, 31] with 2.125 bits, INT8 [-127, 127] with 3.
 * Version 4 files have 3-bit panels and a mixture of experts (Qwen3-MoE) with at most 1024 experts per layer.
 *
 *     token -> Q4_0 row from host RAM -> n_layers blocks -> RMSNorm -> Q8_0 head -> sampler
 *
 * The active KV frames and all weights except the embedding table share one device allocation sized
 * beforehand (nabi_cuda_plan). Pinned host pages are outside that VRAM budget.
 *
 * The library also exports NABI_RUN_BACKEND_SYMBOL of nabi_run.h, which gives nabi_run.c
 * the weight products only. That path copies activations over PCIe and is much slower.
 *
 * KV pages work as in nabi_run.h, but hold 16 positions instead of 64: page p there is pages
 * 4p .. 4p+3 here. An engine is not thread-safe.
 */
#ifndef NABI_CUDA_ENGINE_H
#define NABI_CUDA_ENGINE_H

#include "nabi_run.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NABI_CUDA_PAGE_TOKENS = 16,
    NABI_CUDA_KMAX = 4,      /* tokens fused into one pass over the weights */
    NABI_CUDA_PREFILL_KMAX = 32, /* the same in nabi_cuda_prefill(), with 3-bit panels */
    NABI_CUDA_MAX_STRETCH = 8, /* hot_tokens: max_seq up to this many times max_positions */
    NABI_CUDA_HEAD_DIM = 128 /* every Qwen3 model */
};
#define NABI_CUDA_DEFAULT_BUDGET 4600000000ull /* bytes, with 2.125-bit panels */
#define NABI_CUDA_DEFAULT_BUDGET_3BIT 7200000000ull
/* Qwen3-30B-A3B with 3.25-bit panels and all 40,960 FP16 KV positions uses 16.55 GB. */
#define NABI_CUDA_DEFAULT_BUDGET_MOE 17000000000ull

/* Format of the KV cache. Q8_0 and Q4_0 have one binary16 scale per position, head and 32 channels: 136 or 72
 * bytes per head and position instead of 256. F16 is the default and gives the same bits as before Q8_0 existed. */
enum { NABI_CUDA_KV_F16 = 0, NABI_CUDA_KV_Q8 = 1, NABI_CUDA_KV_Q4 = 2 };

typedef struct nabi_cuda nabi_cuda;

/* Bytes. total is the size of the one device allocation. The CUDA context, the code and the
 * driver's own memory come on top and are not known here. */
typedef struct {
    uint64_t panels, norms, head, overlay, scratch;
    uint64_t kv, kv_page, kv_frames, kv_tokens;
    uint64_t total, budget;
    uint64_t embed_host;               /* stays in the mapped file */
    uint64_t host_pages;               /* pinned RAM holding evicted pages, now */
    uint64_t device_free, device_total; /* from the driver, now; 0 from nabi_cuda_plan */
    uint64_t routers;                  /* BF16 matrices that choose the experts; part of total */
} nabi_cuda_vram;

typedef struct {
    const char *path;          /* .nabi file with a Q8_0 head */
    const char *overlay;       /* safetensors file of dense outlier columns, or NULL; 2.125-bit panels only */
    int32_t device;
    uint32_t host_tier;        /* keep evicted pages in pinned RAM */
    uint32_t track_pages;      /* fill mass, sketch and query of nabi_cuda_kv_view() */
    uint32_t sketch_layer;     /* as in nabi_run_options */
    uint64_t vram_budget;      /* 0: the default for the file's version */
    uint64_t max_seq;          /* 0: the model's max_positions; see hot_tokens for extension */
    uint32_t kv_quant;         /* NABI_CUDA_KV_* */
    uint32_t hot_tokens;       /* 0: manual paging. Otherwise a multiple of 16, >=64.
                                * Requires host_tier and track_pages. Enables automatic
                                * retrieval: attention reads at most this many positions, the first pages,
                                * the latest and those that match the query best (nabi_tiered.h).
                                * YaRN above max_positions (nabi_rope.h), up to
                                * NABI_CUDA_MAX_STRETCH times. Qwen validated Qwen3 up to 131,072.
                                * A file with NABI_FILE_YARN is never stretched further. */
    uint32_t prefill_k;        /* widest pass of nabi_cuda_prefill(): 4, 16 or 32; 0: the default, 32 */
    uint32_t pro_kv;           /* center Q8_0 or Q4_0 keys before RoPE, off by default */
} nabi_cuda_options;

/* Needs no GPU and no file. Uses the dimensions, head_dtype, kv_budget_bytes (0: all that is
 * left), max_seq, max_positions and kv_dtype (NABI_DTYPE_Q8_0, NABI_DTYPE_Q4_0, or else F16) of `shape`. Returns -1 if the shape is unsupported or one page does not fit;
 * sizes beyond 64 bits do not fit either. Use track_pages=2 to budget automatic tiering
 * scratch, and kv_budget_bytes = hot_tokens * kv_page / 16. For extended contexts set
 * shape.max_positions to the requested logical limit after validating the
 * NABI_CUDA_MAX_STRETCH bound. With shape.pro_kv, scratch also covers the means, calibration
 * keys and rotations for the logical context. The KV page size is unchanged. */
int nabi_cuda_plan(const nabi_run_shape *shape, uint64_t vram_budget, uint64_t overlay_bytes,
                   int track_pages, nabi_cuda_vram *out);
/* The same for NABI_DTYPE_PANELS, NABI_DTYPE_P3125 or NABI_DTYPE_P3250. */
int nabi_cuda_plan_panels(const nabi_run_shape *shape, uint32_t panel_dtype, uint64_t vram_budget,
                          uint64_t overlay_bytes, int track_pages, nabi_cuda_vram *out);

nabi_cuda *nabi_cuda_create(const nabi_cuda_options *o, char *err, size_t err_len);
void nabi_cuda_destroy(nabi_cuda *e);
/* Number of keys used to fit the mean, or zero for an ordinary cache. */
uint32_t nabi_cuda_pro_kv_window(const nabi_cuda *e);
/* Wait for previously queued work on this engine, including headless prefill. */
int nabi_cuda_sync(nabi_cuda *e);
/* Independent documents, packed densely. NULL offsets selects consecutive positions. All files must
 * have the engine's kv_quant. Keys of Q8_0 and Q4_0 documents at an offset other than 0 are rounded again.
 * PRO-KV supports causal prefixes only. Each independent document would need its own mean. */
int nabi_cuda_vault_mount(nabi_cuda *e, const char *const *paths, const uint64_t *offsets,
                          size_t count, uint64_t *mounted, uint64_t *room);
/* Fresh isolated prefill. Begin a segment at offset or pass begin=0 to
 * let subsequent tokens attend to all segments. */
int nabi_cuda_vault_segment(nabi_cuda *e, int begin, uint64_t offset);
/* Copies one page as a vault file would hold it, unused rows zeroed. For checks of mounted
 * documents, which cannot be saved. bytes must be kv_page. */
int nabi_cuda_vault_page(nabi_cuda *e, uint32_t page, void *dst, size_t bytes);
/* Snapshot all decoded positions. Load checks an optional prompt prefix of up to n
 * tokens before replacing the cache. Returns 0 or -1 (see nabi_cuda_error). */
int nabi_cuda_vault_save(nabi_cuda *e, const char *path);
int nabi_cuda_vault_load(nabi_cuda *e, const char *path, const uint32_t *prompt, size_t n, uint64_t *restored);
void nabi_cuda_reset(nabi_cuda *e); /* back to position 0 */
const char *nabi_cuda_error(const nabi_cuda *e);
const nabi_file_header *nabi_cuda_info(const nabi_cuda *e);

/* Decode 1 <= k <= NABI_CUDA_KMAX consecutive tokens in one pass.
 *   logits  [k][vocab], or NULL
 *   next    [k], the token chosen after each position, or NULL
 *   s       NULL or temperature <= 0: greedy, the lowest id wins ties. Otherwise
 *           s->seed advances by k if next is not NULL.
 * A NaN or +infinity among the logits is an error whenever the head runs, also with next == NULL;
 * nabi_cuda_reset() is needed after it.
 * With logits == next == NULL the head is skipped, and the call returns before the GPU is done
 * unless pages are tracked. Returns NABI_RUN_OK, NABI_RUN_KV_FULL (nothing changed) or
 * NABI_RUN_ERROR.
 *
 * top_k and top_p keep the same tokens as nabi_run_sample(), except that all tokens tied with
 * the last kept logit stay, and that top_p adds up FP32 weights in fixed point, so a token within
 * rounding of the cut-off can fall on the other side. The random stream is a different one. */
int nabi_cuda_step(nabi_cuda *e, const uint32_t *tokens, uint32_t k, float *logits,
                   nabi_run_sampler *s, uint32_t *next);

/* Decode n tokens without looking at the output: the same KV cache, bit for bit, as nabi_cuda_step() with
 * logits == next == NULL gives, but in passes of 16 or 32 tokens where possible. That needs 3-bit panels,
 * no tracked pages and a position that is a multiple of 16; what comes before the first such position and
 * after the last goes in passes of up to NABI_CUDA_KMAX. Returns before the GPU is done.
 * With hot_tokens, cold pages move to host RAM on the way, as in nabi_cuda_step().
 * NABI_RUN_KV_FULL: the n tokens do not all fit, and nothing was changed. */
int nabi_cuda_prefill(nabi_cuda *e, const uint32_t *tokens, uint32_t n);

/* Score pending token + up to three guesses in one greedy step. On success,
 * next[0..written) contains the matching prefix and one greedy correction/bonus,
 * cut at stop (UINT32_MAX disables). KV advances by written, leaving the last
 * emitted token pending. next needs k slots and must not overlap tokens.
 * Tracked pages use k=1 to preserve their mass and sketches. KV_FULL retries
 * with fewer guesses. *k_used returns the actual batch width. */
int nabi_cuda_verify(nabi_cuda *e, const uint32_t *tokens, uint32_t k, uint32_t stop,
                     uint32_t *next, uint32_t *written, uint32_t *k_used);

/* The same with the sampler of nabi_cuda_step() (NULL: greedy) and any number of stop tokens. The tokens
 * and s->seed afterwards are those of one-token steps with the same seed. */
int nabi_cuda_verify_sampled(nabi_cuda *e, const uint32_t *tokens, uint32_t k, nabi_run_sampler *s,
                             const uint32_t *stops, uint32_t n_stops, uint32_t *next, uint32_t *written,
                             uint32_t *k_used);

/* Forget everything from position pos on. An error, with nothing changed, if pos is ahead, if pages are
 * tracked, or if pos is inside an evicted page. */
int nabi_cuda_rewind(nabi_cuda *e, uint64_t pos);

/* ---- speculative decoding -------------------------------------------------------------- */

/* accepted / drafted is the hit rate; emitted = passes + accepted, or one less if a stop token was a guess. */
typedef struct {
    uint32_t emitted, passes, drafted, accepted;
} nabi_cuda_spec_stats;

/* One dual-engine pass. Supply distinct untracked engines with identical token IDs,
 * prefilled to the same position before pending. Both must have space for
 * k=min(room,4) rows, room>0. out has k slots. On success both caches advance
 * by *count, leaving out[*count-1] pending. Only target choices advance sampler.
 * stats accumulates across calls (initialize to zero). Reset both on ERROR. */
int nabi_cuda_draft_step(nabi_cuda *e, nabi_cuda *draft, uint32_t pending, uint32_t room,
                         nabi_run_sampler *sampler, const uint32_t *stops, uint32_t n_stops,
                         uint32_t *out, uint32_t *count, nabi_cuda_spec_stats *stats);

/* The text of one sequence, from which guesses are copied. Decoding with it is exact: it only changes
 * how many tokens one pass yields. */
typedef struct nabi_cuda_spec nabi_cuda_spec;
nabi_cuda_spec *nabi_cuda_spec_open(uint32_t capacity); /* tokens; NULL: 0, above 2^30, or out of memory */
void nabi_cuda_spec_close(nabi_cuda_spec *s);
int nabi_cuda_spec_append(nabi_cuda_spec *s, const uint32_t *tokens, uint32_t n); /* -1: they do not fit */
void nabi_cuda_spec_get_stats(const nabi_cuda_spec *s, nabi_cuda_spec_stats *out);

/* One pass. The last token of the text is pending: all before it are in the KV cache. Writes up to
 * min(room, NABI_CUDA_KMAX) >= 1 new tokens to out and to the text; the last one is pending then.
 * Returns as nabi_cuda_step(). NABI_RUN_ERROR without nabi_cuda_error() means that room is 0, or that
 * the text is empty or could outgrow its capacity. */
int nabi_cuda_spec_step(nabi_cuda *e, nabi_cuda_spec *s, uint32_t room, nabi_run_sampler *sampler,
                        const uint32_t *stops, uint32_t n_stops, uint32_t *out, uint32_t *count);

/* Greedy, in one call. Prefill history[0..n-1) with nabi_cuda_step first. history[n-1] is pending.
 * Generate up to limit tokens (including stop) into out. On KV_FULL the
 * emitted prefix remains valid. Use UINT32_MAX for fixed length. */
int nabi_cuda_spec_decode(nabi_cuda *e, const uint32_t *history, uint32_t n, uint32_t limit,
                          uint32_t stop, uint32_t *out, nabi_cuda_spec_stats *stats);

/* The state nabi_kv_hook functions such as nabi_bitrip_hook() take. Mass, sketches and query are
 * zero without track_pages. Valid until the next call. */
int nabi_cuda_kv_view(nabi_cuda *e, nabi_kv_view *out);

/* Automatic moves since reset. host_bytes includes pinned slabs held for reuse. */
void nabi_cuda_tiered_stats(const nabi_cuda *e, nabi_run_stats *out);

/* Manual paging (hot_tokens=0). Take the lists of a nabi_kv_plan. Only complete resident pages can be evicted; only pages with
 * a host copy can come back. The list is checked first: on error nothing moves. */
int nabi_cuda_evict_pages(nabi_cuda *e, const uint16_t *pages, uint32_t n);
int nabi_cuda_prefetch_pages(nabi_cuda *e, const uint16_t *pages, uint32_t n);

int nabi_cuda_vram_stats(nabi_cuda *e, nabi_cuda_vram *out);

#ifdef __cplusplus
}
#endif

#endif
