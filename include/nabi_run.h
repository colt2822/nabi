/*
 * nabi_run.h - streaming decode of a whole Qwen3 model from one .nabi file.
 *
 *     token -> embedding row -> n_layers blocks -> RMSNorm -> head -> sample
 *
 * The file reader and the panel kernels come from libnabi_block.so. The blocks compute
 * exactly what nabi_block_step() computes: with an F32 cache the hidden states are
 * bit-identical. The difference is the KV cache, which is paged.
 *
 * KV cache: one page holds NABI_KV_PAGE_TOKENS positions of every layer. kv_budget_bytes
 * buys a fixed number of page frames, allocated once and never exceeded. When all frames
 * are taken, decoding stops with NABI_RUN_KV_FULL unless a hook evicts pages. Evicted pages
 * are invisible to attention; with host_tier they are kept in host RAM and can come back.
 *
 * Eviction makes attention approximate. A page that returns has its exact bytes and its
 * original positions, but the tokens decoded while it was away did not see it: their hidden
 * states differ, and so do the keys and values that every layer after the first stored for
 * them. Bringing the page back does not recompute those, so with two or more layers the
 * output generally keeps differing from a run without eviction. Only a run that evicts
 * nothing, or that restores a page before the next token, is exact.
 */
#ifndef NABI_RUN_H
#define NABI_RUN_H

#include "nabi_block.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    NABI_KV_PAGE_TOKENS = 64, /* the page size of Bitrip-KV */
    NABI_KV_MAX_MOVES = 16,   /* evictions or prefetches in one step */
    NABI_KV_MAX_PAGES = 65535,

    NABI_RUN_OK = 0,
    NABI_RUN_ERROR = -1,   /* see nabi_run_error(). A bad argument (token id, empty prompt,
                              sampler) changes nothing; after any other error only
                              nabi_run_reset() helps */
    NABI_RUN_KV_FULL = -2, /* no free frame, or max_seq reached; the state is intact */
    NABI_RUN_STOPPED = 1,  /* the token callback asked to stop */
    NABI_RUN_EOS = 2
};

/* ---- KV eviction hook ----------------------------------------------------- */

typedef struct {
    uint64_t sketch;   /* SimHash of the mean key, before RoPE; 0 until complete */
    float mass;        /* share of this step's attention, mean over layers and heads */
    uint8_t resident;  /* in a frame, seen by attention */
    uint8_t complete;  /* all positions written; only complete pages can be evicted */
    uint8_t in_host;   /* has a copy in host RAM, so it can be prefetched */
    uint8_t reserved;
} nabi_kv_page;

typedef struct {
    uint32_t pages, resident, frames; /* pages includes the open one */
    uint32_t host_tier;
    uint64_t pos;    /* tokens decoded so far */
    uint64_t query;  /* SimHash of this step's mean query, comparable with sketch */
    const nabi_kv_page *page;
} nabi_kv_view;

typedef struct {
    uint32_t evicted, prefetched;
    uint16_t evict[NABI_KV_MAX_MOVES], prefetch[NABI_KV_MAX_MOVES];
} nabi_kv_plan;

/* Called after every step with an empty plan to fill in. Evictions are applied first.
 * A nonzero return, or a plan that breaks the rules above, is NABI_RUN_ERROR. To go on
 * past the budget it must leave one frame free whenever the newest page is complete. */
typedef int (*nabi_kv_hook)(void *user, const nabi_kv_view *view, nabi_kv_plan *plan);

/* Bitrip-KV (bitrip/kv_controller/kv_kernel.c built as a shared library) as a hook:
 * pass nabi_bitrip_hook with the returned object as user pointer. One per nabi_run.
 * The controller needs NABI_BITRIP_MIN_FRAMES frames. With fewer the hook plans nothing:
 * nabi_run_open() accepts that if max_seq fits in the frames, so that nothing ever has to
 * leave, and refuses it otherwise. It also refuses more than NABI_BITRIP_MAX_PAGES pages. */
enum { NABI_BITRIP_MIN_FRAMES = 4, NABI_BITRIP_MAX_PAGES = 2048 };
typedef struct nabi_bitrip nabi_bitrip;
nabi_bitrip *nabi_bitrip_open(const char *library, char *err, size_t err_len);
void nabi_bitrip_close(nabi_bitrip *b);
/* NULL user selects the built-in mass + sketch policy up to NABI_KV_MAX_PAGES. */
int nabi_bitrip_hook(void *bitrip, const nabi_kv_view *view, nabi_kv_plan *plan);

/* ---- weight backend hook --------------------------------------------------- */

/* One matrix stored as panels[groups][outs], inside the mapped file. The pointer is the
 * matrix's identity: a backend uploads everything in open() and looks it up later. */
typedef struct {
    const nabi_panel *panels;
    uint32_t groups, outs;
    float *y; /* [32 * outs], to be overwritten */
} nabi_run_matrix;

/* Weight products on another device. Norms, RoPE, attention and the KV cache stay in
 * nabi_run.c. src/nabi_cuda.cu has the kernels for this but is a stand-alone program; a
 * library wrapping them must export NABI_RUN_BACKEND_SYMBOL with type nabi_run_backend_open. */
typedef struct {
    void *ctx;
    /* If the open function fails it must release what it allocated: close is not called.
     * y = W x for n matrices that share one input: codes[128 * groups], ax[groups]. */
    int (*project)(void *ctx, const nabi_run_matrix *m, int n, const int8_t *codes, const float *ax);
    void (*close)(void *ctx); /* may be NULL */
} nabi_run_backend;

#define NABI_RUN_BACKEND_SYMBOL "nabi_run_backend_open_v1"
typedef int (*nabi_run_backend_open)(const nabi_file *file, nabi_run_backend *out, char *err,
                                     size_t err_len);

/* ---- memory ---------------------------------------------------------------- */

typedef struct {
    uint32_t n_layers, hidden, intermediate, heads, kv_heads, head_dim, vocab;
    uint32_t embed_dtype, head_dtype; /* NABI_DTYPE_*; head 0 = tied to the embedding */
    uint32_t kv_dtype;                /* F16, F32, Q8_0 or Q4_0; Q8_0/Q4_0 need head_dim % 32 == 0 */
    uint32_t embed_on_host;           /* count the embedding as host memory; ignored if the
                                         head is tied, since every token reads all of it */
    uint32_t max_positions;           /* the model's limit; 0 = none */
    uint64_t kv_budget_bytes, max_seq;
    uint32_t no_qk_norm;              /* nonzero: the file has NABI_FILE_NO_QK_NORM */
    /* Mixture of experts, version 4; all 0 in a dense model. As in the file, intermediate is
     * num_experts_per_tok * moe_intermediate. */
    uint32_t num_experts, num_experts_per_tok, moe_intermediate;
    uint32_t pro_kv;                  /* budget centered Q8_0 or Q4_0 keys and their calibration window */
} nabi_run_shape;

/* Exact sizes of what the engine stores, computed and not measured. `device` is what a card
 * would hold if all of it were placed there; nabi_run.c itself runs everything on the CPU
 * except the weight products of a backend. A driver's context, a backend's own buffers and
 * allocator overhead come on top and are not known here. */
typedef struct {
    uint64_t panels, norms, embed, head;
    uint64_t kv, kv_page, kv_frames, kv_tokens; /* kv = kv_frames * kv_page <= budget */
    uint64_t scratch;
    uint64_t device; /* all of the above, without embed if it is on the host */
    uint64_t host;   /* embed if it is on the host; excludes the evicted pages */
    uint64_t routers; /* BF16 router matrices, part of device; 0 in a dense model */
} nabi_run_memory;

/* Needs no model file; nabi_run_open() uses the same computation. Returns 0, or -1 if the
 * shape is invalid or a size does not fit in 63 bits. NABI_RUN_KV_FULL means that the budget
 * is below one page and nabi_run_open() would refuse it; *out is filled in, and kv_page is the
 * smallest budget that works. */
int nabi_run_plan(const nabi_run_shape *shape, nabi_run_memory *out);

/* ---- engine ---------------------------------------------------------------- */

/* A table outside the .nabi file, which has no checksum: `bytes` at `offset` of `path`, [vocab][hidden]. */
typedef struct {
    const char *path; /* NULL: use the table in the .nabi file */
    uint64_t offset, bytes;
    uint32_t dtype;
} nabi_run_table;

typedef struct {
    const char *path;
    nabi_run_table embed, head;
    uint64_t kv_budget_bytes;
    uint64_t max_seq;        /* 0: as many positions as the budget holds and the model has;
                                more than the model's max_positions is an error */
    uint32_t kv_dtype;       /* 0: F16; also F32, Q8_0, Q4_0 */
    uint32_t embed_on_host;  /* accounting only */
    uint32_t host_tier;      /* keep evicted pages in host RAM */
    uint32_t sketch_layer;   /* layer whose keys and queries are sketched */
    int32_t isa;             /* nabi_isa, or -1 for the best */
    int32_t threads;         /* 0: OpenMP's default, or 1 for a tiny model; needs OpenMP */
    nabi_kv_hook kv_hook;    /* may be NULL */
    void *kv_user;
    const char *backend;     /* shared library, or NULL for the CPU */
    uint32_t pro_kv;         /* center the keys of a Q8_0 or Q4_0 cache: PRO-KV in nabi_kv_quant.h */
} nabi_run_options;

typedef struct {
    uint64_t hook_calls, evicted, prefetched;
    uint64_t pages, resident, host_bytes; /* now */
} nabi_run_stats;

typedef struct nabi_run nabi_run;

/* Reads the whole file once to check the CRC-32 of the tensor table and of every tensor.
 * The 256-byte header has no checksum; its fields are checked for plausibility only. */
nabi_run *nabi_run_open(const nabi_run_options *o, char *err, size_t err_len);
void nabi_run_close(nabi_run *r);
void nabi_run_reset(nabi_run *r); /* position 0, statistics cleared */
/* Make dst hold exactly the first n positions of src. dst == src rewinds. Both must be opened from
 * the same model with the same tables and kv_dtype; of that, the header and the KV layout are checked.
 * Neither may have a KV hook. The bytes are copied, so decoding goes on as if dst had decoded those
 * tokens itself. nabi_run_hidden() is zero until the next step. Returns NABI_RUN_OK,
 * NABI_RUN_KV_FULL if n does not fit in dst, or NABI_RUN_ERROR; dst is unchanged unless OK. */
int nabi_run_copy_prefix(nabi_run *dst, const nabi_run *src, uint64_t n);
const char *nabi_run_error(const nabi_run *r);
const nabi_file_header *nabi_run_info(const nabi_run *r);
void nabi_run_get_memory(const nabi_run *r, nabi_run_memory *out);
void nabi_run_get_stats(const nabi_run *r, nabi_run_stats *out);

/* Persist the decoded KV cache as a .nabi_kv file (the CUDA vault layout: 16-token
 * pages, head_dim 128, FP16, Q8_0 or Q4_0). Load checks the header, the KV dtype and
 * an optional prompt prefix of up to n tokens before replacing the cache. A matching
 * file restores the same cache bytes, so the next logits are bit-identical. Returns 0,
 * or -1 with nabi_run_error() set. A rejected load leaves the live cache unchanged. */
int nabi_run_vault_save(nabi_run *r, const char *path);
int nabi_run_vault_load(nabi_run *r, const char *path, const uint32_t *prompt, size_t n, uint64_t *restored);

/* Decode one token. logits[vocab] may be NULL, which skips the head. */
int nabi_run_step(nabi_run *r, uint32_t token, float *logits);
uint64_t nabi_run_position(const nabi_run *r);
const float *nabi_run_hidden(const nabi_run *r); /* last step's state before the final norm */

typedef struct {
    float temperature; /* finite; <= 0: greedy, the lowest id wins ties */
    float top_p;       /* not NaN; >= 1: off */
    uint32_t top_k;    /* 0: off */
    uint64_t seed;
} nabi_run_sampler;

/* Advances s->seed unless greedy. Returns -1, with nabi_run_error() set and the engine still
 * usable, if a logit is NaN or +infinity or if the sampler is invalid. -infinity excludes a
 * token; if all are excluded the result is token 0, whose logit tells. */
long nabi_run_sample(nabi_run *r, const float *logits, nabi_run_sampler *s);

typedef struct {
    uint32_t token, is_prompt;
    uint64_t index;    /* within the prompt, or within the generated tokens */
    uint64_t ns;       /* since nabi_run_generate() was called */
} nabi_run_event;

/* Called for each prompt token once it is processed and each new token once it is sampled.
 * Nonzero stops. */
typedef int (*nabi_run_on_token)(void *user, const nabi_run_event *e);

/* Continue from the current position: feed the prompt, then sample up to max_new tokens.
 * An end token is reported to the callback too. The last sampled token is not decoded: to
 * continue, pass it as the first token of the next prompt. */
int nabi_run_generate(nabi_run *r, const uint32_t *prompt, size_t n_prompt, size_t max_new,
                      nabi_run_sampler *s, const uint32_t *eos, size_t n_eos,
                      nabi_run_on_token on_token, void *user);

/* ---- CPU speculative decoding --------------------------------------------- */

enum { NABI_RUN_SPEC_K = 4 }; /* pending token plus up to three drafts */

/* Forget everything from position pos on. Causal attention ignores the discarded
 * rows until they are overwritten. An error, with nothing changed, if pos is ahead
 * or a KV hook is set. */
int nabi_run_rewind(nabi_run *r, uint64_t pos);

/* Decode k tokens in one pass. logits is [k][vocab], or NULL to skip the head.
 * Versions 3 and 4 (k <= 16) use one k-wide 3-bit GEMM. Version 1 (k <= 4) fuses
 * up to NABI_KMAX positions per weight pass. k = 1 is nabi_run_step(). A KV hook or a
 * weight backend falls back to k sequential steps. */
int nabi_run_step_k(nabi_run *r, const uint32_t *tokens, uint32_t k, float *logits);

/* Same limits as step_k. Writes only the final row [vocab], or skips the head if NULL. */
int nabi_run_prefill_k(nabi_run *r, const uint32_t *tokens, uint32_t k, float *logits);

/* accepted / drafted is the hit rate. The first new token comes from the prompt
 * logits, so emitted can be one more than passes + accepted. */
typedef struct {
    uint32_t emitted, passes, drafted, accepted;
} nabi_run_spec_stats;

/* Prompt-lookup speculative decoding. Drafts are copied from earlier prompt or
 * output tokens (src/nabi_ngram.c). Each cycle scores the pending token and up to
 * three drafts in one batched pass, keeps the greedy or sampled prefix that
 * matches, emits one correction or bonus token, and rewinds rejected KV rows.
 * The tokens and the sampler seed match nabi_run_generate() with the same seed.
 * stats may be NULL. */
int nabi_run_generate_spec(nabi_run *r, const uint32_t *prompt, size_t n_prompt, size_t max_new,
                           nabi_run_sampler *s, const uint32_t *eos, size_t n_eos,
                           nabi_run_on_token on_token, void *user, nabi_run_spec_stats *stats);

/* NULL layers selects prompt lookup. Otherwise supply n_layers bytes, nonzero
 * for each block to run while drafting on native CPU v3 or v4. Verification always
 * runs all blocks. accepted includes a matched EOS or callback stop token. */
int nabi_run_generate_drafted(nabi_run *r, const uint32_t *prompt, size_t n_prompt, size_t max_new,
                               nabi_run_sampler *s, const uint32_t *eos, size_t n_eos,
                               nabi_run_on_token on_token, void *user, nabi_run_spec_stats *stats,
                               const uint8_t *layers);

#ifdef __cplusplus
}
#endif

#endif
