/*
 * nabi_block.h - the .nabi model file and a dense decoder block that runs from it: Qwen3, or Llama 3 and
 * Mistral, which are the same block without the RMS norms of queries and keys (NABI_FILE_NO_QK_NORM).
 *
 * A .nabi file (docs/NABI_V3_SPEC.md) is used in place through
 * mmap. Everything is little-endian and every tensor starts on a 64-byte boundary:
 *
 *     0             nabi_file_header, 256 bytes
 *     256           nabi_file_tensor[n_tensors], 128 bytes each
 *     data_offset   tensor data, zero-padded to 64 bytes between tensors
 *
 * Tensors keep their Hugging Face names, except that a quantized projection is
 * "<layer>.nabi_panels". Its panels are stored as [cols/128][rows/32], the order
 * nabi_gemv() takes. Norm weights are always F32. The embedding and head may be Q4_0
 * or Q8_0: [rows][cols/32] ggml blocks, a binary16 scale and then 16 or 32 code bytes.
 *
 * Version 3 is the same file with 3-bit panels, in the order src/nabi3_cuda_ops.cuh reads them, so that
 * loading is a copy. Its activations are rounded to INT8, [-127, 127], instead of [-31, 31]. A panel is 1536 bytes of codes, uint32_t[3][8][4][4], and then one (3.125 bits) or
 * two (3.25 bits) binary16 scales for each of its 32 rows; see panel3 there. All 3-bit panels of a
 * file have the size panel_bytes of its header. The CPU runners execute them with src/nabi_3bit_cpu.c.
 *
 * Version 4 is version 3 with a mixture of experts (Qwen3-MoE) in place of every dense MLP. The version 3
 * format is frozen and has no such tensors, hence the new number. num_experts, num_experts_per_tok and
 * moe_intermediate are set, and intermediate is num_experts_per_tok * moe_intermediate, the width that is
 * active for one token. A layer has, instead of mlp.gate_proj, up_proj and down_proj:
 *     mlp.gate.weight                    BF16, [num_experts][hidden], the router
 *     mlp.experts.gate_up_proj.nabi_panels   [num_experts][hidden/128][gate rows/32, then up rows/32]
 *     mlp.experts.down_proj.nabi_panels      [num_experts][moe_intermediate/128][hidden/32]
 * so the matrices of one expert are contiguous and are ordinary version 3 matrices. See docs/NABI_V4_SPEC.md.
 */
#ifndef NABI_BLOCK_H
#define NABI_BLOCK_H

#include "nabi.h"

#ifdef __cplusplus
extern "C" {
#define _Static_assert static_assert
#endif

#define NABI_FILE_MAGIC "NABIBIN1" /* 8 bytes, no terminator in the file */

enum {
    NABI_FILE_VERSION = 1,
    NABI_FILE_VERSION_3BIT = 3,
    NABI_FILE_VERSION_MOE = 4, /* 3-bit panels and a mixture of experts */
    NABI_MOE_TOP_K_MAX = 8,
    NABI_MOE_EXPERTS_MAX = 65535,
    NABI_FILE_ALIGN = 64,
    NABI_FILE_ENDIAN = 0x01020304,

    NABI_FILE_HADAMARD = 1,   /* y = Q (H x), H = orthonormal Sylvester order 128 */
    NABI_FILE_TIED_EMBED = 2, /* lm_head is model.embed_tokens.weight */
    NABI_FILE_NO_QK_NORM = 4, /* no q_norm and k_norm tensors: Llama 3, Mistral */
    NABI_FILE_YARN = 8,       /* the yarn_* fields and query_beta of the header apply: Ministral 3, Devstral Small 2 */
    NABI_FILE_FLAGS = 15,     /* all of the above; nabi_file_open() refuses any other */

    NABI_DTYPE_PANELS = 1,
    NABI_DTYPE_F32 = 2,
    NABI_DTYPE_F16 = 3,
    NABI_DTYPE_BF16 = 4,
    NABI_DTYPE_Q4_0 = 5, /* 18 bytes per 32 weights */
    NABI_DTYPE_Q8_0 = 6, /* 34 bytes per 32 weights */
    NABI_DTYPE_P3125 = 7, /* 3-bit panels, versions 3 and 4: one scale per row and 128 inputs */
    NABI_DTYPE_P3250 = 8, /*                               one per row and 64 inputs */

    NABI_P3125_BYTES = 1600,
    NABI_P3250_BYTES = 1664
};

typedef struct {
    char magic[8];
    uint32_t version, header_bytes, endian, flags;
    uint64_t file_bytes, toc_offset;
    uint32_t n_tensors, tensor_bytes; /* tensor_bytes = sizeof(nabi_file_tensor) */
    uint64_t data_offset;
    uint32_t n_layers, hidden, intermediate, heads, kv_heads, head_dim, vocab, max_positions;
    double rms_eps, rope_theta;
    uint32_t panel_rows, panel_cols, panel_bytes, align;
    uint32_t toc_crc32;
    /* Version 4, or versions 1 and 3 with NABI_FILE_YARN. Without either, all of this is 0. */
    union {
        uint32_t num_experts;
        uint32_t yarn_original; /* original_max_position_embeddings */
    };
    union { /* in two parts, so that the doubles are aligned */
        struct { /* version 4 */
            uint32_t num_experts_per_tok, moe_intermediate;
            uint8_t moe_reserved[120]; /* 0, and nabi_file_open() insists on it */
        };
        struct { /* NABI_FILE_YARN: the rope_parameters of the model's config; see nabi_rope.h */
            double yarn_factor, yarn_beta_fast, yarn_beta_slow, yarn_mscale, yarn_mscale_all_dim;
            double query_beta; /* llama_4_scaling_beta: queries grow with their position; 0 = no */
        };
    };
} nabi_file_header;

typedef struct {
    char name[64]; /* NUL-terminated */
    uint32_t dtype, crc32;
    uint64_t offset, bytes, rows, cols; /* a vector has rows = 1 */
    uint8_t reserved[24];
} nabi_file_tensor;

_Static_assert(sizeof(nabi_file_header) == 256, "header is 256 bytes");
_Static_assert(offsetof(nabi_file_header, yarn_original) == 124 && offsetof(nabi_file_header, yarn_factor) == 128 &&
               offsetof(nabi_file_header, num_experts) == 124, "the fields after toc_crc32 start at byte 124");
_Static_assert(sizeof(nabi_file_tensor) == 128, "tensor entry is 128 bytes");

/* 3-bit panels and INT8 activations. */
static inline int nabi_file_has_3bit(const nabi_file_header *h) {
    return h->version == NABI_FILE_VERSION_3BIT || h->version == NABI_FILE_VERSION_MOE;
}

typedef struct nabi_file nabi_file;
typedef struct nabi_block nabi_block;

/* Map a file and check its header, table and bounds. Returns NULL and writes a
 * message on failure. Tensor contents are not read: use tools/nabi_inspect.py --verify
 * for the checksums. */
nabi_file *nabi_file_open(const char *path, char *err, size_t err_len);
void nabi_file_close(nabi_file *f); /* after every block using it is freed */
const nabi_file_header *nabi_file_info(const nabi_file *f);
const nabi_file_tensor *nabi_file_find(const nabi_file *f, const char *name);
const void *nabi_file_data(const nabi_file *f, const nabi_file_tensor *t);

/* One decoder layer with its own KV cache of max_seq positions. An ISA that this
 * CPU cannot run is an error. */
nabi_block *nabi_block_new(const nabi_file *f, unsigned layer, size_t max_seq, nabi_isa isa,
                           char *err, size_t err_len);
void nabi_block_free(nabi_block *b);
void nabi_block_reset(nabi_block *b); /* back to position 0 */

/* Forward pass of the next token: hidden state x[hidden] -> y[hidden]; x == y is
 * allowed. Returns its position, or -1 without advancing if the cache is full
 * or attention quantization fails. Not thread-safe. */
long nabi_block_step(nabi_block *b, const float *x, float *y);

/* For tests: copy the activation codes of every later step into `codes`, which must
 * hold nabi_block_trace_len() entries. Order: q/k/v input, o input, gate/up input,
 * down input. NULL turns it off. With experts, the down inputs of the chosen ones, best first. */
size_t nabi_block_trace_len(const nabi_block *b);
void nabi_block_trace(nabi_block *b, int8_t *codes);

/* GGML Q8_0 KV rows: dim must be a multiple of 32. Each block is a binary16
 * scale and 32 signed codes. Quantize, then integer-dot and weighted-sum.
 * AVX2 and scalar give the same bits. */
size_t nabi_q8_0_row_bytes(size_t dim);
int nabi_q8_0_quantize(const float *x, size_t dim, void *row);
float nabi_q8_0_dot(nabi_isa isa, const void *query, const void *key, size_t dim);
void nabi_q8_0_axpy(nabi_isa isa, float weight, const void *value, size_t dim, float *y);
/* Causal attention of one query over n quantized key/value rows. */
int nabi_q8_0_attend(nabi_isa isa, const float *query, const void *keys, const void *values,
                     size_t n, size_t dim, float *out);

/* GGML Q4_0 KV rows: 18 bytes per 32 channels, binary16 scale then 16 nibble
 * bytes. Channel j is the low nibble of byte j, channel j+16 the high nibble.
 * Codes are signed, -8..7; the value farthest from zero is -8. A query is
 * stored as Q8_0 for the integer dot. AVX2 uses vpmaddubsw and vpmaddwd. */
size_t nabi_q4_0_row_bytes(size_t dim);
int nabi_q4_0_quantize(const float *x, size_t dim, void *row);
float nabi_q4_0_dot(nabi_isa isa, const void *query, const void *key, size_t dim);
void nabi_q4_0_axpy(nabi_isa isa, float weight, const void *value, size_t dim, float *y);
int nabi_q4_0_attend(nabi_isa isa, const float *query, const void *keys, const void *values,
                     size_t n, size_t dim, float *out);

/* KV storage of a block: 0 keeps the default (Q8_0 when head_dim is a multiple
 * of 32, otherwise F32). Q4_0 and Q8_0 need that multiple. Call before the
 * first step. Q4_0 fits in the default cache. Explicit F32 can require a
 * larger arena and returns -1 on allocation failure. */
int nabi_block_set_kv_dtype(nabi_block *b, uint32_t kv_dtype);

/* Pin the calling thread and, when threads > 1, the GEMM pool, with
 * sched_setaffinity. threads <= 0 leaves affinity unchanged. */
void nabi_cpu_pin_threads(int threads);

#ifdef __cplusplus
#undef _Static_assert
}
#endif

#endif
