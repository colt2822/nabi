#ifndef NABI_KV_VAULT_H
#define NABI_KV_VAULT_H
#include "nabi_run.h"

#ifdef __cplusplus
extern "C" {
#endif

/* v1 little-endian CUDA page layout. Mode includes tracking and host tier.
 * kv_quant is NABI_CUDA_KV_*: FP16, Q8_0 or Q4_0 pages of 256, 136 or 72 bytes per
 * head and position. Pages are stored as they are, so a file loads only into an
 * engine with the same kv_quant, on either backend. A block is [16][128] binary16, or
 * [16][128] codes and then [16][4] binary16 scales. Q4_0 codes are signed (-8..7), the
 * even channel in the low half of a byte; GGML rows, as in nabi_run.c, hold code + 8.
 * sketch_layer is 0 in files with mode 0, and ignored there when read. Above the model's
 * positions mode also holds max_seq << 2: YaRN makes the keys depend on it. */
typedef struct {
    uint8_t model[32], overlay[32];
    uint32_t layers, hidden, heads, kv_heads, dim, vocab;
    uint32_t kv_quant, page_tokens, mode, sketch_layer;
    uint64_t page_bytes;
} nabi_vault_shape;

typedef struct {
    uint8_t magic[8];
    uint32_t version, pages;
    nabi_vault_shape shape;
    uint64_t pos, query;
} nabi_vault_header;

/* Logical page order. Dropped pages have no payload, dual-tier pages share one. */
typedef struct {
    const nabi_vault_header *header;
    const nabi_kv_page *table;
    const float *key_sum;
    const uint32_t *tokens;
    const uint8_t *payload;
    size_t length;
} nabi_vault_view;

typedef int (*nabi_vault_read_page)(void *, uint32_t, void *);
int nabi_vault_save(const char *path, const nabi_vault_view *v, nabi_vault_read_page read_page,
                    void *ctx, char *err, size_t len);
int nabi_vault_map(const char *path, const nabi_vault_shape *shape, uint64_t capacity, uint32_t frames,
                   nabi_vault_view *v, char *err, size_t len);
int nabi_vault_pack(const nabi_vault_view *v, uint64_t start, uint8_t *dst,
                    size_t bytes, char *err, size_t len);
void nabi_vault_unmap(nabi_vault_view *v);

#ifdef __cplusplus
}
#endif
#endif
