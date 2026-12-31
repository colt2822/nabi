#define _POSIX_C_SOURCE 200809L
#include "nabi_kv_vault.h"
#include "nabi_kv_quant.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

_Static_assert(sizeof(nabi_vault_header) == 144 && sizeof(nabi_kv_page) == 16, "vault ABI");
static const uint8_t magic[8] = "NABI_KV";

static int invalid(char *err, size_t len, const char *why) {
    snprintf(err, len, "KV vault: %s", why);
    return -1;
}

/* Formats of nabi_cuda_options.kv_quant and their bytes per head and position. */
static const struct { const char *name, *flag; uint32_t row; } formats[] = {
    {"FP16", "fp16", 256}, {"Q8_0", "q8", 136}, {"Q4_0", "q4", 72}
};
enum { FORMATS = sizeof formats / sizeof *formats };

static uint32_t base_format(uint32_t kv_quant) { return kv_quant & ~NABI_VAULT_PRO; }
static int is_pro(uint32_t kv_quant) { return (kv_quant & NABI_VAULT_PRO) != 0; }

static int format_mismatch(char *err, size_t len, uint32_t file, uint32_t engine) {
    const uint32_t f = base_format(file), e = base_format(engine);
    if (f < FORMATS && e < FORMATS && (is_pro(file) || is_pro(engine)))
        snprintf(err, len, "KV vault: kv_quant mismatch: file holds %s%s KV, engine uses %s%s; load it with --kv-quant %s %s",
                 formats[f].name, is_pro(file) ? " PRO-KV" : "", formats[e].name, is_pro(engine) ? " PRO-KV" : "",
                 formats[f].flag, is_pro(file) ? "--pro-kv" : "and without --pro-kv");
    else if (file >= FORMATS || engine >= FORMATS)
        snprintf(err, len, "KV vault: kv_quant mismatch: file has kv_quant=%u, engine has kv_quant=%u", file, engine);
    else
        snprintf(err, len, "KV vault: kv_quant mismatch: file holds %s KV (kv_quant=%u), engine uses %s (kv_quant=%u); "
                 "load it with --kv-quant %s", formats[file].name, file, formats[engine].name, engine, formats[file].flag);
    return -1;
}

static size_t sum_bytes(const nabi_vault_shape *s) {
    return (size_t)s->kv_heads * s->dim * sizeof(float);
}

static size_t mean_bytes(const nabi_vault_header *h) {
    if (!is_pro(h->shape.kv_quant)) return 0;
    const size_t rows = h->pos < NABI_KVQ_MEAN_TOKENS ? h->pos : NABI_KVQ_MEAN_TOKENS;
    return sizeof(nabi_vault_mean) + h->shape.layers * sum_bytes(&h->shape) + rows * h->shape.layers * sum_bytes(&h->shape) / 2;
}

/* Without tracked or host pages nothing was sketched, and the backends name different layers. */
static nabi_vault_shape canonical(nabi_vault_shape s) {
    if (!s.mode) s.sketch_layer = 0;
    return s;
}

static int layout(const nabi_vault_header *h) {
    const nabi_vault_shape *s = &h->shape;
    return s->page_tokens == 16 && s->dim == 128 && base_format(s->kv_quant) < FORMATS &&
           (!is_pro(s->kv_quant) || base_format(s->kv_quant)) &&
           s->layers && s->layers <= 65535 && s->kv_heads && s->kv_heads <= 65535 &&
           s->page_bytes == (uint64_t)s->layers * 2 * s->kv_heads * 16 * formats[base_format(s->kv_quant)].row &&
           h->pages <= NABI_KV_MAX_PAGES && h->pages == h->pos / 16 + !!(h->pos % 16);
}

static int put(FILE *f, const void *p, size_t n, uint32_t *crc) {
    if (!n) return 0;
    *crc = crc32_z(*crc, p, n);
    return fwrite(p, 1, n, f) != n;
}

int nabi_vault_save(const char *path, const nabi_vault_view *v, nabi_vault_read_page read_page,
                    void *ctx, char *err, size_t len) {
    nabi_vault_header h = *v->header;
    if (!layout(&h)) return invalid(err, len, "invalid layout");
    const int pro = is_pro(h.shape.kv_quant);
    nabi_vault_mean mean = {.window = NABI_KVQ_MEAN_TOKENS};
    mean.rows = h.pos < mean.window ? (uint32_t)h.pos : mean.window;
    if (pro && (!v->key_mean || !v->calib)) return invalid(err, len, "missing PRO-KV mean keys");
    memcpy(h.magic, magic, sizeof magic);
    h.version = 1;
    h.shape = canonical(h.shape);
    char *tmp = malloc(strlen(path) + 12);
    void *buf = malloc(h.shape.page_bytes);
    if (!tmp || !buf) {
        free(tmp);
        free(buf);
        return invalid(err, len, "out of memory");
    }
    sprintf(tmp, "%s.XXXXXX", path);
    int fd = mkstemp(tmp);
    FILE *f = fd < 0 ? NULL : fdopen(fd, "wb");
    uint32_t crc = 0;
    int bad = !f || put(f, &h, sizeof h, &crc) ||
              put(f, v->table, h.pages * sizeof(nabi_kv_page), &crc) ||
              put(f, v->key_sum, sum_bytes(&h.shape), &crc) ||
              put(f, v->tokens, h.pos * 4, &crc);
    if (!bad && pro) {
        const size_t layer = sum_bytes(&h.shape);
        bad = put(f, &mean, sizeof mean, &crc) || put(f, v->key_mean, h.shape.layers * layer, &crc) ||
              put(f, v->calib, mean.rows * h.shape.layers * layer / 2, &crc);
    }
    for (uint32_t i = 0; !bad && i < h.pages; i++)
        if (v->table[i].resident || v->table[i].in_host)
            bad = read_page(ctx, i, buf) || put(f, buf, h.shape.page_bytes, &crc);
    if (f) {
        bad = bad || fwrite(&crc, sizeof crc, 1, f) != 1 || fflush(f) || fsync(fd);
        if (fclose(f)) bad = 1;
    } else if (fd >= 0) close(fd);
    if (!bad) bad = rename(tmp, path);
    if (bad && fd >= 0) unlink(tmp);
    free(tmp);
    free(buf);
    return bad ? invalid(err, len, "page transfer or file write failed") : 0;
}

void nabi_vault_unmap(nabi_vault_view *v) {
    if (v->header) munmap((void *)v->header, v->length);
    *v = (nabi_vault_view){0};
}

int nabi_vault_map(const char *path, const nabi_vault_shape *shape, uint64_t capacity, uint32_t frames,
                   nabi_vault_view *v, char *err, size_t len) {
    *v = (nabi_vault_view){0};
    int fd = open(path, O_RDONLY);
    if (fd < 0) return invalid(err, len, "cannot open file");
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(nabi_vault_header) + 4) {
        close(fd);
        return invalid(err, len, "missing header");
    }
    const uint8_t *base = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return invalid(err, len, "mmap failed");
    v->length = st.st_size;
    const nabi_vault_header *h = v->header = (const void *)base;
    size_t end = v->length - 4;
    const char *why = "wrong magic, version, model, shape or capacity";
    if (memcmp(h->magic, magic, 8) || h->version != 1) goto reject;
    if (h->shape.kv_quant != shape->kv_quant) { /* checked first: page_bytes differs too */
        const uint32_t file = h->shape.kv_quant;
        nabi_vault_unmap(v);
        return format_mismatch(err, len, file, shape->kv_quant);
    }
    const nabi_vault_shape file_shape = canonical(h->shape), want = canonical(*shape);
    if (memcmp(&file_shape, &want, sizeof want) ||
        !layout(h) || h->pos > capacity) goto reject;
    why = "invalid page table or length";
    size_t off = sizeof *h + h->pages * sizeof(nabi_kv_page) + sum_bytes(shape) + h->pos * 4;
    if (off > end) goto reject;
    v->table = (const void *)(h + 1);
    v->key_sum = (const void *)(v->table + h->pages);
    v->tokens = (const void *)(base + off - h->pos * 4);
    if (is_pro(shape->kv_quant)) {
        const size_t extra = mean_bytes(h), means = (size_t)shape->layers * shape->kv_heads * shape->dim;
        why = "invalid PRO-KV mean keys";
        if (extra > end - off) goto reject;
        v->mean = (const void *)(base + off);
        v->key_mean = (const void *)(v->mean + 1);
        v->calib = (const void *)(v->key_mean + means);
        off += extra;
        if (v->mean->window != NABI_KVQ_MEAN_TOKENS || v->mean->reserved[0] || v->mean->reserved[1] ||
            v->mean->rows != (h->pos < NABI_KVQ_MEAN_TOKENS ? h->pos : NABI_KVQ_MEAN_TOKENS)) goto reject;
        for (size_t i = 0; i < means; i++)
            if (!isfinite(v->key_mean[i])) goto reject;
        for (size_t i = 0; i < v->mean->rows * means; i++)
            if ((v->calib[i] & 0x7c00) == 0x7c00) goto reject;
        why = "invalid page table or length";
    }
    v->payload = base + off;
    for (size_t i = 0; i < h->pos; i++)
        if (v->tokens[i] >= shape->vocab) goto reject;
    for (uint32_t i = 0; i < h->pages; i++) {
        const nabi_kv_page *p = v->table + i;
        if (p->reserved || p->resident > 1 || p->in_host > 1 || !isfinite(p->mass) ||
            p->complete != (i < h->pos / 16) || (!p->complete && (!p->resident || p->in_host)) ||
            (p->in_host && !(shape->mode & 2)) || (p->resident && !frames--)) goto reject;
        if (p->resident || p->in_host) {
            if (shape->page_bytes > end - off) goto reject;
            off += shape->page_bytes;
        }
    }
    if (off != end) goto reject;
    why = "CRC32 mismatch";
    uint32_t crc;
    memcpy(&crc, base + end, 4);
    if (crc == crc32_z(0, base, end)) return 0;
reject:
    nabi_vault_unmap(v);
    return invalid(err, len, why);
}

/* Dense pages in the file's format. A document boundary need not coincide with a frame
 * boundary. Copy only live rows, including every layer's V unchanged. Quantized blocks
 * hold the codes of all 16 rows, then their scales. */
int nabi_vault_pack(const nabi_vault_view *v, uint64_t start, uint8_t *dst,
                    size_t bytes, char *err, size_t len) {
    const nabi_vault_header *h = v->header;
    const size_t page = h->shape.page_bytes;
    if (is_pro(h->shape.kv_quant)) /* each document has its own mean */
        return invalid(err, len, "PRO-KV documents cannot be mounted");
    if (!layout(h) || !h->pos || start > bytes / page * 16 || h->pos > bytes / page * 16 - start)
        return invalid(err, len, "expected a nonempty document within capacity");
    for (uint32_t i = 0; i < h->pages; ++i)
        if (!v->table[i].resident) return invalid(err, len, "missing document page");
    if (!(start % 16)) {
        memcpy(dst + start / 16 * page, v->payload, h->pages * page);
        return 0;
    }
    const size_t row = formats[h->shape.kv_quant].row, block = 16 * row;
    const size_t scales = h->shape.kv_quant ? 8 : 0, codes = row - scales;
    for (size_t i = 0; i < h->pos;) {
        const size_t from = i % 16, to = (start + i) % 16;
        size_t n = 16 - (from > to ? from : to);
        if (n > h->pos - i) n = h->pos - i;
        const uint8_t *src = v->payload + i / 16 * page;
        uint8_t *out = dst + (start + i) / 16 * page;
        for (size_t j = 0; j < page; j += block) {
            memcpy(out + j + to * codes, src + j + from * codes, n * codes);
            memcpy(out + j + 16 * codes + to * scales, src + j + 16 * codes + from * scales, n * scales);
        }
        i += n;
    }
    return 0;
}
