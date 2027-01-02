/* libnabi_cuda.so: a whole Qwen3 NABI model on one GPU. See include/nabi_cuda_engine.h; the kernels
 * are in nabi_cuda_ops.cuh, in nabi3_cuda_ops.cuh for 3-bit panels and in nabi_moe_cuda_ops.cuh for experts.
 *
 * All launches and copies go through one stream, so a copy into a page frame or an activation
 * buffer needs no fence against the kernels that used it before. */
#include "nabi_moe_cuda_ops.cuh"
#include "nabi_rope.h"
#include "nabi_tiered.h"

#ifdef NABI_ENABLE_VAULT
#include "nabi_kv_vault.h"
#include <openssl/sha.h>
#endif
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace {

enum { SLOTS = 4, STAGING = 32 << 20, HOST_SLAB_PAGES = 16 };
enum { SWEEP_PAGES = 8192 }; /* page summaries compared with the query in one step: 128K tokens */
enum { Q, K, V, O, GATE, UP, DOWN, N_PROJ };
enum { NORM_IN, NORM_POST, NORM_Q, NORM_K, N_NORM };

void set_error(char *err, size_t len, const char *fmt, ...) {
    if (!err || !len) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, len, fmt, ap);
    va_end(ap);
}

/* For functions with err and len in scope that return 0 or -1. */
#define TRY(call)                                                                    \
    do {                                                                             \
        const cudaError_t e_ = (call);                                               \
        if (e_ != cudaSuccess) {                                                     \
            set_error(err, len, "%s: %s", #call, cudaGetErrorString(e_));            \
            return -1;                                                               \
        }                                                                            \
    } while (0)

int blocks_for(size_t threads, int block) { return (int)((threads + block - 1) / block); }

/* ---- memory plan ------------------------------------------------------------ */

struct dims {
    size_t layers, hidden, inter, heads, kv_heads, att, kv, vocab, widest;
    size_t experts, top_k, expert_inter; /* 0 in a dense model; inter = top_k * expert_inter */
    size_t turns; /* PRO-KV: RoPE table length, including the last page's masked rows */
};

/* Sizes stick at 2^64 - 1 instead of wrapping, so that a sum too large to hold never looks small. */
uint64_t sat_add(uint64_t a, uint64_t b) { return b > UINT64_MAX - a ? UINT64_MAX : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) { return b && a > UINT64_MAX / b ? UINT64_MAX : a * b; }
uint64_t pad256(uint64_t n) { return n > UINT64_MAX - 255 ? UINT64_MAX : (n + 255) & ~(uint64_t)255; }

/* Places everything in one allocation. With base == NULL it only measures. */
struct arena {
    uint8_t *base = nullptr;
    uint64_t used = 0;
    template <class T> T *take(size_t count) {
        T *p = base ? (T *)(base + used) : nullptr;
        used = sat_add(used, pad256(sat_mul(count, sizeof(T))));
        return p;
    }
};

struct buffers {
    uint8_t *step; /* step_info, page list, embedding rows */
    uint8_t *wide; /* for nabi_cuda_prefill(), or NULL: step_info[WIDE / KMAX], embedding rows */
    float *x[2], *n, *q, *part_out, *gate_up, *raw, *logits;
    float2 *part_stat, *page_stat;
    act *acts;
    /* for launch_weights_and_act(), NULL with 2-bit panels: */
    act *next_acts; /* written while acts is read */
    int *arrived;   /* [groups] blocks that are done with their part of the group; 0 between launches */
    route *routes;       /* these three only with experts: [k] */
    float *route_logits; /* [k][router_stride(experts)] */
    int *routed;         /* [k] blocks of router_kernel that are done; 0 between launches */
    float *result; /* mass[frames], then the sketch vectors */
    sampled *picked;
    float *key_mean;
    __half *calib;
    rotation *turn;
};

size_t step_bytes(const dims &d, size_t frames) {
    return sizeof(step_info) + ((frames * 4 + 15) & ~(size_t)15) + KMAX * d.hidden * sizeof(float);
}
size_t sketch_count(const dims &d, int track) { return track == 2 && d.layers >= 3 ? 3 : 1; }
size_t wide_bytes(const dims &d) { return WIDE / KMAX * sizeof(step_info) + WIDE * d.hidden * sizeof(float); }
size_t result_floats(const dims &d, size_t frames, int track) {
    return frames + sketch_count(d, track) * KMAX * (d.att + d.kv);
}

void place(arena &a, const dims &d, size_t frames, int track, int overlay, bool fused, buffers *b) {
    const bool wide = fused && !track; /* passes of WIDE tokens; their attention goes page by page */
    const size_t k = wide ? (int)WIDE : (int)KMAX, k_att = wide ? (int)CHUNK : (int)KMAX;
    b->step = a.take<uint8_t>(step_bytes(d, frames));
    b->wide = wide ? a.take<uint8_t>(wide_bytes(d)) : nullptr;
    for (float *&x : b->x) x = a.take<float>(k * d.hidden);
    b->n = a.take<float>(k * d.hidden);
    b->q = a.take<float>(k * std::max(d.att, d.hidden)); /* queries, then the final norm's output */
    b->part_out = a.take<float>(k_att * d.att * PARTS);
    b->part_stat = a.take<float2>(k_att * d.heads * PARTS);
    b->page_stat = track ? a.take<float2>(KMAX * d.heads * frames) : nullptr;
    b->gate_up = a.take<float>(k * std::max(2 * d.inter, wide ? d.att + 2 * d.kv : 0)); /* wide: also q, k and v */
    b->raw = overlay ? a.take<float>(KMAX * d.widest) : nullptr;
    b->acts = a.take<act>((overlay ? MATS : 1) * k * d.widest / NABI_COLS);
    b->next_acts = fused ? a.take<act>(KMAX * d.widest / NABI_COLS) : nullptr;
    b->arrived = fused ? a.take<int>(d.widest / NABI_COLS) : nullptr;
    b->routes = d.experts ? a.take<route>(k) : nullptr;
    b->route_logits = d.experts ? a.take<float>(k * router_stride((int)d.experts)) : nullptr;
    b->routed = d.experts ? a.take<int>(k) : nullptr;
    b->logits = a.take<float>(KMAX * d.vocab);
    b->result = track ? a.take<float>(result_floats(d, frames, track)) : nullptr;
    b->picked = a.take<sampled>(KMAX);
    if (d.turns) {
        b->key_mean = a.take<float>(d.layers * d.kv);
        b->calib = a.take<__half>(PRO * d.layers * d.kv);
        b->turn = a.take<rotation>(d.turns);
    }
}

bool supported_share(uint32_t s) { return s == 1 || s == 2 || s == 4 || s == 5 || s == 8; }

int make_dims(const nabi_run_shape *s, dims *d) {
    const uint32_t cap = 1u << 20;
    if (!s->n_layers || !s->hidden || !s->intermediate || !s->heads || !s->kv_heads || !s->vocab ||
        s->n_layers > 1000 || s->hidden > cap || s->intermediate > cap || s->heads > 4096 || s->vocab > cap ||
        s->head_dim != DIM || s->heads % s->kv_heads || !supported_share(s->heads / s->kv_heads) ||
        s->hidden % NABI_COLS || s->intermediate % NABI_COLS || s->vocab % 32 ||
        (s->head_dtype != NABI_DTYPE_Q8_0 && !(s->head_dtype == 0 && s->embed_dtype == NABI_DTYPE_Q8_0)))
        return -1;
    d->experts = s->num_experts, d->top_k = s->num_experts_per_tok, d->expert_inter = s->moe_intermediate;
    if (d->experts || d->top_k || d->expert_inter) {
        /* Ranking the logits takes experts^2 steps, which is nothing for 128 and much for 65,535. */
        if (!d->experts || d->experts > 1024 || !d->top_k || d->top_k > NABI_MOE_TOP_K_MAX || d->top_k > d->experts ||
            !d->expert_inter || d->expert_inter % NABI_COLS || (uint64_t)d->top_k * d->expert_inter != s->intermediate)
            return -1;
    }
    d->layers = s->n_layers, d->hidden = s->hidden, d->inter = s->intermediate;
    d->heads = s->heads, d->kv_heads = s->kv_heads, d->vocab = s->vocab;
    d->att = d->heads * DIM, d->kv = d->kv_heads * DIM;
    d->widest = std::max(std::max(d->hidden, d->inter), d->att);
    d->turns = 0;
    if (s->pro_kv) {
        if (s->kv_dtype != NABI_DTYPE_Q8_0 && s->kv_dtype != NABI_DTYPE_Q4_0) return -1;
        const size_t limit = (size_t)NABI_KV_MAX_PAGES * PAGE;
        const size_t n = std::min<uint64_t>(limit, s->max_seq ? s->max_seq : s->max_positions ? s->max_positions : limit);
        d->turns = (n + PAGE - 1) / PAGE * PAGE;
    }
    return 0;
}

uint64_t row_bytes(uint32_t dtype, uint64_t cols) {
    switch (dtype) {
    case NABI_DTYPE_F32: return cols * 4;
    case NABI_DTYPE_F16:
    case NABI_DTYPE_BF16: return cols * 2;
    case NABI_DTYPE_Q4_0: return cols / 32 * 18;
    case NABI_DTYPE_Q8_0: return cols / 32 * 34;
    default: return 0;
    }
}

uint64_t panel_bytes(uint32_t dtype) {
    switch (dtype) {
    case NABI_DTYPE_PANELS: return NABI_PANEL_BYTES;
    case NABI_DTYPE_P3125: return NABI_P3125_BYTES;
    case NABI_DTYPE_P3250: return NABI_P3250_BYTES;
    default: return 0;
    }
}
uint64_t default_budget(uint32_t panels, const dims &d) {
    if (d.experts) return NABI_CUDA_DEFAULT_BUDGET_MOE;
    return panels == NABI_DTYPE_PANELS ? NABI_CUDA_DEFAULT_BUDGET : NABI_CUDA_DEFAULT_BUDGET_3BIT;
}

/* ---- upload -------------------------------------------------------------------- */

/* Two pinned buffers: one is filled while the other is on its way. */
struct uploader {
    cudaStream_t stream = nullptr;
    uint8_t *buf[2] = {};
    cudaEvent_t done[2] = {};
    int at = 0;

    int open(cudaStream_t s, char *err, size_t len) {
        stream = s;
        for (int i = 0; i < 2; i++) {
            TRY(cudaMallocHost((void **)&buf[i], STAGING));
            TRY(cudaEventCreate(&done[i]));
        }
        return 0;
    }
    int next(uint8_t **p, char *err, size_t len) {
        TRY(cudaEventSynchronize(done[at])); /* returns at once if never recorded */
        *p = buf[at];
        return 0;
    }
    int send(void *to, size_t from, size_t bytes, char *err, size_t len) {
        TRY(cudaMemcpyAsync(to, buf[at] + from, bytes, cudaMemcpyHostToDevice, stream));
        return 0;
    }
    int flip(char *err, size_t len) {
        TRY(cudaEventRecord(done[at], stream));
        at ^= 1;
        return 0;
    }
    int copy(void *to, const void *from, uint64_t bytes, char *err, size_t len) {
        for (uint64_t i = 0; i < bytes; i += STAGING) {
            const size_t n = (size_t)std::min<uint64_t>(STAGING, bytes - i);
            uint8_t *p;
            if (next(&p, err, len)) return -1;
            memcpy(p, (const uint8_t *)from + i, n);
            if (send((uint8_t *)to + i, 0, n, err, len) || flip(err, len)) return -1;
        }
        return 0;
    }
    ~uploader() {
        for (int i = 0; i < 2; i++) {
            if (done[i]) cudaEventDestroy(done[i]);
            if (buf[i]) cudaFreeHost(buf[i]);
        }
    }
};

/* ggml Q8_0 rows -> the order head_kernel reads, 32 rows at a time. */
int upload_head(uploader &up, uint4 *code, uint16_t *scale, const uint8_t *rows, size_t vocab, size_t groups,
                char *err, size_t len) {
    const size_t tile = 32 * groups, per = STAGING / (tile * 34), tiles = vocab / 32;
    for (size_t t = 0; t < tiles; t += per) {
        const size_t n = std::min(per, tiles - t);
        uint8_t *p;
        if (up.next(&p, err, len)) return -1;
        uint8_t *scales = p + n * tile * 32;
        for (size_t i = 0; i < n * 32; i++)
            for (size_t g = 0; g < groups; g++) {
                const uint8_t *block = rows + ((t * 32 + i) * groups + g) * 34;
                const size_t at = (i / 32 * groups + g) * 32;
                memcpy(p + (2 * at + i % 32) * 16, block + 2, 16);
                memcpy(p + (2 * at + 32 + i % 32) * 16, block + 18, 16);
                memcpy(scales + (at + i % 32) * 2, block, 2);
            }
        if (up.send(code + 2 * t * tile, 0, n * tile * 32, err, len) ||
            up.send(scale + t * tile, n * tile * 32, n * tile * 2, err, len) || up.flip(err, len))
            return -1;
    }
    return 0;
}

/* ---- overlay file ----------------------------------------------------------------- */

struct overlay_matrix {
    const int32_t *cols;
    const uint8_t *vals;
    const float *scale;
    size_t n;
    bool is_i8;
};

/* The outlier overlay, a safetensors file. Only the JSON that Python's json.dumps writes is understood. */
struct overlay_file {
    void *map = MAP_FAILED;
    size_t size = 0;
    std::string head;
    const uint8_t *body = nullptr;
    size_t body_len = 0;
    bool split = false;

    ~overlay_file() {
        if (map != MAP_FAILED) munmap(map, size);
    }
    int open(const char *path, char *err, size_t len) {
        struct stat st;
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd >= 0 && !fstat(fd, &st) && st.st_size > 8) {
            size = (size_t)st.st_size;
            map = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        }
        if (fd >= 0) close(fd);
        uint64_t n = 0;
        if (map != MAP_FAILED) memcpy(&n, map, 8);
        if (!n || n > size - 8 || n % 8) {
            set_error(err, len, "%s: not an overlay file", path);
            return -1;
        }
        head.assign((const char *)map + 8, n);
        body = (const uint8_t *)map + 8 + n;
        body_len = size - 8 - n;
        split = head.find("\"mode\": \"split\"") != std::string::npos;
        if (head.find("\"format\": \"nabi-outlier-overlay-1\"") == std::string::npos ||
            (!split && head.find("\"mode\": \"residual\"") == std::string::npos)) {
            set_error(err, len, "%s: not a nabi-outlier-overlay-1 file", path);
            return -1;
        }
        return 0;
    }
    /* Tensor `name`: 1 found, 0 absent, -1 malformed. */
    int tensor(const std::string &name, char type[4], unsigned long long shape[2], const uint8_t **data,
               unsigned long long *bytes) const {
        const size_t at = head.find("\"" + name + "\": {");
        if (at == std::string::npos) return 0;
        const std::string e = head.substr(at + name.size() + 4, head.find('}', at) - at - name.size() - 4);
        unsigned long long lo = 0, hi = 0;
        const size_t d = e.find("\"dtype\": \""), s = e.find("\"shape\": ["), o = e.find("\"data_offsets\": [");
        shape[1] = 1;
        if (d == std::string::npos || s == std::string::npos || o == std::string::npos ||
            sscanf(e.c_str() + d, "\"dtype\": \"%3[A-Z0-9]\"", type) != 1 ||
            sscanf(e.c_str() + s, "\"shape\": [%llu, %llu", &shape[0], &shape[1]) < 1 ||
            sscanf(e.c_str() + o, "\"data_offsets\": [%llu, %llu]", &lo, &hi) != 2 || lo > hi || hi > body_len)
            return -1;
        *data = body + lo;
        *bytes = hi - lo;
        return 1;
    }
    /* 1 found, 0 no overlay for this matrix, -1 error. `t` is its panel tensor. *m is empty unless found. */
    int matrix(const std::string &name, const nabi_file_tensor *t, overlay_matrix *m, char *err, size_t len) const {
        char type[4] = "";
        unsigned long long c[2] = {}, v[2] = {}, s[2] = {}, bytes = 0;
        const uint8_t *cols = nullptr, *vals = nullptr, *scale = nullptr;
        *m = {};
        const int found = tensor(name + ".cols", type, c, &cols, &bytes);
        if (!found) return 0;
        bool ok = found == 1 && !strcmp(type, "I32") && c[0] <= t->cols && bytes == c[0] * 4 &&
                  tensor(name + ".vals", type, v, &vals, &bytes) == 1 && v[0] == c[0] && v[1] == t->rows;
        const bool is_i8 = ok && !strcmp(type, "I8");
        ok = ok && (is_i8 || !strcmp(type, "F16")) && bytes == c[0] * t->rows * (is_i8 ? 1 : 2);
        if (ok && is_i8)
            ok = tensor(name + ".scale", type, s, &scale, &bytes) == 1 && !strcmp(type, "F32") && bytes == c[0] * 4;
        ok = ok && !((uintptr_t)cols % 4) && !((uintptr_t)scale % 4);
        const int32_t *channel = ok ? (const int32_t *)cols : nullptr;
        for (size_t i = 0; ok && i < c[0]; i++) ok = channel[i] >= 0 && (uint64_t)channel[i] < t->cols;
        if (!ok) {
            set_error(err, len, "overlay: %s is malformed", name.c_str());
            return -1;
        }
        const std::string key = "\\\"" + name + "\\\": "; /* JSON inside a JSON string */
        const size_t at = head.find(key);
        if (at == std::string::npos || strtoull(head.c_str() + at + key.size(), nullptr, 10) != t->crc32) {
            set_error(err, len, "overlay: %s was made for other panels", name.c_str());
            return -1;
        }
        m->cols = channel, m->vals = vals, m->scale = (const float *)scale, m->n = (size_t)c[0], m->is_i8 = is_i8;
        return 1;
    }
};

/* ---- engine --------------------------------------------------------------------------- */

struct layer {
    job qkv, o, gate_up, down;
    const float *norm[N_NORM];
    const uint16_t *router; /* NULL in a dense layer. Otherwise m[0].panels of gate_up and down are banks of
                             * experts, and the sizes of these two jobs are those of the chosen ones */
};

struct page_slot {
    int32_t frame; /* -1: not resident */
    uint8_t *host;
};

} /* namespace */

struct nabi_cuda {
    char err[256] = "";
    bool failed = false;
    nabi_file *file = nullptr;
    overlay_file overlay;
    dims d = {};
    nabi_cuda_vram mem = {};
    buffers b = {};
    int device = 0, hadamard = 0, track = 0, host_tier = 0, kv_quant = NABI_CUDA_KV_F16;
    bool sm61 = false;
    unsigned sketch_layer = 0;
    nabi_run_stats stats = {};
    std::unordered_map<uint32_t, std::vector<uint16_t>> postings;
    std::vector<float> bonus;
    /* Tiering (track == 2). Per page: boxes[page * box_count], whether they are filled, how well they
     * match the query, the planner's score and the step of last use. */
    nabi_window window = {};
    size_t box_count = 0, sweep = 0; /* boxes per page; next page to compare */
    size_t box_page = SIZE_MAX;      /* the page that key_lo and key_hi have seen from its first token on */
    std::vector<nabi_box> boxes;
    std::vector<uint8_t> boxed;
    std::vector<float> match, score;
    std::vector<uint32_t> used;
    std::vector<uint16_t> top;
    uint32_t clock = 0;
    std::vector<float> key_lo, key_hi, asked; /* [box_count][DIM]: the open page, and recent queries */
    std::vector<nabi_box_query> ask;
    uint32_t panels = NABI_DTYPE_PANELS; /* format of every matrix */
    float eps = 0, qmax = NABI_QMAX;
    size_t max_seq = 0;

    cudaStream_t stream = nullptr;
    uint8_t *vram = nullptr;
    uint16_t *kv = nullptr;
    uint4 *head_code = nullptr;
    uint16_t *head_scale = nullptr;
    float *final_norm = nullptr;
    std::vector<layer> layers;
    std::vector<float> inv_freq;
    float mscale = 1; /* of cos and sin; not 1 only with YaRN */
    bool stretched = false; /* max_seq is above the model's positions */
    const uint8_t *embed = nullptr;
    uint32_t embed_dtype = 0;

    uint8_t *staging = nullptr; /* pinned: [SLOTS][step_bytes, then wide_bytes] */
    size_t staging_row = 0, staging_wide = 0; /* these two */
    uint32_t prefill_k = WIDE;
    cudaEvent_t sent[SLOTS] = {};
    unsigned turn = 0;
    float *result = nullptr; /* pinned */
    sampled *picked = nullptr;

#ifdef NABI_ENABLE_VAULT
    nabi_vault_shape identity = {};
    std::vector<uint32_t> history;
#endif
    size_t rope_shift = 0, rope_limit = 0, segment = 0, prefix_floor = 0;
    bool independent = false;
    size_t pos = 0;
    std::vector<page_slot> slot;
    std::vector<nabi_kv_page> info;
    std::vector<int32_t> free_frames;
    std::vector<uint32_t> visible; /* resident pages in position order */
    std::vector<uint8_t *> slabs;  /* pinned, HOST_SLAB_PAGES pages each */
    size_t host_used = 0;          /* pages */
    std::vector<std::vector<float>> key_sum;
    std::vector<float> query_sum;
    uint64_t query = 0;
};

namespace {

int fail(nabi_cuda *e) {
    e->failed = true;
    return NABI_RUN_ERROR;
}

uint64_t mix(uint64_t x) { /* splitmix64 */
    x += 0x9e3779b97f4a7c15u;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9u;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebu;
    return x ^ (x >> 31);
}

/* As in nabi_run.c, whose sketches a Bitrip-KV controller compares. */
uint64_t simhash(const std::vector<float> &x) {
    float side[64] = {0};
    for (size_t i = 0; i < x.size(); i++) {
        const uint64_t sign = mix(i);
        for (int b = 0; b < 64; b++) side[b] += sign >> b & 1 ? x[i] : -x[i];
    }
    uint64_t h = 0;
    for (int b = 0; b < 64; b++) h |= (uint64_t)(side[b] >= 0) << b;
    return h;
}

/* A row that is not Q4_0, as floats. */
void decode_row(uint32_t dtype, const uint8_t *p, size_t cols, float *y) {
    uint16_t h;
    if (dtype == NABI_DTYPE_F32) memcpy(y, p, cols * 4);
    for (size_t i = 0; dtype != NABI_DTYPE_F32 && i < cols; i++) {
        if (dtype == NABI_DTYPE_Q8_0) {
            memcpy(&h, p + i / 32 * 34, 2);
            y[i] = (float)(int8_t)p[i / 32 * 34 + 2 + i % 32] * nabi_f16_to_f32(h);
        } else {
            memcpy(&h, p + 2 * i, 2);
            const uint32_t u = (uint32_t)h << 16;
            if (dtype == NABI_DTYPE_BF16) memcpy(y + i, &u, 4);
            else y[i] = nabi_f16_to_f32(h);
        }
    }
}

template <int QUANT, bool CENTERED = false>
void launch_attention(const attention_args &a, cudaStream_t stream) {
    if constexpr (QUANT && !CENTERED)
        if (a.mean) return launch_attention<QUANT, true>(a, stream);
    const int blocks = blocks_for((size_t)a.k * a.kv.kv_heads * a.parts, BLOCK / 32);
    switch (a.kv.heads / a.kv.kv_heads) {
    case 1: attention_kernel<1, QUANT, CENTERED><<<blocks, BLOCK, 0, stream>>>(a); break;
    case 2: attention_kernel<2, QUANT, CENTERED><<<blocks, BLOCK, 0, stream>>>(a); break;
    case 4: attention_kernel<4, QUANT, CENTERED><<<blocks, BLOCK, 0, stream>>>(a); break;
    case 5: attention_kernel<5, QUANT, CENTERED><<<blocks, BLOCK, 0, stream>>>(a); break;
    case 8: attention_kernel<8, QUANT, CENTERED><<<blocks, BLOCK, 0, stream>>>(a); break;
    }
}

template <int SRC> void launch_act(const act_args &a, act *to, cudaStream_t stream) {
    const int blocks = blocks_for((size_t)a.variants * a.k * a.groups, BLOCK / 32);
    act_kernel<SRC><<<blocks, BLOCK, 0, stream>>>(a, to);
}

template <int SCALES, int KT, int OUT, int WARPS, int PANELS, int NEXT>
void launch_split(const job &j, const gemv_args &g, const act *acts, cudaStream_t stream, const then_act &then) {
    const int blocks = blocks_for(j.outs, PANELS), threads = 32 * WARPS * PANELS;
    gemv3_kernel<SCALES, KT, OUT, WARPS, PANELS, NEXT><<<blocks, threads, 0, stream>>>(j, g, acts, then);
}
/* One warp per panel is enough for gate and up, 1,088 panels in Qwen3-14B. The other matrices have 160
 * to 224, about five warps for each SM of an RTX 3060 Ti, too few loads in flight. Measured there, k = 1
 * is best with four warps per panel and k = 4, with four times the arithmetic, with two. A P40 (sm61) reads the
 * weights at 240 GB/s with four warps per panel and at 205 with two, whatever the matrix; it can do 253. */
enum { MANY_PANELS = 512, FEW_WARPS = 4 };
template <int SCALES, int KT, int OUT, int NEXT>
void launch_best(const job &j, const gemv_args &g, const act *acts, cudaStream_t stream, const then_act &then, bool sm61 = false) {
    if constexpr (OUT == OUT_QKV) launch_split<SCALES, KT, OUT, KT == 1 ? 4 : 1, 4, NEXT>(j, g, acts, stream, then);
    else if constexpr (KT > 1) launch_split<SCALES, KT, OUT, 2, 2, NEXT>(j, g, acts, stream, then);
    else if (j.outs >= MANY_PANELS && !sm61) launch_split<SCALES, KT, OUT, 1, 4, NEXT>(j, g, acts, stream, then);
    else launch_split<SCALES, KT, OUT, FEW_WARPS, 1, NEXT>(j, g, acts, stream, then);
}

/* One product of weights in the format `panels`. */
template <int KT, int OUT>
void launch_weights(uint32_t panels, const job &j, const gemv_args &g, const act *acts, cudaStream_t stream, bool sm61 = false) {
    const int blocks = blocks_for(j.outs, BLOCK / 32);
    switch (panels) {
    case NABI_DTYPE_P3125: launch_best<1, KT, OUT, NO_ACT>(j, g, acts, stream, {}, sm61); break;
    case NABI_DTYPE_P3250: launch_best<2, KT, OUT, NO_ACT>(j, g, acts, stream, {}, sm61); break;
    default: gemv_kernel<KT, OUT><<<blocks, BLOCK, 0, stream>>>(j, g, acts);
    }
}
/* The same for 3-bit panels, and act_kernel<SRC>(then.next, then.to) along the way. */
template <int KT, int SRC>
void launch_weights_and_act(uint32_t panels, const job &j, const gemv_args &g, const act *acts, const then_act &then, cudaStream_t stream, bool sm61 = false) {
    if (panels == NABI_DTYPE_P3125) launch_best<1, KT, OUT_PLAIN, SRC>(j, g, acts, stream, then, sm61);
    else launch_best<2, KT, OUT_PLAIN, SRC>(j, g, acts, stream, then, sm61);
}

void launch_router(const router_args &r, cudaStream_t stream) {
    const int blocks = r.k * blocks_for(r.experts, BLOCK / 32);
    router_kernel<<<blocks, BLOCK, 0, stream>>>(r);
}
template <int SCALES, int PART, int WARPS, int PANELS, int NEXT>
void launch_moe_split(const moe_args &m, const act *acts, cudaStream_t stream, const then_act &then) {
    const int blocks = m.k * (m.outs / PANELS), threads = 32 * WARPS * PANELS;
    moe_kernel<SCALES, PART, WARPS, PANELS, NEXT><<<blocks, threads, 0, stream>>>(m, acts, then);
}
/* Eight experts of Qwen3-30B-A3B have 384 output panels for gate and up and 64 for down. The shapes of a block
 * are those of launch_best() for matrices of about these sizes; they have not been measured with experts. */
template <int SCALES, int PART, int NEXT>
void launch_moe_best(const moe_args &m, const act *acts, cudaStream_t stream, const then_act &then, bool sm61) {
    if constexpr (PART == MOE_UP)
        if (!sm61) return launch_moe_split<SCALES, PART, 1, 4, NEXT>(m, acts, stream, then);
    launch_moe_split<SCALES, PART, FEW_WARPS, 1, NEXT>(m, acts, stream, then);
}
template <int PART, int NEXT>
void launch_moe(uint32_t panels, const moe_args &m, const act *acts, cudaStream_t stream, const then_act &then, bool sm61) {
    if (panels == NABI_DTYPE_P3125) launch_moe_best<1, PART, NEXT>(m, acts, stream, then, sm61);
    else launch_moe_best<2, PART, NEXT>(m, acts, stream, then, sm61);
}
/* What both parts of a layer share; j is its gate_up or its down. */
moe_args make_moe(const dims &d, const job &j, const route *routes, float *y, int k, int stride, bool down) {
    moe_args m = {};
    m.bank = j.m[0].panels, m.routes = routes, m.y = y, m.k = k, m.stride = stride, m.groups = j.groups, m.outs = j.outs;
    m.top_k = (int32_t)d.top_k, m.inv_n = j.inv_n, m.eps = j.eps;
    m.expert_groups = (int32_t)((down ? d.expert_inter : d.hidden) / NABI_COLS);
    m.expert_outs = (int32_t)((down ? d.hidden : 2 * d.expert_inter) / NABI_ROWS);
    return m;
}
router_args make_router(const dims &d, const buffers &b, const job &j, const uint16_t *router, const float *x, const float *weight, int k) {
    router_args r = {};
    r.router = router, r.x = x, r.weight = weight, r.inv_n = j.inv_n, r.eps = j.eps, r.k = k, r.groups = j.groups;
    r.experts = (int32_t)d.experts, r.top_k = (int32_t)d.top_k;
    r.stride = router_stride(r.experts), r.logits = b.route_logits, r.arrived = b.routed, r.routes = b.routes;
    return r;
}

template <int KT>
void launch_head(const uint4 *code, const uint16_t *scale, const float *x, int hidden, int vocab, float *logits, cudaStream_t stream) {
    const int blocks = blocks_for(vocab, BLOCK);
    head_kernel<KT><<<blocks, BLOCK, 0, stream>>>(code, scale, x, hidden, vocab, logits);
}

/* A pass never straddles the calibration boundary. Before it, save the
 * pre-RoPE keys. After it, both the store and attention use the fitted mean. */
void pro_args(const nabi_cuda *e, gemv_args &g, attention_args &t) {
    if (!e->b.key_mean) return;
    if (e->pos < PRO) {
        g.stride = e->d.layers * e->d.kv;
        g.calib = e->b.calib + e->pos * g.stride;
    } else {
        g.mean = t.mean = e->b.key_mean;
        t.turn = e->b.turn;
    }
}

void pro_encode(nabi_cuda *e, int n) {
    const dims &d = e->d;
    const kv_cache kv = {e->kv, e->mem.kv_page / 2, (int32_t)d.kv_heads, (int32_t)d.heads, e->kv_quant};
    const int blocks = blocks_for(d.layers * d.kv_heads, BLOCK / 32);
    cudaStream_t stream = e->stream;
    pro_encode_kernel<<<blocks, BLOCK, 0, stream>>>(kv, e->slot[0].frame, d.layers * d.kv, e->b.calib, e->b.key_mean, e->b.turn, n);
}

/* The step's launches. `seen`: resident positions before it; `pages`: resident pages with it. */
template <int KT>
void launch_step(nabi_cuda *e, size_t seen, size_t pages, bool head) {
    const dims &d = e->d;
    const buffers &b = e->b;
    const cudaStream_t stream = e->stream;
    const step_info *info = (const step_info *)b.step;
    const uint32_t *page_list = (const uint32_t *)(b.step + sizeof(step_info));
    const uint8_t *rows = b.step + step_bytes(d, e->mem.kv_frames) - KMAX * d.hidden * sizeof(float);
    float *x = b.x[0], *spare = b.x[1];

    if (e->embed_dtype == NABI_DTYPE_Q4_0) {
        const int blocks = blocks_for(KT * d.hidden, BLOCK);
        embed_kernel<<<blocks, BLOCK, 0, stream>>>(rows, KT, (int)d.hidden, x);
    } else {
        cudaMemcpyAsync(x, rows, KT * d.hidden * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }
    if (e->track) cudaMemsetAsync(b.result, 0, pages * sizeof(float), stream);

    act_args a = {};
    a.k = KT;
    a.hadamard = e->hadamard;
    a.qmax = e->qmax;
    act *acts = b.acts, *next_acts = b.next_acts;
    auto prepare = [&](const job &j) {
        a.groups = j.groups;
        a.mask = j.mask;
        a.variants = j.mask ? j.mats : 1;
        a.raw = b.raw;
    };
    auto feed = [&](const job &j, int source) {
        prepare(j);
        if (source == SRC_RESIDUAL) {
            a.in = x, a.out = spare;
            launch_act<SRC_RESIDUAL>(a, acts, stream);
            std::swap(x, spare);
        } else if (source == SRC_ATTENTION) {
            launch_act<SRC_ATTENTION>(a, acts, stream);
        } else if (source == SRC_MOE) {
            launch_act<SRC_MOE>(a, acts, stream);
        } else {
            launch_act<SRC_SWIGLU>(a, acts, stream);
        }
    };
    const kv_cache kv = {e->kv, e->mem.kv_page / 2, (int32_t)d.kv_heads, (int32_t)d.heads, e->kv_quant};
    gemv_args g = {};
    g.raw = b.raw, g.step = info, g.q = b.q, g.kv = kv, g.eps = e->eps;
    attention_args t = {};
    pro_args(e, g, t);
    t.segment = (int)e->segment;
    t.k = KT, t.seen = (int32_t)seen, t.parts = (int32_t)std::min<size_t>(PARTS, pages);
    t.frames = (int32_t)e->mem.kv_frames, t.q = b.q, t.pages = page_list, t.kv = kv;
    t.out = b.part_out, t.stat = b.part_stat, t.page_stat = b.page_stat;
    a.part_out = t.out, a.part_stat = t.stat, a.page_stat = t.page_stat;
    a.parts = t.parts, a.frames = t.frames, a.seen = t.seen, a.mass = b.result;
    a.mass_unit = 1.0f / (float)(d.heads * d.layers * KT);
    a.gate_up = b.gate_up;

    if (b.arrived) cudaMemsetAsync(b.arrived, 0, d.widest / NABI_COLS * sizeof(int), stream);
    /* y = j's product, then the codes for `next` out of it: in one launch with 3-bit panels */
    auto product = [&](const job &j, float *y, const job *next, int source) {
        g.y = y;
        if (!next || !b.arrived) {
            launch_weights<KT, OUT_PLAIN>(e->panels, j, g, acts, stream, e->sm61);
            if (next) feed(*next, source);
            return;
        }
        prepare(*next);
        if (source == SRC_RESIDUAL) {
            a.in = x, a.out = spare;
            launch_weights_and_act<KT, SRC_RESIDUAL>(e->panels, j, g, acts, {a, next_acts, b.arrived}, stream, e->sm61);
            std::swap(x, spare);
        } else {
            launch_weights_and_act<KT, SRC_SWIGLU>(e->panels, j, g, acts, {a, next_acts, b.arrived}, stream, e->sm61);
        }
        std::swap(acts, next_acts);
    };
    /* The same for the experts. Several tokens have separate blocks, which the counters do not tell apart. */
    auto experts = [&](const job &j, float *y, const job *next, int source) {
        const moe_args m = make_moe(d, j, b.routes, y, KT, KMAX, source != SRC_MOE);
        const bool fused = KT == 1 && next;
        if (next) prepare(*next);
        const then_act then = {a, next_acts, b.arrived};
        if (source == SRC_MOE) {
            if (!fused) launch_moe<MOE_UP, NO_ACT>(e->panels, m, acts, stream, {}, e->sm61);
            else launch_moe<MOE_UP, SRC_MOE>(e->panels, m, acts, stream, then, e->sm61);
        } else if (!fused) {
            launch_moe<MOE_DOWN, NO_ACT>(e->panels, m, acts, stream, {}, e->sm61);
        } else {
            then_act residual = then;
            residual.next.in = x, residual.next.out = spare;
            launch_moe<MOE_DOWN, SRC_RESIDUAL>(e->panels, m, acts, stream, residual, e->sm61);
            std::swap(x, spare);
        }
        if (fused) std::swap(acts, next_acts);
        else if (next) feed(*next, source);
    };
    if (d.experts) {
        cudaMemsetAsync(b.routed, 0, KT * sizeof(int), stream);
        a.routes = b.routes, a.slot_groups = (int32_t)(d.expert_inter / NABI_COLS);
    }

    a.weight = e->layers[0].norm[NORM_IN];
    feed(e->layers[0].qkv, SRC_RESIDUAL);
    a.add = b.n;
    for (size_t l = 0; l < d.layers; l++) {
        const layer &w = e->layers[l], *next = l + 1 < d.layers ? &e->layers[l + 1] : nullptr;
        g.layer = t.layer = (int32_t)l;
        g.norm_q = w.norm[NORM_Q], g.norm_k = w.norm[NORM_K];
        g.sketch = nullptr;
        const size_t count = sketch_count(d, e->track);
        for (size_t j = 0; e->track && j < count; ++j) {
            const size_t layer = count == 1 ? e->sketch_layer : (j + 1) * d.layers / 4;
            if (l == layer) g.sketch = b.result + e->mem.kv_frames + j * KT * (d.att + d.kv);
        }
        launch_weights<KT, OUT_QKV>(e->panels, w.qkv, g, acts, stream, e->sm61);
        if (e->kv_quant == NABI_CUDA_KV_Q4) launch_attention<NABI_CUDA_KV_Q4>(t, stream);
        else if (e->kv_quant) launch_attention<NABI_CUDA_KV_Q8>(t, stream);
        else launch_attention<NABI_CUDA_KV_F16>(t, stream);
        feed(w.o, SRC_ATTENTION);
        a.weight = w.norm[NORM_POST];
        product(w.o, b.n, &w.gate_up, SRC_RESIDUAL);
        if (w.router) {
            launch_router(make_router(d, b, w.gate_up, w.router, x, w.norm[NORM_POST], KT), stream);
            experts(w.gate_up, b.gate_up, &w.down, SRC_MOE);
            if (next) a.weight = next->norm[NORM_IN];
            experts(w.down, b.n, next ? &next->qkv : nullptr, SRC_RESIDUAL);
            continue;
        }
        product(w.gate_up, b.gate_up, &w.down, SRC_SWIGLU);
        if (next) a.weight = next->norm[NORM_IN];
        product(w.down, b.n, next ? &next->qkv : nullptr, SRC_RESIDUAL);
    }
    if (!head) return;
    const int hidden = (int)d.hidden, vocab = (int)d.vocab;
    final_norm_kernel<<<KT, BLOCK, 0, stream>>>(x, b.n, e->final_norm, hidden, e->eps, spare, b.q);
    launch_head<KT>(e->head_code, e->head_scale, b.q, hidden, vocab, b.logits, stream);
}

/* The shape of a block was measured on an RTX 3060 Ti, where these passes are limited by __dp4a, not by memory:
 * more tokens per warp spread the unpacking of a weight, more rows per lane the loads of the activations. */
template <int SCALES, int KT>
void launch_wide_weights(const job &j, const act *acts, float *y, cudaStream_t stream, bool sm61) {
    if (sm61) {
        if constexpr (KT == WIDE) {
            enum { KW = 4, PANELS = 2 };
            const int blocks = blocks_for(j.outs, PANELS), threads = 32 * KT / KW * PANELS;
            gemv3_shared_kernel<SCALES, KT, KW, PANELS><<<blocks, threads, 0, stream>>>(j, acts, y, 0x10101010u);
        } else {
            enum { KW = 4, WARPS = 2, PANELS = 1 };
            const int blocks = blocks_for(j.outs, PANELS), threads = 32 * KT / KW * WARPS * PANELS;
            gemv3_wide_kernel<SCALES, KT, KW, WARPS, PANELS><<<blocks, threads, 0, stream>>>(j, acts, y, 0x10101010u);
        }
        return;
    }
    enum { KW = 8, WARPS = 2, PANELS = 1 };
    const int blocks = blocks_for(j.outs, PANELS), threads = 32 * KT / KW * WARPS * PANELS;
    gemv3_wide_kernel<SCALES, KT, KW, WARPS, PANELS><<<blocks, threads, 0, stream>>>(j, acts, y, 0x10101010u);
}

template <int QUANT, bool CENTERED = false>
void launch_wide_attention(const attention_args &a, cudaStream_t stream) {
    if constexpr (QUANT && !CENTERED)
        if (a.mean) return launch_wide_attention<QUANT, true>(a, stream);
    const int share = a.kv.heads / a.kv.kv_heads, threads = attention_threads(share, CENTERED);
    const int blocks = a.kv.kv_heads * a.parts * attention_crews(share, CENTERED);
    switch (share) {
    case 1: attention_wide_kernel<1, QUANT, CENTERED><<<blocks, threads, 0, stream>>>(a); break;
    case 2: attention_wide_kernel<2, QUANT, CENTERED><<<blocks, threads, 0, stream>>>(a); break;
    case 4: attention_wide_kernel<4, QUANT, CENTERED><<<blocks, threads, 0, stream>>>(a); break;
    case 5: attention_wide_kernel<5, QUANT, CENTERED><<<blocks, threads, 0, stream>>>(a); break;
    case 8: attention_wide_kernel<8, QUANT, CENTERED><<<blocks, threads, 0, stream>>>(a); break;
    }
}

/* launch_step() for KT = 16 or 32 tokens from the start of a page on, 3-bit panels only. It ends with the
 * keys and values of the last layer: nobody reads what would come after them. */
template <int KT>
void launch_wide_step(nabi_cuda *e, size_t seen, size_t pages) {
    const dims &d = e->d;
    const buffers &b = e->b;
    const cudaStream_t stream = e->stream;
    const uint8_t *rows = b.wide + WIDE / KMAX * sizeof(step_info);
    float *x = b.x[0], *spare = b.x[1];
    if (e->embed_dtype == NABI_DTYPE_Q4_0) {
        const int blocks = blocks_for(KT * d.hidden, BLOCK);
        embed_kernel<<<blocks, BLOCK, 0, stream>>>(rows, KT, (int)d.hidden, x);
    } else {
        cudaMemcpyAsync(x, rows, KT * d.hidden * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }

    act_args a = {};
    a.k = KT, a.variants = 1, a.stride = WIDE, a.hadamard = e->hadamard, a.qmax = e->qmax;
    a.part_out = b.part_out, a.part_stat = b.part_stat, a.gate_up = b.gate_up;
    a.parts = (int32_t)std::min<size_t>(PARTS, pages);
    const kv_cache kv = {e->kv, e->mem.kv_page / 2, (int32_t)d.kv_heads, (int32_t)d.heads, e->kv_quant};
    gemv_args g = {};
    g.step = (const step_info *)b.wide, g.q = b.q, g.kv = kv, g.eps = e->eps;
    attention_args t = {};
    pro_args(e, g, t);
    t.k = CHUNK, t.parts = a.parts, t.frames = (int32_t)e->mem.kv_frames;
    t.pages = (const uint32_t *)(b.step + sizeof(step_info)), t.kv = kv, t.out = b.part_out, t.stat = b.part_stat;

    auto product = [&](const job &j, float *y) {
        if (e->panels == NABI_DTYPE_P3125) launch_wide_weights<1, KT>(j, b.acts, y, stream, e->sm61);
        else launch_wide_weights<2, KT>(j, b.acts, y, stream, e->sm61);
    };
    auto residual = [&](const job &j, const float *weight) {
        a.groups = j.groups, a.weight = weight, a.in = x, a.out = spare;
        launch_act<SRC_RESIDUAL>(a, b.acts, stream);
        std::swap(x, spare);
    };
    if (d.experts) {
        cudaMemsetAsync(b.routed, 0, KT * sizeof(int), stream);
        a.routes = b.routes, a.slot_groups = (int32_t)(d.expert_inter / NABI_COLS);
    }
    for (size_t l = 0; l < d.layers; l++) {
        const layer &w = e->layers[l];
        residual(w.qkv, w.norm[NORM_IN]);
        a.add = b.n;
        product(w.qkv, b.gate_up);
        g.layer = t.layer = (int32_t)l, g.norm_q = w.norm[NORM_Q], g.norm_k = w.norm[NORM_K];
        const int blocks = blocks_for(KT * (d.heads + 2 * d.kv_heads), BLOCK / 32), k = KT;
        heads_kernel<<<blocks, BLOCK, 0, stream>>>(g, b.gate_up, k);
        if (l + 1 == d.layers) return;
        a.k = CHUNK, a.groups = w.o.groups;
        for (int c = 0; c < KT; c += CHUNK) {
            t.seen = (int32_t)seen + c, t.q = b.q + c * d.att;
            if (e->kv_quant == NABI_CUDA_KV_Q4) launch_wide_attention<NABI_CUDA_KV_Q4>(t, stream);
            else if (e->kv_quant) launch_wide_attention<NABI_CUDA_KV_Q8>(t, stream);
            else launch_wide_attention<NABI_CUDA_KV_F16>(t, stream);
            launch_act<SRC_ATTENTION>(a, b.acts + c, stream);
        }
        a.k = KT;
        product(w.o, b.n);
        residual(w.gate_up, w.norm[NORM_POST]);
        if (w.router) {
            launch_router(make_router(d, b, w.gate_up, w.router, x, w.norm[NORM_POST], KT), stream);
            const moe_args up = make_moe(d, w.gate_up, b.routes, b.gate_up, KT, WIDE, false);
            launch_moe<MOE_UP, NO_ACT>(e->panels, up, b.acts, stream, {}, e->sm61);
            a.groups = w.down.groups;
            launch_act<SRC_MOE>(a, b.acts, stream);
            const moe_args down = make_moe(d, w.down, b.routes, b.n, KT, WIDE, true);
            launch_moe<MOE_DOWN, NO_ACT>(e->panels, down, b.acts, stream, {}, e->sm61);
            continue;
        }
        product(w.gate_up, b.gate_up);
        a.groups = w.down.groups;
        launch_act<SRC_SWIGLU>(a, b.acts, stream);
        product(w.down, b.n);
    }
}

void open_page(nabi_cuda *e) {
    page_slot s = {e->free_frames.back(), nullptr};
    e->free_frames.pop_back();
    e->visible.push_back((uint32_t)e->slot.size());
    e->slot.push_back(s);
    nabi_kv_page p = {};
    p.resident = 1;
    e->info.push_back(p);
}

void list_visible(nabi_cuda *e) {
    e->visible.clear();
    for (size_t p = 0; p < e->slot.size(); p++)
        if (e->slot[p].frame >= 0) e->visible.push_back((uint32_t)p);
}

/* Shared by the engine and the backend: device, stream and the one allocation. */
int open_device(int device, uint64_t bytes, cudaStream_t *stream, uint8_t **vram, char *err, size_t len) {
    size_t free_bytes, total;
    cudaDeviceProp prop;
    TRY(cudaSetDevice(device));
    TRY(cudaGetDeviceProperties(&prop, device));
    if (prop.major * 10 + prop.minor < 61) {
        set_error(err, len, "device %d is sm_%d%d; sm_61 is needed", device, prop.major, prop.minor);
        return -1;
    }
    TRY(cudaMemGetInfo(&free_bytes, &total));
    if (free_bytes < bytes) {
        set_error(err, len, "device %d has %llu bytes free, %llu are needed", device,
                  (unsigned long long)free_bytes, (unsigned long long)bytes);
        return -1;
    }
    TRY(cudaStreamCreate(stream));
    TRY(cudaMalloc((void **)vram, bytes));
    return 0;
}

struct projection { const char *name; size_t rows, cols; };

const nabi_file_tensor *find(const nabi_file *f, const std::string &name, uint32_t dtype, size_t rows, size_t cols,
                             char *err, size_t len) {
    const nabi_file_tensor *t = nabi_file_find(f, name.c_str());
    if (t && t->dtype == dtype && t->rows == rows && t->cols == cols) return t;
    set_error(err, len, "%s: %s", name.c_str(), t ? "wrong dtype or shape" : "missing");
    return nullptr;
}

/* First pass (up == NULL): checks the file and measures. Second pass: places and uploads. */
int load_weights(nabi_cuda *e, arena &a, uploader *up, char *err, size_t len) {
    const dims &d = e->d;
    const nabi_file *f = e->file;
    const size_t H = d.hidden, I = d.inter, A = d.att, C = d.kv;
    const projection proj[N_PROJ] = {{"self_attn.q_proj", A, H}, {"self_attn.k_proj", C, H},
                                     {"self_attn.v_proj", C, H}, {"self_attn.o_proj", H, A},
                                     {"mlp.gate_proj", I, H},    {"mlp.up_proj", I, H},
                                     {"mlp.down_proj", H, I}};
    const char *const norms[N_NORM] = {"input_layernorm", "post_attention_layernorm", "self_attn.q_norm",
                                       "self_attn.k_norm"};
    const size_t norm_len[N_NORM] = {H, H, DIM, DIM};
    const bool qk_norm = !(nabi_file_info(f)->flags & NABI_FILE_NO_QK_NORM);

    auto put = [&](const void *from, uint64_t bytes, uint8_t **to) {
        *to = a.take<uint8_t>(bytes);
        return up && bytes ? up->copy(*to, from, bytes, err, len) : 0;
    };
    auto norm = [&](const std::string &name, size_t n, const float **to) {
        const nabi_file_tensor *t = find(f, name, NABI_DTYPE_F32, 1, n, err, len);
        return t ? put(nabi_file_data(f, t), t->bytes, (uint8_t **)to) : -1;
    };
    /* Matrices first .. first + n - 1 of a layer share their input. */
    auto make_job = [&](const std::string &prefix, int first, int n, bool normed, job *j) {
        memset(j, 0, sizeof *j);
        const size_t cols = proj[first].cols;
        std::vector<uint32_t> mask(n * cols / 32);
        bool masked = false;
        j->mats = n;
        j->groups = (int32_t)(cols / NABI_COLS);
        j->inv_n = normed ? 1.0f / (float)cols : 0.0f;
        j->eps = e->eps;
        for (int i = 0; i < n; i++) {
            const std::string name = prefix + proj[first + i].name;
            const nabi_file_tensor *t = find(f, name + ".nabi_panels", e->panels, proj[first + i].rows, cols, err, len);
            matrix &m = j->m[i];
            if (!t || put(nabi_file_data(f, t), t->bytes, (uint8_t **)&m.panels)) return -1;
            m.outs = (int32_t)(t->rows / NABI_ROWS);
            j->outs += m.outs;
            if (!e->overlay.body) continue;
            overlay_matrix o;
            const int found = e->overlay.matrix(name, t, &o, err, len);
            if (found < 0) return -1;
            if (!found || !o.n) continue;
            m.n_cols = (int32_t)o.n;
            m.is_i8 = o.is_i8;
            if (put(o.cols, o.n * 4, (uint8_t **)&m.cols) ||
                put(o.vals, o.n * t->rows * (o.is_i8 ? 1 : 2), (uint8_t **)&m.vals) ||
                (o.is_i8 && put(o.scale, o.n * 4, (uint8_t **)&m.scale)))
                return -1;
            for (size_t c = 0; e->overlay.split && c < o.n; c++, masked = true)
                mask[i * cols / 32 + o.cols[c] / 32] |= 1u << (o.cols[c] % 32);
        }
        return masked ? put(mask.data(), mask.size() * 4, (uint8_t **)&j->mask) : 0;
    };

    /* All experts of a layer; the job has the sizes of the chosen ones. */
    auto make_bank = [&](const std::string &name, size_t rows, size_t cols, size_t groups, size_t outs, int mats, job *j) {
        const nabi_file_tensor *t = find(f, name + ".nabi_panels", e->panels, d.experts * rows, cols, err, len);
        memset(j, 0, sizeof *j);
        if (!t || put(nabi_file_data(f, t), t->bytes, (uint8_t **)&j->m[0].panels)) return -1;
        j->mats = mats, j->groups = (int32_t)groups, j->outs = (int32_t)outs;
        j->eps = e->eps;
        for (int i = 0; i < mats; i++) j->m[i].outs = (int32_t)outs / mats;
        return 0;
    };
    auto make_experts = [&](const std::string &prefix, layer *w) {
        const size_t M = d.expert_inter;
        const nabi_file_tensor *t = find(f, prefix + "mlp.gate.weight", NABI_DTYPE_BF16, d.experts, H, err, len);
        if (!t || put(nabi_file_data(f, t), t->bytes, (uint8_t **)&w->router) ||
            make_bank(prefix + "mlp.experts.gate_up_proj", 2 * M, H, H / NABI_COLS, 2 * I / NABI_ROWS, 2, &w->gate_up) ||
            make_bank(prefix + "mlp.experts.down_proj", H, M, I / NABI_COLS, H / NABI_ROWS, 1, &w->down))
            return -1;
        w->gate_up.inv_n = 1.0f / (float)H;
        return 0;
    };

    e->layers.resize(d.layers);
    for (size_t l = 0; l < d.layers; l++) {
        layer &w = e->layers[l];
        const std::string prefix = "model.layers." + std::to_string(l) + ".";
        for (int i = 0; i < N_NORM; i++) {
            w.norm[i] = nullptr;
            if (!qk_norm && (i == NORM_Q || i == NORM_K)) continue;
            if (norm(prefix + norms[i] + ".weight", norm_len[i], &w.norm[i])) return -1;
        }
        w.router = nullptr;
        if (make_job(prefix, Q, 3, true, &w.qkv) || make_job(prefix, O, 1, false, &w.o)) return -1;
        if (d.experts ? make_experts(prefix, &w)
                      : make_job(prefix, GATE, 2, true, &w.gate_up) || make_job(prefix, DOWN, 1, false, &w.down))
            return -1;
    }
    if (norm("model.norm.weight", H, (const float **)&e->final_norm)) return -1;
    return 0;
}

void make_turn(const nabi_cuda *e, size_t pos, float *c, float *s) {
    for (size_t i = 0; i < DIM / 2; i++) {
        const float angle = (float)pos * e->inv_freq[i];
        c[i] = cosf(angle) * e->mscale;
        s[i] = sinf(angle) * e->mscale;
    }
}

int open_engine(nabi_cuda *e, const nabi_cuda_options *o, char *err, size_t len) {
    if (!(e->file = nabi_file_open(o->path, err, len))) return -1;
    const nabi_file_header *h = nabi_file_info(e->file);
    const nabi_file_tensor *embed = nabi_file_find(e->file, "model.embed_tokens.weight");
    const nabi_file_tensor *head = h->flags & NABI_FILE_TIED_EMBED ? embed : nabi_file_find(e->file, "lm_head.weight");
    if (!embed || !head || head->dtype != NABI_DTYPE_Q8_0 || embed->rows != h->vocab || head->rows != h->vocab ||
        embed->cols != h->hidden || head->cols != h->hidden || !row_bytes(embed->dtype, h->hidden)) {
        set_error(err, len, "%s: needs an embedding and a Q8_0 head of [%u][%u]",
                  o->path, h->vocab, h->hidden);
        return -1;
    }
    /* The first matrix tells the format; load_weights() insists on it for all others. */
    const nabi_file_tensor *first = nabi_file_find(e->file, "model.layers.0.self_attn.q_proj.nabi_panels");
    if (first && panel_bytes(first->dtype)) e->panels = first->dtype;
    if (e->panels != NABI_DTYPE_PANELS) e->qmax = NABI3_QMAX;
    if (o->overlay && e->panels != NABI_DTYPE_PANELS) {
        set_error(err, len, "%s has 3-bit panels, which take no overlay", o->path);
        return -1;
    }
    if (o->overlay && e->overlay.open(o->overlay, err, len)) return -1;

    nabi_run_shape shape = {};
    shape.n_layers = h->n_layers, shape.hidden = h->hidden, shape.intermediate = h->intermediate;
    shape.heads = h->heads, shape.kv_heads = h->kv_heads, shape.head_dim = h->head_dim, shape.vocab = h->vocab;
    shape.embed_dtype = embed->dtype, shape.head_dtype = head->dtype, shape.max_seq = o->max_seq;
    shape.max_positions = h->max_positions;
    shape.no_qk_norm = (h->flags & NABI_FILE_NO_QK_NORM) != 0;
    if (h->version == NABI_FILE_VERSION_MOE) {
        shape.num_experts = h->num_experts, shape.num_experts_per_tok = h->num_experts_per_tok;
        shape.moe_intermediate = h->moe_intermediate;
    }
    if (o->kv_quant > NABI_CUDA_KV_Q4) {
        set_error(err, len, "kv_quant = %u is not 0 (F16), 1 (Q8_0) or 2 (Q4_0)", o->kv_quant);
        return -1;
    }
    e->kv_quant = (int)o->kv_quant;
    shape.pro_kv = o->pro_kv;
    if (shape.pro_kv && !e->kv_quant) {
        set_error(err, len, "PRO-KV needs a Q8_0 or Q4_0 KV cache");
        return -1;
    }
    if (o->prefill_k && o->prefill_k != KMAX && o->prefill_k != CHUNK && o->prefill_k != WIDE) {
        set_error(err, len, "prefill_k = %u is not 0, %d, %d or %d", o->prefill_k, (int)KMAX, (int)CHUNK, (int)WIDE);
        return -1;
    }
    if (o->prefill_k) e->prefill_k = o->prefill_k;
    shape.kv_dtype = e->kv_quant == NABI_CUDA_KV_Q4 ? NABI_DTYPE_Q4_0 : e->kv_quant ? NABI_DTYPE_Q8_0 : NABI_DTYPE_F16;
    if (make_dims(&shape, &e->d)) {
        set_error(err, len, "unsupported dimensions: head_dim must be 128, heads per key head 1, 2, 4, 5 or 8, and experts at most 1024");
        return -1;
    }
    if (o->sketch_layer >= h->n_layers) {
        set_error(err, len, "sketch_layer is out of range");
        return -1;
    }
    e->device = o->device, e->track = o->track_pages != 0, e->host_tier = o->host_tier != 0;
    if (o->hot_tokens) {
        if (!e->track || !e->host_tier || o->hot_tokens < 4 * PAGE || o->hot_tokens % PAGE) {
            set_error(err, len, "hot_tokens requires host_tier, track_pages and at least four whole pages");
            return -1;
        }
        e->track = 2;
        shape.kv_budget_bytes = (uint64_t)o->hot_tokens / PAGE * h->n_layers * 2 * h->kv_heads * kv_block(e->kv_quant);
        if (h->max_positions && shape.max_seq > h->max_positions && !(h->flags & NABI_FILE_YARN) &&
            shape.max_seq <= (uint64_t)NABI_CUDA_MAX_STRETCH * h->max_positions) {
            e->stretched = true;
            shape.max_positions = (uint32_t)shape.max_seq;
        }
    }
    e->sketch_layer = o->sketch_layer;
    { cudaDeviceProp prop; if (cudaGetDeviceProperties(&prop, e->device) == cudaSuccess) e->sm61 = (prop.major == 6); }
    e->eps = (float)h->rms_eps;
    e->hadamard = (h->flags & NABI_FILE_HADAMARD) != 0;

    /* Measure the file, then compare with the plan: both must agree on every byte. */
    arena weights;
    if (load_weights(e, weights, nullptr, err, len)) return -1;
    nabi_cuda_vram bare;
    if (nabi_cuda_plan_panels(&shape, e->panels, ~0ull >> 1, 0, e->track, &bare)) {
        set_error(err, len, "max_seq is above the %u positions of the model or the page table", h->max_positions);
        return -1;
    }
    const uint64_t overlay_bytes = weights.used - bare.panels - bare.norms - bare.routers;
    const uint64_t budget = o->vram_budget ? o->vram_budget : default_budget(e->panels, e->d);
    if (nabi_cuda_plan_panels(&shape, e->panels, budget, overlay_bytes, e->track, &e->mem)) {
        set_error(err, len, "the model does not fit in %llu bytes with one KV page", (unsigned long long)budget);
        return -1;
    }
    e->max_seq = (size_t)(o->max_seq ? o->max_seq : h->max_positions ? h->max_positions : (uint64_t)NABI_KV_MAX_PAGES * PAGE);

    if (o->hot_tokens && e->mem.kv_frames < 4 && e->max_seq > e->mem.kv_tokens) {
        set_error(err, len, "tiered KV needs at least four frames");
        return -1;
    }
    if (open_device(o->device, e->mem.total, &e->stream, &e->vram, err, len)) return -1;
    arena a;
    a.base = e->vram;
    uploader up;
    if (up.open(e->stream, err, len) || load_weights(e, a, &up, err, len)) return -1;
    const size_t groups = e->d.hidden / 32;
    e->head_code = a.take<uint4>(e->d.vocab * groups * 2);
    e->head_scale = a.take<uint16_t>(e->d.vocab * groups);
    if (upload_head(up, e->head_code, e->head_scale, (const uint8_t *)nabi_file_data(e->file, head), e->d.vocab, groups, err, len))
        return -1;
    place(a, e->d, e->mem.kv_frames, e->track, overlay_bytes != 0, e->panels != NABI_DTYPE_PANELS, &e->b);
    e->kv = a.take<uint16_t>(e->mem.kv / 2);
    if (a.used != e->mem.total) {
        set_error(err, len, "internal error: placed %llu of %llu bytes", (unsigned long long)a.used,
                  (unsigned long long)e->mem.total);
        return -1;
    }

    e->embed = (const uint8_t *)nabi_file_data(e->file, embed);
    e->embed_dtype = embed->dtype;
    const uintptr_t from = (uintptr_t)e->embed & ~(uintptr_t)4095;
    madvise((void *)from, (uintptr_t)e->embed + embed->bytes - from, MADV_WILLNEED);
    e->staging_row = step_bytes(e->d, e->mem.kv_frames);
    e->staging_wide = e->b.wide ? wide_bytes(e->d) : 0;
    TRY(cudaMallocHost((void **)&e->staging, SLOTS * (e->staging_row + e->staging_wide)));
    for (cudaEvent_t &ev : e->sent) TRY(cudaEventCreate(&ev));
    TRY(cudaMallocHost((void **)&e->result, result_floats(e->d, e->mem.kv_frames, e->track) * sizeof(float)));
    TRY(cudaMallocHost((void **)&e->picked, KMAX * sizeof(sampled)));
    e->rope_limit = h->max_positions ? h->max_positions : NABI_KV_MAX_PAGES * PAGE;
    if (o->hot_tokens) e->rope_limit = std::max(e->rope_limit, e->max_seq);
    e->inv_freq.resize(DIM / 2);
    e->mscale = nabi_file_rope(h, e->stretched ? e->max_seq : 0, e->inv_freq.data());
    /* Same turns as place_token(), shared across all layers and heads. */
    for (size_t p = 0; p < e->d.turns;) {
        const size_t n = std::min(e->d.turns - p, STAGING / sizeof(rotation));
        uint8_t *buf;
        if (up.next(&buf, err, len)) return -1;
        rotation *r = (rotation *)buf;
        for (size_t i = 0; i < n; i++) make_turn(e, p + i, r[i].c, r[i].s);
        if (up.send(e->b.turn + p, 0, n * sizeof(rotation), err, len) || up.flip(err, len)) return -1;
        p += n;
    }
    e->key_sum.resize(sketch_count(e->d, e->track), std::vector<float>(e->d.kv));
    e->query_sum.resize(e->d.kv);
    if (e->track == 2) {
        e->window = nabi_window_split((uint32_t)e->mem.kv_frames);
        e->top.resize(e->window.top + 1);
        e->box_count = e->key_sum.size() * e->d.kv_heads;
        e->key_lo.resize(e->box_count * DIM), e->key_hi.resize(e->box_count * DIM);
        e->asked.resize(e->box_count * DIM), e->ask.resize(e->box_count);
        /* Address space only: pages that are never written take no memory. Growing would copy everything. */
        e->boxes.reserve((e->max_seq + PAGE - 1) / PAGE * e->box_count);
    }
    nabi_cuda_reset(e);
    TRY(cudaStreamSynchronize(e->stream));
    return 0;
}

/* Compares the summaries with the latest queries. Runs while the GPU computes the step just launched, so it
 * costs no time as long as it is faster than that; the price is that the newest query counts one step later. */
void match_pages(nabi_cuda *e) {
    const size_t pages = e->boxed.size();
    if (pages <= e->mem.kv_frames) return;
    for (size_t j = 0; j < e->box_count; ++j) nabi_box_pack_query(&e->asked[j * DIM], &e->ask[j]);
    const size_t count = std::min<size_t>(pages, SWEEP_PAGES);
    if (e->sweep >= pages) e->sweep = 0;
    const size_t start = e->sweep;
    double sum = 0, squares = 0;
    size_t n = 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t p = (start + i) % pages;
        if (!e->boxed[p]) continue;
        float bound = 0;
        for (size_t j = 0; j < e->box_count; ++j) bound += nabi_box_bound(&e->boxes[p * e->box_count + j], &e->ask[j]);
        e->match[p] = bound;
        sum += bound, squares += (double)bound * bound, ++n;
    }
    e->sweep = (start + count) % pages;
    if (!n) return;
    /* In standard deviations, so that sweeps for different queries compare. */
    const double mean = sum / n, var = squares / n - mean * mean;
    const float unit = var > 1e-12 * mean * mean ? (float)(1 / sqrt(var)) : 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t p = (start + i) % pages;
        if (e->boxed[p]) e->match[p] = (e->match[p] - (float)mean) * unit;
    }
}

/* The summary of the open page, and the queries. q: one token's sample of tracked layer j. */
void track_box(nabi_cuda *e, size_t j, size_t p, const float *q) {
    const dims &d = e->d;
    const size_t share = d.heads / d.kv_heads;
    float *lo = &e->key_lo[j * d.kv], *hi = &e->key_hi[j * d.kv], *asked = &e->asked[j * d.kv];
    const float *key = q + d.att;
    if (p % PAGE == 0) {
        memcpy(lo, key, d.kv * sizeof(float)), memcpy(hi, key, d.kv * sizeof(float));
        e->box_page = p / PAGE;
    }
    for (size_t i = 0; i < d.kv; ++i) {
        lo[i] = std::min(lo[i], key[i]);
        hi[i] = std::max(hi[i], key[i]);
        asked[i] *= 0.5f; /* so a query still counts when the sweep takes more than one step */
    }
    for (size_t i = 0; i < d.att; ++i) asked[i / DIM / share * DIM + i % DIM] += q[i];
    if (p % PAGE != PAGE - 1 || e->box_page != p / PAGE) return; /* a vault can restore half a page */
    for (size_t h = 0; h < d.kv_heads; ++h)
        nabi_box_pack(lo + h * DIM, hi + h * DIM, &e->boxes[p / PAGE * e->box_count + j * d.kv_heads + h]);
    e->boxed[p / PAGE] = 1;
}

/* Mass, sketches and the query of the step that just finished. */
void read_pages(nabi_cuda *e, size_t k) {
    const dims &d = e->d;
    for (nabi_kv_page &p : e->info) p.mass = 0;
    for (size_t v = 0; v < e->visible.size(); v++) e->info[e->visible[v]].mass = e->result[v];
    const size_t share = d.heads / d.kv_heads;
    e->query = 0;
    if (e->track == 2) {
        e->boxes.resize(e->info.size() * e->box_count);
        e->boxed.resize(e->info.size());
        e->match.resize(e->info.size());
    }
    for (size_t j = 0; j < e->key_sum.size(); ++j) {
        auto &sum = e->key_sum[j];
        // Disjoint bits from the three layers retain independent Hamming votes.
        const uint64_t mask = e->key_sum.size() == 1 ? UINT64_MAX : 0x9249249249249249ull << j;
        for (size_t t = 0; t < k; ++t) {
            const float *q = e->result + e->mem.kv_frames + (j * k + t) * (d.att + d.kv);
            const size_t p = e->pos - k + t;
            if (e->track == 2) track_box(e, j, p, q);
            if (p % PAGE == 0) std::fill(sum.begin(), sum.end(), 0.0f);
            for (size_t i = 0; i < d.kv; ++i) sum[i] += q[d.att + i];
            if (p % PAGE == PAGE - 1) e->info[p / PAGE].sketch |= simhash(sum) & mask;
            if (t + 1 < k) continue;
            std::fill(e->query_sum.begin(), e->query_sum.end(), 0.0f);
            for (size_t i = 0; i < d.att; ++i) e->query_sum[i / DIM / share * DIM + i % DIM] += q[i];
            e->query |= simhash(e->query_sum) & mask;
        }
    }
}

/* Opens the page of position e->pos + t if it is the first there, and writes the token's part of a step:
 * entry t % KMAX of info, and its embedding row. */
void place_token(nabi_cuda *e, uint32_t t, uint32_t token, step_info *info, uint8_t *rows) {
    const size_t p = e->pos + t, j = t % KMAX, row = row_bytes(e->embed_dtype, e->d.hidden);
    if (p % PAGE == 0) open_page(e);
    info->frame[j] = (uint32_t)e->slot[p / PAGE].frame;
    info->slot[j] = (uint32_t)(p % PAGE);
    if (p % PAGE == PAGE - 1) e->info[p / PAGE].complete = 1;
    make_turn(e, p + e->rope_shift, info->cos[j], info->sin[j]);
    info->grow[j] = nabi_file_query_scale(nabi_file_info(e->file), p + e->rope_shift);
    const uint8_t *from = e->embed + token * row;
    if (e->embed_dtype == NABI_DTYPE_Q4_0) memcpy(rows + t * row, from, row);
    else decode_row(e->embed_dtype, from, e->d.hidden, (float *)rows + t * e->d.hidden);
}

size_t list_pages(nabi_cuda *e, uint8_t *step) { /* frames in position order */
    uint32_t *list = (uint32_t *)(step + sizeof(step_info));
    for (size_t v = 0; v < e->visible.size(); v++) {
        const uint32_t p = e->visible[v];
        list[v] = (p << 16) | (uint32_t)e->slot[p].frame;
    }
    return e->visible.size();
}

size_t sent_row(const nabi_cuda *e) {
    return e->embed_dtype == NABI_DTYPE_Q4_0 ? row_bytes(e->embed_dtype, e->d.hidden) : e->d.hidden * sizeof(float);
}

/* Everything after the checks. */
int run_step(nabi_cuda *e, const uint32_t *tokens, uint32_t k, float *logits, nabi_run_sampler *s, uint32_t *next) {
    char *err = e->err;
    const size_t len = sizeof e->err;
    const dims &d = e->d;
    const buffers &b = e->b;
    if (b.key_mean && e->pos < PRO && e->pos + k > PRO) {
        const uint32_t first = PRO - e->pos;
        if (run_step(e, tokens, first, logits, s, next)) return -1;
        return run_step(e, tokens + first, k - first, logits ? logits + first * d.vocab : nullptr,
                        s, next ? next + first : nullptr);
    }
    const size_t frames = e->mem.kv_frames;
    size_t seen = e->visible.size() * PAGE;
    if (e->pos % PAGE) seen -= PAGE - e->pos % PAGE;

    TRY(cudaSetDevice(e->device));
    const unsigned turn = e->turn++ % SLOTS;
    TRY(cudaEventSynchronize(e->sent[turn]));
    uint8_t *host = e->staging + turn * (e->staging_row + e->staging_wide);
    const size_t rows_at = e->staging_row - KMAX * d.hidden * sizeof(float);
    for (uint32_t t = 0; t < k; t++) place_token(e, t, tokens[t], (step_info *)host, host + rows_at);
    const size_t pages = list_pages(e, host);
    TRY(cudaMemcpyAsync(b.step, host, sizeof(step_info) + pages * 4, cudaMemcpyHostToDevice, e->stream));
    TRY(cudaMemcpyAsync(b.step + rows_at, host + rows_at, k * sent_row(e), cudaMemcpyHostToDevice, e->stream));
    TRY(cudaEventRecord(e->sent[turn], e->stream));

    const bool head = logits || next;
    switch (k) {
    case 1: launch_step<1>(e, seen, pages, head); break;
    case 2: launch_step<2>(e, seen, pages, head); break;
    case 3: launch_step<3>(e, seen, pages, head); break;
    case 4: launch_step<4>(e, seen, pages, head); break;
    }
    if (b.key_mean && e->pos + k == PRO) pro_encode(e, PRO);
    if (head) { /* also without `next`: the sampler is what looks for NaN and +infinity */
        const cudaStream_t stream = e->stream;
        const nabi_run_sampler greedy = {}, *c = next && s ? s : &greedy;
        const int blocks = (int)k;
        sample_kernel<<<blocks, SAMPLE_BLOCK, 0, stream>>>(b.logits, (int)d.vocab, c->temperature, c->top_p, c->top_k, c->seed, b.picked);
        TRY(cudaMemcpyAsync(e->picked, b.picked, k * sizeof(sampled), cudaMemcpyDeviceToHost, e->stream));
        if (c->temperature > 0) s->seed += k;
    }
    if (e->track)
        TRY(cudaMemcpyAsync(e->result, b.result, (frames + e->key_sum.size() * k * (d.att + d.kv)) * sizeof(float), cudaMemcpyDeviceToHost, e->stream));
    TRY(cudaGetLastError()); /* of any launch above */
#ifdef NABI_ENABLE_VAULT
    e->history.insert(e->history.end(), tokens, tokens + k);
#endif
    e->pos += k;
    if (logits) TRY(cudaMemcpyAsync(logits, b.logits, k * d.vocab * sizeof(float), cudaMemcpyDeviceToHost, e->stream));
    if (!head && !e->track) return 0;
    if (e->track == 2) match_pages(e);
    TRY(cudaStreamSynchronize(e->stream));
    if (e->track) read_pages(e, k);
    for (uint32_t t = 0; head && t < k; t++) {
        if (next) next[t] = e->picked[t].id;
        if (e->picked[t].bad) {
            set_error(err, len, "the model produced a NaN or infinite logit");
            return -1;
        }
    }
    return 0;
}

/* 16 or 32 tokens from the start of a page on, without output. */
int run_wide_step(nabi_cuda *e, const uint32_t *tokens, uint32_t k) {
    char *err = e->err;
    const size_t len = sizeof e->err, seen = e->visible.size() * PAGE;
    const buffers &b = e->b;
    TRY(cudaSetDevice(e->device));
    const unsigned turn = e->turn++ % SLOTS;
    TRY(cudaEventSynchronize(e->sent[turn]));
    uint8_t *host = e->staging + turn * (e->staging_row + e->staging_wide), *wide = host + e->staging_row;
    const size_t infos = WIDE / KMAX * sizeof(step_info);
    for (uint32_t t = 0; t < k; t++) place_token(e, t, tokens[t], (step_info *)wide + t / KMAX, wide + infos);
    const size_t pages = list_pages(e, host), list = sizeof(step_info);
    TRY(cudaMemcpyAsync(b.step + list, host + list, pages * 4, cudaMemcpyHostToDevice, e->stream));
    TRY(cudaMemcpyAsync(b.wide, wide, infos + k * sent_row(e), cudaMemcpyHostToDevice, e->stream));
    TRY(cudaEventRecord(e->sent[turn], e->stream));
    if (k == WIDE) launch_wide_step<WIDE>(e, seen, pages);
    else launch_wide_step<CHUNK>(e, seen, pages);
    if (b.key_mean && e->pos + k == PRO) pro_encode(e, PRO);
    TRY(cudaGetLastError());
#ifdef NABI_ENABLE_VAULT
    e->history.insert(e->history.end(), tokens, tokens + k);
#endif
    e->pos += k;
    return 0;
}

/* The next pass of a prefill with `left` tokens to go. Wide attention cannot mask earlier documents. */
uint32_t prefill_width(const nabi_cuda *e, uint32_t left) {
    if (e->b.key_mean && e->pos < PRO) left = std::min<uint32_t>(left, PRO - e->pos);
    const uint32_t to_page = PAGE - e->pos % PAGE;
    if (e->b.wide && e->prefill_k > KMAX && !e->segment) {
        if (to_page == PAGE && left >= CHUNK) return e->prefill_k == WIDE && left >= WIDE ? WIDE : CHUNK;
        return std::min(left, std::min<uint32_t>(KMAX, to_page));
    }
    return std::min<uint32_t>(left, KMAX);
}

} /* namespace */

extern "C" {

int nabi_cuda_plan(const nabi_run_shape *s, uint64_t budget, uint64_t overlay_bytes, int track, nabi_cuda_vram *out) {
    return nabi_cuda_plan_panels(s, NABI_DTYPE_PANELS, budget, overlay_bytes, track, out);
}

int nabi_cuda_plan_panels(const nabi_run_shape *s, uint32_t panels, uint64_t budget, uint64_t overlay_bytes, int track,
                          nabi_cuda_vram *out) {
    dims d;
    nabi_cuda_vram m = {};
    if (!panel_bytes(panels) || make_dims(s, &d)) return -1;
    if (!budget) budget = default_budget(panels, d);
    /* Every array starts on a 256-byte boundary, hence the padded sizes. */
    if (d.experts && panels == NABI_DTYPE_PANELS) return -1;
    size_t shapes[N_PROJ][2] = {{d.att, d.hidden}, {d.kv, d.hidden}, {d.kv, d.hidden}, {d.hidden, d.att},
                                {d.inter, d.hidden}, {d.inter, d.hidden}, {d.hidden, d.inter}};
    if (d.experts) { /* two banks */
        shapes[GATE][0] = 2 * d.experts * d.expert_inter, shapes[UP][0] = 0;
        shapes[DOWN][0] = d.experts * d.hidden, shapes[DOWN][1] = d.expert_inter;
    }
    m.routers = d.layers * pad256((uint64_t)d.experts * d.hidden * 2);
    for (const auto &p : shapes) m.panels += d.layers * pad256((uint64_t)p[0] * p[1] / NABI_WEIGHTS * panel_bytes(panels));
    m.norms = d.layers * (2 * pad256(d.hidden * 4) + (s->no_qk_norm ? 0 : 2 * pad256(DIM * 4))) + pad256(d.hidden * 4);
    m.head = pad256((uint64_t)d.vocab * d.hidden) + pad256((uint64_t)d.vocab * (d.hidden / 32) * 2);
    m.overlay = overlay_bytes;
    /* A multiple of 256: a key and a value block have 8192 bytes, 4352 with Q8_0 or 2304 with Q4_0. */
    const int quant = s->kv_dtype == NABI_DTYPE_Q4_0 ? NABI_CUDA_KV_Q4 : s->kv_dtype == NABI_DTYPE_Q8_0 ? NABI_CUDA_KV_Q8 : NABI_CUDA_KV_F16;
    m.kv_page = (uint64_t)d.layers * 2 * d.kv_heads * kv_block(quant);
    m.budget = budget;
    m.embed_host = s->head_dtype ? row_bytes(s->embed_dtype, d.hidden) * d.vocab : 0;

    /* make_dims() bounds every product here; only the overlay and the budget can be any number. */
    const uint64_t weights = sat_add(sat_add(sat_add(sat_add(m.panels, m.routers), m.norms), m.head), m.overlay);
    uint64_t want = NABI_KV_MAX_PAGES;
    const uint64_t limit = s->max_positions ? s->max_positions : want * PAGE;
    if (s->max_seq > want * PAGE || s->max_seq > limit) return -1;
    want = std::min<uint64_t>(want, ((s->max_seq ? s->max_seq : limit) + PAGE - 1) / PAGE);
    if (s->kv_budget_bytes) want = std::min<uint64_t>(want, s->kv_budget_bytes / m.kv_page);
    if (weights >= budget) return -1;
    const uint64_t room = budget - weights; /* compared by subtraction from here on: nothing can wrap */
    want = std::min<uint64_t>(want, room / m.kv_page);
    /* The scratch space grows with the number of frames, by far less than a page each. */
    for (; want; want--) {
        arena a;
        buffers b;
        place(a, d, want, track, overlay_bytes != 0, panels != NABI_DTYPE_PANELS, &b);
        m.scratch = a.used;
        if (m.scratch <= room && want * m.kv_page <= room - m.scratch) break;
    }
    if (!want) return -1;
    m.kv_frames = want;
    m.kv_tokens = want * PAGE;
    m.kv = want * m.kv_page;
    m.total = weights + m.scratch + m.kv;
    *out = m;
    return 0;
}

nabi_cuda *nabi_cuda_create(const nabi_cuda_options *o, char *err, size_t len) {
    nabi_cuda *e = new (std::nothrow) nabi_cuda;
    if (!e) {
        set_error(err, len, "out of memory");
        return nullptr;
    }
    if (open_engine(e, o, err, len)) {
        nabi_cuda_destroy(e);
        return nullptr;
    }
    return e;
}

void nabi_cuda_destroy(nabi_cuda *e) {
    if (!e) return;
    if (e->stream) {
        cudaSetDevice(e->device);
        cudaStreamSynchronize(e->stream);
    }
    for (cudaEvent_t ev : e->sent)
        if (ev) cudaEventDestroy(ev);
    for (uint8_t *p : e->slabs) cudaFreeHost(p);
    if (e->staging) cudaFreeHost(e->staging);
    if (e->result) cudaFreeHost(e->result);
    if (e->picked) cudaFreeHost(e->picked);
    if (e->vram) cudaFree(e->vram);
    if (e->stream) cudaStreamDestroy(e->stream);
    nabi_file_close(e->file);
    delete e;
}

void nabi_cuda_reset(nabi_cuda *e) {
    e->independent = false;
    e->rope_shift = e->segment = e->prefix_floor = 0;
    e->pos = e->host_used = 0; /* the slabs stay for the next text */
#ifdef NABI_ENABLE_VAULT
    e->history.clear();
    for (auto &ks : e->key_sum) std::fill(ks.begin(), ks.end(), 0.0f);
#endif
    e->stats = {};
    e->bonus.clear();
    e->postings.clear();
    e->boxes.clear();
    e->boxed.clear();
    e->match.clear();
    e->score.clear();
    e->used.clear();
    std::fill(e->asked.begin(), e->asked.end(), 0.0f);
    e->sweep = e->clock = 0;
    e->box_page = SIZE_MAX;
    e->slot.clear();
    e->info.clear();
    e->visible.clear();
    e->free_frames.resize(e->mem.kv_frames);
    for (size_t i = 0; i < e->free_frames.size(); i++) e->free_frames[i] = (int32_t)(e->free_frames.size() - 1 - i);
    e->query = 0;
    e->failed = false;
    e->err[0] = 0;
}

const char *nabi_cuda_error(const nabi_cuda *e) { return e->err; }
const nabi_file_header *nabi_cuda_info(const nabi_cuda *e) { return nabi_file_info(e->file); }
uint32_t nabi_cuda_pro_kv_window(const nabi_cuda *e) { return e->b.key_mean ? PRO : 0; }

int nabi_cuda_sync(nabi_cuda *e) {
    if (e->failed) return NABI_RUN_ERROR;
    cudaError_t rc = cudaSetDevice(e->device);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(e->stream);
    if (rc == cudaSuccess) return NABI_RUN_OK;
    set_error(e->err, sizeof e->err, "CUDA sync: %s", cudaGetErrorString(rc));
    return fail(e);
}

void nabi_cuda_tiered_stats(const nabi_cuda *e, nabi_run_stats *out) {
    *out = e->stats;
    out->pages = e->slot.size();
    out->resident = e->visible.size();
    out->host_bytes = e->slabs.size() * HOST_SLAB_PAGES * e->mem.kv_page;
}

/* Automatic tiering that can run out of frames. */
static bool pages_itself(const nabi_cuda *e) { return e->track == 2 && e->max_seq > e->mem.kv_tokens; }

static int retrieve(nabi_cuda *e, const uint32_t *tokens, size_t k) {
    // Rare shared tokens supplement noisy mean keys. Bound each posting list
    // and decay hits so transient matches cannot pin a page indefinitely.
    e->bonus.resize(e->info.size());
    for (float &b : e->bonus) b *= 0.94f;
    for (size_t t = 0; t < k; ++t) {
        auto &ids = e->postings[tokens[t]];
        if (ids.size() > 8) continue;
        const size_t page = (e->pos - k + t) / PAGE;
        for (size_t id : ids) {
            if (id + 1 >= page) continue;
            e->bonus[id] = std::min(64.f, e->bonus[id] + 32.f / ids.size());
            e->bonus[id + 1] = std::max(e->bonus[id + 1], 20.f / ids.size());
        }
        if (ids.empty() || ids.back() != page) ids.push_back((uint16_t)page);
    }
    nabi_kv_view v;
    nabi_kv_plan plan = {};
    ++e->stats.hook_calls;
    if (nabi_cuda_kv_view(e, &v)) return -1;
    e->score.resize(v.pages);
    e->used.resize(v.pages);
    for (size_t i = 0; i < v.pages; ++i) {
        /* Both in standard deviations: 64 random bits match 32 times, give or take 4. A page restored from a
         * vault has only its sketch. */
        const float match = e->boxed[i] ? e->match[i] : (32 - __builtin_popcountll(v.page[i].sketch ^ v.query)) / 4.0f;
        e->score[i] = match + e->bonus[i] / 4 + (v.page[i].resident ? 0.25f : 0); /* no swaps on near ties */
    }
    if (nabi_window_plan(&v, &e->window, e->score.data(), e->used.data(), ++e->clock, e->top.data(), &plan)) {
        set_error(e->err, sizeof e->err, "tiered KV planning failed");
        return -1;
    }
    if (plan.evicted && nabi_cuda_evict_pages(e, plan.evict, plan.evicted)) return -1;
    if (plan.prefetched && nabi_cuda_prefetch_pages(e, plan.prefetch, plan.prefetched)) return -1;
    e->stats.evicted += plan.evicted;
    e->stats.prefetched += plan.prefetched;
    return 0;
}

int nabi_cuda_step(nabi_cuda *e, const uint32_t *tokens, uint32_t k, float *logits, nabi_run_sampler *s, uint32_t *next) {
    if (e->failed) return NABI_RUN_ERROR;
    if (!k || k > KMAX) {
        set_error(e->err, sizeof e->err, "k = %u is not in 1..%d", k, (int)KMAX);
        return NABI_RUN_ERROR; /* nothing was changed */
    }
    for (uint32_t t = 0; t < k; t++)
        if (tokens[t] >= e->d.vocab) {
            set_error(e->err, sizeof e->err, "token %u is outside the vocabulary", tokens[t]);
            return NABI_RUN_ERROR;
        }
    if (next && s && (!std::isfinite(s->temperature) || std::isnan(s->top_p))) {
        set_error(e->err, sizeof e->err, "the sampler is invalid");
        return NABI_RUN_ERROR;
    }
    const size_t pages = (e->pos + k + PAGE - 1) / PAGE;
    if (e->pos + k + e->rope_shift > e->rope_limit || e->pos + k > e->max_seq ||
        pages > NABI_KV_MAX_PAGES || pages - e->slot.size() > e->free_frames.size())
        return NABI_RUN_KV_FULL;
    if (run_step(e, tokens, k, logits, s, next)) return fail(e);
    if (pages_itself(e) && retrieve(e, tokens, k)) return fail(e);
    return NABI_RUN_OK;
}

int nabi_cuda_prefill(nabi_cuda *e, const uint32_t *tokens, uint32_t n) {
    if (e->failed) return NABI_RUN_ERROR;
    for (uint32_t t = 0; t < n; t++)
        if (tokens[t] >= e->d.vocab) {
            set_error(e->err, sizeof e->err, "token %u is outside the vocabulary", tokens[t]);
            return NABI_RUN_ERROR;
        }
    const size_t pages = (e->pos + n + PAGE - 1) / PAGE;
    if (e->pos + n + e->rope_shift > e->rope_limit || e->pos + n > e->max_seq || pages > NABI_KV_MAX_PAGES ||
        (pages_itself(e) ? e->free_frames.empty() : pages - e->slot.size() > e->free_frames.size()))
        return NABI_RUN_KV_FULL;
    const bool paging = pages_itself(e);
    for (uint32_t at = 0, k; at < n; at += k) {
        k = prefill_width(e, n - at);
        if (paging) {
            if (run_step(e, tokens + at, k, nullptr, nullptr, nullptr) || retrieve(e, tokens + at, k)) return fail(e);
            continue;
        }
        if (k > KMAX ? run_wide_step(e, tokens + at, k) : run_step(e, tokens + at, k, nullptr, nullptr, nullptr)) return fail(e);
    }
    return NABI_RUN_OK;
}

int nabi_cuda_rewind(nabi_cuda *e, uint64_t pos) {
    if (e->failed) return NABI_RUN_ERROR;
    if (pos < e->prefix_floor) {
        set_error(e->err, sizeof e->err, "cannot rewind across an independent document boundary");
        return NABI_RUN_ERROR;
    }
    if (pos == e->pos) return NABI_RUN_OK;
    const size_t pages = (size_t)std::min<uint64_t>(pos, e->pos) / PAGE + (pos % PAGE != 0), part = pos % PAGE;
    /* Page mass and sketches are sums over the text and cannot be unwound. */
    if (pos > e->pos || e->track || (part && !e->info[pages - 1].resident)) {
        set_error(e->err, sizeof e->err, "cannot go from position %zu to %llu%s", e->pos, (unsigned long long)pos,
                  pos > e->pos ? "" : e->track ? " with tracked pages" : ": its page was evicted");
        return NABI_RUN_ERROR;
    }
    if (e->b.key_mean && e->pos >= PRO && pos && pos < PRO) {
        char *err = e->err;
        size_t len = sizeof e->err;
        TRY(cudaSetDevice(e->device));
        pro_encode(e, (int)pos);
        TRY(cudaGetLastError());
    }
    /* Causal attention ignores the rows after pos until they are overwritten. */
    e->pos = (size_t)pos;
#ifdef NABI_ENABLE_VAULT
    e->history.resize(e->pos);
#endif
    for (; e->slot.size() > pages; e->slot.pop_back(), e->info.pop_back())
        if (e->slot.back().frame >= 0) e->free_frames.push_back(e->slot.back().frame);
    if (part) { /* it will change, so a copy in host RAM is no longer one */
        e->info.back().complete = e->info.back().in_host = 0;
        e->slot.back().host = nullptr;
    }
    list_visible(e);
    return NABI_RUN_OK;
}

int nabi_cuda_verify_sampled(nabi_cuda *e, const uint32_t *tokens, uint32_t k, nabi_run_sampler *s, const uint32_t *stops,
                             uint32_t n_stops, uint32_t *next, uint32_t *written, uint32_t *k_used) {
    *written = *k_used = 0;
    if (e->track && k <= KMAX && k) k = 1; /* see nabi_cuda_rewind() */
    int rc;
    while ((rc = nabi_cuda_step(e, tokens, k, nullptr, s, next)) == NABI_RUN_KV_FULL && k > 1) --k;
    if (rc != NABI_RUN_OK) return rc;
    *k_used = k;
    uint32_t keep = 1;
    while (keep < k && next[keep - 1] == tokens[keep] && std::find(stops, stops + n_stops, next[keep - 1]) == stops + n_stops) ++keep;
    *written = keep;
    if (keep == k) return NABI_RUN_OK;
    /* Position t of a pass draws with seed + t, as t passes of one token would. */
    if (s && s->temperature > 0) s->seed -= k - keep;
    return nabi_cuda_rewind(e, e->pos - (k - keep));
}

int nabi_cuda_verify(nabi_cuda *e, const uint32_t *tokens, uint32_t k, uint32_t stop,
                     uint32_t *next, uint32_t *written, uint32_t *k_used) {
    return nabi_cuda_verify_sampled(e, tokens, k, nullptr, &stop, 1, next, written, k_used);
}

int nabi_cuda_kv_view(nabi_cuda *e, nabi_kv_view *v) {
    if (e->failed) return NABI_RUN_ERROR;
    v->pages = (uint32_t)e->slot.size();
    v->resident = (uint32_t)e->visible.size();
    v->frames = (uint32_t)e->mem.kv_frames;
    v->host_tier = (uint32_t)e->host_tier;
    v->pos = e->pos;
    v->query = e->query;
    v->page = e->info.data();
    return NABI_RUN_OK;
}

/* A list is valid if every page is in range, listed once and in the wanted state. */
static int check_pages(nabi_cuda *e, const uint16_t *pages, uint32_t n, bool evict) {
    std::vector<bool> twice(e->slot.size());
    for (uint32_t i = 0; i < n; i++) {
        const size_t p = pages[i];
        const bool ok = p < e->slot.size() && !twice[p] &&
                        (evict ? e->info[p].resident && e->info[p].complete : !e->info[p].resident && e->info[p].in_host);
        if (!ok) {
            set_error(e->err, sizeof e->err, "page %u cannot be %s", pages[i], evict ? "evicted" : "prefetched");
            return -1;
        }
        twice[p] = true;
    }
    if (evict || n <= e->free_frames.size()) return 0;
    set_error(e->err, sizeof e->err, "%u pages do not fit in %zu free frames", n, e->free_frames.size());
    return -1;
}

static int allocate_host_page(nabi_cuda *e, page_slot &s) {
    char *err = e->err;
    size_t len = sizeof e->err, bytes = e->mem.kv_page;
    if (e->host_used == e->slabs.size() * HOST_SLAB_PAGES) {
        uint8_t *slab;
        TRY(cudaMallocHost((void **)&slab, HOST_SLAB_PAGES * bytes));
        e->slabs.push_back(slab);
    }
    s.host = e->slabs[e->host_used / HOST_SLAB_PAGES] + e->host_used % HOST_SLAB_PAGES * bytes;
    e->host_used++;
    return 0;
}

#ifdef NABI_ENABLE_VAULT
/* Hash the actual open mappings once, including any weight overlay. */
static int vault_identity(nabi_cuda *e) {
    nabi_vault_shape &s = e->identity;
    if (s.layers) return 0;
    const nabi_file_header *h = nabi_file_info(e->file);
    if (!SHA256((const unsigned char *)h, h->file_bytes, s.model) ||
        (e->overlay.size && !SHA256((const unsigned char *)e->overlay.map, e->overlay.size, s.overlay))) {
        set_error(e->err, sizeof e->err, "model SHA-256 failed");
        return -1;
    }
    s.layers = h->n_layers;
    s.hidden = h->hidden;
    s.heads = h->heads;
    s.kv_heads = h->kv_heads;
    s.dim = h->head_dim;
    s.vocab = h->vocab;
    s.kv_quant = e->kv_quant | (e->b.key_mean ? NABI_VAULT_PRO : 0);
    s.page_tokens = PAGE;
    s.page_bytes = e->mem.kv_page;
    s.mode = e->track | (e->host_tier << 1);
    if (e->stretched) s.mode |= (uint32_t)e->max_seq << 2; /* YaRN turns and scales the stored keys by max_seq */
    s.sketch_layer = e->sketch_layer;
    return 0;
}

static int vault_read(void *ctx, uint32_t i, void *dst) {
    nabi_cuda *e = (nabi_cuda *)ctx;
    const page_slot &s = e->slot[i];
    size_t bytes = e->mem.kv_page;
    if (s.host) memcpy(dst, s.host, bytes);
    else if (cudaMemcpyAsync(dst, (uint8_t *)e->kv + s.frame * bytes, bytes, cudaMemcpyDeviceToHost, e->stream)
             || cudaStreamSynchronize(e->stream)) return -1;
    /* Never export stale rows from an earlier request or a rejected draft. */
    if (!e->info[i].complete) {
        const size_t n = e->pos % PAGE, block = kv_block(e->kv_quant);
        const size_t row = e->kv_quant == NABI_CUDA_KV_Q4 ? DIM / 2 : e->kv_quant ? DIM : DIM * 2; /* codes */
        for (size_t j = 0; j < bytes; j += block) {
            uint8_t *p = (uint8_t *)dst + j;
            memset(p + n * row, 0, (PAGE - n) * row);
            if (e->kv_quant) memset(p + PAGE * row + n * KV_GROUPS * 2, 0, (PAGE - n) * KV_GROUPS * 2);
        }
    }
    return 0;
}

int nabi_cuda_vault_page(nabi_cuda *e, uint32_t page, void *dst, size_t bytes) {
    if (e->failed) return -1;
    if (!dst || page >= e->slot.size() || !(e->info[page].resident || e->info[page].in_host) || bytes != e->mem.kv_page) {
        set_error(e->err, sizeof e->err, "KV vault: no page %u of %zu bytes", page, bytes);
        return -1;
    }
    char *err = e->err;
    const size_t len = sizeof e->err;
    TRY(cudaSetDevice(e->device));
    TRY(cudaStreamSynchronize(e->stream));
    if (!vault_read(e, page, dst)) return 0;
    set_error(err, len, "KV vault: page transfer failed");
    return -1;
}

/* Independent fresh prefill reference. Restrict attention to the new segment
 * until the caller opens attention to the entire prefix for the query. */
int nabi_cuda_vault_segment(nabi_cuda *e, int begin, uint64_t offset) {
    if (e->b.key_mean) {
        set_error(e->err, sizeof e->err, "PRO-KV requires a single causal prefix");
        return -1;
    }
    if (e->track || e->failed || (begin && (offset < e->pos + e->rope_shift || offset >= e->rope_limit))) {
        set_error(e->err, sizeof e->err, "invalid independent segment offset or mode");
        return -1;
    }
    e->prefix_floor = e->pos;
    e->segment = begin ? e->pos : 0;
    if (begin) e->rope_shift = offset - e->pos;
    e->independent = true;
    return 0;
}

struct mapped_doc {
    nabi_vault_view view = {};
    size_t start = 0, offset = 0;
    ~mapped_doc() { nabi_vault_unmap(&view); }
};

int nabi_cuda_vault_mount(nabi_cuda *e, const char *const *paths, const uint64_t *offsets,
                          size_t count, uint64_t *mounted, uint64_t *room) {
    char *err = e->err;
    size_t len = sizeof e->err;
    if (e->b.key_mean) {
        set_error(err, len, "PRO-KV documents cannot be mounted");
        return -1;
    }
    if (!paths || !mounted || !count || count > e->max_seq || e->track || e->host_tier) {
        set_error(err, len, "mount requires indexed documents and untracked resident KV");
        return -1;
    }
    if (vault_identity(e)) return -1;
    TRY(cudaSetDevice(e->device));
    cudaStream_t stream = e->stream;
    TRY(cudaStreamSynchronize(stream));
    try {
        nabi_vault_shape shape = e->identity;
        shape.mode = 1; // indexer tracks pre-RoPE sketches
        std::vector<mapped_doc> docs(count);
        size_t total = 0, end = 0;
        for (size_t i = 0; i < count; ++i) {
            mapped_doc &d = docs[i];
            if (!paths[i] || nabi_vault_map(paths[i], &shape, e->max_seq - total, e->mem.kv_frames,
                                             &d.view, err, len)) return -1;
            d.start = total;
            d.offset = offsets ? offsets[i] : end;
            size_t n = d.view.header->pos;
            if (!n || d.offset < end || d.offset >= e->rope_limit || n > e->rope_limit - d.offset ||
                total + n > e->mem.kv_tokens) {
                set_error(err, len, "empty, overlapping or out-of-range document");
                return -1;
            }
            end = d.offset + n;
            total += n;
        }
        size_t pages = (total + PAGE - 1) / PAGE;
        std::vector<uint8_t> packed(pages * e->mem.kv_page);
        for (auto &d : docs)
            if (nabi_vault_pack(&d.view, d.start, packed.data(), packed.size(), err, len)) return -1;

        e->slot.reserve(pages);
        e->visible.reserve(pages);
        e->info.reserve(pages);
        e->history.reserve(total);
        nabi_cuda_reset(e);
        e->failed = true;
        for (size_t i = 0; i < pages; ++i) {
            open_page(e);
            e->info.back().complete = i < total / PAGE;
        }
        TRY(cudaMemcpyAsync(e->kv, packed.data(), packed.size(), cudaMemcpyHostToDevice, stream));
        for (auto &d : docs) {
            size_t n = d.view.header->pos;
            e->history.insert(e->history.end(), d.view.tokens, d.view.tokens + n);
            if (!d.offset) continue;
            rotation r; /* no mscale: a mount is never stretched, and stored keys would have it already */
            for (int i = 0; i < DIM / 2; ++i) {
                float angle = (float)d.offset * e->inv_freq[i];
                r.c[i] = cosf(angle);
                r.s[i] = sinf(angle);
            }
            const int blocks = (int)(n * shape.layers * shape.kv_heads), threads = DIM / 2;
            const int layers = (int)shape.layers, heads = (int)shape.kv_heads;
            uint8_t *kv = (uint8_t *)e->kv;
            if (e->kv_quant == NABI_CUDA_KV_Q4) rotate_document<NABI_CUDA_KV_Q4><<<blocks, threads, 0, stream>>>(kv, d.start, layers, heads, r);
            else if (e->kv_quant) rotate_document<NABI_CUDA_KV_Q8><<<blocks, threads, 0, stream>>>(kv, d.start, layers, heads, r);
            else rotate_document<NABI_CUDA_KV_F16><<<blocks, threads, 0, stream>>>(kv, d.start, layers, heads, r);
        }
        TRY(cudaStreamSynchronize(stream));
        TRY(cudaGetLastError());
        e->failed = false;
        e->independent = true;
        e->rope_shift = end - total;
        *mounted = e->prefix_floor = e->pos = total;
        if (room) *room = std::min<size_t>(std::min<size_t>(e->max_seq, e->mem.kv_tokens) - total,
                                           e->rope_limit - end);
        return 0;
    } catch (const std::bad_alloc &) {
        set_error(err, len, "KV vault: out of memory");
        return -1;
    }
}

int nabi_cuda_vault_save(nabi_cuda *e, const char *path) {
    char *err = e->err;
    size_t len = sizeof e->err;
    if (e->independent) {
        set_error(err, len, "independent documents cannot be saved as a causal prefix");
        return -1;
    }
    if (e->history.size() != e->pos) { /* never write what lies beyond it */
        set_error(err, len, "KV vault: the token history does not cover the cache");
        return -1;
    }
    if (e->failed || !path || vault_identity(e)) return -1;
    TRY(cudaSetDevice(e->device));
    std::vector<float> mean;
    std::vector<uint16_t> calib;
    if (e->b.key_mean) {
        const size_t stride = e->d.layers * e->d.kv, rows = std::min<size_t>(e->pos, PRO);
        try {
            mean.resize(stride); /* all zero until the fit, including after reset */
            calib.resize(std::max<size_t>(1, rows * stride));
        } catch (const std::bad_alloc &) {
            set_error(err, len, "KV vault: out of memory");
            return -1;
        }
        if (rows == PRO)
            TRY(cudaMemcpyAsync(mean.data(), e->b.key_mean, stride * sizeof(float), cudaMemcpyDeviceToHost, e->stream));
        if (rows)
            TRY(cudaMemcpyAsync(calib.data(), e->b.calib, rows * stride * sizeof(uint16_t), cudaMemcpyDeviceToHost, e->stream));
    }
    TRY(cudaStreamSynchronize(e->stream));
    nabi_vault_header h = {};
    // Persist the tail sketch for document search. Live partial pages retain
    // their zero sketch until complete, as required by nabi_cuda_kv_view.
    const bool tail = e->track && e->pos % PAGE;
    if (tail && !e->key_sum.empty()) e->info.back().sketch = simhash(e->key_sum[0]);
    h.shape = e->identity;
    h.pos = e->pos;
    h.query = e->query;
    h.pages = (uint32_t)e->info.size();
    nabi_vault_view v = {};
    v.header = &h;
    v.table = e->info.data();
    v.key_sum = e->key_sum.empty() ? nullptr : e->key_sum[0].data();
    v.tokens = e->history.data();
    v.key_mean = mean.data();
    v.calib = calib.data();
    int rc = nabi_vault_save(path, &v, vault_read, e, err, len);
    if (tail) e->info.back().sketch = 0;
    return rc;
}

static int vault_restore(nabi_cuda *e, const nabi_vault_view &v) {
    char *err = e->err;
    size_t len = sizeof e->err, bytes = e->mem.kv_page;
    const uint8_t *src = v.payload;
    nabi_cuda_reset(e);
    if (v.mean) {
        const size_t stride = e->d.layers * e->d.kv;
        TRY(cudaMemcpyAsync(e->b.key_mean, v.key_mean, stride * sizeof(float), cudaMemcpyHostToDevice, e->stream));
        if (v.mean->rows)
            TRY(cudaMemcpyAsync(e->b.calib, v.calib, v.mean->rows * stride * sizeof(uint16_t), cudaMemcpyHostToDevice, e->stream));
    }
    e->pos = v.header->pos;
    e->query = v.header->query;
    e->history.assign(v.tokens, v.tokens + e->pos);
    e->info.assign(v.table, v.table + v.header->pages);
    if (e->track && e->pos % PAGE) e->info.back().sketch = 0;
    if (!e->key_sum.empty() && v.key_sum) memcpy(e->key_sum[0].data(), v.key_sum, e->key_sum[0].size() * sizeof(float));
    for (const nabi_kv_page &p : e->info) {
        page_slot s = {-1, nullptr};
        if (p.in_host) {
            if (allocate_host_page(e, s)) return -1;
            memcpy(s.host, src, bytes);
        }
        if (p.resident) {
            s.frame = e->free_frames.back();
            e->free_frames.pop_back();
            TRY(cudaMemcpyAsync((uint8_t *)e->kv + s.frame * bytes, src, bytes, cudaMemcpyHostToDevice, e->stream));
        }
        if (p.resident || p.in_host) src += bytes;
        e->slot.push_back(s);
    }
    list_visible(e);
    return 0;
}

int nabi_cuda_vault_load(nabi_cuda *e, const char *path, const uint32_t *prompt, size_t n, uint64_t *restored) {
    char *err = e->err;
    size_t len = sizeof e->err;
    if (!path || !restored || vault_identity(e)) return -1;
    TRY(cudaSetDevice(e->device));
    TRY(cudaStreamSynchronize(e->stream));
    nabi_vault_view v;
    if (nabi_vault_map(path, &e->identity, e->max_seq, e->mem.kv_frames, &v, err, len)) return -1;
    if (prompt && (v.header->pos > n || memcmp(prompt, v.tokens, v.header->pos * 4))) {
        nabi_vault_unmap(&v);
        set_error(err, len, "KV vault: prompt prefix mismatch");
        return -1;
    }
    int rc = -1;
    try {
        rc = vault_restore(e, v);
    } catch (const std::bad_alloc &) {
        set_error(err, len, "KV vault: out of memory");
    }
    cudaError_t sync = cudaStreamSynchronize(e->stream);
    nabi_vault_unmap(&v);
    if (sync != cudaSuccess) set_error(err, len, "%s", cudaGetErrorString(sync));
    if (rc || sync != cudaSuccess) return fail(e);
    *restored = e->pos;
    return 0;
}
#endif

static int move_pages(nabi_cuda *e, const uint16_t *pages, uint32_t n, bool evict) {
    char *err = e->err;
    const size_t len = sizeof e->err, bytes = e->mem.kv_page;
    TRY(cudaSetDevice(e->device));
    for (uint32_t i = 0; i < n; i++) {
        page_slot &s = e->slot[pages[i]];
        nabi_kv_page &p = e->info[pages[i]];
        if (evict) {
            if (e->host_tier && !s.host) { /* complete pages never change: copied once */
                if (allocate_host_page(e, s)) return -1;
                TRY(cudaMemcpyAsync(s.host, (uint8_t *)e->kv + s.frame * bytes, bytes, cudaMemcpyDeviceToHost, e->stream));
                p.in_host = 1;
            }
            e->free_frames.push_back(s.frame);
            s.frame = -1;
        } else {
            s.frame = e->free_frames.back();
            e->free_frames.pop_back();
            TRY(cudaMemcpyAsync((uint8_t *)e->kv + s.frame * bytes, s.host, bytes, cudaMemcpyHostToDevice, e->stream));
        }
        p.resident = !evict;
    }
    list_visible(e);
    return 0;
}

int nabi_cuda_evict_pages(nabi_cuda *e, const uint16_t *pages, uint32_t n) {
    if (e->failed || check_pages(e, pages, n, true)) return NABI_RUN_ERROR;
    return move_pages(e, pages, n, true) ? fail(e) : NABI_RUN_OK;
}

int nabi_cuda_prefetch_pages(nabi_cuda *e, const uint16_t *pages, uint32_t n) {
    if (e->failed || check_pages(e, pages, n, false)) return NABI_RUN_ERROR;
    return move_pages(e, pages, n, false) ? fail(e) : NABI_RUN_OK;
}

int nabi_cuda_vram_stats(nabi_cuda *e, nabi_cuda_vram *out) {
    char *err = e->err;
    const size_t len = sizeof e->err;
    size_t free_bytes, total;
    TRY(cudaSetDevice(e->device));
    TRY(cudaMemGetInfo(&free_bytes, &total));
    *out = e->mem;
    out->host_pages = e->slabs.size() * HOST_SLAB_PAGES * e->mem.kv_page;
    out->device_free = free_bytes;
    out->device_total = total;
    return 0;
}

} /* extern "C" */

/* ---- weight backend of nabi_run.c ------------------------------------------------------ */

namespace {

struct backend {
    cudaStream_t stream = nullptr;
    uint8_t *vram = nullptr, *pinned = nullptr;
    act *acts;
    float *y;
    std::unordered_map<const void *, const nabi_panel *> panels; /* mapped file -> device */
    size_t groups = 0, rows = 0; /* capacity */
};

void backend_close(void *ctx) {
    backend *b = (backend *)ctx;
    if (b->stream) cudaStreamSynchronize(b->stream);
    if (b->vram) cudaFree(b->vram);
    if (b->pinned) cudaFreeHost(b->pinned);
    if (b->stream) cudaStreamDestroy(b->stream);
    delete b;
}

int project(backend *b, const nabi_run_matrix *m, int n, const int8_t *codes, const float *ax, char *err, size_t len) {
    job j = {};
    act *in = (act *)b->pinned;
    for (int i = 0; i < n; i++) {
        const auto at = b->panels.find(m[i].panels);
        if (n > MATS || at == b->panels.end() || m[i].groups != m[0].groups || m[i].groups > b->groups) return -1;
        j.m[i].panels = at->second;
        j.m[i].outs = (int32_t)m[i].outs;
        j.outs += j.m[i].outs;
    }
    if ((size_t)j.outs * NABI_ROWS > b->rows) return -1;
    j.mats = n;
    j.groups = (int32_t)m[0].groups;
    for (int g = 0; g < j.groups; g++) {
        act &a = in[g * KMAX];
        a.sum = 0;
        a.ax = ax[g];
        a.sq = 0;
        for (int c = 0; c < NABI_COLS; c++) {
            const int8_t q = codes[g * NABI_COLS + c];
            a.q[c / 32][c & 1][(c & 7) >> 1][c / 8 & 3] = q;
            a.sum += q;
        }
    }
    const cudaStream_t stream = b->stream;
    gemv_args g = {};
    g.y = b->y;
    float *y = (float *)(b->pinned + b->groups * KMAX * sizeof(act));
    TRY(cudaMemcpyAsync(b->acts, in, j.groups * KMAX * sizeof(act), cudaMemcpyHostToDevice, stream));
    launch_weights<1, OUT_PLAIN>(NABI_DTYPE_PANELS, j, g, b->acts, stream);
    TRY(cudaGetLastError());
    TRY(cudaMemcpyAsync(y, b->y, (size_t)j.outs * NABI_ROWS * sizeof(float), cudaMemcpyDeviceToHost, stream));
    TRY(cudaStreamSynchronize(stream));
    for (int i = 0; i < n; y += m[i++].outs * NABI_ROWS) memcpy(m[i].y, y, m[i].outs * NABI_ROWS * sizeof(float));
    return 0;
}

int backend_project(void *ctx, const nabi_run_matrix *m, int n, const int8_t *codes, const float *ax) {
    char err[256] = "";
    if (!project((backend *)ctx, m, n, codes, ax, err, sizeof err)) return 0;
    if (*err) fprintf(stderr, "libnabi_cuda: %s\n", err); /* the hook has no other way to say why */
    return -1;
}

int backend_start(backend *b, const nabi_file *f, char *err, size_t len) {
    const nabi_file_header *h = nabi_file_info(f);
    if (nabi_file_has_3bit(h)) {
        set_error(err, len, "the weight backend runs 2.125-bit panels only");
        return -1;
    }
    /* The table follows the header in the mapped file. */
    const nabi_file_tensor *toc = (const nabi_file_tensor *)((const uint8_t *)h + h->toc_offset);
    const size_t widest = std::max(std::max<size_t>(h->hidden, h->intermediate), (size_t)h->heads * h->head_dim);
    b->groups = widest / NABI_COLS;
    b->rows = MATS * widest;
    arena size;
    for (uint32_t i = 0; i < h->n_tensors; i++)
        if (toc[i].dtype == NABI_DTYPE_PANELS) size.take<uint8_t>(toc[i].bytes);
    size.take<act>(b->groups * KMAX);
    size.take<float>(b->rows);
    if (size.used > NABI_CUDA_DEFAULT_BUDGET) {
        set_error(err, len, "the panels need %llu bytes, more than the budget", (unsigned long long)size.used);
        return -1;
    }
    if (open_device(0, size.used, &b->stream, &b->vram, err, len)) return -1; /* CUDA_VISIBLE_DEVICES chooses */
    arena a;
    a.base = b->vram;
    uploader up;
    if (up.open(b->stream, err, len)) return -1;
    for (uint32_t i = 0; i < h->n_tensors; i++) {
        if (toc[i].dtype != NABI_DTYPE_PANELS) continue;
        uint8_t *to = a.take<uint8_t>(toc[i].bytes);
        const void *from = nabi_file_data(f, &toc[i]);
        if (up.copy(to, from, toc[i].bytes, err, len)) return -1;
        b->panels[from] = (const nabi_panel *)to;
    }
    b->acts = a.take<act>(b->groups * KMAX);
    b->y = a.take<float>(b->rows);
    TRY(cudaMallocHost((void **)&b->pinned, b->groups * KMAX * sizeof(act) + b->rows * sizeof(float)));
    memset(b->pinned, 0, b->groups * KMAX * sizeof(act));
    TRY(cudaStreamSynchronize(b->stream));
    return 0;
}

} /* namespace */

/* NABI_RUN_BACKEND_SYMBOL */
extern "C" int nabi_run_backend_open_v1(const nabi_file *file, nabi_run_backend *out, char *err, size_t len) {
    backend *b = new (std::nothrow) backend;
    if (!b || backend_start(b, file, err, len)) {
        if (b) backend_close(b);
        return -1;
    }
    out->ctx = b;
    out->project = backend_project;
    out->close = backend_close;
    return 0;
}
static_assert(std::is_same<decltype(&nabi_run_backend_open_v1), nabi_run_backend_open>::value, "the hook's type");
