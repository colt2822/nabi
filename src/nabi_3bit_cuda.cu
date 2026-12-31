/*
 * nabi_3bit_cuda - every matrix of a Hadamard-rotated NABI model in 3 bits, in one CUDA engine.
 *
 *   nabi_3bit_cuda --test                   the kernel, bit for bit against a scalar reference
 *   nabi_3bit_cuda --model FILE [options]   run a model; JSON. A version 3 file holds
 *                                           3-bit panels, which are used in place. In a version 1 file
 *                                           they replace the 2.125-bit ones and come from
 *       --weights transcode|DIR     the file's own weights, which 3 bits hold exactly (default), the 3-bit
 *                                   pool (one file per layer), or a Hugging Face checkpoint to quantize
 *       --cache FILE                keep the 3-bit panels there, and use them if they are there
 *       --budget BYTES --max-seq N  as in nabi_cuda_options
 *       --kv-quant fp16|q8|q4       format of the KV cache
 *       --spec FILE [--stop ID]     paired greedy decoding, one line of token IDs per prompt
 *                                   --ctx caps prompt length, --steps caps generated tokens
 *       --ctx A,B,.. --steps N      time N steps of k = 1 and k = 4 after A, B, .. cached tokens
 *       --parity                    first, middle and last layer against the scalar reference, and against
 *                                   the FP32 products of the checkpoint in --weights or --against DIR
 *       --tokens FILE [--dump FILE] negative log-likelihood of texts: u32 count, lengths, tokens
 *
 * The engine is src/nabi_cuda_engine.cu, included as it is, with the kernel of src/nabi3_cuda_ops.cuh. Two
 * names are replaced on the way in, so that the lookups in the mapped file return the 3-bit tensors made
 * here. libnabi_cuda.so runs version 3 files without this program, which is for tests and measurements.
 * The checkpoint reader, timing and scoring are those of src/nabi_mixed_cuda.cu.
 *
 * -DNABI3_SCALES=2 (default): one binary16 scale per row and 64 inputs, 26 bytes per 64 weights, 3.25 bits.
 * -DNABI3_SCALES=1: one per row and 128 inputs, 50 bytes per 128 weights, 3.125 bits.
 * -DNABI3_QMAX=31: activation codes in [-31, 31] as in NABI v1, instead of [-127, 127]. Both are a byte.
 */
#include "nabi3_cuda_ops.cuh"

#include <atomic>
#include <chrono>
#include <functional>
#include <fstream>
#include <sstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef NABI3_SCALES
#define NABI3_SCALES 2
#endif

namespace {

/* ---- format ----------------------------------------------------------------- */

/* As in the file and the engine; see panel3 in nabi3_cuda_ops.cuh for the order of the bits. */
using nabi3_panel = panel3<NABI3_SCALES>;
enum {
    SCALES = NABI3_SCALES,
    SPAN = NABI_COLS / SCALES, /* inputs per scale */
    DTYPE3 = SCALES == 1 ? NABI_DTYPE_P3125 : NABI_DTYPE_P3250,
    NABI3_DOT_MAX = SPAN * 7 * NABI3_QMAX
};
static_assert(SCALES == 1 || SCALES == 2, "one scale per 128 or per 64 inputs");
static_assert(sizeof(nabi3_panel) == NABI_ROWS * SCALES * (SPAN * 3 / 8 + 2), "26 bytes per 64 weights, or 50 per 128");

struct place3 { int n, i, shift; }; /* word of the row, position of the input, bit of its byte */
place3 nabi3_at(int c) {
    const int b = c & 7;
    return {c / 32 * 3, 4 * (b & 1) + (b >> 1), 8 * ((c >> 3) & 3)};
}
void nabi3_set(nabi3_panel *p, int r, int c, int level) {
    const place3 at = nabi3_at(c);
    const uint32_t code = (uint32_t)((level - 1) / 2) & 7; /* level is odd: exact */
    auto put = [&](int n, int bit, uint32_t mask, uint32_t v) {
        uint32_t &w = p->code[(at.n + n) >> 2][r & 7][r >> 3][(at.n + n) & 3];
        w = (w & ~(mask << (at.shift + bit))) | v << (at.shift + bit);
    };
    if (at.i < 6) return put(at.i / 2, at.i & 1 ? 2 : 5, 7, code);
    for (int bit = 0; bit < 3; bit++) { /* top bit first */
        const int spare = 3 * (at.i - 6) + bit;
        put(spare / 2, 1 - spare % 2, 1, code >> (2 - bit) & 1);
    }
}
int nabi3_get(const nabi3_panel &p, int r, int c) {
    const place3 at = nabi3_at(c);
    auto bit = [&](int n, int b) { return p.code[(at.n + n) >> 2][r & 7][r >> 3][(at.n + n) & 3] >> (at.shift + b) & 1; };
    int code = 0;
    for (int b = 0; b < 3; b++) {
        const int spare = 3 * (at.i - 6) + b;
        code = 2 * code + (int)(at.i < 6 ? bit(at.i / 2, (at.i & 1 ? 4 : 7) - b) : bit(spare / 2, 1 - spare % 2));
    }
    return 2 * (code < 4 ? code : code - 8) + 1;
}

/* ---- 3-bit tensors in place of the file's ------------------------------------- */

struct tensor3 {
    nabi_file_tensor t; /* the file's entry with the size of the 3-bit panels */
    nabi3_panel *data;
};
std::map<std::string, tensor3> tensors3; /* by tensor name; filled before the engine opens the file */

const nabi_file_tensor *file_find3(const nabi_file *f, const char *name) {
    const auto w = tensors3.find(name);
    return w != tensors3.end() ? &w->second.t : nabi_file_find(f, name);
}
const void *file_data3(const nabi_file *f, const nabi_file_tensor *t) {
    for (const auto &w : tensors3)
        if (&w.second.t == t) return w.second.data;
    return nabi_file_data(f, t);
}

} /* namespace */

#define nabi_file_find file_find3
#define nabi_file_data file_data3
#include "nabi_cuda_engine.cu"
#undef nabi_file_find
#undef nabi_file_data
#include "nabi_spec_cuda.cu"

namespace {

#define DIE(...) (fprintf(stderr, "nabi_3bit_cuda: " __VA_ARGS__), fputc('\n', stderr), exit(1))
#define CU(call)                                                         \
    do {                                                                 \
        const cudaError_t e_ = (call);                                   \
        if (e_ != cudaSuccess) DIE("%s: %s", #call, cudaGetErrorString(e_)); \
    } while (0)

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void parallel(size_t n, const std::function<void(size_t)> &f) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = std::max(1u, std::min(12u, std::thread::hardware_concurrency())); t--;)
        pool.emplace_back([&] { for (size_t i; (i = next++) < n;) f(i); });
    for (std::thread &t : pool) t.join();
}

uint64_t rng_state = 20261225;
uint64_t random64() { return mix(rng_state++); }
float uniform() { return (float)(random64() >> 40) * 0x1p-24f; }
float gauss() { return sqrtf(-2 * logf(uniform() + 0x1p-25f)) * cosf(6.2831853f * uniform()); }

/* ---- quantization -------------------------------------------------------------- */

void hadamard128(float *z) {
    for (int h = 1; h < 128; h *= 2)
        for (int i = 0; i < 128; i++)
            if (!(i & h)) {
                const float a = z[i], b = z[i + h];
                z[i] = a + b, z[i + h] = a - b;
            }
    for (int i = 0; i < 128; i++) z[i] *= 0.088388347648318440550f;
}
/* Least-squares scale for SPAN weights on odd levels -7 .. 7, from three starting points around the
 * best step for a normal distribution (0.293 sigma). Returns the squared error. */
double fit3(const float *x, int8_t *level, uint16_t *scale) {
    float xx = 0, best = INFINITY;
#pragma omp simd reduction(+ : xx)
    for (int i = 0; i < SPAN; i++) xx += x[i] * x[i];
    *scale = 0;
    for (float start : {0.25f, 0.30f, 0.36f}) {
        float s = start * sqrtf(xx / SPAN);
        for (int turn = 0; turn < 6; turn++) {
            const uint16_t h = nabi_f32_to_f16(s);
            const float f = nabi_f16_to_f32(h);
            if (!(f > 0)) break;
            const float inv = 0.5f / f;
            float wx = 0, ww = 0;
#pragma omp simd reduction(+ : wx, ww)
            for (int i = 0; i < SPAN; i++) {
                const float v = 2 * fminf(3, fmaxf(-4, floorf(x[i] * inv))) + 1;
                wx += v * x[i], ww += v * v;
            }
            const float err = xx - 2 * f * wx + f * f * ww;
            if (err < best) best = err, *scale = h;
            s = wx / ww;
        }
    }
    const float f = nabi_f16_to_f32(*scale);
    double err = 0;
    for (int i = 0; i < SPAN; i++) {
        level[i] = (int8_t)(f > 0 ? 2 * fminf(3, fmaxf(-4, floorf(x[i] * (0.5f / f)))) + 1 : 1);
        err += ((double)x[i] - (double)level[i] * f) * ((double)x[i] - (double)level[i] * f);
    }
    return err;
}

/* A Hugging Face checkpoint: only the tensor table and rows as floats. Or a 3-bit pool, one
 * block_<layer>.safetensors per layer, whose U8 panels [cols / 128][rows / 32][panel] stay as they are. */
struct checkpoint {
    size_t panel = 0; /* bytes, of a pool; 0: not a pool */
    bool pool = false;
    struct tensor { const uint8_t *data; std::string dtype; size_t rows, cols; };
    std::map<std::string, tensor> tensors;

    void open_shard(const std::string &path) {
        const int fd = open(path.c_str(), O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) || st.st_size < 8) DIE("%s: cannot be read", path.c_str());
        const uint8_t *p = (const uint8_t *)mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) DIE("%s: mmap failed", path.c_str());
        uint64_t n;
        memcpy(&n, p, 8);
        if (n > (uint64_t)st.st_size - 8) DIE("%s: damaged header", path.c_str());
        const std::string head((const char *)p + 8, n);
        for (size_t at = 0; (at = head.find("\"dtype\"", at)) != std::string::npos; at++) {
            const size_t brace = head.rfind('{', at), end = head.rfind('"', brace), begin = head.rfind('"', end - 1);
            char dtype[8];
            size_t rows, cols;
            unsigned long long from, to;
            const std::string body = head.substr(at, head.find('}', at) - at);
            const size_t shape = body.find("\"shape\""), offsets = body.find("\"data_offsets\"");
            if (shape == std::string::npos || offsets == std::string::npos) continue;
            if (sscanf(body.c_str() + body.find(':'), ": \"%7[A-Z0-9]\"", dtype) != 1 &&
                sscanf(body.c_str() + body.find(':'), ":\"%7[A-Z0-9]\"", dtype) != 1) continue;
            const char *const dims = body.c_str() + body.find('[', shape);
            size_t groups, outs, unit;
            const bool panels = pool && !strcmp(dtype, "U8") && sscanf(dims, "[%zu , %zu , %zu]", &groups, &outs, &unit) == 3 && (unit == NABI_P3125_BYTES || unit == NABI_P3250_BYTES);
            if (panels) {
                if (panel && unit != panel) DIE("%s: panels of different sizes", path.c_str());
                panel = unit, rows = outs * NABI_ROWS, cols = groups * NABI_COLS;
            }
            else if (sscanf(dims, "[%zu , %zu]", &rows, &cols) != 2) continue; /* norms */
            if (sscanf(body.c_str() + body.find('[', offsets), "[%llu , %llu]", &from, &to) != 2) continue;
            if (to < from || to > (uint64_t)st.st_size - 8 - n) DIE("%s: damaged offsets", path.c_str());
            if (to - from != (panels ? groups * outs * unit : rows * cols * (std::string(dtype) == "F32" ? 4 : 2))) continue;
            tensors[head.substr(begin + 1, end - begin - 1)] = {p + 8 + n + from, dtype, rows, cols};
        }
    }
    explicit checkpoint(const std::string &dir) {
        for (int i = 0;; i++) {
            char name[32];
            snprintf(name, sizeof name, "/block_%02d.safetensors", i);
            if (access((dir + name).c_str(), R_OK)) break;
            pool = true;
            open_shard(dir + name);
        }
        if (pool) return;
        for (int n = 1; n <= 99; n++) { /* model.safetensors, or model-0000i-of-0000n */
            char name[64];
            snprintf(name, sizeof name, "/model-00001-of-%05d.safetensors", n);
            if (access((dir + name).c_str(), R_OK)) continue;
            for (int i = 1; i <= n; i++) {
                snprintf(name, sizeof name, "/model-%05d-of-%05d.safetensors", i, n);
                open_shard(dir + name);
            }
            return;
        }
        open_shard(dir + "/model.safetensors");
    }
    const tensor &get(const std::string &name, size_t rows, size_t cols) const {
        const auto t = tensors.find(name);
        if (t == tensors.end() || t->second.rows != rows || t->second.cols != cols) DIE("%s: missing or wrong shape", name.c_str());
        return t->second;
    }
    static void row(const tensor &t, size_t r, float *x) {
        const uint8_t *p = t.data + r * t.cols * (t.dtype == "F32" ? 4 : 2);
        for (size_t c = 0; c < t.cols; c++) {
            uint16_t h;
            if (t.dtype == "F32") { memcpy(x + c, p + 4 * c, 4); continue; }
            memcpy(&h, p + 2 * c, 2);
            const uint32_t u = (uint32_t)h << 16;
            if (t.dtype == "BF16") memcpy(x + c, &u, 4);
            else x[c] = nabi_f16_to_f32(h);
        }
    }
};

const char *const PROJ[N_PROJ] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
std::string projection_name(size_t l, int i) { return "model.layers." + std::to_string(l) + "." + PROJ[i]; }

/* A panel of the pool with `scales` scales per row: planes s and t [row half][octet][row & 15][s|t] as in nabi_panel, plane u
 * [row half][octet][row & 15], scale[scales][row]. Level = s + 2t + 4u with s, t, u in {-1, 1}. */
void from_pool(nabi3_panel *p, const uint8_t *from, int scales) {
    for (int r = 0; r < NABI_ROWS; r++) {
        for (int c = 0; c < NABI_COLS; c++) {
            const int half = r >> 4, octet = c >> 3, row = r & 15;
            const uint8_t *st = from + 512 * half + 32 * octet + 2 * row, *u = from + 1024 + 256 * half + 16 * octet + row;
            auto sign = [&](const uint8_t *plane) { return 2 * (*plane >> (c & 7) & 1) - 1; };
            nabi3_set(p, r, c, sign(st) + 2 * sign(st + 1) + 4 * sign(u));
        }
        for (int h = 0; h < SCALES; h++) memcpy(&p->scale[h][r], from + 1536 + 2 * (h % scales * NABI_ROWS + r), 2);
    }
}

/* Fills one tensor and adds its squared error and norm to e, n (nothing without an FP32 checkpoint). */
void convert(const nabi_file *f, const std::string &name, const tensor3 &to, const checkpoint *ck, bool hadamard, double *e, double *n) {
    const nabi_file_tensor *t = nabi_file_find(f, (name + ".nabi_panels").c_str());
    const size_t groups = t->cols / NABI_COLS, outs = t->rows / NABI_ROWS;
    const nabi_panel *from = (const nabi_panel *)nabi_file_data(f, t);
    const checkpoint::tensor *source = ck ? &ck->get(name + (ck->pool ? ".nabi3_panels" : ".weight"), t->rows, t->cols) : nullptr;
    std::vector<double> err(outs), norm(outs);
    parallel(outs, [&](size_t o) {
        std::vector<float> x(t->cols);
        for (size_t g = 0; g < groups; g++) {
            nabi3_panel &p = to.data[g * outs + o];
            memset(&p, 0, sizeof p);
            if (source && ck->pool) from_pool(&p, source->data + (g * outs + o) * ck->panel, ck->panel == NABI_P3125_BYTES ? 1 : 2);
            if (source) continue;
            uint8_t codes[NABI_ROWS][NABI_COLS]; /* 2.125-bit weights are gamma * {-3, -1, 1, 3} */
            nabi_unpack_codes(&from[g * outs + o], codes);
            for (int r = 0; r < NABI_ROWS; r++) {
                for (int c = 0; c < NABI_COLS; c++) nabi3_set(&p, r, c, 2 * codes[r][c] - 3);
                for (int h = 0; h < SCALES; h++) p.scale[h][r] = from[g * outs + o].gamma[r];
            }
        }
        for (int r = 0; source && !ck->pool && r < NABI_ROWS; r++) {
            checkpoint::row(*source, o * NABI_ROWS + r, x.data());
            for (size_t g = 0; g < groups; g++) {
                float *z = &x[g * NABI_COLS];
                if (hadamard) hadamard128(z); /* W x = (W H)(H x) */
                nabi3_panel &p = to.data[g * outs + o];
                int8_t level[NABI_COLS];
                for (int h = 0; h < SCALES; h++) err[o] += fit3(z + SPAN * h, level + SPAN * h, &p.scale[h][r]);
                for (int c = 0; c < NABI_COLS; c++) nabi3_set(&p, r, c, level[c]), norm[o] += (double)z[c] * z[c];
            }
        }
    });
    for (size_t o = 0; o < outs; o++) *e += err[o], *n += norm[o];
}

/* All matrices of the model in one mapping: of the cache file, or of nothing. Or where they are in a
 * version 3 file. */
struct model3 {
    struct header { char magic[8]; uint64_t bytes; double error; char source[1000]; };
    enum { HEADER = 4096 };
    uint8_t *map = nullptr;
    size_t bytes = 0;
    double params = 0, error = 0; /* relative Frobenius error against the checkpoint */
    bool cached = false;

    model3(const nabi_file *f, const checkpoint *ck, const std::string &source, const char *cache) {
        const nabi_file_header h = *nabi_file_info(f);
        if (nabi_file_has_3bit(&h)) {
            in_place(f, h);
            return;
        }
        for (size_t l = 0; l < h.n_layers; l++)
            for (int i = 0; i < N_PROJ; i++) {
                const std::string name = projection_name(l, i) + ".nabi_panels";
                const nabi_file_tensor *t = nabi_file_find(f, name.c_str());
                if (!t || t->bytes % sizeof(nabi_panel)) DIE("%s: missing or damaged", name.c_str());
                tensor3 &w = tensors3[name];
                w.t = *t, w.t.dtype = DTYPE3, w.t.bytes = t->bytes / sizeof(nabi_panel) * sizeof(nabi3_panel);
                w.data = (nabi3_panel *)(HEADER + bytes); /* map is added below */
                bytes += w.t.bytes, params += (double)(t->rows * t->cols);
            }
        header want = {{'N', 'A', 'B', 'I', '3', 'B', 'T', '0' + SCALES}, bytes, 0, {}};
        snprintf(want.source, sizeof want.source, "%s", source.c_str());
        int fd = cache ? open(cache, O_RDONLY) : -1;
        if (fd >= 0) {
            struct stat st;
            header have;
            if (fstat(fd, &st) || (size_t)st.st_size != HEADER + bytes || pread(fd, &have, sizeof have, 0) != (ssize_t)sizeof have ||
                memcmp(have.magic, want.magic, 8) || have.bytes != bytes || strncmp(have.source, want.source, sizeof want.source))
                DIE("%s: made from other weights or in another format", cache);
            cached = true, error = have.error;
        }
        const std::string part = cache ? std::string(cache) + ".part" : "";
        if (cache && !cached && ((fd = open(part.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644)) < 0 || posix_fallocate(fd, 0, (off_t)(HEADER + bytes))))
            DIE("%s: cannot be written", part.c_str());
        map = (uint8_t *)mmap(nullptr, HEADER + bytes, cached ? PROT_READ : PROT_READ | PROT_WRITE, fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) DIE("the 3-bit panels do not fit in memory");
        if (fd >= 0) close(fd);
        for (auto &w : tensors3) w.second.data = (nabi3_panel *)(map + (size_t)w.second.data);
        if (cached) return;
        double e = 0, n = 0;
        for (size_t l = 0; l < h.n_layers; l++)
            for (int i = 0; i < N_PROJ; i++)
                convert(f, projection_name(l, i), tensors3[projection_name(l, i) + ".nabi_panels"], ck, h.flags & NABI_FILE_HADAMARD, &e, &n);
        want.error = error = n > 0 ? sqrt(e / n) : 0;
        memcpy(map, &want, sizeof want);
        if (cache && (msync(map, HEADER + bytes, MS_SYNC) || rename(part.c_str(), cache))) DIE("%s: cannot be written", cache);
    }
    void in_place(const nabi_file *f, const nabi_file_header &h) {
        const bool moe = h.version == NABI_FILE_VERSION_MOE; /* two banks of experts instead of gate, up and down */
        for (size_t l = 0; l < h.n_layers; l++)
            for (int i = 0; i < (moe ? O + 3 : (int)N_PROJ); i++) {
                const std::string bank = "model.layers." + std::to_string(l) + ".mlp.experts." + (i == O + 1 ? "gate_up_proj" : "down_proj");
                const std::string name = (moe && i > O ? bank : projection_name(l, i)) + ".nabi_panels";
                const nabi_file_tensor *t = nabi_file_find(f, name.c_str());
                if (!t || t->dtype != DTYPE3)
                    DIE("%s: missing, or not in the %s-bit panels of this build", name.c_str(), SCALES == 1 ? "3.125" : "3.25");
                tensor3 &w = tensors3[name];
                w.t = *t;
                w.data = (nabi3_panel *)(uintptr_t)nabi_file_data(f, t); /* read-only: nobody writes there */
                bytes += t->bytes, params += (double)(t->rows * t->cols);
            }
    }
    ~model3() {
        if (map) munmap(map, HEADER + bytes);
    }
    model3(const model3 &) = delete;
};

/* ---- scalar reference ------------------------------------------------------------ */

struct host_matrix { /* panels[groups][outs] */
    const nabi3_panel *panels = nullptr;
    size_t groups = 0, outs = 0;
};

/* nabi_quantize_activations() with codes up to NABI3_QMAX. */
float quantize_group(const float x[NABI_COLS], int8_t q[NABI_COLS]) {
    float top = 0;
    bool finite = true;
    for (int i = 0; i < NABI_COLS; i++) finite &= fabsf(x[i]) <= FLT_MAX, top = fmaxf(top, fabsf(x[i]));
    const float scale = top / NABI3_QMAX;
    const bool zero = !finite || scale == 0;
    for (int i = 0; i < NABI_COLS; i++) q[i] = (int8_t)(zero ? 0 : fmaxf(-NABI3_QMAX, fminf(NABI3_QMAX, rintf(x[i] / scale))));
    return zero ? (finite ? 1.0f : NAN) : scale;
}

/* Activation codes of k inputs, in both the kernel's order and channel order. */
struct inputs {
    size_t groups;
    int k;
    std::vector<int8_t> q;     /* [k][groups][128] */
    std::vector<float> ax, sq; /* [k][groups] */
    std::vector<act> acts;     /* [groups][KMAX] */
    inputs(size_t groups_, int k_) : groups(groups_), k(k_), q(k_ * groups_ * NABI_COLS), ax(k_ * groups_), sq(k_ * groups_), acts(groups_ * KMAX) {}
    void pack() {
        for (int t = 0; t < k; t++)
            for (size_t g = 0; g < groups; g++) {
                act &a = acts[g * KMAX + t];
                memset(&a, 0, sizeof a);
                for (int c = 0; c < NABI_COLS; c++) {
                    const int8_t v = q[(t * groups + g) * NABI_COLS + c];
                    a.q[c / 32][c & 1][(c & 7) >> 1][(c / 8) & 3] = v;
                    a.sum += v;
                }
                a.ax = ax[t * groups + g], a.sq = sq[t * groups + g];
            }
    }
    void quantize(const std::vector<float> &x, bool hadamard) { /* x[k][cols] */
        for (size_t i = 0; i < k * groups; i++) {
            float z[NABI_COLS];
            memcpy(z, &x[i * NABI_COLS], sizeof z);
            if (hadamard) hadamard128(z);
            ax[i] = quantize_group(z, &q[i * NABI_COLS]);
        }
        pack();
    }
};

float reduce8(const float s[SPLITS]) { /* the order of the kernel's shuffles */
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

struct reference {
    std::vector<float> bits;    /* same roundings as the kernel: must match exactly */
    std::vector<float> f32;     /* dequantized weight times dequantized input, summed left to right */
    std::vector<double> f64;    /* the same in double: the exact value for our purposes */
    int max_dot = 0;            /* largest dot product of SPAN inputs */
};

/* [k][rows]. Integer products come from weights unpacked bit by bit, one at a time. */
reference refer(const host_matrix &m, const inputs &in, float inv_n, float eps) {
    const size_t rows = m.outs * NABI_ROWS;
    reference ref;
    ref.bits.resize(in.k * rows), ref.f32.resize(in.k * rows), ref.f64.resize(in.k * rows);
    std::vector<float> norm(in.k, 1.0f);
    std::vector<int> peak(m.outs);
    for (int t = 0; t < in.k && inv_n > 0; t++) {
        float s[SPLITS] = {};
        for (int i = 0; i < SPLITS; i++)
            for (size_t g = m.groups * i / SPLITS; g < m.groups * (i + 1) / SPLITS; g++) s[i] += in.sq[t * m.groups + g];
        norm[t] = 1.0f / sqrtf(fmaf(reduce8(s), inv_n, eps));
    }
    parallel(m.outs, [&](size_t o) {
        std::vector<float> part(in.k * NABI_ROWS * SPLITS);
        for (int i = 0; i < SPLITS; i++)
            for (size_t g = m.groups * i / SPLITS; g < m.groups * (i + 1) / SPLITS; g++) {
                const nabi3_panel &p = m.panels[g * m.outs + o];
                for (int r = 0; r < NABI_ROWS; r++) {
                    int w[NABI_COLS];
                    float scale[SCALES];
                    for (int c = 0; c < NABI_COLS; c++) w[c] = nabi3_get(p, r, c);
                    for (int h = 0; h < SCALES; h++) scale[h] = nabi_f16_to_f32(p.scale[h][r]);
                    for (int t = 0; t < in.k; t++) {
                        const int8_t *q = &in.q[(t * m.groups + g) * NABI_COLS];
                        const float ax = in.ax[t * m.groups + g];
                        const size_t at = t * rows + o * NABI_ROWS + r;
                        float &sum = part[(t * NABI_ROWS + r) * SPLITS + i], plain = ref.f32[at];
                        int dot[SCALES] = {};
                        for (int c = 0; c < NABI_COLS; c++) {
                            dot[c / SPAN] += w[c] * q[c];
                            plain += ((float)w[c] * scale[c / SPAN]) * ((float)q[c] * ax);
                        }
                        ref.f32[at] = plain;
                        for (int h = 0; h < SCALES; h++) {
                            ref.f64[at] += (double)dot[h] * scale[h] * ax;
                            sum = fmaf((float)dot[h], scale[h] * ax, sum);
                            peak[o] = std::max(peak[o], abs(dot[h]));
                        }
                    }
                }
            }
        for (int t = 0; t < in.k; t++)
            for (int r = 0; r < NABI_ROWS; r++) {
                const size_t at = t * rows + o * NABI_ROWS + r;
                ref.bits[at] = reduce8(&part[(t * NABI_ROWS + r) * SPLITS]) * norm[t];
                ref.f32[at] *= norm[t], ref.f64[at] *= norm[t];
            }
    });
    for (int p : peak) ref.max_dot = std::max(ref.max_dot, p);
    return ref;
}

template <class A, class B> double rel_l2(const A *a, const B *b, size_t n) {
    double e = 0, s = 0;
    for (size_t i = 0; i < n; i++) e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]), s += (double)b[i] * b[i];
    return s > 0 ? sqrt(e / s) : sqrt(e);
}
size_t bit_diff(const float *a, const float *b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += memcmp(a + i, b + i, 4) != 0;
    return bad;
}

/* ---- device helpers ----------------------------------------------------------------- */

struct device_array {
    uint8_t *p = nullptr;
    explicit device_array(size_t bytes) { CU(cudaMalloc((void **)&p, bytes)); }
    ~device_array() { cudaFree(p); }
    device_array(const device_array &) = delete;
};
void to_device(void *to, const void *from, size_t bytes, cudaStream_t stream) {
    CU(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream));
    CU(cudaStreamSynchronize(stream));
}

void launch_plain(int k, const job &j, const gemv_args &g, const act *acts, cudaStream_t stream) {
    switch (k) {
    case 1: launch_weights<1, OUT_PLAIN>(DTYPE3, j, g, acts, stream); break;
    case 2: launch_weights<2, OUT_PLAIN>(DTYPE3, j, g, acts, stream); break;
    case 3: launch_weights<3, OUT_PLAIN>(DTYPE3, j, g, acts, stream); break;
    case 4: launch_weights<4, OUT_PLAIN>(DTYPE3, j, g, acts, stream); break;
    }
    CU(cudaGetLastError());
}

template <int KT, int SRC>
void launch_test(bool fused, const job &j, const gemv_args &g, const act *acts, const act_args &a, act *to, int *arrived, cudaStream_t stream) {
    if (fused) return launch_weights_and_act<KT, SRC>(DTYPE3, j, g, acts, {a, to, arrived}, stream);
    launch_weights<KT, OUT_PLAIN>(DTYPE3, j, g, acts, stream);
    launch_act<SRC>(a, to, stream);
}
void launch_test(int k, int source, bool fused, const job &j, const gemv_args &g, const act *acts, const act_args &a, act *to, int *arrived, cudaStream_t stream) {
    const auto go = [&](auto kt) {
        if (source == SRC_RESIDUAL) launch_test<kt(), SRC_RESIDUAL>(fused, j, g, acts, a, to, arrived, stream);
        else launch_test<kt(), SRC_SWIGLU>(fused, j, g, acts, a, to, arrived, stream);
    };
    switch (k) {
    case 1: go(std::integral_constant<int, 1>()); break;
    case 2: go(std::integral_constant<int, 2>()); break;
    case 3: go(std::integral_constant<int, 3>()); break;
    case 4: go(std::integral_constant<int, 4>()); break;
    }
    CU(cudaGetLastError());
}

/* Outputs [matrix][k][rows] of a job whose arrays are on the device. */
std::vector<float> run_job(const job &j, const inputs &in, int k, cudaStream_t stream) {
    std::vector<float> y((size_t)k * j.outs * NABI_ROWS);
    device_array acts(in.acts.size() * sizeof(act)), out(y.size() * 4);
    to_device(acts.p, in.acts.data(), in.acts.size() * sizeof(act), stream);
    gemv_args g = {};
    g.y = (float *)out.p;
    launch_plain(k, j, g, (const act *)acts.p, stream);
    CU(cudaMemcpyAsync(y.data(), out.p, y.size() * 4, cudaMemcpyDeviceToHost, stream));
    CU(cudaStreamSynchronize(stream));
    return y;
}

/* ---- --test --------------------------------------------------------------------------- */

struct shape { size_t groups; std::vector<int> outs; bool normed; };

/* Outputs, codes and residual of a launch that includes the next activation step, against two launches. */
size_t fused_diff(int k, int source, int groups, cudaStream_t stream, size_t *compared) {
    const bool residual = source == SRC_RESIDUAL;
    const size_t cols = (size_t)groups * NABI_COLS, kt = (size_t)k;
    job j = {};
    j.mats = residual ? 1 : 2, j.outs = j.mats * groups * NABI_COLS / NABI_ROWS, j.groups = 5, j.inv_n = 1.0f / (5 * NABI_COLS), j.eps = 1e-6f;
    inputs in(j.groups, KMAX);
    for (int8_t &q : in.q) q = (int8_t)((int)(random64() % (2 * NABI3_QMAX + 1)) - NABI3_QMAX);
    for (float &x : in.ax) x = 0.001f + 0.1f * uniform();
    for (float &x : in.sq) x = 100 * uniform();
    in.pack();
    std::vector<nabi3_panel> panels((size_t)j.groups * j.outs);
    for (nabi3_panel &p : panels) {
        for (size_t w = 0; w < sizeof p.code / 8; w++) ((uint64_t *)p.code)[w] = random64();
        for (int r = 0; r < SCALES * NABI_ROWS; r++) p.scale[r / NABI_ROWS][r % NABI_ROWS] = nabi_f32_to_f16(0.002f + 0.05f * uniform());
    }
    std::vector<float> x(KMAX * cols), w(cols);
    for (float &v : x) v = uniform() - 0.5f;
    for (float &v : w) v = 0.5f + uniform();
    const size_t acts = KMAX * (size_t)groups * sizeof(act), y_bytes = kt * j.outs * NABI_ROWS * 4, x_bytes = kt * cols * 4;
    device_array dp(panels.size() * sizeof(nabi3_panel)), da(in.acts.size() * sizeof(act)), dx(x.size() * 4), dw(cols * 4), arrived(groups * sizeof(int));
    to_device(dp.p, panels.data(), panels.size() * sizeof(nabi3_panel), stream), to_device(da.p, in.acts.data(), in.acts.size() * sizeof(act), stream);
    to_device(dx.p, x.data(), x.size() * 4, stream), to_device(dw.p, w.data(), cols * 4, stream);
    CU(cudaMemsetAsync(arrived.p, 0, groups * sizeof(int), stream));
    const size_t outs = j.outs / j.mats;
    for (int i = 0; i < j.mats; i++) j.m[i].panels = (const nabi_panel *)((nabi3_panel *)dp.p + i * outs * j.groups), j.m[i].outs = (int32_t)outs;
    std::vector<uint8_t> got[2];
    for (int fused = 0; fused < 2; fused++) {
        device_array y(y_bytes), to(acts), out(x_bytes);
        CU(cudaMemsetAsync(to.p, 0, acts, stream));
        CU(cudaMemsetAsync(out.p, 0, x_bytes, stream));
        gemv_args g = {};
        g.y = (float *)y.p;
        act_args a = {};
        a.k = k, a.groups = groups, a.variants = 1, a.hadamard = 1, a.qmax = NABI3_QMAX;
        a.in = (const float *)dx.p, a.add = g.y, a.weight = (const float *)dw.p, a.out = (float *)out.p, a.gate_up = g.y;
        launch_test(k, source, fused, j, g, (const act *)da.p, a, (act *)to.p, (int *)arrived.p, stream);
        got[fused].resize(y_bytes + acts + x_bytes);
        CU(cudaMemcpyAsync(got[fused].data(), y.p, y_bytes, cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(got[fused].data() + y_bytes, to.p, acts, cudaMemcpyDeviceToHost, stream));
        CU(cudaMemcpyAsync(got[fused].data() + y_bytes + acts, out.p, x_bytes, cudaMemcpyDeviceToHost, stream));
        CU(cudaStreamSynchronize(stream));
    }
    size_t bad = 0;
    for (size_t i = 0; i < got[0].size(); i++) bad += got[0][i] != got[1][i];
    *compared += got[0].size();
    return bad;
}

float reduce32(float *s) { /* warp_sum(): distance 1 first */
    for (int h = 1; h < 32; h *= 2)
        for (int l = 0; l < 32; l += 2 * h) s[l] += s[l + h];
    return s[0];
}

struct moe_result { size_t outputs = 0, bad = 0, routes = 0, bad_routes = 0; };

/* router_kernel and both moe_kernels for k tokens against scalar code, bit for bit. The codes between the two
 * products are random, so that every kernel is tested by itself. CASE: 0 random logits, 1 equal rows in the router,
 * 2 a NaN in the last token. On a card expf() may differ from the host's in its last bits, so the weights
 * of the route are compared within 1e-6. */
void test_moe(int experts, int top_k, size_t hidden_groups, size_t inter_groups, int k, int kind, bool sm61, cudaStream_t stream, moe_result *res) {
    const size_t H = hidden_groups * NABI_COLS, M = inter_groups * NABI_COLS;
    dims d = {};
    d.hidden = H, d.experts = (size_t)experts, d.top_k = (size_t)top_k, d.expert_inter = M, d.inter = top_k * M;
    std::vector<uint16_t> gate((size_t)experts * H);
    std::vector<float> x(k * H), norm(H);
    for (uint16_t &v : gate) { const float f = 0.1f * gauss(); uint32_t u; memcpy(&u, &f, 4); v = (uint16_t)(u >> 16); }
    if (kind == 1) for (size_t i = H; i < gate.size(); i++) gate[i] = gate[i - H];
    for (float &v : x) v = 3 * gauss();
    for (float &v : norm) v = 0.5f + uniform();
    if (kind == 2) x[(k - 1) * H + 5] = NAN;

    const size_t up_expert = hidden_groups * 2 * M / NABI_ROWS, down_expert = inter_groups * H / NABI_ROWS; /* panels */
    std::vector<nabi3_panel> up(experts * up_expert), down(experts * down_expert);
    for (std::vector<nabi3_panel> *bank : {&up, &down})
        for (nabi3_panel &p : *bank) {
            for (size_t w = 0; w < sizeof p / 4; w++) ((uint32_t *)&p)[w] = (uint32_t)(random64() >> 7);
            for (int r = 0; r < SCALES * NABI_ROWS; r++) p.scale[r / NABI_ROWS][r % NABI_ROWS] = nabi_f32_to_f16(0.002f + 0.05f * uniform());
        }
    auto random_inputs = [&](size_t groups) {
        inputs in(groups, k);
        in.acts.resize(groups * WIDE);
        for (int8_t &q : in.q) q = (int8_t)((int)(random64() % (2 * NABI3_QMAX + 1)) - NABI3_QMAX);
        for (float &v : in.ax) v = 0.001f + 0.1f * uniform();
        for (float &v : in.sq) v = 100 * uniform();
        inputs one(groups, 1); /* pack() has room for KMAX tokens per group; here there are up to WIDE */
        for (int t = 0; t < k; t++) {
            std::copy_n(&in.q[t * groups * NABI_COLS], groups * NABI_COLS, one.q.begin());
            std::copy_n(&in.ax[t * groups], groups, one.ax.begin()), std::copy_n(&in.sq[t * groups], groups, one.sq.begin());
            one.pack();
            for (size_t g = 0; g < groups; g++) in.acts[g * WIDE + t] = one.acts[g * KMAX];
        }
        return in;
    };
    const inputs in_up = random_inputs(hidden_groups), in_down = random_inputs(top_k * inter_groups);
    auto token = [&](const inputs &in, int t) {
        inputs one(in.groups, 1);
        std::copy_n(&in.q[t * in.groups * NABI_COLS], in.groups * NABI_COLS, one.q.begin());
        std::copy_n(&in.ax[t * in.groups], in.groups, one.ax.begin()), std::copy_n(&in.sq[t * in.groups], in.groups, one.sq.begin());
        return one;
    };

    const int stride = router_stride(experts);
    device_array d_gate(gate.size() * 2), d_x(x.size() * 4), d_norm(H * 4), d_up(up.size() * sizeof(nabi3_panel)), d_down(down.size() * sizeof(nabi3_panel));
    device_array d_acts_up(in_up.acts.size() * sizeof(act)), d_acts_down(in_down.acts.size() * sizeof(act));
    device_array d_logits((size_t)k * stride * 4), d_routes(k * sizeof(route)), d_arrived(k * 4), y_up(2 * k * d.inter * 4), y_down(k * H * 4);
    to_device(d_gate.p, gate.data(), gate.size() * 2, stream), to_device(d_x.p, x.data(), x.size() * 4, stream), to_device(d_norm.p, norm.data(), H * 4, stream);
    to_device(d_up.p, up.data(), up.size() * sizeof(nabi3_panel), stream), to_device(d_down.p, down.data(), down.size() * sizeof(nabi3_panel), stream);
    to_device(d_acts_up.p, in_up.acts.data(), in_up.acts.size() * sizeof(act), stream);
    to_device(d_acts_down.p, in_down.acts.data(), in_down.acts.size() * sizeof(act), stream);
    const std::vector<int> zero(k);
    to_device(d_arrived.p, zero.data(), k * 4, stream);
    CU(cudaMemsetAsync(d_routes.p, 0, k * sizeof(route), stream)); /* a route that is not written is an error, not a crash */

    job j_up = {}, j_down = {};
    j_up.m[0].panels = (const nabi_panel *)d_up.p, j_up.groups = (int32_t)hidden_groups, j_up.outs = (int32_t)(2 * d.inter / NABI_ROWS);
    j_up.inv_n = 1.0f / (float)H, j_up.eps = 1e-6f;
    j_down.m[0].panels = (const nabi_panel *)d_down.p, j_down.groups = (int32_t)(top_k * inter_groups), j_down.outs = (int32_t)(H / NABI_ROWS);
    buffers b = {};
    b.route_logits = (float *)d_logits.p, b.routed = (int *)d_arrived.p, b.routes = (route *)d_routes.p;
    launch_router(make_router(d, b, j_up, (const uint16_t *)d_gate.p, (const float *)d_x.p, (const float *)d_norm.p, k), stream);
    launch_moe<MOE_UP, NO_ACT>(DTYPE3, make_moe(d, j_up, b.routes, (float *)y_up.p, k, WIDE, false), (const act *)d_acts_up.p, stream, {}, sm61);
    launch_moe<MOE_DOWN, NO_ACT>(DTYPE3, make_moe(d, j_down, b.routes, (float *)y_down.p, k, WIDE, true), (const act *)d_acts_down.p, stream, {}, sm61);
    CU(cudaGetLastError());
    std::vector<float> logits((size_t)k * stride), got_up(2 * k * d.inter), got_down(k * H);
    std::vector<route> routes(k);
    CU(cudaMemcpyAsync(logits.data(), d_logits.p, logits.size() * 4, cudaMemcpyDeviceToHost, stream));
    CU(cudaMemcpyAsync(routes.data(), d_routes.p, k * sizeof(route), cudaMemcpyDeviceToHost, stream));
    CU(cudaMemcpyAsync(got_up.data(), y_up.p, got_up.size() * 4, cudaMemcpyDeviceToHost, stream));
    CU(cudaMemcpyAsync(got_down.data(), y_down.p, got_down.size() * 4, cudaMemcpyDeviceToHost, stream));
    CU(cudaStreamSynchronize(stream));

    for (int t = 0; t < k; t++) {
        std::vector<float> want(experts);
        for (int e = 0; e < experts; e++) {
            float sum[32] = {}, sq[32] = {};
            for (size_t i = 0; i < H; i++) {
                const uint32_t u = (uint32_t)gate[e * H + i] << 16;
                float w;
                memcpy(&w, &u, 4);
                const float v = x[t * H + i];
                const size_t l = i / 4 % 32;
                sum[l] = fmaf(v * norm[i], w, sum[l]), sq[l] = fmaf(v, v, sq[l]);
            }
            const float n = reduce32(sq);
            want[e] = reduce32(sum) * (1.0f / sqrtf(fmaf(n, j_up.inv_n, j_up.eps)));
        }
        const bool nan = kind == 2 && t == k - 1;
        res->outputs += experts;
        for (int e = 0; e < experts; e++) res->bad += nan ? !std::isnan(logits[t * stride + e]) : memcmp(&want[e], &logits[t * stride + e], 4) != 0;
        std::vector<uint32_t> order(experts);
        for (int e = 0; e < experts; e++) order[e] = (uint32_t)e;
        if (!nan) std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t c) { return want[a] > want[c]; });
        double total = 0;
        for (int s = 0; s < top_k; s++) total += exp((double)want[order[s]] - want[order[0]]);
        for (int s = 0; s < top_k; s++) {
            const double w = exp((double)want[order[s]] - want[order[0]]) / total;
            res->routes++;
            res->bad_routes += routes[t].id[s] != order[s] || (nan ? !std::isnan(routes[t].weight[s]) : !(fabs(routes[t].weight[s] - w) <= 1e-6));
        }
        /* The products, with the experts that the scalar code chose. */
        const inputs one_up = token(in_up, t), one_down = token(in_down, t);
        std::vector<nabi3_panel> joined; /* the chosen experts of DOWN as one matrix */
        for (int s = 0; s < top_k; s++) {
            const host_matrix m = {&up[order[s] * up_expert], hidden_groups, 2 * M / NABI_ROWS};
            const reference ref = refer(m, one_up, j_up.inv_n, j_up.eps);
            for (int half = 0; half < 2; half++)
                res->bad += bit_diff(&got_up[((size_t)half * k + t) * d.inter + s * M], &ref.bits[half * M], M);
            res->outputs += 2 * M;
            joined.insert(joined.end(), &down[order[s] * down_expert], &down[order[s] * down_expert] + down_expert);
        }
        const host_matrix m = {joined.data(), top_k * inter_groups, H / NABI_ROWS};
        res->bad += bit_diff(&got_down[t * H], refer(m, one_down, 0, 0).bits.data(), H), res->outputs += H;
    }
}

int test() {
    std::vector<shape> shapes = {{1, {1}, false}, {3, {1, 1}, true}, {9, {2, 1, 1}, true}, {17, {3, 2}, false}};
#ifndef NABI_3BIT_SMALL_TEST
    shapes.insert(shapes.end(), {{40, {160, 32, 32}, true}, {40, {160}, false}, {40, {544, 544}, true}, {136, {160}, false}}); /* 14B */
#endif
    cudaStream_t stream;
    CU(cudaSetDevice(0));
    CU(cudaStreamCreate(&stream));
    size_t outputs = 0, bad = 0, flips = 0, caught = 0;
    double worst = 0, worst_f32 = 0;
    int peak = 0;
    for (const shape &s : shapes) {
        inputs in(s.groups, KMAX);
        for (int8_t &q : in.q) q = (int8_t)((int)(random64() % (2 * NABI3_QMAX + 1)) - NABI3_QMAX);
        for (float &x : in.ax) x = 0.001f + 0.1f * uniform();
        for (float &x : in.sq) x = 100 * uniform();
        for (int c = 0; c < NABI_COLS; c++) in.q[c] = c & 1 ? NABI3_QMAX : -NABI3_QMAX; /* group 0 of input 0: rails */
        in.pack();

        job j = {};
        j.mats = (int32_t)s.outs.size(), j.groups = (int32_t)s.groups;
        j.inv_n = s.normed ? 1.0f / (float)(s.groups * NABI_COLS) : 0, j.eps = 1e-6f;
        std::vector<device_array *> on_device;
        std::vector<host_matrix> host(s.outs.size());
        for (size_t i = 0; i < s.outs.size(); i++) {
            const size_t outs = (size_t)s.outs[i], n = s.groups * outs, bytes = n * sizeof(nabi3_panel);
            nabi3_panel *mem;
            if (posix_memalign((void **)&mem, 64, bytes)) DIE("out of memory");
            for (size_t w = 0; w < bytes / 8; w++) ((uint64_t *)mem)[w] = random64(); /* any code bits are valid */
            for (size_t p = 0; p < n; p++)
                for (int r = 0; r < SCALES * NABI_ROWS; r++)
                    mem[p].scale[r / NABI_ROWS][r % NABI_ROWS] = nabi_f32_to_f16((0.002f + 0.05f * uniform()) * (r % 5 ? 1 : -1));
            for (int c = 0; c < NABI_COLS; c++) nabi3_set(mem, 0, c, c & 1 ? 7 : -7), nabi3_set(mem, 1, c, c & 1 ? -7 : 7);
            on_device.push_back(new device_array(bytes));
            to_device(on_device.back()->p, mem, bytes, stream);
            j.m[i].panels = (const nabi_panel *)on_device.back()->p;
            j.m[i].outs = (int32_t)outs, j.outs += (int32_t)outs;
            host[i].panels = mem, host[i].groups = s.groups, host[i].outs = outs;
        }
        std::vector<reference> ref;
        for (const host_matrix &m : host) ref.push_back(refer(m, in, j.inv_n, j.eps)), peak = std::max(peak, ref.back().max_dot);
        for (int k = 1; k <= KMAX; k++) {
            const std::vector<float> y = run_job(j, in, k, stream);
            size_t at = 0;
            for (size_t i = 0; i < host.size(); i++) {
                const size_t n = k * host[i].outs * NABI_ROWS;
                outputs += n, bad += bit_diff(&y[at], ref[i].bits.data(), n);
                worst = std::max(worst, rel_l2(&y[at], ref[i].f64.data(), n));
                worst_f32 = std::max(worst_f32, rel_l2(ref[i].f32.data(), ref[i].f64.data(), n));
                at += n;
            }
        }
        /* One flipped weight bit on the device must change its row and nothing else: all 96 bits a row
         * has for 32 inputs, in the smallest shape. */
        if (s.groups == 1) {
            flips = 0;
            for (int b = 0; b < 96; b++) {
                nabi3_panel p = host[0].panels[0];
                const int n = 6 + b / 32; /* inputs 64-95 of row 29 */
                p.code[n >> 2][5][3][n & 3] ^= 1u << (b % 32);
                to_device(on_device[0]->p, &p, sizeof p, stream);
                const std::vector<float> y = run_job(j, in, 1, stream);
                flips++, caught += bit_diff(y.data(), ref[0].bits.data(), NABI_ROWS) == 1 && memcmp(&y[29], &ref[0].bits[29], 4);
            }
        }
        for (device_array *d : on_device) delete d;
        for (host_matrix &m : host) free((void *)m.panels);
    }
    size_t fused_bytes = 0, fused_bad = 0;
#ifdef NABI_3BIT_SMALL_TEST
    const int widths[2] = {3, 5}, rounds = 1;
#else
    const int widths[2] = {40, 136}, rounds = 20; /* 14B; more than once, since the last block is a matter of timing */
#endif
    for (int round = 0; round < rounds; round++)
        for (int k = 1; k <= KMAX; k++) {
            fused_bad += fused_diff(k, SRC_RESIDUAL, widths[0], stream, &fused_bytes);
            fused_bad += fused_diff(k, SRC_SWIGLU, widths[1], stream, &fused_bytes);
        }
    moe_result moe;
    for (int sm61 = 0; sm61 < 2; sm61++) {
        for (int kind = 0; kind < 3; kind++) {
            test_moe(6, 3, 2, 1, 1 + kind, kind, sm61, stream, &moe);
            test_moe(19, 8, 1, 2, 5, kind, sm61, stream, &moe);
        }
#ifndef NABI_3BIT_SMALL_TEST
        for (int k : {1, 4, 32}) test_moe(128, 8, 16, 6, k, 0, sm61, stream, &moe); /* Qwen3-30B-A3B */
#endif
    }
    cudaStreamDestroy(stream);
    const bool ok = !moe.bad && !moe.bad_routes && !bad && !fused_bad && flips == 96 && caught == flips && peak == NABI3_DOT_MAX;
    printf("{\"ok\": %s, \"bits_per_weight\": %.3f, \"act_qmax\": %d, \"outputs\": %zu, \"mismatches\": %zu, \"fused_bytes\": %zu, \"fused_mismatches\": %zu, \"max_dot\": %d, \"flipped_bits\": %zu, "
           "\"flipped_bits_caught\": %zu, \"gpu_vs_f64\": %.3g, \"plain_f32_vs_f64\": %.3g, \"moe_outputs\": %zu, \"moe_mismatches\": %zu, "
           "\"moe_routes\": %zu, \"moe_route_errors\": %zu}\n",
           ok ? "true" : "false", 8.0 * sizeof(nabi3_panel) / (NABI_ROWS * NABI_COLS), NABI3_QMAX, outputs, bad, fused_bytes, fused_bad, peak, flips, caught, worst, worst_f32, moe.outputs, moe.bad, moe.routes, moe.bad_routes);
    return ok ? 0 : 1;
}

/* ---- --model --------------------------------------------------------------------------- */

struct options {
    const char *model = nullptr, *weights = nullptr, *against = nullptr, *cache = nullptr, *tokens = nullptr, *dump = nullptr;
    uint64_t budget = 7200000000ull, max_seq = 0;
    std::vector<int> ctx;
    const char *spec = nullptr;
    uint32_t stop = UINT32_MAX;
    int steps = 64;
    bool parity = false;
    uint32_t kv_quant = NABI_CUDA_KV_F16;
};

job *jobs_of(layer &w, int i) { return i <= V ? &w.qkv : i == O ? &w.o : i <= UP ? &w.gate_up : &w.down; }
int place_in_job(int i) { return i <= V ? i : i == UP ? 1 : 0; }

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void need(nabi_cuda *e, int code) {
    if (code != NABI_RUN_OK) DIE("step: %s", code == NABI_RUN_KV_FULL ? "the KV cache is full" : nabi_cuda_error(e));
}

/* Whole steps, as an application sees them: embedding, layers, head, sampler, token back on the host. */
void time_steps(nabi_cuda *e, int ctx, int k, int steps) {
    const uint32_t vocab = (uint32_t)e->d.vocab;
    /* What an earlier, shorter or equal context has cached stays: with contexts in rising order nothing is fed twice. */
    static int filled = 0;
    if (!filled || filled > ctx || nabi_cuda_rewind(e, (uint32_t)filled)) nabi_cuda_reset(e), filled = 0;
    const int from = filled;
    uint32_t t[KMAX] = {}, next[KMAX];
    double t0 = now();
    for (int at = from; at < ctx; at += KMAX) {
        for (uint32_t &x : t) x = (uint32_t)(random64() % std::min(vocab, 100000u));
        need(e, nabi_cuda_step(e, t, KMAX, nullptr, nullptr, nullptr));
    }
    CU(cudaStreamSynchronize(e->stream));
    const double fill = now() - t0;
    filled = ctx - ctx % KMAX == ctx ? ctx : 0; /* positions past ctx hold padding */
    std::vector<double> ms;
    double total = 0;
    for (int s = -4; s < steps; s++) { /* four steps to warm up */
        t0 = now();
        need(e, nabi_cuda_step(e, t, (uint32_t)k, nullptr, nullptr, next));
        const double d = now() - t0;
        if (s >= 0) ms.push_back(d * 1e3), total += d;
        memcpy(t, next, sizeof(uint32_t) * k);
    }
    printf("{\"ctx\": %d, \"k\": %d, \"steps\": %d, \"tok_s\": %.2f, \"tok_s_median\": %.2f, \"step_ms_median\": %.3f, "
           "\"step_ms_min\": %.3f, \"step_ms_max\": %.3f, \"prefill_tok_s\": %.1f}",
           ctx, k, steps, steps * k / total, 1e3 * k / median(ms), median(ms), *std::min_element(ms.begin(), ms.end()),
           *std::max_element(ms.begin(), ms.end()), ctx > from ? (ctx - from) / fill : 0.0);
}

/* The weight products alone and the head, on the codes the last step left behind. */
template <int KT> void time_weights(nabi_cuda *e) {
    const buffers &b = e->b;
    gemv_args g = {};
    g.step = (const step_info *)b.step, g.q = b.q, g.eps = e->eps;
    g.kv = {e->kv, e->mem.kv_page / 2, (int32_t)e->d.kv_heads, (int32_t)e->d.heads, e->kv_quant};
    const char *const names[6] = {"qkv", "o", "gate_up", "down", "all", "head"};
    for (int part = 0; part < 6; part++) {
        double bytes = 0, best = INFINITY;
        for (int rep = 0; rep < 8; rep++) {
            bytes = 0;
            CU(cudaStreamSynchronize(e->stream));
            const double t0 = now();
            for (size_t l = 0; part < 5 && l < e->layers.size(); l++) {
                layer &w = e->layers[l];
                job *const all[4] = {&w.qkv, &w.o, &w.gate_up, &w.down};
                g.layer = (int32_t)l, g.norm_q = w.norm[NORM_Q], g.norm_k = w.norm[NORM_K];
                for (int i = 0; i < 4; i++) {
                    if (part < 4 && part != i) continue;
                    g.y = i == 2 ? b.gate_up : b.n;
                    if (i) launch_weights<KT, OUT_PLAIN>(DTYPE3, *all[i], g, b.acts, e->stream);
                    else launch_weights<KT, OUT_QKV>(DTYPE3, *all[i], g, b.acts, e->stream);
                    bytes += (double)all[i]->outs * all[i]->groups * sizeof(nabi3_panel);
                }
            }
            if (part == 5) {
                const int hidden = (int)e->d.hidden, vocab = (int)e->d.vocab;
                launch_head<KT>(e->head_code, e->head_scale, b.q, hidden, vocab, b.logits, e->stream);
                bytes = (double)vocab * hidden / 32 * 34;
            }
            CU(cudaStreamSynchronize(e->stream));
            if (rep) best = std::min(best, now() - t0);
        }
        CU(cudaGetLastError());
        printf("%s{\"k\": %d, \"part\": \"%s\", \"ms\": %.3f, \"gb_s\": %.1f, \"bytes\": %.0f}",
               part ? ",\n  " : "", KT, names[part], best * 1e3, bytes / best / 1e9, bytes);
    }
}

/* Every matrix of the first, middle and last layer, as resident on the device. */
void check_parity(nabi_cuda *e, const checkpoint *ck) {
    bool comma = false;
    const size_t last = e->d.layers - 1;
    for (size_t l = 0; l <= last; l += std::max<size_t>(1, l ? last - l : (last + 1) / 2))
        for (int i = 0; i < N_PROJ; i++) {
            const std::string name = projection_name(l, i);
            const job &all = *jobs_of(e->layers[l], i);
            job j = {}; /* this matrix alone, without RMSNorm */
            j.m[0] = all.m[place_in_job(i)];
            j.mats = 1, j.outs = j.m[0].outs, j.groups = all.groups;
            host_matrix m;
            m.groups = (size_t)j.groups, m.outs = (size_t)j.outs;
            m.panels = tensors3.at(name + ".nabi_panels").data;

            const size_t cols = m.groups * NABI_COLS, rows = m.outs * NABI_ROWS;
            std::vector<float> x(KMAX * cols), y(KMAX * rows);
            for (float &v : x) v = gauss();
            inputs in(m.groups, KMAX);
            in.quantize(x, e->hadamard);
            const reference ref = refer(m, in, 0, 0);
            size_t bad = 0;
            for (int k = 1; k <= KMAX; k++) {
                y = run_job(j, in, k, e->stream);
                bad += bit_diff(y.data(), ref.bits.data(), k * rows);
            }
            printf("%s{\"matrix\": \"%s\", \"outputs\": %zu, \"bit_mismatches\": %zu, \"gpu_vs_dequantized_f32\": %.3g, "
                   "\"gpu_vs_dequantized_f64\": %.3g, \"dequantized_f32_vs_f64\": %.3g",
                   comma ? ",\n  " : "", name.c_str(), 10 * rows, bad, rel_l2(y.data(), ref.f32.data(), y.size()),
                   rel_l2(y.data(), ref.f64.data(), y.size()), rel_l2(ref.f32.data(), ref.f64.data(), y.size()));
            comma = true;
            if (!ck) { printf("}"); continue; }
            const checkpoint::tensor &t = ck->get(name + ".weight", rows, cols);
            std::vector<double> truth(KMAX * rows);
            std::vector<float> truth32(KMAX * rows);
            parallel(rows, [&](size_t r) {
                std::vector<float> v(cols);
                checkpoint::row(t, r, v.data());
                for (int k = 0; k < KMAX; k++) {
                    double s = 0;
                    float s32 = 0;
                    for (size_t c = 0; c < cols; c++) s += (double)v[c] * x[k * cols + c], s32 += v[c] * x[k * cols + c];
                    truth[k * rows + r] = s, truth32[k * rows + r] = s32;
                }
            });
            printf(", \"gpu_vs_original_f32\": %.4f, \"original_f32_vs_f64\": %.3g}", rel_l2(y.data(), truth32.data(), y.size()), rel_l2(truth32.data(), truth.data(), y.size()));
        }
}

/* Teacher forcing, four tokens a step. The dump holds {float nll, u32 argmax} for every scored token. */
void score_texts(nabi_cuda *e, const options &o) {
    FILE *f = fopen(o.tokens, "rb");
    uint32_t n;
    if (!f || fread(&n, 4, 1, f) != 1 || n > 100000) DIE("%s: cannot be read", o.tokens);
    std::vector<uint32_t> len(n);
    if (fread(len.data(), 4, n, f) != n) DIE("%s: too short", o.tokens);
    FILE *dump = o.dump ? fopen(o.dump, "wb") : nullptr;
    if (o.dump && !dump) DIE("%s: cannot be written", o.dump);
    const size_t vocab = e->d.vocab;
    std::vector<float> logits(KMAX * vocab);
    double nll = 0;
    size_t scored = 0;
    for (uint32_t text = 0; text < n; text++) {
        std::vector<uint32_t> t(len[text]);
        if (fread(t.data(), 4, t.size(), f) != t.size()) DIE("%s: too short", o.tokens);
        nabi_cuda_reset(e);
        for (size_t at = 0; at + 1 < t.size(); at += KMAX) {
            const uint32_t k = (uint32_t)std::min<size_t>(KMAX, t.size() - 1 - at);
            need(e, nabi_cuda_step(e, &t[at], k, logits.data(), nullptr, nullptr));
            struct { float nll; uint32_t top; } out[KMAX];
            parallel(k, [&](size_t i) {
                const float *l = &logits[i * vocab];
                const size_t top = (size_t)(std::max_element(l, l + vocab) - l);
                double sum = 0;
                for (size_t v = 0; v < vocab; v++) sum += expf(l[v] - l[top]);
                out[i] = {(float)(log(sum) - ((double)l[t[at + i + 1]] - l[top])), (uint32_t)top};
            });
            for (uint32_t i = 0; i < k; i++) nll += out[i].nll;
            scored += k;
            if (dump) fwrite(out, sizeof out[0], k, dump);
        }
    }
    fclose(f);
    if (dump) fclose(dump);
    printf(",\n \"texts\": {\"count\": %u, \"tokens\": %zu, \"nll\": %.6f, \"perplexity\": %.4f}", n, scored, nll / scored, exp(nll / scored));
}

/* One whitespace-separated prompt per line. Compare complete greedy streams,
 * including the first prediction from the last prompt token. */
void benchmark_spec(nabi_cuda *e, const options &o) {
    std::ifstream file(o.spec);
    if (!file || o.ctx.size() > 1 || (!o.ctx.empty() && o.ctx[0] <= 0))
        DIE("--spec needs a readable prompt file and at most one positive --ctx limit");
    printf(",\n \"spec\": [");
    std::string line;
    int index = 0;
    while (std::getline(file, line)) {
        std::istringstream input(line);
        std::vector<uint32_t> prompt;
        while (input >> std::ws && !input.eof()) {
            uint32_t t;
            if (!(input >> t) || t >= e->d.vocab) DIE("invalid prompt token");
            prompt.push_back(t);
        }
        if (prompt.empty()) continue;
        if (!o.ctx.empty() && prompt.size() > (size_t)o.ctx[0]) DIE("prompt exceeds --ctx");
        std::vector<uint32_t> plain(o.steps), spec(o.steps);
        nabi_cuda_spec_stats stats = {};
        auto run = [&](bool lookup) {
            nabi_cuda_reset(e);
            for (size_t at = 0; at + 1 < prompt.size();) {
                const uint32_t k = lookup ? std::min<size_t>(KMAX, prompt.size() - 1 - at) : 1;
                need(e, nabi_cuda_step(e, &prompt[at], k, nullptr, nullptr, nullptr));
                at += k;
            }
            CU(cudaStreamSynchronize(e->stream));
            const double start = now();
            if (lookup) {
                need(e, nabi_cuda_spec_decode(e, prompt.data(), prompt.size(), o.steps, o.stop, spec.data(), &stats));
                spec.resize(stats.emitted);
            } else {
                uint32_t t = prompt.back();
                for (int i = 0; i < o.steps; i++) {
                    need(e, nabi_cuda_step(e, &t, 1, nullptr, nullptr, &plain[i]));
                    t = plain[i];
                    if (t == o.stop) { plain.resize(i + 1); break; }
                }
            }
            const double elapsed = now() - start;
            if (e->pos != prompt.size() - 1 + (lookup ? spec.size() : plain.size())) DIE("wrong KV position");
            return elapsed;
        };
        double baseline, elapsed;
        if (index % 2) elapsed = run(true), baseline = run(false);
        else baseline = run(false), elapsed = run(true);
        if (plain != spec) DIE("greedy mismatch on prompt %d", index);
        printf("%s\n  {\"ctx\": %zu, \"passes\": %u, \"drafted\": %u, \"accepted\": %u, "
               "\"acceptance\": %.6f, \"k1_tok_s\": %.3f, \"tok_s\": %.3f, \"speedup\": %.4f, \"tokens\": [",
               index++ ? "," : "", prompt.size(), stats.passes, stats.drafted, stats.accepted,
               stats.drafted ? (double)stats.accepted / stats.drafted : 0.0,
               plain.size() / baseline, spec.size() / elapsed, baseline / elapsed);
        for (size_t i = 0; i < spec.size(); i++) printf("%s%u", i ? "," : "", spec[i]);
        printf("]}");
    }
    if (!index || file.bad()) DIE("empty or unreadable prompt file");
    printf("]");
}

int run_model(const options &o) {
    char err[256];
    const double start = now();
    nabi_file *f = nabi_file_open(o.model, err, sizeof err);
    if (!f) DIE("%s", err);
    const bool three = nabi_file_has_3bit(nabi_file_info(f)), moe = nabi_file_info(f)->version == NABI_FILE_VERSION_MOE;
    if (moe && o.parity) DIE("--parity compares the matrices of dense models only");
    if (three && (o.weights || o.cache)) DIE("%s holds 3-bit weights: --weights and --cache do not apply", o.model);
    const char *const weights = three ? "file" : o.weights ? o.weights : "transcode";
    const bool from_file = three || !strcmp(weights, "transcode");
    checkpoint *ck = from_file ? nullptr : new checkpoint(weights), *against = o.against ? new checkpoint(o.against) : nullptr;
    if (ck && ck->panel > sizeof(nabi3_panel)) DIE("%s: 3.25-bit panels do not fit in the 3.125 bits of this build", weights);
    if (against && against->pool) DIE("--against needs an FP32, FP16 or BF16 checkpoint");
    const double t0 = now();
    model3 *w3 = new model3(f, ck, from_file ? std::string("transcode ") + o.model : weights, o.cache);
    const double built = now() - t0;

    size_t free0, free1, free2, total;
    CU(cudaSetDevice(0));
    cudaStream_t warm; /* the context exists after this */
    CU(cudaStreamCreate(&warm));
    CU(cudaMemGetInfo(&free0, &total));
    nabi_cuda_options c = {};
    c.path = o.model, c.vram_budget = o.budget, c.max_seq = o.max_seq, c.kv_quant = o.kv_quant;
    nabi_cuda *e = nabi_cuda_create(&c, err, sizeof err);
    if (!e) DIE("%s", err);
    e->qmax = NABI3_QMAX; /* also when the engine reads 2.125-bit panels itself */
    const double loaded = now() - start; /* open_engine() waits for the last copy */
    CU(cudaMemGetInfo(&free1, &total));

    const nabi_cuda_vram &m = e->mem;
    printf("{\"model\": \"%s\", \"weights\": \"%s\",\n", o.model, weights);
    printf(" \"params\": %.0f, \"bits_per_weight\": %.4f, \"weight_error\": %.4f, \"cached\": %s, \"build_seconds\": %.1f, "
           "\"load_seconds\": %.2f, \"act_qmax\": %d,\n",
           w3->params, 8.0 * (double)w3->bytes / w3->params, w3->error, w3->cached ? "true" : "false", built, loaded, NABI3_QMAX);
    printf(" \"vram\": {\"panels\": %zu, \"head\": %llu, \"norms\": %llu, \"weights\": %llu, \"scratch\": %llu, "
           "\"kv\": %llu, \"kv_tokens\": %llu, \"engine_total\": %llu, \"embed_on_host\": %llu, \"context_before\": %zu}",
           w3->bytes, (unsigned long long)m.head, (unsigned long long)m.norms, (unsigned long long)(w3->bytes + m.head + m.norms),
           (unsigned long long)m.scratch, (unsigned long long)m.kv, (unsigned long long)m.kv_tokens, (unsigned long long)m.total,
           (unsigned long long)m.embed_host, total - free0);
    if (o.parity) {
        printf(",\n \"parity\": [\n  ");
        check_parity(e, against ? against : ck && !ck->pool ? ck : nullptr);
        printf("]");
    }
    if (o.tokens) score_texts(e, o);
    if (o.spec) benchmark_spec(e, o);
    else if (!o.ctx.empty()) {
        printf(",\n \"steps\": [");
        for (size_t i = 0; i < o.ctx.size(); i++)
            for (int k : {1, 4}) {
                printf(i || k > 1 ? ",\n  " : "\n  ");
                time_steps(e, o.ctx[i], k, o.steps);
            }
        printf("]");
        if (!moe) { /* which experts to read is known only within a step */
            printf(",\n \"weights_only\": [\n  ");
            time_weights<1>(e);
            printf(",\n  ");
            time_weights<4>(e);
            printf("]");
        }
    }
    CU(cudaMemGetInfo(&free2, &total));
    printf(",\n \"device_used_after_load\": %zu, \"device_used_after_run\": %zu, \"device_total\": %zu}\n", total - free1, total - free2, total);
    nabi_cuda_destroy(e);
    cudaStreamDestroy(warm);
    delete w3;
    nabi_file_close(f);
    delete ck;
    delete against;
    return 0;
}

} /* namespace */

int main(int argc, char **argv) {
    options o;
    bool testing = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--test") { testing = true; continue; }
        if (a == "--parity") { o.parity = true; continue; }
        if (i + 1 == argc) DIE("%s: unknown or without a value", argv[i]);
        const char *v = argv[++i];
        if (a == "--model") o.model = v;
        else if (a == "--weights") o.weights = v;
        else if (a == "--against") o.against = v;
        else if (a == "--cache") o.cache = v;
        else if (a == "--tokens") o.tokens = v;
        else if (a == "--spec") o.spec = v;
        else if (a == "--stop") o.stop = strtoul(v, nullptr, 10);
        else if (a == "--dump") o.dump = v;
        else if (a == "--budget") o.budget = strtoull(v, nullptr, 10);
        else if (a == "--kv-quant") {
            if (strcmp(v, "q4") && strcmp(v, "q8") && strcmp(v, "fp16")) DIE("--kv-quant is fp16, q8 or q4");
            o.kv_quant = !strcmp(v, "q4") ? NABI_CUDA_KV_Q4 : !strcmp(v, "q8") ? NABI_CUDA_KV_Q8 : NABI_CUDA_KV_F16;
        }
        else if (a == "--max-seq") o.max_seq = strtoull(v, nullptr, 10);
        else if (a == "--steps") o.steps = std::max(1, atoi(v));
        else if (a == "--ctx") for (const char *p = v; p; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr) o.ctx.push_back(atoi(p));
        else DIE("%s: unknown option", a.c_str());
    }
    if (testing) return test();
    if (!o.model) DIE("--test or --model FILE is needed");
    return run_model(o);
}
