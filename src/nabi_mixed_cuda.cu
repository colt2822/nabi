/*
 * nabi_mixed_cuda - 2.125-bit and 4-bit NABI panels in one CUDA engine.
 *
 *   nabi_mixed_cuda --test                     both formats, bit for bit against a scalar reference
 *   nabi_mixed_cuda --model FILE [options]     load a .nabi file with some matrices in 4 bits; JSON
 *       --wide none|transcode|DIR   where 4-bit weights come from: nowhere; the file's own 2.125-bit
 *                                   weights, which 4 bits hold exactly; or a Hugging Face checkpoint
 *       --policy layers|attention|PLAN  every fifth layer (20%); q, k, v, o of all layers (19%); or
 *                                   the "promoted" list in a JSON plan
 *       --budget BYTES --max-seq N  as in nabi_cuda_options
 *       --ctx A,B,.. --steps N      time N steps of k = 1 and k = 4 after A, B, .. cached tokens
 *       --parity                    real matrices against the checkpoint's FP32 products (needs DIR)
 *       --tokens FILE [--dump FILE] negative log-likelihood of texts: u32 count, lengths, tokens
 *
 * The engine is src/nabi_cuda_engine.cu, included as it is. Three names are replaced on the way in:
 * gemv_kernel becomes the kernel below, and the two lookups in the mapped file return a 4-bit tensor
 * for the chosen matrices. Memory plan, upload, attention, KV cache, head and sampler are the engine's.
 * With -DNABI_MIXED_STOCK nothing is replaced: that build measures the original engine.
 *
 * A 4-bit panel covers the same 32 rows x 128 inputs as a nabi_panel and takes exactly twice the
 * bytes: 4096 signed nibbles and one binary16 scale per row and 64 inputs, 4.25 bits per weight.
 * It uses the same activation codes, so matrices of both kinds can share one input and one launch.
 */
#include "nabi_cuda_ops.cuh"

#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

/* ---- format ----------------------------------------------------------------- */

/* code[w][r][band] are the 32 weights of row 8 * band + r for inputs 32w .. 32w + 31. Input
 * b + 8 * octet of those is in byte 4 * ((4 * (b & 1) + (b >> 1)) >> 1) + octet, in the high nibble
 * if b >> 1 is odd: masking a word gives the operand of one __dp4a against act::q.
 * The four bands of a row number are neighbours, so a warp reads whole 64-byte lines. */
struct alignas(64) nabi4_panel {
    uint8_t code[4][8][4][16];
    uint16_t scale[2][NABI_ROWS]; /* binary16, for inputs 0-63 and 64-127 */
};
static_assert(sizeof(nabi4_panel) == 2 * sizeof(nabi_panel), "the loader relies on this");

enum { IS_WIDE = 2, NABI4_DOT_MAX = 64 * 8 * NABI_QMAX }; /* bit 1 of matrix::is_i8; bit 0 is the engine's */

struct nibble { int byte, shift; };
nibble nabi4_at(int c) {
    const int b = c & 7, i = 4 * (b & 1) + (b >> 1);
    return {4 * (i >> 1) + ((c >> 3) & 3), i & 1 ? 4 : 0};
}
void nabi4_set(nabi4_panel *p, int r, int c, int w) {
    const nibble n = nabi4_at(c);
    uint8_t &b = p->code[c / 32][r & 7][r >> 3][n.byte];
    b = (uint8_t)((b & ~(15 << n.shift)) | (w & 15) << n.shift);
}
int nabi4_get(const nabi4_panel &p, int r, int c) {
    const nibble n = nabi4_at(c);
    const int v = p.code[c / 32][r & 7][r >> 3][n.byte] >> n.shift & 15;
    return v < 8 ? v : v - 16;
}

/* ---- kernel ------------------------------------------------------------------ */

/* Adds one 4-bit panel's rows 8 * band .. + 7 to sum. A nibble in the high half of a byte is
 * 16 times the weight as a signed byte; the integer sum is exact, so >> 4 is too. */
template <int K>
__device__ __forceinline__ void panel4_add(const nabi4_panel *__restrict__ p, int band,
                                           const act *__restrict__ a, float sum[8][K]) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int dot[8][K];
#pragma unroll
        for (int r = 0; r < 8; r++)
#pragma unroll
            for (int k = 0; k < K; k++) dot[r][k] = 0;
#pragma unroll
        for (int w = 2 * h; w < 2 * h + 2; w++) {
            int4 e[K], o[K];
#pragma unroll
            for (int k = 0; k < K; k++) {
                const int4 *q = (const int4 *)a[k].q[w];
                e[k] = q[0], o[k] = q[1];
            }
#pragma unroll
            for (int r = 0; r < 8; r++) {
                const uint4 c = *(const uint4 *)p->code[w][r][band];
#pragma unroll
                for (int k = 0; k < K; k++) {
                    int acc = dot[r][k];
                    acc = __dp4a((int)(c.x << 4 & 0xf0f0f0f0u), e[k].x, acc);
                    acc = __dp4a((int)(c.x & 0xf0f0f0f0u), e[k].y, acc);
                    acc = __dp4a((int)(c.y << 4 & 0xf0f0f0f0u), e[k].z, acc);
                    acc = __dp4a((int)(c.y & 0xf0f0f0f0u), e[k].w, acc);
                    acc = __dp4a((int)(c.z << 4 & 0xf0f0f0f0u), o[k].x, acc);
                    acc = __dp4a((int)(c.z & 0xf0f0f0f0u), o[k].y, acc);
                    acc = __dp4a((int)(c.w << 4 & 0xf0f0f0f0u), o[k].z, acc);
                    acc = __dp4a((int)(c.w & 0xf0f0f0f0u), o[k].w, acc);
                    dot[r][k] = acc;
                }
            }
        }
        const uint4 s = ((const uint4 *)p->scale[h])[band];
        float scale[8];
        half2_to_float(s.x, scale), half2_to_float(s.y, scale + 2);
        half2_to_float(s.z, scale + 4), half2_to_float(s.w, scale + 6);
#pragma unroll
        for (int k = 0; k < K; k++)
#pragma unroll
            for (int r = 0; r < 8; r++)
                sum[r][k] = __fmaf_rn((float)(dot[r][k] >> 4), scale[r] * a[k].ax, sum[r][k]);
    }
}

/* gemv_kernel of nabi_cuda_ops.cuh, except that every warp looks up the format of its matrix. */
template <int K, int OUT>
__global__ void mixed_gemv_kernel(job j, gemv_args a, const act *__restrict__ acts) {
    __shared__ float head[OUT == OUT_QKV ? K : 1][DIM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int split = lane >> 2, band = lane & 3;
    int o = blockIdx.x * (BLOCK / 32) + warp, mi = 0, before = 0;
    if (o >= j.outs) return; /* never in OUT_QKV: a head is four panels */
    while (o - before >= j.m[mi].outs) before += j.m[mi++].outs;
    o -= before;
    const matrix &m = j.m[mi];
    if (j.mask) acts += (size_t)mi * j.groups * KMAX;

    float sum[8][K], sq[K];
#pragma unroll
    for (int k = 0; k < K; k++) {
        sq[k] = 0;
#pragma unroll
        for (int r = 0; r < 8; r++) sum[r][k] = 0;
    }
    const int begin = j.groups * split / SPLITS, end = j.groups * (split + 1) / SPLITS;
    if (m.is_i8 & IS_WIDE) {
        const nabi4_panel *__restrict__ panels = (const nabi4_panel *)m.panels + o;
        for (int g = begin; g < end; g++) {
            const act *__restrict__ in = acts + g * KMAX;
            panel4_add<K>(panels + (size_t)g * m.outs, band, in, sum);
#pragma unroll
            for (int k = 0; k < K; k++) sq[k] += in[k].sq;
        }
    } else {
        const nabi_panel *__restrict__ panels = m.panels + o;
        for (int g = begin; g < end; g++) {
            const nabi_panel *__restrict__ p = panels + (size_t)g * m.outs;
            const act *__restrict__ in = acts + g * KMAX;
            int dot[8][K];
            panel_dot8<K>(p, band, in, dot);
            const uint4 h = ((const uint4 *)p->gamma)[band];
            float gamma[8];
            half2_to_float(h.x, gamma), half2_to_float(h.y, gamma + 2);
            half2_to_float(h.z, gamma + 4), half2_to_float(h.w, gamma + 6);
#pragma unroll
            for (int k = 0; k < K; k++) {
                const int4 tail = ((const int4 *)&in[k])[8]; /* sum, ax, sq */
                const float ax = __int_as_float(tail.y);
                sq[k] += __int_as_float(tail.z);
#pragma unroll
                for (int r = 0; r < 8; r++)
                    sum[r][k] = __fmaf_rn((float)(2 * dot[r][k] - 3 * tail.x), gamma[r] * ax, sum[r][k]);
            }
        }
    }

    for (int s = split; s < m.n_cols; s += SPLITS) { /* overlay, as in the engine */
        const size_t row = (size_t)s * m.outs * NABI_ROWS + o * NABI_ROWS + band * 8;
        float v[8];
        if (m.is_i8 & 1) {
            const uint2 b = *(const uint2 *)((const int8_t *)m.vals + row);
            const float scale = m.scale[s];
#pragma unroll
            for (int r = 0; r < 8; r++) v[r] = (float)(int8_t)((r < 4 ? b.x : b.y) >> (8 * (r & 3))) * scale;
        } else {
            const uint4 b = *(const uint4 *)((const uint16_t *)m.vals + row);
            half2_to_float(b.x, v), half2_to_float(b.y, v + 2);
            half2_to_float(b.z, v + 4), half2_to_float(b.w, v + 6);
        }
#pragma unroll
        for (int k = 0; k < K; k++) {
            const float x = a.raw[k * j.groups * NABI_COLS + m.cols[s]];
#pragma unroll
            for (int r = 0; r < 8; r++) sum[r][k] = __fmaf_rn(v[r], x, sum[r][k]);
        }
    }

#pragma unroll
    for (int h = 4; h < 32; h *= 2)
#pragma unroll
        for (int k = 0; k < K; k++) {
            sq[k] += __shfl_xor_sync(0xffffffffu, sq[k], h);
#pragma unroll
            for (int r = 0; r < 8; r++) sum[r][k] += __shfl_xor_sync(0xffffffffu, sum[r][k], h);
        }

    if (split == 0)
#pragma unroll
        for (int k = 0; k < K; k++) {
            const float scale = j.inv_n > 0 ? 1.0f / sqrtf(__fmaf_rn(sq[k], j.inv_n, j.eps)) : 1.0f;
            float *out = OUT == OUT_QKV ? &head[k][warp * NABI_ROWS + band * 8]
                                        : a.y + (size_t)(before * K + k * m.outs + o) * NABI_ROWS + band * 8;
#pragma unroll
            for (int r = 0; r < 8; r++) out[r] = sum[r][k] * scale;
        }
    if (OUT == OUT_QKV) {
        __syncthreads();
        if (warp < K) finish_head(a, head[warp], blockIdx.x, warp, lane);
    }
}

/* ---- 4-bit tensors in place of the file's ------------------------------------- */

struct wide_tensor {
    nabi_file_tensor t; /* the file's entry with twice the bytes */
    nabi4_panel *data = nullptr;
};
std::map<std::string, wide_tensor> wide; /* by tensor name; filled before the engine opens the file */

const nabi_file_tensor *mixed_file_find(const nabi_file *f, const char *name) {
    const auto w = wide.find(name);
    return w != wide.end() ? &w->second.t : nabi_file_find(f, name);
}
const void *mixed_file_data(const nabi_file *f, const nabi_file_tensor *t) {
    for (const auto &w : wide)
        if (&w.second.t == t) return w.second.data;
    return nabi_file_data(f, t);
}

} /* namespace */

#ifndef NABI_MIXED_STOCK
#define gemv_kernel mixed_gemv_kernel
#define nabi_file_find mixed_file_find
#define nabi_file_data mixed_file_data
#endif
#include "nabi_cuda_engine.cu"
#undef gemv_kernel
#undef nabi_file_find
#undef nabi_file_data

namespace {

#define DIE(...) (fprintf(stderr, "nabi_mixed_cuda: " __VA_ARGS__), fputc('\n', stderr), exit(1))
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

/* Least-squares scale for 64 weights in [-8, 7], from two starting points. Returns the squared error. */
double fit4(const float *x, int8_t *w, uint16_t *scale) {
    float peak = 0;
    for (int i = 0; i < 64; i++)
        if (fabsf(x[i]) > fabsf(peak)) peak = x[i];
    double best = INFINITY;
    for (int start = 0; start < 2; start++) {
        float s = start ? fabsf(peak) / 7 : peak / -8;
        for (int turn = 0; turn < 6; turn++) {
            const uint16_t h = nabi_f32_to_f16(s);
            const float f = nabi_f16_to_f32(h);
            int8_t c[64];
            double err = 0, wx = 0, ww = 0;
            for (int i = 0; i < 64; i++) {
                c[i] = f == 0 ? 0 : (int8_t)fmaxf(-8, fminf(7, rintf(x[i] / f)));
                const double d = x[i] - (double)c[i] * f;
                err += d * d, wx += (double)c[i] * x[i], ww += c[i] * c[i];
            }
            if (err < best) best = err, *scale = h, memcpy(w, c, 64);
            if (ww == 0) break;
            s = (float)(wx / ww);
        }
    }
    return best;
}

/* A Hugging Face checkpoint: only the tensor table and rows as floats. */
struct checkpoint {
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
            if (sscanf(body.c_str() + body.find('[', shape), "[%zu , %zu]", &rows, &cols) != 2) continue; /* norms */
            if (sscanf(body.c_str() + body.find('[', offsets), "[%llu , %llu]", &from, &to) != 2) continue;
            if (to < from || to > (uint64_t)st.st_size - 8 - n) DIE("%s: damaged offsets", path.c_str());
            if (to - from != rows * cols * (std::string(dtype) == "F32" ? 4 : 2)) continue;
            tensors[head.substr(begin + 1, end - begin - 1)] = {p + 8 + n + from, dtype, rows, cols};
        }
    }
    explicit checkpoint(const std::string &dir) {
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

/* Weights the file stores in 2.125 bits, exactly. */
void transcode(const nabi_panel &from, nabi4_panel *to) {
    uint8_t codes[NABI_ROWS][NABI_COLS];
    nabi_unpack_codes(&from, codes);
    for (int r = 0; r < NABI_ROWS; r++) {
        for (int c = 0; c < NABI_COLS; c++) nabi4_set(to, r, c, 2 * codes[r][c] - 3);
        to->scale[0][r] = to->scale[1][r] = from.gamma[r];
    }
}

/* The "promoted" array of a plan file, as text. */
std::string read_plan(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) DIE("--policy is layers, attention or a readable plan file");
    std::string text;
    char part[4096];
    for (size_t n; (n = fread(part, 1, sizeof part, f)) > 0;) text.append(part, n);
    fclose(f);
    const size_t key = text.find("\"promoted\""), open = text.find('[', key), end = text.find(']', open);
    if (key == std::string::npos || open == std::string::npos || end == std::string::npos) DIE("%s: no list of promoted matrices", path);
    return text.substr(open, end - open);
}

/* Adds one matrix to `wide`. Returns the relative Frobenius error against the checkpoint, or 0. */
double widen(const nabi_file *f, const std::string &name, const checkpoint *ck, bool hadamard) {
    const nabi_file_tensor *t = nabi_file_find(f, (name + ".nabi_panels").c_str());
    if (!t) DIE("%s is not in the file", name.c_str());
    wide_tensor &w = wide[name + ".nabi_panels"];
    w.t = *t;
    w.t.bytes = 2 * t->bytes;
    const size_t groups = t->cols / NABI_COLS, outs = t->rows / NABI_ROWS;
    if (posix_memalign((void **)&w.data, 4096, w.t.bytes)) DIE("out of memory");
    const nabi_panel *from = (const nabi_panel *)nabi_file_data(f, t);
    const checkpoint::tensor *source = ck ? &ck->get(name + ".weight", t->rows, t->cols) : nullptr;
    std::vector<double> err(outs), norm(outs);
    parallel(outs, [&](size_t o) {
        std::vector<float> x(t->cols);
        for (size_t g = 0; g < groups; g++) {
            memset(&w.data[g * outs + o], 0, sizeof(nabi4_panel));
            if (!source) transcode(from[g * outs + o], &w.data[g * outs + o]);
        }
        for (int r = 0; source && r < NABI_ROWS; r++) {
            checkpoint::row(*source, o * NABI_ROWS + r, x.data());
            for (size_t g = 0; g < groups; g++) {
                float *z = &x[g * NABI_COLS];
                if (hadamard) hadamard128(z); /* W x = (W H)(H x) */
                nabi4_panel &p = w.data[g * outs + o];
                for (int h = 0; h < 2; h++) {
                    int8_t c[64];
                    err[o] += fit4(z + 64 * h, c, &p.scale[h][r]);
                    for (int i = 0; i < 64; i++) nabi4_set(&p, r, 64 * h + i, c[i]), norm[o] += (double)z[64 * h + i] * z[64 * h + i];
                }
            }
        }
    });
    double e = 0, n = 0;
    for (size_t o = 0; o < outs; o++) e += err[o], n += norm[o];
    return n > 0 ? sqrt(e / n) : 0;
}

/* ---- scalar reference ------------------------------------------------------------ */

struct host_matrix { /* panels[groups][outs] of one format */
    const nabi_panel *narrow = nullptr;
    const nabi4_panel *wide = nullptr;
    size_t groups = 0, outs = 0;
    void weights(size_t g, size_t o, int8_t w[NABI_ROWS][NABI_COLS], float scale[2][NABI_ROWS]) const {
        uint8_t codes[NABI_ROWS][NABI_COLS];
        if (narrow) nabi_unpack_codes(&narrow[g * outs + o], codes);
        for (int r = 0; r < NABI_ROWS; r++) {
            for (int c = 0; c < NABI_COLS; c++)
                w[r][c] = (int8_t)(narrow ? 2 * codes[r][c] - 3 : nabi4_get(wide[g * outs + o], r, c));
            for (int h = 0; h < 2; h++)
                scale[h][r] = nabi_f16_to_f32(narrow ? narrow[g * outs + o].gamma[r] : wide[g * outs + o].scale[h][r]);
        }
    }
};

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
            ax[i] = nabi_quantize_activations(z, &q[i * NABI_COLS]);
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
    int max_dot = 0;            /* largest 4-bit dot product of 64 inputs */
};

/* [k][rows]. Integer products come from unpacked weights, one at a time: neither the packed layout
 * nor the kernel's nibble arithmetic is used. */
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
                int8_t w[NABI_ROWS][NABI_COLS];
                float scale[2][NABI_ROWS];
                m.weights(g, o, w, scale);
                for (int t = 0; t < in.k; t++) {
                    const int8_t *q = &in.q[(t * m.groups + g) * NABI_COLS];
                    const float ax = in.ax[t * m.groups + g];
                    for (int r = 0; r < NABI_ROWS; r++) {
                        const size_t at = t * rows + o * NABI_ROWS + r;
                        float &p = part[(t * NABI_ROWS + r) * SPLITS + i], plain = ref.f32[at];
                        int dot[2] = {};
                        for (int c = 0; c < NABI_COLS; c++) {
                            dot[c / 64] += w[r][c] * q[c];
                            plain += (w[r][c] * scale[c / 64][r]) * (q[c] * ax);
                        }
                        ref.f32[at] = plain;
                        for (int h = 0; h < 2; h++) ref.f64[at] += (double)dot[h] * scale[h][r] * ax;
                        if (m.narrow) p = fmaf((float)(dot[0] + dot[1]), scale[0][r] * ax, p);
                        for (int h = 0; m.wide && h < 2; h++) {
                            p = fmaf((float)dot[h], scale[h][r] * ax, p);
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

template <int KT, int OUT> void launch_gemv(const job &j, const gemv_args &g, const act *acts, cudaStream_t stream) {
    const int blocks = blocks_for(j.outs, BLOCK / 32);
#ifdef NABI_MIXED_STOCK
    gemv_kernel<KT, OUT><<<blocks, BLOCK, 0, stream>>>(j, g, acts);
#else
    mixed_gemv_kernel<KT, OUT><<<blocks, BLOCK, 0, stream>>>(j, g, acts);
#endif
}
void launch_plain(int k, const job &j, const gemv_args &g, const act *acts, cudaStream_t stream) {
    switch (k) {
    case 1: launch_gemv<1, OUT_PLAIN>(j, g, acts, stream); break;
    case 2: launch_gemv<2, OUT_PLAIN>(j, g, acts, stream); break;
    case 3: launch_gemv<3, OUT_PLAIN>(j, g, acts, stream); break;
    case 4: launch_gemv<4, OUT_PLAIN>(j, g, acts, stream); break;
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

struct shape { size_t groups; std::vector<int> outs; bool normed; }; /* outs < 0: 4-bit */

int test() {
    std::vector<shape> shapes = {{1, {-1}, false}, {3, {1, -1}, true}, {9, {-2, 1, -1}, true}, {17, {-3, -2}, false}};
#ifndef NABI_MIXED_SMALL_TEST
    shapes.insert(shapes.end(), {{40, {-160, 32, -32}, true}, {40, {160, -32, 32}, true}, {40, {-160}, false},
                                 {40, {544, -544}, true}, {40, {-544, -544}, true}, {136, {-160}, false}, {136, {160}, false}});
#endif
    cudaStream_t stream;
    CU(cudaSetDevice(0));
    CU(cudaStreamCreate(&stream));
    size_t rows4 = 0, rows2 = 0, bad4 = 0, bad2 = 0, control = 0;
    double worst = 0, worst_f32 = 0;
    int peak = 0;
    for (const shape &s : shapes) {
        inputs in(s.groups, KMAX);
        for (int8_t &q : in.q) q = (int8_t)((int)(random64() % (2 * NABI_QMAX + 1)) - NABI_QMAX);
        for (float &x : in.ax) x = 0.001f + 0.1f * uniform();
        for (float &x : in.sq) x = 100 * uniform();
        for (int c = 0; c < NABI_COLS; c++) in.q[c] = c & 1 ? NABI_QMAX : -NABI_QMAX; /* group 0 of input 0: rails */
        in.pack();

        job j = {};
        j.mats = (int32_t)s.outs.size(), j.groups = (int32_t)s.groups;
        j.inv_n = s.normed ? 1.0f / (float)(s.groups * NABI_COLS) : 0, j.eps = 1e-6f;
        std::vector<std::vector<uint64_t>> data(s.outs.size());
        std::vector<device_array *> on_device;
        std::vector<host_matrix> host(s.outs.size());
        for (size_t i = 0; i < s.outs.size(); i++) {
            const bool is_wide = s.outs[i] < 0;
            const size_t outs = (size_t)abs(s.outs[i]), n = s.groups * outs, bytes = n * (is_wide ? sizeof(nabi4_panel) : sizeof(nabi_panel));
            void *mem;
            if (posix_memalign(&mem, 64, bytes)) DIE("out of memory");
            for (size_t w = 0; w < bytes / 8; w++) ((uint64_t *)mem)[w] = random64(); /* any code bits are valid */
            for (size_t p = 0; p < n; p++) {
                uint16_t *scale = is_wide ? ((nabi4_panel *)mem)[p].scale[0] : ((nabi_panel *)mem)[p].gamma;
                for (int r = 0; r < (is_wide ? 64 : 32); r++) scale[r] = nabi_f32_to_f16((0.002f + 0.05f * uniform()) * (is_wide && r % 5 == 0 ? -1 : 1));
            }
            if (is_wide) /* row 0 of the first panel has the largest possible dot product with input 0 */
                for (int c = 0; c < NABI_COLS; c++) nabi4_set((nabi4_panel *)mem, 0, c, c & 1 ? -8 : 7), nabi4_set((nabi4_panel *)mem, 1, c, -8);
            on_device.push_back(new device_array(bytes));
            to_device(on_device.back()->p, mem, bytes, stream);
            j.m[i].panels = (const nabi_panel *)on_device.back()->p;
            j.m[i].outs = (int32_t)outs, j.m[i].is_i8 = is_wide ? IS_WIDE : 0;
            j.outs += (int32_t)outs;
            host[i].groups = s.groups, host[i].outs = outs;
            (is_wide ? *(const void **)&host[i].wide : *(const void **)&host[i].narrow) = mem;
        }
        if (s.groups > 1) { /* input 0, group 1: all codes at one rail against row 1 (all -8) */
            for (int c = 0; c < NABI_COLS; c++) in.q[NABI_COLS + c] = -NABI_QMAX;
            for (size_t i = 0; i < host.size(); i++)
                if (host[i].wide) {
                    nabi4_panel *p = (nabi4_panel *)&host[i].wide[host[i].outs];
                    for (int c = 0; c < NABI_COLS; c++) nabi4_set(p, 1, c, -8);
                    to_device(on_device[i]->p + host[i].outs * sizeof *p, p, sizeof *p, stream);
                }
            in.pack();
        }
        std::vector<reference> ref;
        for (const host_matrix &m : host) ref.push_back(refer(m, in, j.inv_n, j.eps)), peak = std::max(peak, ref.back().max_dot);
        for (int k = 1; k <= KMAX; k++) {
            const std::vector<float> y = run_job(j, in, k, stream);
            size_t at = 0;
            for (size_t i = 0; i < host.size(); i++) {
                const size_t n = k * host[i].outs * NABI_ROWS;
                (host[i].wide ? rows4 : rows2) += n;
                (host[i].wide ? bad4 : bad2) += bit_diff(&y[at], ref[i].bits.data(), n);
                worst = std::max(worst, rel_l2(&y[at], ref[i].f64.data(), n));
                worst_f32 = std::max(worst_f32, rel_l2(ref[i].f32.data(), ref[i].f64.data(), n));
                at += n;
            }
        }
        /* One flipped weight bit on the device must change its row and nothing else. */
        for (size_t i = 0; i < host.size() && !control; i++)
            if (host[i].wide) {
                nabi4_panel p = host[i].wide[0];
                p.code[2][5][3][9] ^= 0x20; /* row 29 */
                to_device(on_device[i]->p, &p, sizeof p, stream);
                const std::vector<float> y = run_job(j, in, 1, stream);
                size_t at = 0;
                for (size_t b = 0; b < i; b++) at += host[b].outs * NABI_ROWS;
                control = bit_diff(&y[at], ref[i].bits.data(), host[i].outs * NABI_ROWS) == 1 && memcmp(&y[at + 29], &ref[i].bits[29], 4) ? 1 : 2;
            }
        for (device_array *d : on_device) delete d;
        for (host_matrix &m : host) free(m.wide ? (void *)m.wide : (void *)m.narrow);
    }
    cudaStreamDestroy(stream);
    const bool ok = !bad4 && !bad2 && control == 1 && peak == NABI4_DOT_MAX;
    printf("{\"ok\": %s, \"outputs_4bit\": %zu, \"mismatches_4bit\": %zu, \"outputs_2bit\": %zu, \"mismatches_2bit\": %zu, "
           "\"max_dot_4bit\": %d, \"flipped_bit_caught\": %s, \"gpu_vs_f64\": %.3g, \"plain_f32_vs_f64\": %.3g}\n",
           ok ? "true" : "false", rows4, bad4, rows2, bad2, peak, control == 1 ? "true" : "false", worst, worst_f32);
    return ok ? 0 : 1;
}

/* ---- --model --------------------------------------------------------------------------- */

struct options {
    const char *model = nullptr, *wide = "none", *policy = "layers", *tokens = nullptr, *dump = nullptr;
    uint64_t budget = 7200000000ull, max_seq = 0;
    std::vector<int> ctx;
    int steps = 64;
    bool parity = false;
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
    nabi_cuda_reset(e);
    uint32_t t[KMAX], next[KMAX];
    double t0 = now();
    for (int at = 0; at < ctx; at += KMAX) {
        for (uint32_t &x : t) x = (uint32_t)(random64() % std::min(vocab, 100000u));
        need(e, nabi_cuda_step(e, t, KMAX, nullptr, nullptr, nullptr));
    }
    CU(cudaStreamSynchronize(e->stream));
    const double fill = now() - t0;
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
           *std::max_element(ms.begin(), ms.end()), ctx ? ctx / fill : 0.0);
}

/* The weight products alone, on the codes the last step left behind. */
template <int KT> void time_weights(nabi_cuda *e) {
    const buffers &b = e->b;
    gemv_args g = {};
    g.step = (const step_info *)b.step, g.q = b.q, g.eps = e->eps;
    g.kv = {e->kv, e->mem.kv_page / 2, (int32_t)e->d.kv_heads, (int32_t)e->d.heads};
    const char *const names[5] = {"qkv", "o", "gate_up", "down", "all"};
    for (int part = 0; part < 5; part++) {
        double bytes[2] = {}, best = INFINITY;
        for (int rep = 0; rep < 8; rep++) {
            bytes[0] = bytes[1] = 0;
            CU(cudaStreamSynchronize(e->stream));
            const double t0 = now();
            for (size_t l = 0; l < e->layers.size(); l++) {
                layer &w = e->layers[l];
                job *const all[4] = {&w.qkv, &w.o, &w.gate_up, &w.down};
                g.layer = (int32_t)l, g.norm_q = w.norm[NORM_Q], g.norm_k = w.norm[NORM_K];
                for (int i = 0; i < 4; i++) {
                    if (part < 4 && part != i) continue;
                    g.y = i == 2 ? b.gate_up : b.n;
                    if (i) launch_gemv<KT, OUT_PLAIN>(*all[i], g, b.acts, e->stream);
                    else launch_gemv<KT, OUT_QKV>(*all[i], g, b.acts, e->stream);
                    for (int m = 0; m < all[i]->mats; m++) {
                        const bool is_wide = all[i]->m[m].is_i8 & IS_WIDE;
                        bytes[is_wide] += (double)all[i]->m[m].outs * all[i]->groups * (is_wide ? sizeof(nabi4_panel) : sizeof(nabi_panel));
                    }
                }
            }
            CU(cudaStreamSynchronize(e->stream));
            if (rep) best = std::min(best, now() - t0);
        }
        CU(cudaGetLastError());
        printf("%s{\"k\": %d, \"part\": \"%s\", \"ms\": %.3f, \"gb_s\": %.1f, \"bytes_2bit\": %.0f, \"bytes_4bit\": %.0f}",
               part ? ",\n  " : "", KT, names[part], best * 1e3, (bytes[0] + bytes[1]) / best / 1e9, bytes[0], bytes[1]);
    }
}

/* Every matrix of a 4-bit layer and of the 2.125-bit layer before it, as resident on the device. */
void check_parity(nabi_cuda *e, const checkpoint &ck) {
    size_t first_wide = 0;
    while (first_wide < e->d.layers && !(e->layers[first_wide].qkv.m[0].is_i8 & IS_WIDE)) first_wide++;
    if (first_wide == e->d.layers) DIE("--parity needs a 4-bit layer");
    bool comma = false;
    for (size_t l = first_wide ? first_wide - 1 : 0; l <= first_wide; l++)
        for (int i = 0; i < N_PROJ; i++) {
            const std::string name = projection_name(l, i);
            const job &all = *jobs_of(e->layers[l], i);
            job j = {}; /* this matrix alone, without RMSNorm */
            j.m[0] = all.m[place_in_job(i)];
            j.mats = 1, j.outs = j.m[0].outs, j.groups = all.groups;
            host_matrix m;
            m.groups = (size_t)j.groups, m.outs = (size_t)j.outs;
            const auto w = wide.find(name + ".nabi_panels");
            if (w != wide.end()) m.wide = w->second.data;
            else m.narrow = (const nabi_panel *)nabi_file_data(e->file, nabi_file_find(e->file, (name + ".nabi_panels").c_str()));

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
            const checkpoint::tensor &t = ck.get(name + ".weight", rows, cols);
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
            printf("%s{\"matrix\": \"%s\", \"bits\": %s, \"outputs\": %zu, \"bit_mismatches\": %zu, \"gpu_vs_dequantized_f32\": %.3g, "
                   "\"gpu_vs_dequantized_f64\": %.3g, \"dequantized_f32_vs_f64\": %.3g, \"gpu_vs_original_f32\": %.4f, \"original_f32_vs_f64\": %.3g}",
                   comma ? ",\n  " : "", name.c_str(), m.wide ? "4.25" : "2.125", 10 * rows, bad, rel_l2(y.data(), ref.f32.data(), y.size()),
                   rel_l2(y.data(), ref.f64.data(), y.size()), rel_l2(ref.f32.data(), ref.f64.data(), y.size()),
                   rel_l2(y.data(), truth32.data(), y.size()), rel_l2(truth32.data(), truth.data(), y.size()));
            comma = true;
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

int run_model(const options &o) {
    char err[256];
    nabi_file *f = nabi_file_open(o.model, err, sizeof err);
    if (!f) DIE("%s", err);
    const nabi_file_header h = *nabi_file_info(f);
    if (nabi_file_has_3bit(&h)) DIE("%s holds 3-bit weights already", o.model);
    const bool hadamard = h.flags & NABI_FILE_HADAMARD, from_file = !strcmp(o.wide, "transcode"), none = !strcmp(o.wide, "none");
    const bool by_layer = !strcmp(o.policy, "layers"), by_plan = !by_layer && strcmp(o.policy, "attention");
    const std::string plan = by_plan ? read_plan(o.policy) : "";
#ifdef NABI_MIXED_STOCK
    if (!none) DIE("this build has the original kernels only");
#endif
    checkpoint *ck = none || from_file ? nullptr : new checkpoint(o.wide);
    if (o.parity && !ck) DIE("--parity needs --wide DIR");

    const double t0 = now();
    double params[2] = {}, bytes[2] = {}, worst = 0, mean = 0;
    for (size_t l = 0; l < h.n_layers; l++)
        for (int i = 0; i < N_PROJ; i++) {
            const std::string name = projection_name(l, i);
            const nabi_file_tensor *t = nabi_file_find(f, (name + ".nabi_panels").c_str());
            if (!t) DIE("%s: missing", name.c_str());
            const bool pick = !none && (by_plan ? plan.find('"' + name + '"') != std::string::npos
                                        : by_layer ? l % 5 == 2 % std::min(5u, h.n_layers) : i <= O);
            if (pick) {
                const double rel = widen(f, name, ck, hadamard);
                worst = std::max(worst, rel), mean += rel * (double)(t->rows * t->cols);
            }
            params[pick] += (double)(t->rows * t->cols), bytes[pick] += (double)t->bytes * (pick ? 2 : 1);
        }
    const double built = now() - t0;

    size_t free0, free1, free2, total;
    CU(cudaSetDevice(0));
    cudaStream_t warm; /* the context exists after this */
    CU(cudaStreamCreate(&warm));
    CU(cudaMemGetInfo(&free0, &total));
    nabi_cuda_options c = {};
    c.path = o.model, c.vram_budget = o.budget, c.max_seq = o.max_seq;
    nabi_cuda *e = nabi_cuda_create(&c, err, sizeof err);
    if (!e) DIE("%s", err);
    for (size_t l = 0; l < e->d.layers; l++)
        for (int i = 0; i < N_PROJ; i++)
            if (wide.count(projection_name(l, i) + ".nabi_panels")) jobs_of(e->layers[l], i)->m[place_in_job(i)].is_i8 |= IS_WIDE;
    /* The engine takes the extra bytes for an overlay and would keep a copy of every input for it. */
    if (!wide.empty()) e->b.raw = nullptr;
    CU(cudaMemGetInfo(&free1, &total));

    printf("{\"model\": \"%s\", \"wide\": \"%s\", \"policy\": \"%s\",\n", o.model, o.wide, o.policy);
    printf(" \"params_2bit\": %.0f, \"params_4bit\": %.0f, \"share_4bit\": %.4f, \"bits_per_weight\": %.4f,\n", params[0], params[1],
           params[1] / (params[0] + params[1]), 8 * (bytes[0] + bytes[1]) / (params[0] + params[1]));
    if (ck) printf(" \"weight_error_4bit_mean\": %.4f, \"weight_error_4bit_max\": %.4f,\n", mean / params[1], worst);
    printf(" \"quantize_seconds\": %.1f,\n", built);
    const nabi_cuda_vram &m = e->mem;
    printf(" \"vram\": {\"panels_2bit\": %.0f, \"panels_4bit\": %.0f, \"head\": %llu, \"norms\": %llu, \"weights\": %.0f, \"scratch\": %llu, "
           "\"kv\": %llu, \"kv_tokens\": %llu, \"engine_total\": %llu, \"embed_on_host\": %llu, \"context_before\": %zu",
           bytes[0], bytes[1], (unsigned long long)m.head, (unsigned long long)m.norms, bytes[0] + bytes[1] + (double)(m.head + m.norms),
           (unsigned long long)m.scratch, (unsigned long long)m.kv, (unsigned long long)m.kv_tokens, (unsigned long long)m.total,
           (unsigned long long)m.embed_host, total - free0);

    if (o.parity) {
        printf("},\n \"parity\": [\n  ");
        check_parity(e, *ck);
        printf("]");
    } else {
        printf("}");
    }
    if (o.tokens) score_texts(e, o);
    if (!o.ctx.empty()) {
        printf(",\n \"steps\": [");
        for (size_t i = 0; i < o.ctx.size(); i++)
            for (int k : {1, 4}) {
                printf(i || k > 1 ? ",\n  " : "\n  ");
                time_steps(e, o.ctx[i], k, o.steps);
            }
        printf("],\n \"weights_only\": [\n  ");
        time_weights<1>(e);
        printf(",\n  ");
        time_weights<4>(e);
        printf("]");
    }
    CU(cudaMemGetInfo(&free2, &total));
    printf(",\n \"device_used_after_load\": %zu, \"device_used_after_run\": %zu, \"device_total\": %zu}\n", total - free1, total - free2, total);
    nabi_cuda_destroy(e);
    cudaStreamDestroy(warm);
    for (auto &w : wide) free(w.second.data);
    nabi_file_close(f);
    delete ck;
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
        else if (a == "--wide") o.wide = v;
        else if (a == "--policy") o.policy = v;
        else if (a == "--tokens") o.tokens = v;
        else if (a == "--dump") o.dump = v;
        else if (a == "--budget") o.budget = strtoull(v, nullptr, 10);
        else if (a == "--max-seq") o.max_seq = strtoull(v, nullptr, 10);
        else if (a == "--steps") o.steps = std::max(1, atoi(v));
        else if (a == "--ctx") for (const char *p = v; p; p = strchr(p, ',') ? strchr(p, ',') + 1 : nullptr) o.ctx.push_back(atoi(p));
        else DIE("%s: unknown option", a.c_str());
    }
#ifdef NABI_MIXED_STOCK
    if (testing) DIE("this build has the original kernels only");
#else
    if (testing) return test();
#endif
    if (!o.model) DIE("--test or --model FILE is needed");
    return run_model(o);
}
