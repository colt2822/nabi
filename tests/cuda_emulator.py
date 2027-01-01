"""The few CUDA declarations the kernel tests need on a CPU: every thread of a warp is a fiber, and a lane that misses a shuffle or
a barrier is an error. Headers for a host C++ compiler, used by test_nabi_qwen4_prefill.py."""

CUDA_RUNTIME_H = r"""
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>
#include <sanitizer/asan_interface.h>

#define __global__ static
#define __device__ static
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)

struct uint2 { unsigned x, y; } __attribute__((aligned(8)));
struct uint4 { unsigned x, y, z, w; } __attribute__((aligned(16)));
struct int4 { int x, y, z, w; } __attribute__((aligned(16)));
struct float2 { float x, y; } __attribute__((aligned(8)));
struct float4 { float x, y, z, w; } __attribute__((aligned(16)));
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

/* ---- threads as fibers ---- */
struct dim3 { int x; };
static dim3 blockIdx, threadIdx, blockDim, gridDim;

#define HOST_DIE(...) (fprintf(stderr, "emulator: " __VA_ARGS__), fputc('\n', stderr), exit(3))
/* Saves the callee-saved registers and changes stacks: swapcontext() without its system calls. */
extern "C" void host_switch(void **from, void *to);
__asm__(".pushsection .text\n.p2align 4\n.weak host_switch\n.type host_switch,@function\nhost_switch:\n"
        "push %rbp; push %rbx; push %r12; push %r13; push %r14; push %r15\n"
        "mov %rsp, (%rdi); mov %rsi, %rsp\n"
        "pop %r15; pop %r14; pop %r13; pop %r12; pop %rbx; pop %rbp; ret\n.popsection\n");
struct host_fiber {
    void *at; /* saved stack pointer */
    std::vector<char> stack;
    bool done;
    unsigned shuffles, barriers;
    unsigned slot[2]; /* of the last two shuffles: a lane is at most one ahead */
};
struct host_gate { unsigned arrived, open; int tag; };
static std::vector<host_fiber> host_fibers(1024);
static host_gate host_warp[32], host_block;
static void *host_main;
static bool host_progress;
static void (*host_body)(const void *);
static const void *host_arg;

static void host_yield() { host_switch(&host_fibers[threadIdx.x].at, host_main); }
static void host_entry() {
    host_body(host_arg);
    host_fibers[threadIdx.x].done = host_progress = true;
    host_yield();
}
static void host_wait(host_gate &g, unsigned turn, unsigned all, int tag) {
    if (g.arrived && g.tag != tag) HOST_DIE("lanes of a warp shuffle over different distances");
    g.tag = tag;
    host_progress = true;
    if (++g.arrived == all) g.arrived = 0, g.open = turn;
    while (g.open < turn) host_yield();
}
static void host_run_block(int threads) {
    for (host_gate &g : host_warp) g = host_gate{};
    host_block = host_gate{};
    for (int t = 0; t < threads; t++) {
        host_fiber &f = host_fibers[t];
        f.stack.resize(1 << 16);
        f.done = false;
        f.shuffles = f.barriers = 0;
        void **top = (void **)(((uintptr_t)f.stack.data() + f.stack.size()) & ~(uintptr_t)15);
        for (int i = 1; i <= 8; i++) top[-i] = nullptr;
        top[-2] = (void *)host_entry; /* below it: six registers */
        f.at = top - 8;
    }
    for (bool left = true; left;) {
        left = host_progress = false;
        for (int t = 0; t < threads; t++) {
            if (host_fibers[t].done) continue;
            left = true;
            threadIdx.x = t;
            host_switch(&host_main, host_fibers[t].at);
        }
        if (left && !host_progress) HOST_DIE("a lane missed a shuffle or a barrier");
    }
}
template <class F> static void host_launch(int blocks, int threads, const F &f) {
    if (threads % 32 || threads > 1024) HOST_DIE("block size");
    gridDim.x = blocks, blockDim.x = threads;
    host_body = [](const void *p) { (*(const F *)p)(); };
    host_arg = &f;
    for (int b = 0; b < blocks; b++) blockIdx.x = b, host_run_block(threads);
    host_arg = nullptr;
}
#define HOST_LAUNCH(blocks, threads, ...) host_launch(blocks, threads, [&] { __VA_ARGS__; })

static inline void __syncthreads() {
    host_wait(host_block, ++host_fibers[threadIdx.x].barriers, blockDim.x, 0);
}
template <class T> static inline T __shfl_xor_sync(unsigned mask, T v, int distance) {
    static_assert(sizeof(T) == 4, "32-bit shuffles only");
    if (mask != 0xffffffffu) HOST_DIE("partial shuffle mask");
    const int t = threadIdx.x;
    const unsigned turn = ++host_fibers[t].shuffles;
    memcpy(&host_fibers[t].slot[turn & 1], &v, 4);
    host_wait(host_warp[t / 32], turn, 32, distance);
    memcpy(&v, &host_fibers[t ^ distance].slot[turn & 1], 4);
    return v;
}
static inline void __syncwarp() {
    host_wait(host_warp[threadIdx.x / 32], ++host_fibers[threadIdx.x].shuffles, 32, 0);
}
static inline void __threadfence() {}
template <class T> static inline T atomicAdd(T *p, T v) { T old = *p; *p += v; return old; }
template <class T> static inline T atomicMax(T *p, T v) { T old = *p; if (v > *p) *p = v; return old; }
template <class T> static inline T atomicOr(T *p, T v) { T old = *p; *p |= v; return old; }

static inline int __dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; i++) c += (int8_t)((unsigned)a >> (8 * i)) * (int8_t)((unsigned)b >> (8 * i));
    return c;
}
static inline unsigned __byte_perm(unsigned x, unsigned y, unsigned s) {
    const uint64_t both = (uint64_t)y << 32 | x;
    unsigned r = 0;
    for (int i = 0; i < 4; i++) r |= (unsigned)((both >> (8 * ((s >> (4 * i)) & 7))) & 255) << (8 * i);
    return r;
}
static inline float __int_as_float(int u) { float f; memcpy(&f, &u, 4); return f; }
static inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
static inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }

/* ---- runtime: copies happen at once ---- */
typedef int cudaError_t;
typedef int *cudaStream_t, *cudaEvent_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
struct cudaDeviceProp { int major, minor; };
static uint64_t host_vram, host_vram_calls;
static bool host_red_zones; /* see guarded_take() */
static std::map<void *, size_t> host_sizes;

static inline const char *cudaGetErrorString(cudaError_t) { return "emulated error"; }
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
static inline cudaError_t cudaSetDevice(int d) { return d; }
static inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int) {
    const char *sm = getenv("HOST_CUDA_SM"); /* 61: the launches for a P40 */
    const int v = sm ? atoi(sm) : 86;
    *p = {v / 10, v % 10};
    return 0;
}
static inline cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total) {
    const char *fake = getenv("HOST_CUDA_FREE_BYTES");
    *total = (size_t)8 << 30;
    *free_bytes = (fake ? strtoull(fake, nullptr, 10) : *total) - host_vram;
    return 0;
}
static inline cudaError_t cudaMallocHost(void **p, size_t n) {
    *p = aligned_alloc(4096, (n + 4095) / 4096 * 4096);
    return *p ? memset(*p, 0xff, n), cudaSuccess : cudaErrorMemoryAllocation;
}
static inline cudaError_t cudaMalloc(void **p, size_t n) {
    host_vram += n, host_vram_calls++;
    if (posix_memalign(p, 256, n)) return cudaErrorMemoryAllocation;
    memset(*p, 0xff, n);
    host_sizes[*p] = n;
    return cudaSuccess;
}
static inline cudaError_t cudaFree(void *p) { host_vram -= host_sizes[p]; free(p); return 0; }
static inline cudaError_t cudaFreeHost(void *p) { free(p); return 0; }
static inline cudaError_t cudaStreamCreate(cudaStream_t *s) { *s = new int; return 0; }
static inline cudaError_t cudaStreamDestroy(cudaStream_t s) { delete s; return 0; }
static inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
static inline cudaError_t cudaEventCreate(cudaEvent_t *e) { *e = new int; return 0; }
static inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return 0; }
static inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
static inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return 0; }
static inline cudaError_t cudaMemcpyAsync(void *d, const void *s, size_t n, cudaMemcpyKind, cudaStream_t) {
    memcpy(d, s, n);
    return 0;
}
static inline cudaError_t cudaMemsetAsync(void *p, int v, size_t n, cudaStream_t) { memset(p, v, n); return 0; }
"""

CUDA_FP16_H = r"""
#pragma once
#include "cuda_runtime.h"
extern "C" float nabi_f16_to_f32(uint16_t);
extern "C" uint16_t nabi_f32_to_f16(float);
struct __half { uint16_t v; };
struct __half2 { uint16_t x, y; } __attribute__((aligned(4)));
static inline float __half2float(__half h) { return nabi_f16_to_f32(h.v); }
static inline float2 __half22float2(__half2 h) { return {nabi_f16_to_f32(h.x), nabi_f16_to_f32(h.y)}; }
static inline __half __float2half_rn(float f) { return {nabi_f32_to_f16(f)}; }
"""
