/*
 * nabi_cublas_load.cpp - cuBLAS, looked up when the program starts instead of linked, so that one binary also runs where no CUDA
 * toolkit is installed. Defines the three functions that nabi_qwen4_prefill.cuh calls. Not a part of the .cu file, where
 * cublas_v2.h declares them for the card as well.
 *
 * Looked for, in this order: $NABI_CUBLAS (the library or its directory), next to the program, the loader's own places, and the
 * usual directories of a toolkit. tools/nabi_qwen4.py also finds the nvidia-cublas-cu12 package of pip and sets NABI_CUBLAS.
 */
#include "nabi_cublas_load.h"

#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <string>
#include <vector>

#define NABI_CUBLASLT_SO "libcublasLt.so." NABI_TEXT(CUBLAS_VER_MAJOR)

static struct {
    decltype(&cublasCreate) create;
    decltype(&cublasSetStream) set_stream;
    /* C++ also has an overload with 64-bit sizes */
    cublasStatus_t (*gemm)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void *, const void *, cudaDataType, int, const void *, cudaDataType, int,
                           const void *, void *, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t);
} nabi_cublas;

extern "C" cublasStatus_t CUBLASWINAPI cublasCreate(cublasHandle_t *h) { return nabi_cublas.create(h); }
extern "C" cublasStatus_t CUBLASWINAPI cublasSetStream(cublasHandle_t h, cudaStream_t s) { return nabi_cublas.set_stream(h, s); }
extern "C" cublasStatus_t CUBLASWINAPI cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const void *alpha, const void *A,
                                                    cudaDataType At, int lda, const void *B, cudaDataType Bt, int ldb, const void *beta, void *C, cudaDataType Ct, int ldc,
                                                    cublasComputeType_t how, cublasGemmAlgo_t algo) {
    return nabi_cublas.gemm(h, ta, tb, m, n, k, alpha, A, At, lda, B, Bt, ldb, beta, C, Ct, ldc, how, algo);
}

std::string nabi_load_cublas() {
    std::vector<std::string> places;
    struct stat st;
    if (const char *own = getenv("NABI_CUBLAS")) {
        if (*own) places.push_back(!stat(own, &st) && S_ISDIR(st.st_mode) ? std::string(own) + "/" NABI_CUBLAS_SO : own);
    }
    char self[4096];
    const ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
    if (n > 0) {
        const std::string path(self, n);
        places.push_back(path.substr(0, path.rfind('/') + 1) + NABI_CUBLAS_SO);
    }
    places.push_back(NABI_CUBLAS_SO);
    for (const char *dir : {"/usr/local/cuda/lib64/", "/opt/cuda/lib64/", "/usr/lib/x86_64-linux-gnu/", "/usr/lib64/"}) places.push_back(std::string(dir) + NABI_CUBLAS_SO);
    for (const std::string &p : places) {
        const size_t slash = p.rfind('/');
        /* its other half is in the same directory, where the loader does not look by itself */
        if (slash != std::string::npos && !access(p.c_str(), R_OK)) dlopen((p.substr(0, slash + 1) + NABI_CUBLASLT_SO).c_str(), RTLD_NOW | RTLD_GLOBAL);
        void *lib = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) continue;
        nabi_cublas.create = (decltype(nabi_cublas.create))dlsym(lib, NABI_TEXT(cublasCreate));
        nabi_cublas.set_stream = (decltype(nabi_cublas.set_stream))dlsym(lib, NABI_TEXT(cublasSetStream));
        nabi_cublas.gemm = (decltype(nabi_cublas.gemm))dlsym(lib, NABI_TEXT(cublasGemmEx));
        if (nabi_cublas.create && nabi_cublas.set_stream && nabi_cublas.gemm) return p;
        dlclose(lib);
    }
    return "";
}
