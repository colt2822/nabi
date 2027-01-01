CC      ?= cc
PYTHON  ?= python3
CFLAGS  ?= -O3 -Wall -Wextra
# The CPU engine needs AVX2, FMA and F16C on x86-64.
SIMD    := $(if $(filter x86_64,$(shell uname -m)),-mavx2 -mfma -mf16c)
BASE    := -std=c11 -D_GNU_SOURCE -Iinclude

# GPU targets are separate: `make nabi` and `make test` never need a CUDA toolkit.
# sm_61 is Pascal (Tesla P40, GTX 10-series); sm_86 is Ampere and also runs on RTX 40 (sm_89).
# Other generations need their own -gencode, such as sm_75 for RTX 20.
# CUDA 13 dropped Pascal, so use a 12.x toolkit. nvcc 12.0 needs g++ 12 or older:
#   make cuda-engine NVCCFLAGS='-O3 -gencode arch=compute_61,code=sm_61 -ccbin g++-12'
NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -gencode arch=compute_61,code=sm_61 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89

BUILD    := build
CLI      := $(BUILD)/nabi
CUDA_LIB := $(BUILD)/libnabi_cuda.so
HEADERS  := $(wildcard include/*.h)
C_TESTS  := $(BUILD)/test_nabi $(BUILD)/test_nabi_portable $(BUILD)/test_nabi_tiered
RUN_C    := $(notdir $(C_TESTS:%=%.run))
RUN_PY   := $(patsubst tests/%.py,%.run,$(wildcard tests/test_*.py))

.PHONY: all nabi cuda-engine nabi-cuda qwen4-cuda cuda-test test clean $(RUN_C) $(RUN_PY)

all: nabi

# The command-line program. It needs no Python at run time.
nabi: $(CLI)

CLI_SRC := $(addprefix src/nabi_,cli.c tok.c run.c kv_vault.c kv_quant.c ngram.c block_runner.c 3bit_cpu.c kernel.c)
$(CLI): $(CLI_SRC) $(HEADERS) Makefile | $(BUILD)
	$(CC) $(BASE) -DNABI_CLI_TOK $(SIMD) $(CFLAGS) -fopenmp -pthread $(CLI_SRC) -o $@ -Wl,-rpath,'$$ORIGIN' -ldl -lz -lm

# The GPU engine, for build/nabi and the Python tools with --backend cuda. Building needs nvcc but no GPU.
cuda-engine: $(CUDA_LIB)
nabi-cuda: nabi cuda-engine

# Standalone Qwen4 v5 runner. Build for one card, e.g. QWEN4_ARCH=89 for RTX 4090, or for several at once, as the release does:
#   make -B qwen4-cuda QWEN4_ARCH='80 86 89 120'
QWEN4_ARCH  ?= 86
QWEN4_FLAGS ?= $(if $(filter 61,$(QWEN4_ARCH)),-DNABI_QWEN4_SM61)
# Prompts in chunks use cuBLAS and tensor cores; the sm_61 build has neither. cuBLAS is loaded when the program starts, not linked.
QWEN4_SRC   = src/nabi_qwen4_cuda.cu $(if $(findstring NABI_QWEN4_SM61,$(QWEN4_FLAGS)),,src/nabi_cublas_load.cpp)
QWEN4_HEADERS := src/nabi_qwen4_session.h src/nabi_qwen4_warm.h src/nabi_qwen4_prefill.cuh src/nabi_qwen4_prokv.cuh src/nabi_qwen4_ops.cuh src/nabi_qwen4_moe_fast.cuh \
                 src/nabi_qwen4_sample.cuh src/nabi_cublas_load.h src/nabi_225bit_cuda.cuh src/nabi3_cuda_ops.cuh src/nabi_cuda_ops.cuh
qwen4-cuda: $(BUILD)/nabi_qwen4_cuda

$(BUILD)/nabi_qwen4_cuda: $(QWEN4_SRC) $(QWEN4_HEADERS) $(HEADERS) Makefile | $(BUILD)
	$(NVCC) -std=c++17 -O3 $(foreach a,$(QWEN4_ARCH),-gencode arch=compute_$(a),code=sm_$(a)) \
	    -DNABI_QWEN4_ARCHS='"$(strip $(QWEN4_ARCH))"' $(QWEN4_FLAGS) $(QWEN4_CC) -Iinclude $(QWEN4_SRC) -lz -ldl -o $@

$(BUILD)/cuda_%.o: src/nabi_%.c $(HEADERS) Makefile | $(BUILD)
	$(CC) $(BASE) $(CFLAGS) -fPIC -c $< -o $@

CUDA_SRC := src/nabi_cuda_engine.cu src/nabi_spec_cuda.cu
CUDA_HEADERS := src/nabi_cuda_ops.cuh src/nabi3_cuda_ops.cuh src/nabi_moe_cuda_ops.cuh
CUDA_OBJ := $(addprefix $(BUILD)/cuda_,kv_vault.o ngram.o kernel.o block_runner.o 3bit_cpu.o)
$(CUDA_LIB): $(CUDA_SRC) $(CUDA_HEADERS) $(CUDA_OBJ) $(HEADERS) Makefile
	$(NVCC) -std=c++17 -DNABI_ENABLE_VAULT $(NVCCFLAGS) -Xcompiler -fPIC,-pthread -shared -Xlinker -Bsymbolic -Iinclude \
	    $(CUDA_SRC) $(CUDA_OBJ) -lcrypto -lz -o $@

# Kernels on the installed GPUs, bit for bit against the C reference. No model needed.
$(BUILD)/nabi_cuda: src/nabi_cuda.cu $(CUDA_OBJ) $(HEADERS) Makefile
	$(NVCC) $(NVCCFLAGS) -Iinclude $< $(addprefix $(BUILD)/cuda_,kernel.o block_runner.o 3bit_cpu.o) -o $@

$(BUILD)/nabi_3bit_cuda: src/nabi_3bit_cuda.cu $(CUDA_SRC) $(CUDA_HEADERS) $(CUDA_OBJ) $(HEADERS) Makefile
	$(NVCC) -std=c++17 -DNABI_ENABLE_VAULT $(NVCCFLAGS) -Iinclude $< $(CUDA_OBJ) -lcrypto -lz -o $@

cuda-test: $(BUILD)/nabi_cuda $(BUILD)/nabi_3bit_cuda
	$(BUILD)/nabi_cuda --test
	$(BUILD)/nabi_3bit_cuda --test

# Every test file is a target of its own, so `make -j2 test` runs them side by side.
test: $(RUN_C) $(RUN_PY)

$(BUILD)/test_nabi: tests/test_nabi.c src/nabi_kernel.c $(HEADERS) Makefile | $(BUILD)
	$(CC) $(BASE) $(SIMD) $(CFLAGS) -pthread $(filter %.c,$^) -o $@ -lm

# The fallback on its own, without intrinsics.
$(BUILD)/test_nabi_portable: tests/test_nabi.c src/nabi_kernel.c $(HEADERS) Makefile | $(BUILD)
	$(CC) $(BASE) $(CFLAGS) -DNABI_NO_SIMD $(filter %.c,$^) -o $@ -lm

$(BUILD)/test_nabi_tiered: tests/test_nabi_tiered.c $(HEADERS) Makefile | $(BUILD)
	$(CC) $(BASE) $(CFLAGS) $< -o $@ -lm

$(RUN_C): %.run: $(BUILD)/%
	$<

$(RUN_PY): %.run: tests/%.py $(CLI)
	$(PYTHON) -B -m unittest discover -s tests -p '$(<F)'

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)
