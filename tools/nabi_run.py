#!/usr/bin/env python3
"""Stream text from a .nabi model (src/nabi_run.c): Qwen3, Llama 3 or Mistral 7B. Standard library only.

    python3 tools/nabi_run.py --nabi model.nabi --tokenizer DIR --prompt "Hello" --chat
    python3 tools/nabi_run.py --nabi model.nabi --prompt-ids 1,2,3 --bench
    python3 tools/nabi_run.py --nabi model.nabi --prompt "Hello" --backend cuda     # after `make cuda-engine`
    python3 tools/nabi_run.py --nabi model.nabi --prompt "Hello" --backend cuda --spec
    python3 tools/nabi_run.py --plan-14b --kv-budget-mb 240

--embed / --head name an embed_head.safetensors file (or its directory), or a raw file of ggml
blocks. They are only needed if the .nabi file does not contain these two tables.

The KV cache never exceeds --kv-budget-mb (1 MB = 10^6 bytes). When it is full, generation
stops, unless --bitrip-kv lets the Bitrip-KV controller move 64-token pages to host RAM.
That makes attention approximate: tokens decoded while a page is away do not see it, and
bringing the page back does not repair what was computed without it.

--backend cuda runs the whole model on one GPU (src/nabi_cuda_engine.cu); only the embedding stays in
host RAM. --vram-target-gb is then a hard limit, and the KV cache gets what it leaves, up to
--kv-budget-mb. The file must hold a Q8_0 head, and --bitrip-kv, --embed, --head and an F32 cache are
refused. The same --seed gives other text than on the CPU. CUDA_VISIBLE_DEVICES picks the card. There
is no silent fallback: without a usable GPU, or with a part of the model missing from it, it is an error.
A warning says when KV pages can move over PCIe (--hot-tokens) or the driver seems to have placed part of the
allocation in host RAM. The default is --backend cpu, with a warning if an NVIDIA GPU is left unused.

The sampling defaults are those Qwen recommends for Qwen3 in thinking mode: temperature 0.6, top-p 0.95,
top-k 20 and min-p 0, which is off; the engines have no min-p.

The CPU and GPU engines read 2.125-bit (version 1), 3.125-bit and 3.25-bit (version 3 dense or version 4 MoE) files.
On CUDA, --vram-target-gb defaults to 4.6 for v1, 7.2 for v3 and 17 for v4.

--spec guesses up to three tokens per pass by looking up the last ones earlier in the text, and keeps those
the model would have chosen. The output is the same with any sampling options, seed included. It is faster on
text that repeats itself, such as edits, code and quotes, and changes little elsewhere.

--self-spec drafts with the outer half of CPU v3/v4 blocks. The full model checks each guess.
Both modes report accepted / drafted as acceptance_rate, or zero for no drafts.

--draft-model FILE uses a second CUDA engine instead of prompt lookup. Both files must use the same
token IDs. An explicit --vram-target-gb caps the combined allocations. Without it each file uses its
format default. The draft must support the target context and adds its own KV cache.

On the CPU, opening a model reads all of it once to check its checksums. External --embed and --head
tables have none. The GPU engine does not check them; nabi_inspect.py --verify does.

The memory table is computed from sizes, not measured. With --backend cpu, "device" is what a card
would hold if everything were placed there. A CUDA context and allocator overhead come on top. Text goes to stdout, everything else to stderr; --bench prints JSON
to stdout instead of text.
"""
import argparse
import codecs
import ctypes as C
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F32, F16, BF16, Q4_0, Q8_0 = 2, 3, 4, 5, 6
BLOCK_BYTES = {Q4_0: 18, Q8_0: 34}
DTYPE_NAMES = {F32: "F32", F16: "F16", BF16: "BF16", Q4_0: "Q4_0", Q8_0: "Q8_0"}
PAGE_TOKENS = 64
CUDA_LIB = ROOT / "build" / "libnabi_cuda.so"
BITRIP_MAX_TOKENS = 2048 * PAGE_TOKENS
VERSION_3BIT = 3  # of the file; 3.125-bit and 3.25-bit panels run on the CPU and on CUDA
VERSION_MOE = 4   # the same panels, and a mixture of experts
CPU_TARGET_GB = 4.6
EMBED, HEAD = "model.embed_tokens.weight", "lm_head.weight"
OK, ERROR, KV_FULL, STOPPED, EOS = 0, -1, -2, 1, 2
STATUS = {OK: "length", ERROR: "error", KV_FULL: "kv_full", STOPPED: "stopped", EOS: "eos"}
# Qwen3 in thinking mode: "Best Practices" of the model cards, and their generation_config.json. The engines have
# no min_p, which is the same as 0.
QWEN3_THINKING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)
THINK, END_THINK = "<think>", "</think>"
# {format: (the token that gives it away, one question)}. The official templates, without a system message.
CHAT_FORMATS = {
    "qwen3": ("<|im_start|>", "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"),
    "llama3": ("<|start_header_id|>", "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|>"
                                      "<|start_header_id|>assistant<|end_header_id|>\n\n"),
    "mistral": ("[INST]", "<s>[INST] %s[/INST]")}
END_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "</s>")
QWEN3_14B = dict(n_layers=40, hidden=5120, intermediate=17408, heads=40, kv_heads=8, head_dim=128,
                 vocab=151936, max_positions=40960)


class RunError(Exception):
    pass


# ---- C interface (include/nabi_run.h) ----------------------------------------------------------

u8, u16, u32, u64, i32 = C.c_uint8, C.c_uint16, C.c_uint32, C.c_uint64, C.c_int32


class KvPage(C.Structure):
    _fields_ = [("sketch", u64), ("mass", C.c_float), ("resident", u8), ("complete", u8),
                ("in_host", u8), ("reserved", u8)]


class KvView(C.Structure):
    _fields_ = [("pages", u32), ("resident", u32), ("frames", u32), ("host_tier", u32), ("pos", u64),
                ("query", u64), ("page", C.POINTER(KvPage))]


class KvPlan(C.Structure):
    _fields_ = [("evicted", u32), ("prefetched", u32), ("evict", u16 * 16), ("prefetch", u16 * 16)]


KV_HOOK = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(KvView), C.POINTER(KvPlan))


class Shape(C.Structure):
    _fields_ = [(n, u32) for n in ("n_layers", "hidden", "intermediate", "heads", "kv_heads", "head_dim",
                                   "vocab", "embed_dtype", "head_dtype", "kv_dtype", "embed_on_host",
                                   "max_positions")]
    _fields_ += [("kv_budget_bytes", u64), ("max_seq", u64), ("no_qk_norm", u32),
                 ("num_experts", u32), ("num_experts_per_tok", u32), ("moe_intermediate", u32), ("pro_kv", u32)]


class Memory(C.Structure):
    _fields_ = [(n, u64) for n in ("panels", "norms", "embed", "head", "kv", "kv_page", "kv_frames",
                                   "kv_tokens", "scratch", "device", "host", "routers")]


class Table(C.Structure):
    _fields_ = [("path", C.c_char_p), ("offset", u64), ("bytes", u64), ("dtype", u32)]


class Options(C.Structure):
    _fields_ = [("path", C.c_char_p), ("embed", Table), ("head", Table), ("kv_budget_bytes", u64),
                ("max_seq", u64), ("kv_dtype", u32), ("embed_on_host", u32), ("host_tier", u32),
                ("sketch_layer", u32), ("isa", i32), ("threads", i32), ("kv_hook", KV_HOOK),
                ("kv_user", C.c_void_p), ("backend", C.c_char_p), ("pro_kv", u32)]


class Stats(C.Structure):
    _fields_ = [(n, u64) for n in ("hook_calls", "evicted", "prefetched", "pages", "resident", "host_bytes")]


class Sampler(C.Structure):
    _fields_ = [("temperature", C.c_float), ("top_p", C.c_float), ("top_k", u32), ("seed", u64)]


class Event(C.Structure):
    _fields_ = [("token", u32), ("is_prompt", u32), ("index", u64), ("ns", u64)]


class Header(C.Structure):
    _fields_ = [("magic", C.c_char * 8), ("version", u32), ("header_bytes", u32), ("endian", u32),
                ("flags", u32), ("file_bytes", u64), ("toc_offset", u64), ("n_tensors", u32),
                ("tensor_bytes", u32), ("data_offset", u64), ("n_layers", u32), ("hidden", u32),
                ("intermediate", u32), ("heads", u32), ("kv_heads", u32), ("head_dim", u32), ("vocab", u32),
                ("max_positions", u32), ("rms_eps", C.c_double), ("rope_theta", C.c_double),
                ("panel_rows", u32), ("panel_cols", u32), ("panel_bytes", u32), ("align", u32),
                ("toc_crc32", u32), ("num_experts", u32), ("num_experts_per_tok", u32), ("moe_intermediate", u32)]

    @property
    def stretched_positions(self):
        """The largest max_seq with hot tokens: a file with YaRN of its own (NABI_FILE_YARN) has its full range already."""
        return self.max_positions * (1 if self.flags & 8 else CudaEngine.MAX_STRETCH)


class CudaVram(C.Structure):  # include/nabi_cuda_engine.h
    _fields_ = [(n, u64) for n in ("panels", "norms", "head", "overlay", "scratch", "kv", "kv_page", "kv_frames",
                                   "kv_tokens", "total", "budget", "embed_host", "host_pages", "device_free",
                                   "device_total", "routers")]


class CudaOptions(C.Structure):
    _fields_ = [("path", C.c_char_p), ("overlay", C.c_char_p), ("device", i32), ("host_tier", u32),
                ("track_pages", u32), ("sketch_layer", u32), ("vram_budget", u64), ("max_seq", u64),
                ("kv_quant", u32), ("hot_tokens", u32), ("prefill_k", u32), ("pro_kv", u32)]


class SpecStats(C.Structure):
    _fields_ = [(n, u32) for n in ("emitted", "passes", "drafted", "accepted")]

    @property
    def acceptance_rate(self):
        return self.accepted / self.drafted if self.drafted else 0.0


class NgramConfig(C.Structure):
    _fields_ = [(n, u32) for n in ("capacity", "min_match", "index_match", "max_match", "max_draft", "max_probes")]


ON_TOKEN = C.CFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(Event))


def split_think(text):
    """(reasoning or None, answer) of an assistant message. Qwen3 must not see the reasoning of earlier turns.
    As in the official template, the answer is what follows the last </think>. A block that was cut off
    before its end is reasoning too, but a <think> inside an answer is just text."""
    reasoning = None
    if END_THINK in text:
        head, _, text = text.rpartition(END_THINK)
        reasoning = head.split(END_THINK)[0].split(THINK)[-1].strip("\n")
        text = text.lstrip("\n")
    if text.lstrip().startswith(THINK):
        cut = text.lstrip()[len(THINK):].strip("\n")
        reasoning, text = cut if reasoning is None else reasoning, ""
    return reasoning, text


def as_dict(s):
    return {n: getattr(s, n) for n, *_ in s._fields_}


# ---- building -------------------------------------------------------------------------------------

def compile_library(name, sources, flags, depends=()):
    """Shared library in the cache directory, rebuilt when a source or a flag changes."""
    # The binary distribution has no source tree. Its libraries use a relative
    # RUNPATH, unlike the compiler cache which is tied to one build directory.
    if name.startswith("libnabi_") and (ROOT / "RELEASE").is_file():
        return ROOT / "build" / f"{name}.so"
    h = hashlib.sha256(repr([str(s) for s in sources] + flags).encode())
    for p in [*sources, *depends]:
        h.update(Path(p).read_bytes())
    cache = Path(os.environ.get("NABI_RUN_CACHE") or Path.home() / ".cache" / "nabi_run")
    out = cache / f"{name}-{h.hexdigest()[:16]}.so"
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(".so", name, cache)
        os.close(fd)
        try:
            cmd = [os.environ.get("CC", "cc"), "-std=c11", "-O3", "-fPIC", "-shared", "-o", tmp,
                   *map(str, sources), *flags]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise RunError(f"cannot build {name}:\n{r.stderr.strip()}")
            os.chmod(tmp, 0o755)
            os.replace(tmp, out)
        finally:
            Path(tmp).unlink(missing_ok=True)
    return out


def block_library():
    """build/libnabi_block.so if it is up to date, else the same sources compiled to the cache."""
    src, inc = ROOT / "src", ROOT / "include"
    sources = [src / "nabi_block_runner.c", src / "nabi_3bit_cpu.c", src / "nabi_kernel.c"]
    headers = [inc / "nabi_block.h", inc / "nabi_3bit_cpu.h", inc / "nabi.h"]
    built = ROOT / "build" / "libnabi_block.so"
    if built.exists() and src.is_dir() and built.stat().st_mtime >= max(p.stat().st_mtime for p in sources + headers):
        return built
    flags = ["-D_GNU_SOURCE", f"-I{inc}", "-pthread", "-lm"]
    if os.uname().machine == "x86_64":
        flags[1:1] = ["-mavx2", "-mfma", "-mf16c"]
    return compile_library("libnabi_block", sources, flags, headers)


def load_library():
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")  # do not spin when other jobs need the cores
    inc, block = ROOT / "include", block_library()
    path = compile_library("libnabi_run", [ROOT / "src" / "nabi_run.c", ROOT / "src" / "nabi_kv_vault.c",
                                           ROOT / "src" / "nabi_kv_quant.c",
                                           ROOT / "src" / "nabi_ngram.c"],
                           ["-fopenmp", "-pthread", f"-I{inc}", str(block), "-ldl", "-lm", "-lz"],
                           [inc / "nabi_run.h", inc / "nabi_kv_vault.h", inc / "nabi_kv_quant.h", inc / "nabi_ngram.h", inc / "nabi_tiered.h",
                            inc / "nabi_block.h", inc / "nabi.h", block])
    lib = C.CDLL(str(path))
    P, Z, S = C.c_void_p, C.c_size_t, C.c_char_p
    for name, res, args in (
            ("nabi_run_plan", C.c_int, [C.POINTER(Shape), C.POINTER(Memory)]),
            ("nabi_run_open", P, [C.POINTER(Options), S, Z]), ("nabi_run_close", None, [P]),
            ("nabi_run_reset", None, [P]), ("nabi_run_error", S, [P]),
            ("nabi_run_copy_prefix", C.c_int, [P, P, u64]),
            ("nabi_run_info", C.POINTER(Header), [P]), ("nabi_run_get_memory", None, [P, C.POINTER(Memory)]),
            ("nabi_run_get_stats", None, [P, C.POINTER(Stats)]),
            ("nabi_run_step", C.c_int, [P, u32, P]), ("nabi_run_hidden", C.POINTER(C.c_float), [P]),
            ("nabi_run_sample", C.c_long, [P, P, C.POINTER(Sampler)]),
            ("nabi_run_generate", C.c_int, [P, P, Z, Z, C.POINTER(Sampler), P, Z, ON_TOKEN, P]),
            ("nabi_run_position", u64, [P]),
            ("nabi_run_generate_drafted", C.c_int, [P, P, Z, Z, C.POINTER(Sampler), P, Z, ON_TOKEN, P,
                                                    C.POINTER(SpecStats), P]),
            ("nabi_run_rewind", C.c_int, [P, u64]),
            ("nabi_run_prefill_k", C.c_int, [P, C.POINTER(u32), u32, P]),
            ("nabi_run_step_k", C.c_int, [P, C.POINTER(u32), u32, P]),
            ("nabi_run_generate_spec", C.c_int, [P, P, Z, Z, C.POINTER(Sampler), P, Z, ON_TOKEN, P, C.POINTER(SpecStats)]),
            ("nabi_run_vault_save", C.c_int, [P, S]),
            ("nabi_run_vault_load", C.c_int, [P, S, C.POINTER(u32), Z, C.POINTER(u64)]),
            ("nabi_ngram_new", P, [C.POINTER(NgramConfig)]), ("nabi_ngram_free", None, [P]),
            ("nabi_ngram_append", C.c_int, [P, C.POINTER(i32), Z]),
            ("nabi_ngram_draft", Z, [P, C.POINTER(i32), Z, P]),
            ("nabi_ngram_feedback", None, [P, Z, Z]),
            ("nabi_bitrip_open", P, [S, S, Z]), ("nabi_bitrip_close", None, [P])):
        getattr(lib, name).restype, getattr(lib, name).argtypes = res, args
    return lib


def load_cuda(path):
    """libnabi_cuda.so. Its nabi_run_backend_open_v1, which copies every activation over PCIe, is not used."""
    path = Path(path).resolve()
    if not path.exists():
        raise RunError(f"--backend cuda needs {path}, which does not exist. Build it with `make cuda-engine` "
                       "(src/nabi_cuda.cu is a stand-alone benchmark, not this library), or use --backend cpu.")
    lib = C.CDLL(str(path))
    if not hasattr(lib, "nabi_cuda_create"):
        raise RunError(f"{path} does not export nabi_cuda_create; build it with `make cuda-engine`")
    P = C.c_void_p
    for name, res, args in (
            ("create", P, [C.POINTER(CudaOptions), C.c_char_p, C.c_size_t]), ("destroy", None, [P]),
            ("reset", None, [P]), ("error", C.c_char_p, [P]), ("info", C.POINTER(Header), [P]),
            ("step", C.c_int, [P, P, u32, P, C.POINTER(Sampler), P]), ("prefill", C.c_int, [P, P, u32]),
            ("vram_stats", C.c_int, [P, C.POINTER(CudaVram)]), ("rewind", C.c_int, [P, u64]),
            ("spec_open", P, [u32]), ("spec_close", None, [P]), ("spec_append", C.c_int, [P, P, u32]),
            ("spec_get_stats", None, [P, C.POINTER(SpecStats)]),
            ("spec_step", C.c_int, [P, P, u32, C.POINTER(Sampler), P, u32, P, C.POINTER(u32)])):
        f = getattr(lib, "nabi_cuda_" + name, None)
        if not f:
            raise RunError(f"{path} is older than this program: it has no nabi_cuda_{name}. Run `make cuda-engine`")
        f.restype, f.argtypes = res, args
    return lib


def build_bitrip(directory):
    d = Path(directory)
    source = d / "kv_kernel.c"
    if not source.exists():
        raise RunError(f"{source} does not exist; give the kv_controller directory of bitrip")
    return compile_library("libkv", [source], ["-march=native"], [d / "kv_kernel.h", d / "generated" / "kv_policy.h"])


# ---- engine -----------------------------------------------------------------------------------------

def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(C.sizeof(Header))
    if len(raw) < C.sizeof(Header) or raw[:8] != b"NABIBIN1":
        raise RunError(f"{path}: not a .nabi file")
    return Header.from_buffer_copy(raw)


def weight_bits(header):
    """2.125, 3.125 or 3.25, scales included."""
    return 8 * header.panel_bytes / (header.panel_rows * header.panel_cols)


def table_ranges(path, entries, data_bytes):
    """{name: (begin, end)} of a safetensors header, all inside the data section and disjoint."""
    if not isinstance(entries, dict):
        raise RunError(f"{path}: bad safetensors header")
    ranges = {}
    for name, t in entries.items():
        if name == "__metadata__":
            continue
        at = t.get("data_offsets") if isinstance(t, dict) else None
        if not (isinstance(at, list) and len(at) == 2 and all(type(x) is int for x in at)
                and 0 <= at[0] <= at[1] <= data_bytes):
            raise RunError(f"{path}: {name}: data_offsets {at} are not inside the {data_bytes} data bytes")
        ranges[name] = tuple(at)
    last, last_end = None, 0
    for name, (begin, end) in sorted(ranges.items(), key=lambda x: x[1]):
        if begin < last_end:
            raise RunError(f"{path}: {last} and {name} overlap")
        last, last_end = name, end
    return ranges


def find_table(path, name, vocab, hidden):
    """A Table for `name` in an embed_head.safetensors, or for a raw file of blocks."""
    path = Path(path)
    if path.is_dir():
        path /= "embed_head.safetensors"
    size = path.stat().st_size
    want = {vocab * (hidden // 32) * b: d for d, b in BLOCK_BYTES.items()}
    if path.suffix != ".safetensors":
        if size not in want:
            raise RunError(f"{path}: {size} bytes is neither Q4_0 nor Q8_0 for [{vocab}][{hidden}]")
        return Table(os.fsencode(path), 0, size, want[size])
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if n > size - 8:
            raise RunError(f"{path}: truncated")
        entries = json.loads(f.read(n))
    ranges = table_ranges(path, entries, size - 8 - n)
    for suffix, dtype in (("q4_0", Q4_0), ("q8_0", Q8_0)):
        t = entries.get(f"{name}.{suffix}")
        if t:
            shape = [vocab, hidden // 32, BLOCK_BYTES[dtype]]
            if t.get("dtype") != "U8" or t.get("shape") != shape:
                raise RunError(f"{path}: {name}.{suffix} is {t.get('dtype')} {t.get('shape')}, want U8 {shape}")
            begin, end = ranges[f"{name}.{suffix}"]
            if end - begin != math.prod(shape):
                raise RunError(f"{path}: {name}.{suffix} has {end - begin} bytes, want {math.prod(shape)}")
            return Table(os.fsencode(path), 8 + n + begin, end - begin, dtype)
    raise RunError(f"{path}: no {name}.q4_0 or {name}.q8_0")


def plan(lib, dims, kv_budget, embed=Q4_0, head=Q8_0, kv_dtype=F16, embed_on_host=False, max_seq=0, pro_kv=False):
    """Memory of a model that need not exist, by the computation the engine itself uses. A budget
    that the engine would refuse is an error here too."""
    m = Memory()
    s = Shape(**dims, embed_dtype=embed, head_dtype=head, kv_dtype=kv_dtype, embed_on_host=embed_on_host,
              kv_budget_bytes=kv_budget, max_seq=max_seq, pro_kv=pro_kv)
    rc = lib.nabi_run_plan(C.byref(s), C.byref(m))
    if rc == KV_FULL:
        raise RunError(f"the KV budget of {kv_budget} bytes is smaller than one page ({m.kv_page} bytes)")
    if rc:
        raise RunError("invalid model shape, or sizes too large")
    return m


def snapshot(view):
    """A KvView that owns its pages, so that a hook may keep it."""
    v = KvView.from_buffer_copy(view)
    pages = (KvPage * v.pages).from_buffer_copy(C.string_at(view.page, v.pages * C.sizeof(KvPage)))
    v.page = C.cast(pages, C.POINTER(KvPage))  # keeps `pages` alive
    return v


def cpu_layers(blocks):
    """The blocks that draft for CPU v3/v4 --self-spec: half of them, from the two ends."""
    mask = bytearray(blocks)
    for i in range(blocks // 2):
        mask[-1 - i // 2 if i % 2 else i // 2] = 1
    return bytes(mask)


class Engine:
    """hook: a Python function (view, plan) -> None, called after every step, or bitrip: the
    path of a compiled Bitrip-KV kernel. Evicting pages makes attention approximate.

    Everything handed out (info, events, views) is a copy and stays valid after close(). Any other
    use of a closed engine is a RunError. A callback cannot step, reset or close its engine."""

    def __init__(self, nabi, embed=None, head=None, kv_budget=240_000_000, max_seq=0, kv_dtype=F16,
                 embed_on_host=False, host_tier=False, sketch_layer=None, hook=None, bitrip=None,
                 backend=None, isa=-1, threads=0, lib=None, pro_kv=False):
        self.lib, self._run, self.bitrip = lib or load_library(), None, None
        self.hook_error, self._busy = None, False
        h = read_header(nabi)
        err = C.create_string_buffer(512)
        o = Options(path=os.fsencode(nabi), kv_budget_bytes=kv_budget, max_seq=max_seq, kv_dtype=kv_dtype,
                    embed_on_host=embed_on_host, host_tier=host_tier, isa=isa, threads=threads,
                    sketch_layer=h.n_layers // 2 if sketch_layer is None else sketch_layer,
                    backend=os.fsencode(backend) if backend else None, pro_kv=pro_kv)
        if embed:
            o.embed = find_table(embed, EMBED, h.vocab, h.hidden)
        if head:
            o.head = find_table(head, HEAD, h.vocab, h.hidden)
        if bitrip:
            self.bitrip = self.lib.nabi_bitrip_open(os.fsencode(bitrip), err, len(err))
            if not self.bitrip:
                raise RunError(err.value.decode(errors="replace"))
            o.kv_hook = C.cast(self.lib.nabi_bitrip_hook, KV_HOOK)
            o.kv_user = self.bitrip
        elif hook:
            def call(_, view, plan):
                try:
                    mine = KvPlan()  # the hook may keep it; the engine's is on its stack
                    hook(snapshot(view.contents), mine)
                    C.memmove(plan, C.byref(mine), C.sizeof(mine))
                    return 0
                except BaseException as e:  # ctypes would only print it
                    self.hook_error = e
                    return -1
            o.kv_hook = KV_HOOK(call)
        self.options = o  # keeps the callback alive
        self._run = self.lib.nabi_run_open(C.byref(o), err, len(err))
        if not self._run:
            self.close()
            raise RunError(err.value.decode(errors="replace"))
        self.info = Header.from_buffer_copy(self.lib.nabi_run_info(self._run).contents)  # not the mapped file
        self.dtypes = (o.embed.dtype, o.head.dtype)
        self.pos, self.spec_stats = 0, None

    @property
    def run(self):
        """The nabi_run pointer, for direct calls into lib."""
        if not self._run:
            raise RunError("the engine is closed")
        return self._run

    def call(self, function, *args):
        """function(run, *args), during which a callback must not touch the engine."""
        run = self.run
        if self._busy:
            raise RunError("the engine is in use; a callback cannot step, reset or close it")
        self._busy = True
        try:
            return function(run, *args)
        finally:
            self._busy = False

    def close(self):
        if self._busy:
            raise RunError("the engine is in use; a callback cannot step, reset or close it")
        if self._run:
            self.lib.nabi_run_close(self._run)
        if self.bitrip:
            self.lib.nabi_bitrip_close(self.bitrip)
        self._run = self.bitrip = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def reset(self):
        self.call(self.lib.nabi_run_reset)
        self.pos = 0

    def copy_prefix(self, source, n):
        """Hold exactly the first n positions of source, an engine with the same model and KV format, or
        this one to forget the rest."""
        if self.check(self.call(self.lib.nabi_run_copy_prefix, source.run, n)) == KV_FULL:
            raise RunError(f"a KV prefix of {n} tokens does not fit")
        self.pos = n

    def rewind(self, pos):
        self.check(self.call(self.lib.nabi_run_rewind, pos))
        self.pos = pos

    def check_token(self, token):
        if not 0 <= token < self.info.vocab:  # ctypes would silently keep the low 32 bits
            raise RunError(f"token {token} is outside the vocabulary of {self.info.vocab}")

    def check_request(self, prompt, max_new, top_k):
        for token in prompt:
            self.check_token(token)
        if max_new < 0 or not 0 <= top_k < 2**32:
            raise RunError("max_new must not be negative and top_k must fit in 32 bits")

    def check(self, rc):
        if rc == ERROR:
            if self.hook_error:
                error, self.hook_error = self.hook_error, None
                raise error
            raise RunError(self.lib.nabi_run_error(self.run).decode(errors="replace"))
        return rc

    def step(self, token):
        """Logits after one more token, or None if the KV cache is full."""
        self.check_token(token)
        logits = (C.c_float * self.info.vocab)()
        if self.check(self.call(self.lib.nabi_run_step, token, logits)) == KV_FULL:
            return None
        self.pos += 1
        return logits

    def step_k(self, tokens, logits=None, *, last_only=False):
        """Decode up to 16 tokens on v3/v4 or 4 tokens on v1. Returns False if the cache is full.
        logits is [k][vocab], [vocab] for last_only, or None to skip the head."""
        k = len(tokens)
        ids = (u32 * k)(*tokens)
        step = self.lib.nabi_run_prefill_k if last_only else self.lib.nabi_run_step_k
        rc = self.check(self.call(step, ids, k, logits))
        if rc == KV_FULL:
            return False
        self.pos += k
        return True

    def memory(self):
        m = Memory()
        self.lib.nabi_run_get_memory(self.run, C.byref(m))
        return m

    def stats(self):
        s = Stats()
        self.lib.nabi_run_get_stats(self.run, C.byref(s))
        return s

    def vault_save(self, path):
        self.check(self.call(self.lib.nabi_run_vault_save, os.fsencode(path)))

    def vault_load(self, path, prefix):
        """Restore a matching prompt prefix. Returns how many tokens came back."""
        pos = u64()
        # NULL disables matching in C. An empty prefix must only accept an empty vault.
        ids = (u32 * len(prefix))(*prefix)
        self.check(self.call(self.lib.nabi_run_vault_load, os.fsencode(path), ids, len(prefix), C.byref(pos)))
        self.pos = pos.value
        return pos.value

    def generate(self, prompt, max_new, temperature=0.0, top_p=1.0, top_k=0, seed=0, eos=(), on_event=None,
                 spec=False, kv_vault_save=None, kv_vault_load=None, kv_vault_mount=None, kv_vault_offsets=None):
        """Returns (status, new token ids). on_event(Event) may return True to stop.
        spec=True uses prompt lookup. spec="self" drafts with a subset of CPU v3/v4 blocks.
        Both modes record target verification counts and acceptance_rate in spec_stats.
        """
        if spec not in (False, True, "self"):
            raise RunError('spec must be False, True (prompt lookup), or "self" (CPU v3/v4)')
        layers = None
        if spec == "self":
            layers = cpu_layers(self.info.n_layers)
        if kv_vault_mount or kv_vault_offsets:
            raise RunError("KV vault mount needs --backend cuda")
        self.check_request(prompt, max_new, top_k)
        self.spec_stats = None
        new, failure = [], []
        offset = elapsed = 0
        if kv_vault_load or kv_vault_save:
            start = time.monotonic_ns()
            if not prompt:
                raise RunError("the prompt is empty")
            offset = len(prompt) - 1
            restored = self.vault_load(kv_vault_load, prompt[:-1]) if kv_vault_load else 0
            for i, token in enumerate(prompt[:-1]):
                if i >= restored and self.step(token) is None:
                    return KV_FULL, new
                if on_event and on_event(Event(token, 1, i, time.monotonic_ns() - start)):
                    return STOPPED, new
            if kv_vault_save:
                self.vault_save(kv_vault_save)
            prompt = prompt[-1:]
            elapsed = time.monotonic_ns() - start

        def callback(_, e):
            try:
                e = Event.from_buffer_copy(e.contents)  # the original is on the C stack
                e.ns += elapsed
                if e.is_prompt:
                    e.index += offset
                else:
                    new.append(e.token)
                return int(bool(on_event and on_event(e)))
            except BaseException as error:
                failure.append(error)
                return 1
        sampler = Sampler(temperature, top_p, top_k, seed)
        ids, stops, n_stops = (u32 * len(prompt))(*prompt), (u32 * len(eos))(*eos), len(eos)
        on_token = ON_TOKEN(callback)
        if spec:
            self.spec_stats = SpecStats()
            rc = self.call(self.lib.nabi_run_generate_drafted, ids, len(prompt), max_new,
                           C.byref(sampler), stops, n_stops, on_token, None, C.byref(self.spec_stats), layers)
        else:
            rc = self.call(self.lib.nabi_run_generate, ids, len(prompt), max_new,
                           C.byref(sampler), stops, n_stops, on_token, None)
        self.pos = self.lib.nabi_run_position(self.run)
        if failure:
            raise failure[0]
        return self.check(rc), new


class Speculator:
    """Prompt lookup for one text on a CudaEngine: nabi_cuda_spec_step(). `tokens` is all of the text so
    far; its last token is not decoded yet, the ones before it are."""

    def __init__(self, engine, tokens, room):
        self.engine, self.lib, self.out, self.count = engine, engine.lib, (u32 * engine.KMAX)(), u32()
        self.ptr = self.lib.nabi_cuda_spec_open(len(tokens) + room)
        if not self.ptr or self.lib.nabi_cuda_spec_append(self.ptr, (u32 * len(tokens))(*tokens), len(tokens)):
            self.close()
            raise RunError("cannot set up speculative decoding: out of memory or too many tokens")

    def next(self, room, sampler, stops):
        """1 to min(room, KMAX) new tokens, up to the first of `stops` (a c_uint32 array), or None if the KV cache
        is full. All but the last are decoded."""
        e = self.engine
        rc = e.call(self.lib.nabi_cuda_spec_step, self.ptr, room, C.byref(sampler), stops, len(stops), self.out,
                    C.byref(self.count))
        if e.check(rc) == KV_FULL:
            return None
        e.pos += self.count.value
        return self.out[:self.count.value]

    def stats(self):
        s = SpecStats()
        self.lib.nabi_cuda_spec_get_stats(self.ptr, C.byref(s))
        return s

    def close(self):
        if self.ptr:
            self.lib.nabi_cuda_spec_close(self.ptr)
        self.ptr = None


class DraftSpeculator:
    """Both engines have decoded the same prefix. Only the last ID is pending."""

    def __init__(self, engine, tokens):
        self.engine, self.pending = engine, tokens[-1]
        self.totals = SpecStats()
        self.out, self.count = (u32 * engine.KMAX)(), u32()

    def next(self, room, sampler, stops):
        e = self.engine
        room = min(room, e.context - e.pos, e.KMAX)
        if room <= 0:
            return None
        rc = e.call(e.lib.nabi_cuda_draft_step, e.draft.run, self.pending, room, C.byref(sampler),
                    stops, len(stops), self.out, C.byref(self.count), C.byref(self.totals))
        if rc == ERROR:
            errors = [x.lib.nabi_cuda_error(x.run).decode(errors="replace") for x in (e, e.draft)]
            raise RunError("CUDA draft pass failed: " + " / ".join(filter(bool, errors)))
        if rc == KV_FULL:
            return None
        e.pos += self.count.value
        e.draft.pos = e.pos
        self.pending = self.out[self.count.value - 1]
        return self.out[:self.count.value]

    def stats(self):
        return SpecStats.from_buffer_copy(self.totals)

    def close(self):
        pass  # the paired engines belong to the caller


class CudaEngine(Engine):
    """CUDA engine with optional automatic KV tiering. stats() counts 16-token pages."""
    PAGE_TOKENS, KMAX, HEAD_DIM = 16, 4, 128
    PREFILL_KMAX = 32  # NABI_CUDA_PREFILL_KMAX
    MAX_STRETCH = 8  # NABI_CUDA_MAX_STRETCH
    KV_QUANT = {"fp16": (0, 256), "q8": (1, 136), "q4": (2, 72)}  # nabi_cuda_options.kv_quant, bytes per head and position

    def __init__(self, nabi, library, kv_budget=240_000_000, max_seq=0, vram_budget=0, kv_quant="fp16", track_pages=False, hot_tokens=0,
                 draft_model=None, pro_kv=False):
        """hot_tokens replaces kv_budget and allows max_seq to exceed the VRAM capacity.
        Above max_positions the tiered engine uses YaRN up to MAX_STRETCH times, unless the file has YaRN of its own."""
        self._run = self.bitrip = self.hook_error = None
        self._busy, self.pos, self.spec_stats = False, 0, None
        h = read_header(nabi)
        code, row = self.KV_QUANT[kv_quant]
        if pro_kv and not code:
            raise RunError("PRO-KV needs a Q8_0 or Q4_0 KV cache")
        page = self.PAGE_TOKENS * h.n_layers * 2 * h.kv_heads * row
        afford = kv_budget // page * self.PAGE_TOKENS if page else 0
        if not afford and not hot_tokens:
            raise RunError(f"the KV budget of {kv_budget} bytes is smaller than one page ({page} bytes)")
        self.lib, err = load_cuda(library), C.create_string_buffer(512)
        if pro_kv and not hasattr(self.lib, "nabi_cuda_pro_kv_window"):
            raise RunError("rebuild cuda-engine for --pro-kv")
        self.draft = None
        if draft_model:
            if hot_tokens or track_pages:
                raise RunError("draft decoding needs untracked KV pages")
            if read_header(draft_model).vocab != h.vocab:
                raise RunError("draft and target vocabulary sizes differ")
            fn = getattr(self.lib, "nabi_cuda_draft_step", None)
            if not fn:
                raise RunError("rebuild cuda-engine for --draft-model")
            P = C.c_void_p
            fn.argtypes = [P, P, u32, u32, C.POINTER(Sampler), P, u32, P, C.POINTER(u32), C.POINTER(SpecStats)]
            fn.restype = C.c_int
        self.hot_tokens = hot_tokens
        if hot_tokens:
            if not 64 <= hot_tokens <= 65535 * self.PAGE_TOKENS or hot_tokens % self.PAGE_TOKENS:
                raise RunError("hot_tokens must be at least 64 and a multiple of 16 within the page table")
            if not hasattr(self.lib, "nabi_cuda_tiered_stats"):
                raise RunError("rebuild cuda-engine for tiered KV")
            self.lib.nabi_cuda_tiered_stats.argtypes = [C.c_void_p, C.POINTER(Stats)]
            self.lib.nabi_cuda_tiered_stats.restype = None
            limit = max_seq or h.max_positions or hot_tokens
        else:
            limit = min(max_seq or afford, afford, h.max_positions or afford)
        self.options = CudaOptions(path=os.fsencode(nabi), vram_budget=vram_budget, max_seq=limit,
                                   kv_quant=code, host_tier=bool(hot_tokens), track_pages=bool(track_pages or hot_tokens),
                                   hot_tokens=hot_tokens, sketch_layer=h.n_layers // 2 if hot_tokens else 0, pro_kv=pro_kv)
        self._run = self.lib.nabi_cuda_create(C.byref(self.options), err, len(err))
        if not self._run:
            raise RunError("CUDA engine: " + err.value.decode(errors="replace"))
        try:
            self.info = Header.from_buffer_copy(self.lib.nabi_cuda_info(self._run).contents)
            m = self.memory()
            if m.kv_page != page:  # a library from before kv_quant ignores it
                raise RunError(f"{library} does not support --kv-quant {kv_quant}. Run `make cuda-engine`")
            if h.version == VERSION_MOE and m.routers != h.n_layers * h.num_experts * h.hidden * 2:
                raise RunError("CUDA engine did not place all BF16 routers on the GPU. Run `make cuda-engine`")
            self.context = limit if hot_tokens else min(limit, m.kv_tokens)
            if max_seq > self.context:
                raise RunError(f"a context of {max_seq} tokens does not fit, {self.context} do; "
                               "raise --kv-budget-mb and --vram-target-gb")
            if draft_model:
                if vram_budget and vram_budget <= m.total:
                    raise RunError("no VRAM budget left for the draft model")
                self.draft = CudaEngine(draft_model, library, kv_budget, self.context,
                                        vram_budget - m.total if vram_budget else 0, kv_quant, pro_kv=pro_kv)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.draft:
            self.draft.close()
            self.draft = None
        if self._run:
            self.lib.nabi_cuda_destroy(self._run)
        self._run = None

    def reset(self):
        if self.draft:
            self.draft.reset()
        self.call(self.lib.nabi_cuda_reset)
        self.pos = 0

    def vault_mount(self, paths, offsets=None):
        """Replace context with independent documents. Return occupied physical positions."""
        if self.draft:
            raise RunError("mounted KV documents have no draft token history")
        n = len(paths)
        if not n or (offsets is not None and (len(offsets) != n or any(not 0 <= x < 2**63 for x in offsets))):
            raise RunError("expected documents and one nonnegative offset per document")
        fn = self._vault_function("mount", C.POINTER(C.c_char_p), C.POINTER(u64), C.c_size_t,
                                  C.POINTER(u64), C.POINTER(u64))
        pos, room = u64(), u64()
        names = (C.c_char_p * n)(*map(os.fsencode, paths))
        starts = None if offsets is None else (u64 * n)(*offsets)
        self.check(self.call(fn, names, starts, n, C.byref(pos), C.byref(room)))
        self.mount_room = room.value
        self.pos = pos.value
        return self.pos

    def vault_save(self, path):
        fn = self._vault_function("save", C.c_char_p)
        self.check(self.call(fn, os.fsencode(path)))

    def vault_load(self, path, prefix):
        """Require all restored tokens to match the start of prefix."""
        fn = self._vault_function("load", C.c_char_p, C.POINTER(u32), C.c_size_t, C.POINTER(u64))
        pos = u64()
        self.check(self.call(fn, os.fsencode(path), (u32 * len(prefix))(*prefix), len(prefix), C.byref(pos)))
        self.pos = pos.value
        if self.draft:
            self.draft.reset()
            for i in range(0, self.pos, self.KMAX):
                if not self.draft.decode(prefix[i:min(i + self.KMAX, self.pos)]):
                    raise RunError("draft KV cache is full")
            if self.options.pro_kv:
                # Include the draft context in PRO-KV restore latency.
                self.draft.sync()
        return self.pos

    def _vault_function(self, name, *args):
        fn = getattr(self.lib, "nabi_cuda_vault_" + name, None)
        if not fn:
            raise RunError("CUDA library lacks KV vault support. Run make cuda-engine")
        fn.argtypes, fn.restype = [C.c_void_p, *args], C.c_int
        return fn

    def rewind(self, pos):
        """Forget what was decoded from position pos on."""
        if self.hot_tokens and pos == self.pos:
            return
        self.check(self.call(self.lib.nabi_cuda_rewind, pos))
        self.pos = pos
        if self.draft:
            self.draft.rewind(pos)

    def check(self, rc):
        if rc == ERROR:
            raise RunError("CUDA engine: " + self.lib.nabi_cuda_error(self.run).decode(errors="replace"))
        return rc

    def decode(self, tokens, logits=None, sampler=None, chosen=None):
        """1 to KMAX tokens in one pass; False if they do not fit. logits: c_float[len(tokens) * vocab].
        chosen: c_uint32[len(tokens)], picked on the GPU. With neither, the head is skipped and the GPU
        is not waited for unless tracking pages."""
        ids = (u32 * len(tokens))(*tokens)
        if self.check(self.call(self.lib.nabi_cuda_step, ids, len(ids), logits, sampler, chosen)) == KV_FULL:
            return False
        if self.draft and not self.draft.decode(tokens):
            raise RunError("draft KV cache is full")
        self.pos += len(ids)
        return True

    def prefill(self, tokens):
        """Any number of tokens, without output, in passes of up to PREFILL_KMAX; False if they do not all fit.
        The KV cache is the one decode() gives. The GPU is not waited for."""
        ids = (u32 * len(tokens))(*tokens)
        if self.check(self.call(self.lib.nabi_cuda_prefill, ids, len(ids))) == KV_FULL:
            return False
        if self.draft and not self.draft.prefill(tokens):
            raise RunError("draft KV cache is full")
        self.pos += len(ids)
        return True

    def prefill_room(self):
        """Tokens up to the end of the widest pass that can start here or at the next page."""
        return self.PREFILL_KMAX - self.pos % self.PAGE_TOKENS

    def sync(self):
        """Wait for queued CUDA work, including headless prefill."""
        fn = self.lib.nabi_cuda_sync
        fn.restype, fn.argtypes = C.c_int, [C.c_void_p]
        self.check(self.call(fn))
        if self.draft:
            self.draft.sync()

    def step(self, token):
        self.check_token(token)
        logits = (C.c_float * self.info.vocab)()
        return logits if self.decode([token], logits) else None

    def next(self, token, sampler):
        """The token after `token`, sampled on the GPU, or None if the KV cache is full."""
        chosen = (u32 * 1)()
        return chosen[0] if self.decode([token], None, C.byref(sampler), chosen) else None

    def memory(self):
        m = CudaVram()
        self.check(self.call(self.lib.nabi_cuda_vram_stats, C.byref(m)))
        return m

    def stats(self):
        if self.hot_tokens:
            stats = Stats()
            self.call(self.lib.nabi_cuda_tiered_stats, C.byref(stats))
            return stats
        pages = -(-self.pos // self.PAGE_TOKENS)
        return Stats(pages=pages, resident=pages)

    def speculator(self, tokens, room):
        if self.draft:
            return DraftSpeculator(self, tokens)
        return Speculator(self, tokens, room)

    def generate(self, prompt, max_new, temperature=0.0, top_p=1.0, top_k=0, seed=0, eos=(), on_event=None, spec=False,
                 kv_vault_save=None, kv_vault_load=None, kv_vault_mount=None, kv_vault_offsets=None):
        """As in Engine. The prompt goes in KMAX tokens at a time, all but its last token. spec: guess tokens by
        prompt lookup. A configured draft model automatically supplies guesses instead. self.spec_stats
        counts verified passes and matches."""
        if self.hot_tokens and spec:
            raise RunError("tiered KV cannot rewind speculative tokens")
        self.spec_stats = None
        self.check_request(prompt, max_new, top_k)
        if not prompt:
            raise RunError("the prompt is empty")
        start, sampler, new = time.monotonic_ns(), Sampler(temperature, top_p, top_k, seed), []

        def stops(token, is_prompt, index):
            return bool(on_event and on_event(Event(token, is_prompt, index, time.monotonic_ns() - start)))
        i, last = 0, len(prompt) - 1
        if kv_vault_mount:
            if kv_vault_load or kv_vault_save:
                raise RunError("cannot mix independent documents and prefix snapshots")
            self.vault_mount(kv_vault_mount, kv_vault_offsets)
        if kv_vault_load:
            i = self.vault_load(kv_vault_load, prompt[:-1])
            for j in range(i):
                if stops(prompt[j], 1, j):
                    return STOPPED, new
        while i < last:
            # Up to the last free position, so that a full cache stops at the same token as on the CPU.
            part = prompt[i:min(last, i + max(1, min(self.prefill_room(), self.context - self.pos)))]
            if not self.prefill(part):
                return KV_FULL, new
            for token in part:
                if stops(token, 1, i):
                    return STOPPED, new
                i += 1
        if kv_vault_save:
            self.vault_save(kv_vault_save)
        if not max_new:
            if not self.decode(prompt[last:]):
                return KV_FULL, new
            return (STOPPED if stops(prompt[last], 1, last) else OK), new
        guess = self.speculator(prompt, min(max_new, self.context) + self.KMAX) if spec or self.draft else None
        ends = (u32 * len(eos))(*eos)

        def more():
            if guess:
                return guess.next(max_new - len(new), sampler, ends)
            token = self.next(new[-1] if new else prompt[last], sampler)
            return None if token is None else [token]

        def run():
            tokens = more()
            if tokens is None:
                return KV_FULL
            before = self.pos - len(tokens) + 1  # what is decoded when the first of them is chosen
            if stops(prompt[last], 1, last):
                self.rewind(before)
                return STOPPED
            while True:
                for i, token in enumerate(tokens):
                    new.append(token)
                    stop = stops(token, 0, len(new) - 1)
                    if token in eos:
                        return EOS
                    if stop:
                        self.rewind(before + i)
                        return STOPPED
                if len(new) == max_new:
                    return OK
                tokens = more()
                if tokens is None:
                    return KV_FULL
                before = self.pos - len(tokens) + 1
        try:
            return run(), new
        finally:
            if guess:
                self.spec_stats = guess.stats()
                guess.close()


def unused_gpu(dev="/dev", wsl="/usr/lib/wsl/lib/libcuda.so.1"):
    """Whether this machine shows an NVIDIA GPU that CUDA_VISIBLE_DEVICES does not hide. Loads no driver."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        return False
    return any(p.name[6:].isdigit() for p in Path(dev).glob("nvidia*")) or Path(wsl).exists()


def assert_cuda(e):
    """Refuse an engine that does not hold the whole model on the GPU."""
    m = e.memory()
    missing = [n for n in ("device_total", "panels", "norms", "head", "kv", "total") if not getattr(m, n)]
    if missing:
        raise RunError(f"--backend cuda: the engine reports no GPU memory for {', '.join(missing)}; refusing to run partly off the GPU")
    total = m.total + (e.draft.memory().total if e.draft else 0)
    if total > m.device_total:
        raise RunError(f"--backend cuda: {total / 1e9:.2f} GB were allocated on a card of {m.device_total / 1e9:.2f} GB, so part of it "
                       "is in host RAM behind PCIe. Lower --kv-budget-mb and --vram-target-gb, or use a smaller model")


def cuda_spillover(e):
    """Warnings about GPU data that is, or will be, on the other side of PCIe. The embedding is always in host
    RAM and costs one row per token, so it is not one."""
    m, out = e.memory(), []
    if e.hot_tokens and e.context > e.hot_tokens:
        out.append(f"PCIe spillover: beyond {e.hot_tokens} hot tokens, KV pages move to host RAM and back, which is slower")
    total = m.total + (e.draft.memory().total if e.draft else 0)
    used = m.device_total - m.device_free
    if used < total:  # WSL and Windows drivers can back cudaMalloc with host RAM; Linux fails instead
        out.append(f"possible PCIe spillover: {total / 1e9:.2f} GB are allocated, but the driver reports only {used / 1e9:.2f} GB in use "
                   "on the card. The rest may be in host RAM, which is many times slower")
    return out


def warn(text):
    print(f"warning: {text}", file=sys.stderr, flush=True)


def open_cuda(a, max_seq=0):
    """The GPU engine for the parsed options of nabi_run.py or nabi_serve.py."""
    for given, name in ((a.embed or a.head, "--embed and --head: the tables must be in the .nabi file"),
                        (a.kv_dtype != "f16", "--kv-dtype f32"), (a.bitrip_kv, "--bitrip-kv")):
        if given:
            raise RunError(f"--backend cuda does not support {name}")
    # Without a target the library has one for the file's format. 0 turns it off: the size of the KV cache is
    # then the only limit.
    budget = 0 if a.vram_target_gb is None else int(a.vram_target_gb * 1e9) or 1 << 62
    e = CudaEngine(a.nabi, a.cuda_lib, int(a.kv_budget_mb * 1e6), max_seq, budget, a.kv_quant,
                   hot_tokens=getattr(a, "hot_tokens", 0), draft_model=getattr(a, "draft_model", None),
                   pro_kv=getattr(a, "pro_kv", False))
    try:
        assert_cuda(e)
        for text in cuda_spillover(e):
            warn(text)
    except BaseException:
        e.close()
        raise
    return e


# ---- tokenizer --------------------------------------------------------------------------------------

class Tokenizer:
    """BPE from a Hugging Face tokenizer.json: byte-level as Qwen and Llama 3 use it, or the converted
    sentencepiece vocabulary of Mistral 7B, where the whole text is one word. src/nabi_tok.c is the same in C."""
    BLANK = "\u2581"  # what sentencepiece writes for a space

    def __init__(self, path):
        import re
        import unicodedata
        path = Path(path)
        if path.is_dir():
            path /= "tokenizer.json"
        t = json.loads(path.read_text(encoding="utf-8"))
        model, pre, norm = t["model"], t.get("pre_tokenizer") or {}, t.get("normalizer") or {}
        steps = pre.get("pretokenizers", [pre])
        split = [s for s in steps if s.get("type") == "Split"]
        self.spm = pre.get("type") == "Metaspace" or not pre and norm.get("type") == "Sequence"
        if model["type"] != "BPE" or (not self.spm and (len(split) != 1 or not any(s["type"] == "ByteLevel" for s in steps))):
            raise RunError(f"{path}: not the tokenizer of a Qwen, Llama 3 or Mistral 7B model")
        self.nfc = norm.get("type") == "NFC"
        self.normalize = unicodedata.normalize
        self.vocab = model["vocab"]
        pairs = (m.split(" ") if isinstance(m, str) else m for m in model["merges"])
        self.ranks = {tuple(p): i for i, p in enumerate(pairs)}
        self.whole_words = bool(model.get("ignore_merges"))
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        self.control = {a["id"] for a in t["added_tokens"] if a.get("special")}
        self.names = {i: s for s, i in self.vocab.items()}
        self.names_special = {i: s for s, i in self.special.items()}
        # GPT-2's printable alphabet for bytes
        plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
        rest = [b for b in range(256) if b not in plain]
        self.alphabet = {b: chr(b) for b in plain} | {b: chr(256 + i) for i, b in enumerate(rest)}
        self.bytes = {c: b for b, c in self.alphabet.items()}
        if self.spm:
            self.prefix = self.spm_prefix(path, pre, norm, model)
            # No token goes on after a blank inside it, so blanks separate words that can be cached.
            whole = any(re.search(f"[^{self.BLANK}]{self.BLANK}", s) for s in self.vocab if s not in self.special)
            self.words = re.compile("(?s:.+)" if whole else f"{self.BLANK}*[^{self.BLANK}]+|{self.BLANK}+")
        else:
            self.words = re.compile(self.expand(split[0]["pattern"]["Regex"], unicodedata.category))
        self.splitter = re.compile("(" + "|".join(map(re.escape, sorted(self.special, key=len, reverse=True)))
                                   + ")") if self.special else None
        self.bos = self.first_token(path, t.get("post_processor"))
        self.eos = [self.special[s] for s in END_TOKENS if s in self.special]
        self.chat_format = next((k for k, (mark, _) in CHAT_FORMATS.items() if mark in self.special), None)
        self.cache = {}

    def spm_prefix(self, path, pre, norm, model):
        """When a piece of text gets a blank in front: "never", "first", "always", or "double": even before a blank."""
        if pre:
            prefix = pre.get("prepend_scheme")
            known = pre.get("replacement") == self.BLANK and pre.get("split") is False and not norm
        else:
            prefix, known = "double", norm.get("normalizers") == [
                {"type": "Prepend", "prepend": self.BLANK},
                {"type": "Replace", "pattern": {"String": " "}, "content": self.BLANK}]
        if (not known or prefix not in ("never", "first", "always", "double") or not model.get("byte_fallback")
                or self.whole_words or not all(f"<0x{b:02X}>" in self.vocab for b in range(256))):
            raise RunError(f"{path}: not the tokenizer of a Qwen, Llama 3 or Mistral 7B model")
        return prefix

    def first_token(self, path, post):
        """Id of the token that the file puts in front of a text, such as <|begin_of_text|>, or None."""
        found = None
        for p in (post or {}).get("processors", [post] if post else []):
            if p["type"] == "ByteLevel":
                continue
            single = p.get("single") or []
            names = [x["SpecialToken"]["id"] for x in single if "SpecialToken" in x]
            if (p["type"] != "TemplateProcessing" or found is not None or "Sequence" not in single[-1]
                    or len(names) != len(single) - 1 or len(names) > 1 or any(n not in self.special for n in names)):
                raise RunError(f"{path}: the post-processor does more than add a first token")
            found = self.special[names[0]] if names else None
        return found

    @staticmethod
    def expand(regex, category):
        """Replace \\p{L}, \\p{Lu} and the like, which `re` lacks, by character ranges."""
        ranges = {k.split("}")[0]: [] for k in regex.split("\\p{")[1:]}
        last = {}
        for c in range(sys.maxunicode + 1):
            kind = category(chr(c))
            for k in (kind[0], kind):
                if k not in ranges:
                    continue
                if last.get(k) == c - 1:
                    ranges[k][-1][1] = c
                else:
                    ranges[k].append([c, c])
                last[k] = c
        text = {k: "".join(f"\\U{a:08x}-\\U{b:08x}" for a, b in r) for k, r in ranges.items()}
        out, i, inside = [], 0, False
        while i < len(regex):
            if regex.startswith("\\p{", i):
                name = regex[i + 3:regex.index("}", i)]
                out.append(text[name] if inside else f"[{text[name]}]")
                i += len(name) + 4
            elif regex[i] == "\\":
                out.append(regex[i:i + 2])
                i += 2
            else:
                inside = regex[i] == "[" or inside and regex[i] != "]"
                out.append(regex[i])
                i += 1
        return "".join(out)

    def bpe(self, word):
        if word not in self.cache:
            if self.spm:  # characters, and the bytes of those that are not in the vocabulary
                parts = [p for c in word for p in ([c] if c in self.vocab else [f"<0x{b:02X}>" for b in c.encode("utf-8")])]
            else:
                parts = [self.alphabet[b] for b in word.encode("utf-8")]
                if self.whole_words and "".join(parts) in self.vocab:
                    parts = ["".join(parts)]
            while len(parts) > 1:
                rank, i = min((self.ranks.get(p, 1 << 30), i) for i, p in enumerate(zip(parts, parts[1:])))
                if rank == 1 << 30:
                    break
                parts[i:i + 2] = [parts[i] + parts[i + 1]]
            self.cache[word] = [self.vocab[p] for p in parts]
        return self.cache[word]

    def encode_piece(self, text, first=False):
        """Text in which control tokens mean nothing. first: nothing comes before it."""
        if not text:
            return []
        if self.spm:
            text = text.replace(" ", self.BLANK)
            if self.prefix == "double" or (not text.startswith(self.BLANK)
                                           and (self.prefix == "always" or self.prefix == "first" and first)):
                text = self.BLANK + text
        elif self.nfc:
            text = self.normalize("NFC", text)
        return [i for word in self.words.findall(text) for i in self.bpe(word)]

    def encode(self, text, bos=False):
        """bos: start with the token that the file puts in front of a text, unless the text has it already."""
        out = []
        for i, piece in enumerate(self.splitter.split(text) if self.splitter else [text]):
            if piece in self.special:
                out.append(self.special[piece])
            else:
                out += self.encode_piece(piece, first=not i)
        return self.with_bos(out) if bos else out

    def with_bos(self, ids):
        return ids if self.bos is None or ids[:1] == [self.bos] else [self.bos, *ids]

    def chat(self, question):
        """One question in the model's chat format."""
        if not self.chat_format:
            raise RunError("--chat: the tokenizer has the control tokens of no known chat format")
        if self.chat_format == "llama3":  # its template does that
            question = question.strip()
        return CHAT_FORMATS[self.chat_format][1].replace("%s", question)

    def decode_bytes(self, token):
        if token in self.names_special:
            return self.names_special[token].encode()
        if self.spm:
            name = self.names.get(token, "")
            if len(name) == 6 and name.startswith("<0x"):
                return bytes([int(name[3:5], 16)])
            return name.replace(self.BLANK, " ").encode()
        return bytes(self.bytes[c] for c in self.names.get(token, ""))


# ---- command line -------------------------------------------------------------------------------------

def memory_row(label, n):
    return f"  {label:<34}{n:>15,} B {n / 1e9:>8.3f} GB {n / 2**30:>8.3f} GiB"


def cuda_report(m, bits, kv_quant="fp16"):
    row = memory_row
    kv = f"KV {dict(q8='Q8_0', q4='Q4_0').get(kv_quant, 'F16')}, {m.kv_frames} x {CudaEngine.PAGE_TOKENS} tokens"
    return "\n".join(["GPU memory (one allocation; the CUDA context comes on top)", row(f"NABI panels, {bits:g} bits", m.panels),
                      *([row("routers BF16", m.routers)] if m.routers else []),
                      row("norms F32", m.norms), row("head Q8_0", m.head), row(kv, m.kv), row("work buffers", m.scratch),
                      row("DEVICE TOTAL", m.total), row("embedding (host)", m.embed_host),
                      row("free on the card now", m.device_free)])


def memory_report(m, embed_name, head_name, embed_on_host, kv_name, target_gb):
    row = memory_row
    place = "host" if embed_on_host else "device"
    kv = f"KV {kv_name}, {m.kv_frames} x {PAGE_TOKENS} tokens"
    lines = ["Memory (computed, not measured)", row("NABI panels", m.panels),
             *([row("routers BF16", m.routers)] if m.routers else []), row("norms F32", m.norms),
             row(f"embedding {embed_name} ({place})", m.embed), row(f"head {head_name}", m.head), row(kv, m.kv),
             row("work buffers", m.scratch), row("DEVICE TOTAL", m.device)]
    if m.host:
        lines.append(row("host", m.host))
    if target_gb:
        gb, gib = target_gb * 1e9 - m.device, target_gb * 2**30 - m.device
        lines.append(f"  target {target_gb:g}: {'OK' if gb >= 0 else 'OVER'} in GB ({gb / 1e6:+.1f} MB), "
                     f"{'OK' if gib >= 0 else 'OVER'} in GiB ({gib / 2**20:+.1f} MiB)")
    return "\n".join(lines)


def rates(prompt_ns, token_ns):
    """The first new token comes from the last prompt step, so n tokens span n - 1 decode steps."""
    gaps = [b - a for a, b in zip(token_ns, token_ns[1:])]
    r = {"prompt_tokens": len(prompt_ns), "new_tokens": len(token_ns)}
    r["prefill_tok_s"] = len(prompt_ns) * 1e9 / prompt_ns[-1] if prompt_ns and prompt_ns[-1] else None
    r["decode_tok_s"] = len(gaps) * 1e9 / sum(gaps) if gaps and sum(gaps) else None
    r["decode_ms_median"] = statistics.median(gaps) / 1e6 if gaps else None
    return r


def validate_vault_args(ap, a):
    if getattr(a, "pro_kv", False):
        if getattr(a, "mock", False):
            ap.error("--pro-kv needs a real model")
        if a.kv_quant == "fp16":
            ap.error("--pro-kv needs --kv-quant q8 or q4")
        if a.kv_vault_mount:
            ap.error("--pro-kv cannot be combined with --kv-vault-mount")
    if a.kv_vault_offsets is not None and not a.kv_vault_mount:
        ap.error("--kv-vault-offsets requires --kv-vault-mount")
    if a.kv_vault_mount is not None:
        if a.kv_vault_load or a.kv_vault_save:
            ap.error("mount cannot be combined with prefix save/load")
        a.kv_vault_mount = a.kv_vault_mount.split(",")
        if not all(a.kv_vault_mount):
            ap.error("empty document path")
        if a.kv_vault_offsets is not None:
            try:
                a.kv_vault_offsets = list(map(int, a.kv_vault_offsets.split(",")))
            except ValueError:
                ap.error("expected comma-separated integer offsets")
    if a.kv_vault_mount and a.backend != "cuda":
        ap.error("--kv-vault-mount needs --backend cuda")


def validate_spec_args(ap, a):
    if getattr(a, "self_spec", False):
        if a.backend != "cpu" or a.spec:
            ap.error("--self-spec requires CPU v3/v4 and cannot be combined with --spec")
        a.spec = "self"
    if a.draft_model:
        if a.backend != "cuda" or getattr(a, "mock", False):
            ap.error("--draft-model needs --backend cuda with a real target")
        if a.spec or a.kv_vault_mount:
            ap.error("--draft-model cannot be combined with --spec or --kv-vault-mount")
        a.spec = True
    if a.spec and getattr(a, "mock", False):
        ap.error("--spec needs a real model")
    if a.hot_tokens and (a.backend != "cuda" or a.spec):
        ap.error("--hot-tokens requires --backend cuda without speculation")


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nabi", help=".nabi model file")
    ap.add_argument("--embed", metavar="PATH", help="Q4_0/Q8_0 embedding table outside the model file")
    ap.add_argument("--head", metavar="PATH", help="Q4_0/Q8_0 lm_head table outside the model file")
    ap.add_argument("--tokenizer", metavar="PATH", help="tokenizer.json or its directory (default: next to --nabi)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--prompt")
    src.add_argument("--prompt-ids", metavar="1,2,3", help="token ids; no tokenizer needed")
    ap.add_argument("--chat", action="store_true", help="wrap --prompt in the model's chat template (Qwen3, Llama 3 or Mistral)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=QWEN3_THINKING["temperature"], help="0 is greedy")
    ap.add_argument("--top-p", type=float, default=QWEN3_THINKING["top_p"])
    ap.add_argument("--top-k", type=int, default=QWEN3_THINKING["top_k"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kv-budget-mb", type=float, default=240, help="hard limit of the KV cache (default 240)")
    ap.add_argument("--kv-dtype", choices=("f16", "f32"), default="f16")
    ap.add_argument("--hot-tokens", type=int, default=0,
                    help="CUDA automatic tiering, replaces --kv-budget-mb (e.g. 4096). "
                         "Beyond model positions uses YaRN, up to 8x")
    ap.add_argument("--bitrip-kv", nargs="?", metavar="DIR", const=str(Path.home() / "bitrip" / "kv_controller"),
                    help="page KV to host RAM with Bitrip-KV; DIR holds kv_kernel.c (default %(const)s)")
    ap.add_argument("--embed-on", choices=("host", "device"), default="host",
                    help="where the memory table counts the embedding (default host: a token reads one row of it)")
    ap.add_argument("--backend", choices=("cpu", "cuda"), help="default cpu; cuda never falls back to it")
    ap.add_argument("--cuda-lib", metavar="SO", default=str(CUDA_LIB),
                    help="the GPU engine, from `make cuda-engine` (default %(default)s)")
    ap.add_argument("--kv-vault-mount", metavar="DOC1,DOC2", help="indexed snapshot paths in prompt order, all of the --kv-quant format")
    ap.add_argument("--kv-vault-offsets", metavar="N,M", help="optional absolute RoPE starts in mount order")
    ap.add_argument("--kv-vault-save", metavar="PATH", help="save prompt KV before the last token")
    ap.add_argument("--kv-vault-load", metavar="PATH", help="restore KV for a matching prompt prefix")
    ap.add_argument("--kv-quant", choices=("fp16", "q8", "q4"), default="fp16",
                    help="KV cache: q8 holds 1.88 times the tokens in the same memory, q4 3.56 "
                         "times, but neither is bit-exact and q4 loses more (default fp16)")
    ap.add_argument("--pro-kv", action="store_true", help="center the keys of a q8 or q4 cache before RoPE")
    ap.add_argument("--draft-model", metavar="FILE", help="small CUDA .nabi model with the same token IDs, up to three guesses per pass")
    ap.add_argument("--self-spec", action="store_true", help="draft with the outer half of CPU v3/v4 blocks")
    ap.add_argument("--spec", action="store_true", help="speculative decoding by prompt lookup: the same output, "
                                                        "faster where the text repeats itself")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--vram-target-gb", type=float, help="compared with the device total; with --backend cuda the hard limit; "
                                                         "0 is off (CUDA defaults: v1 4.6, v3 7.2, v4 MoE 17)")
    ap.add_argument("--bench", action="store_true", help="ignore end tokens and print JSON")
    ap.add_argument("--plan-14b", action="store_true", help="print the Qwen3-14B memory table and exit")
    a = ap.parse_args(argv)
    a.backend_implied, a.backend = a.backend is None, a.backend or "cpu"
    if not a.plan_14b and not (a.nabi and (a.prompt is not None or a.prompt_ids)):
        ap.error("give --nabi and --prompt or --prompt-ids, or --plan-14b")
    if not (1 <= a.max_tokens < 2**31 and 0 < a.kv_budget_mb < 1e12 and 0 <= a.top_k < 2**32):
        ap.error("--max-tokens and --kv-budget-mb must be positive, --top-k not negative, and all of sane size")
    if not (math.isfinite(a.temperature) and abs(a.temperature) < 1e30 and 0 <= a.top_p < 1e30):
        ap.error("--temperature must be finite and --top-p a number that is not negative")
    if not (0 <= a.seed < 2**64 and 0 <= a.threads < 2**16 and 0 <= (a.vram_target_gb or 0) < 1e12):
        ap.error("--seed, --threads or --vram-target-gb is out of range")
    validate_vault_args(ap, a)
    validate_spec_args(ap, a)
    return a


def generate(a):
    budget = int(a.kv_budget_mb * 1e6)
    kv_dtype = {"q4": Q4_0, "q8": Q8_0}.get(a.kv_quant, F16 if a.kv_dtype == "f16" else F32)
    on_host = a.embed_on == "host"
    target = CPU_TARGET_GB if a.vram_target_gb is None else a.vram_target_gb
    if a.plan_14b:
        m = plan(load_library(), QWEN3_14B, budget, kv_dtype=kv_dtype, embed_on_host=on_host, pro_kv=a.pro_kv)
        print("Qwen3-14B, computed from its shape")
        print(memory_report(m, "Q4_0", "Q8_0", on_host, a.kv_dtype.upper(), target))
        return 0

    header, tok = read_header(a.nabi), None
    if a.tokenizer or (Path(a.nabi).parent / "tokenizer.json").exists():
        tok = Tokenizer(a.tokenizer or Path(a.nabi).parent)
    if a.prompt_ids:
        ids = [int(i) for i in a.prompt_ids.split(",")]
    elif tok:
        ids = tok.encode(tok.chat(a.prompt) if a.chat else a.prompt, bos=True)
    else:
        raise RunError("--prompt needs --tokenizer (or use --prompt-ids)")
    if not ids or min(ids) < 0 or max(ids) >= header.vocab:
        raise RunError("the prompt is empty or has token ids outside the vocabulary")
    eos = [] if a.bench or not tok else tok.eos

    # Without paging, positions beyond the budget can never be used. With it, a request that fits in the
    # budget never pages, however few frames that takes; the engine refuses a budget too small to page.
    limit = min(header.max_positions or BITRIP_MAX_TOKENS, BITRIP_MAX_TOKENS)
    max_seq = min(len(ids) + a.max_tokens, limit) if a.bitrip_kv else 0
    cuda = a.backend == "cuda"
    if a.backend_implied and unused_gpu():
        warn("running on the CPU although this machine has an NVIDIA GPU. Use --backend cuda, or --backend cpu to hide this")
    if a.hot_tokens:
        max_seq = len(ids) + a.max_tokens - 1
        limit = max_seq
    with open_cuda(a, max_seq) if cuda else Engine(
            a.nabi, a.embed, a.head, budget, max_seq, kv_dtype, on_host, bool(a.bitrip_kv),
            bitrip=build_bitrip(a.bitrip_kv) if a.bitrip_kv else None, threads=a.threads, pro_kv=a.pro_kv) as e:
        m = e.memory()
        draft_memory = e.draft.memory() if cuda and e.draft else None
        row = header.vocab * header.hidden
        name = {row * 4: "F32", row * 2: "F16", row // 32 * 18: "Q4_0", row // 32 * 34: "Q8_0", 0: "tied"}
        say = lambda *x, **k: print(*x, file=sys.stderr, flush=True, **k)
        say(cuda_report(m, weight_bits(header), a.kv_quant) if cuda else
            memory_report(m, name[m.embed], name[m.head], bool(m.host),
                          {"q4": "Q4_0", "q8": "Q8_0"}.get(a.kv_quant, a.kv_dtype.upper()), target))
        if draft_memory:
            say(memory_row("additional draft VRAM", draft_memory.total))
        say(f"{len(ids)} prompt tokens, backend {a.backend}{', speculative' if a.spec else ''}\n")

        prompt_ns, token_ns, stop = [], [], []
        utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        shown = [time.monotonic()]
        tty = sys.stderr.isatty()

        def on_event(ev):
            (prompt_ns if ev.is_prompt else token_ns).append(ev.ns)
            if not ev.is_prompt and not a.bench:
                if ev.token not in eos:
                    data = tok.decode_bytes(ev.token) if tok else b""
                    if tok and tok.spm and a.chat and len(token_ns) == 1:
                        data = data.removeprefix(b" ")  # it separates the reply from [/INST]
                    text = utf8.decode(data) if tok else f"{ev.token} "
                    print(text, end="", flush=True)
            if time.monotonic() - shown[0] >= 5:  # live speed over the last 32 tokens
                shown[0] = time.monotonic()
                window = (prompt_ns if ev.is_prompt else token_ns)[-33:]
                if len(window) > 1:
                    speed = (len(window) - 1) * 1e9 / max(1, window[-1] - window[0])
                    what = f"prefill {ev.index + 1}/{len(ids)}" if ev.is_prompt else f"{ev.index + 1} tok"
                    say(f"\x1b[2m[{what}, {speed:.2f} tok/s]\x1b[0m" if tty else f"\n[{what}, {speed:.2f} tok/s]",
                        end="" if tty else "\n")
            return bool(stop)

        old = signal.signal(signal.SIGINT, lambda *_: stop.append(1))  # finish the current token
        try:
            status, _ = e.generate(ids, a.max_tokens, a.temperature, a.top_p, a.top_k, a.seed, eos, on_event,
                                   spec=a.spec, kv_vault_load=a.kv_vault_load, kv_vault_save=a.kv_vault_save,
                                   kv_vault_mount=a.kv_vault_mount, kv_vault_offsets=a.kv_vault_offsets)
        finally:
            signal.signal(signal.SIGINT, old)
        r, s = rates(prompt_ns, token_ns), e.stats()
        if a.hot_tokens:
            m = e.memory()
        spec = as_dict(e.spec_stats) if a.spec and e.spec_stats else None
        if spec:
            spec["acceptance_rate"] = e.spec_stats.acceptance_rate
            r["decode_ms_median"] = None  # tokens come several at a time

    if not a.bench:
        print(utf8.decode(b"", True), flush=True)
    show = lambda x: "-" if x is None else f"{x:.2f}"
    say(f"\n{r['new_tokens']} tokens ({STATUS[status]}): decode {show(r['decode_tok_s'])} tok/s "
        f"(median {show(r['decode_ms_median'])} ms), prefill {show(r['prefill_tok_s'])} tok/s")
    if spec:
        say(f"speculative: {spec['emitted']} tokens in {spec['passes']} passes, {spec['accepted']} of {spec['drafted']} guesses right "
            f"({spec['acceptance_rate']:.1%})")
    if a.bitrip_kv or a.hot_tokens:
        say(f"KV pages: {s.pages} written, {s.resident} resident, {s.evicted} evicted, {s.prefetched} fetched back, "
            f"{s.host_bytes / 1e6:.1f} MB in host RAM")
    if status == KV_FULL:
        if max(len(prompt_ns), len(prompt_ns) + len(token_ns) - 1) >= limit:
            say(f"All {limit} positions of the model are used.")
        else:
            say("The KV cache is full. Raise --kv-budget-mb" + (" and --vram-target-gb." if cuda else
                                                                "." if a.bitrip_kv else " or use --bitrip-kv."))
    if a.bench:
        moe = {k: getattr(header, k) for k in ("num_experts", "num_experts_per_tok", "moe_intermediate")
               if header.version == VERSION_MOE}
        print(json.dumps({"model": Path(a.nabi).name, "backend": a.backend, "version": header.version,
                          "bits_per_weight": weight_bits(header), **moe,
                          "kv_quant": a.kv_quant, "pro_kv": a.pro_kv,
                          "status": STATUS[status], **r, "spec": spec,
                          "memory": as_dict(m), "kv": as_dict(s),
                          **({"draft_model": Path(a.draft_model).name, "draft_memory": as_dict(draft_memory)}
                             if draft_memory else {})}, indent=1))
    return 0


def main(argv=None):
    a = parse_args(argv)
    try:
        return generate(a)
    except (RunError, OSError, ValueError, KeyError) as e:
        sys.exit(f"error: {e if isinstance(e, (RunError, OSError)) else f'{type(e).__name__}: {e}'}")


if __name__ == "__main__":
    sys.exit(main())
