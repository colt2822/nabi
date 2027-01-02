#!/usr/bin/env python3
"""nabi: check this machine, download a model, chat with it, serve it and measure it.

    nabi doctor                      what this machine can run, and how to fix what is missing
    nabi pull qwen3-14b              download and verify a model; Qwen4 has tags: qwen4-35b:2.9bit (default), :2.25bit, :3.25bit
    nabi run qwen3-14b               chat; add a prompt for one answer
    nabi serve qwen3-14b             Web UI, OpenAI and Ollama APIs
    nabi warm . --name project       save a Qwen4 prefix for run or serve --warm project
    nabi setup cline --check         settings for Cursor, Cline, Aider or OpenClaw
    nabi bench qwen3-14b             speed, power and file check
    nabi list, nabi rm qwen3-14b     downloaded models

No model yet? `nabi run --mock` shows how it works. Models are kept in ~/.nabi/models; NABI_HOME replaces ~/.nabi.
Options of tools/nabi_serve.py can follow `--` in run and serve: nabi serve qwen3-14b -- --kv-budget-mb 960
Python standard library only.
"""
import argparse
import collections
import http.client
import json
import math
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nabi_qwen4 as q4  # noqa: E402
import nabi_setup  # noqa: E402
import nabi_warm  # noqa: E402
from nabi_pull import (INCOMPLETE, MODELS, QWEN4_29_FILES, QWEN4_FILES, UxError, canonical, cmd_list, cmd_pull, cmd_rm,  # noqa: E402,F401
                       folder_name, installed, model_path, models_dir, nabi_file, resolve_model, say, two_lines)

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
CLI_BIN, CUDA_LIB = ROOT / "build" / "nabi", ROOT / "build" / "libnabi_cuda.so"
QWEN4_BIN = ROOT / "build" / "nabi_qwen4_cuda"

# Compute capabilities that the default `make cuda-engine` has code for: sm_61 and sm_86 also run on later minor versions.
DEFAULT_CUDA = ("6.1", "6.2", "8.6", "8.7", "8.9")


# ---- hardware -------------------------------------------------------------------------------------------

def nvidia_smi(fields):
    """Rows of `nvidia-smi --query-gpu`, or None without a working driver."""
    exe = shutil.which("nvidia-smi") or shutil.which("nvidia-smi", path="/usr/lib/wsl/lib")
    if not exe:
        return None
    args = [exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    # nvidia-smi ignores CUDA_VISIBLE_DEVICES. Honor a single pinned physical GPU during auto-tuning too.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and visible.isdecimal():
        args.append("--id=" + visible)
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode:
        return None
    rows = [[x.strip() for x in line.split(",")] for line in r.stdout.splitlines()]
    return [dict(zip(fields, row)) for row in rows if len(row) == len(fields)]


def to_float(text):
    try:
        value = float(text)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):  # "[N/A]", "[Not Supported]"
        return None


def cap_number(cap):
    m = re.fullmatch(r"(\d+)\.(\d+)", cap or "")
    return int(m[1]) * 10 + int(m[2]) if m else 0


def detect_gpus():
    """The NVIDIA GPUs that CUDA_VISIBLE_DEVICES does not hide. Sizes in GB of 10^9 bytes, as in --vram-target-gb."""
    gpus = []
    for r in nvidia_smi(["index", "uuid", "name", "memory.total", "memory.free", "compute_cap", "driver_version"]) or []:
        total, free = to_float(r["memory.total"]), to_float(r["memory.free"])
        if total is None or not r["index"].isdigit():
            continue
        gpus.append(dict(index=int(r["index"]), uuid=r["uuid"], name=r["name"], vram_total_gb=round(total * 2**20 / 1e9, 2),
                         vram_free_gb=round((total if free is None else free) * 2**20 / 1e9, 2),
                         compute_cap=r["compute_cap"], driver=r["driver_version"]))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return gpus
    keep = []
    for v in visible.split(","):
        found = [g for g in gpus if v.strip() and (v.strip() == str(g["index"]) or g["uuid"].startswith(v.strip()))]
        if not found:
            break  # CUDA ignores everything after the first unknown entry
        keep += found[:1]
    return keep


def best_gpu(gpus):
    """The usable GPU with the most free memory, or the first one if none is usable."""
    usable = [g for g in gpus if cap_number(g["compute_cap"]) >= 61]
    return max(usable, key=lambda g: g["vram_free_gb"]) if usable else gpus[0] if gpus else None


def detect_cpu():
    arch, name, flags = platform.machine(), "", set()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name" and not name:
                name = value.strip()
            elif key.strip() == "flags" and not flags:
                flags = set(value.split())
    except OSError:
        pass
    ram = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            ram[key] = int(value.split()[0]) * 1024 / 1e9
    except (OSError, ValueError, IndexError):
        pass
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    simd = {f: f in flags for f in ("avx2", "fma", "f16c")}
    return dict(name=name or arch, arch=arch, cores=cores or 1, **simd, ok=arch != "x86_64" or all(simd.values()),
                ram_total_gb=round(ram.get("MemTotal", 0), 1), ram_available_gb=round(ram.get("MemAvailable", 0), 1))


def vram_target(gpu, free=True):
    """--vram-target-gb: leaves room for the CUDA context, which comes on top of it. Never 0, which means no limit."""
    room = min(gpu["vram_total_gb"] - 0.6, gpu["vram_free_gb"] - 0.4) if free else gpu["vram_total_gb"] - 0.6
    return max(0.1, int(room * 10 + 1e-6) / 10)


def cuda_build_command(cap="8.6"):
    if cap in DEFAULT_CUDA or not cap_number(cap):
        return "make -j2 cuda-engine"
    sm = cap.replace(".", "")
    return f"make -B cuda-engine NVCCFLAGS='-O3 -gencode arch=compute_{sm},code=sm_{sm}'"


def qwen4_build_command(cap="8.9"):
    sm = cap_number(cap)
    return f"make -B qwen4-cuda QWEN4_ARCH={61 if sm < 70 else sm}"


def doctor_report():
    cpu, gpus = detect_cpu(), detect_gpus()
    gpu = best_gpu(gpus)
    cc = shutil.which(os.environ.get("CC", "cc"))
    project = shlex.quote(str(ROOT))
    build = {"nabi": CLI_BIN.exists(), "libnabi_cuda": CUDA_LIB.exists(), "nabi_qwen4_cuda": QWEN4_BIN.exists(), "compiler": bool(cc)}
    fixes = []
    fix = lambda problem, how: fixes.append(dict(problem=problem, fix=how))
    release = (ROOT / "RELEASE").is_file()
    if release:
        # Releases use runtime ISA dispatch and ship the engine and sampler.
        # A compiler or a populated source cache cannot fix a broken install.
        import nabi_run
        import nabi_serve
        cpu["ok"] = cpu["arch"] == "x86_64"
        try:
            nabi_run.load_library()
            nabi_serve.load_sampler()
            subprocess.run([CLI_BIN, "--help"], check=True, capture_output=True, timeout=10)
            engine = cpu["ok"]
        except (OSError, AttributeError, subprocess.SubprocessError) as e:
            engine = False
            fix(f"The packaged CPU engine failed to load ({e}).",
                "Check the Linux x86-64 runtime, glibc, zlib and libgomp, then reinstall the archive.")
        build["release"] = (ROOT / "RELEASE").read_text().strip()
    else:
        cache = Path(os.environ.get("NABI_RUN_CACHE") or Path.home() / ".cache" / "nabi_run")
        engine = bool(cc) or any(cache.glob("libnabi_run-*.so"))
        if not cpu["ok"]:
            fix(f"This CPU lacks {', '.join(f.upper() for f in ('avx2', 'fma', 'f16c') if not cpu[f])}.",
                "Use a machine with an Intel Haswell (2013), AMD Zen or newer CPU. In a VM, pass the host's CPU type through.")
        if not engine:
            fix("There is no C compiler, and the engine is compiled on first use.",
                "sudo apt install build-essential zlib1g-dev libssl-dev")
        if not build["nabi"]:
            fix("The command-line engine build/nabi is not built.", f"cd {project} && make -j2 nabi")
    usable = bool(gpu) and cap_number(gpu["compute_cap"]) >= 61
    if gpu and not usable:
        fix(f"{gpu['name']} is older than Pascal (compute capability {gpu['compute_cap']}); the GPU engine needs 6.1.",
            "Run on the CPU, which nabi does by itself, or use a GTX 10-series card or newer.")
    elif gpu and not build["libnabi_cuda"]:
        fix(f"{gpu['name']} is not used: the GPU engine build/libnabi_cuda.so is not built.",
            "Install the matching CUDA release or keep using the CPU." if release else
            f"Install a CUDA 12 toolkit and libssl-dev, then: cd {project} && {cuda_build_command(gpu['compute_cap'])}")
    elif gpu and gpu["compute_cap"] not in DEFAULT_CUDA:
        fix(f"The default GPU build has no code for {gpu['name']} (compute capability {gpu['compute_cap']}).",
            f"Unless you built for it already: cd {project} && {cuda_build_command(gpu['compute_cap'])}")
    if not gpus and os.environ.get("CUDA_VISIBLE_DEVICES") is None and any(Path("/dev").glob("nvidia[0-9]*")):
        fix("There is an NVIDIA GPU, but nvidia-smi does not work.", "Install or repair the NVIDIA driver, then reboot.")
    models = []
    for alias, m in MODELS.items():
        on = None if m["device_gb"] is None else \
             "gpu" if usable and vram_target(gpu, free=False) >= (qwen4_need(m, QWEN4_LEAST) if "v5" in m else m["device_gb"] + 0.3) else \
             "cpu" if "v5" not in m and cpu["ok"] and cpu["ram_total_gb"] >= m["size_gb"] + 4 else None
        models.append(dict(alias=alias, size=m["size"], published=bool(m["repo"]), runs_on=on,
                           recommended=bool(m["repo"] and on and "v5" not in m)))
    return dict(ready=cpu["ok"] and engine, gpu_ready=usable and build["libnabi_cuda"], cpu=cpu, gpu=gpu, gpus=gpus,
                build=build, models=models, recommended=[m["alias"] for m in models if m["recommended"]], fixes=fixes)


def cmd_doctor(a):
    r = doctor_report()
    if a.json:
        print(json.dumps(r, indent=1))
        return 0 if r["ready"] else 1
    cpu, mark = r["cpu"], lambda ok: "ok" if ok else "--"
    simd = " ".join(f"{f.upper()} {'yes' if cpu[f] else 'NO'}" for f in ("avx2", "fma", "f16c"))
    print(f"[{mark(cpu['ok'])}] CPU   {cpu['name']}, {cpu['cores']} cores" + (f", {simd}" if cpu["arch"] == "x86_64" else ""))
    print(f"     RAM   {cpu['ram_total_gb']:.1f} GB, {cpu['ram_available_gb']:.1f} GB available")
    for g in r["gpus"]:
        print(f"[{mark(cap_number(g['compute_cap']) >= 61)}] GPU   {g['name']}, {g['vram_total_gb']:.1f} GB, {g['vram_free_gb']:.1f} GB free, "
              f"compute capability {g['compute_cap']}, driver {g['driver']}")
    if not r["gpus"]:
        print("     GPU   no NVIDIA GPU found. CPU inference is available for compatible models.")
    print(f"[{mark(r['build']['nabi'])}] build/nabi")
    if r["gpus"] or r["build"]["libnabi_cuda"]:
        print(f"[{mark(r['build']['libnabi_cuda'])}] build/libnabi_cuda.so")
    print("\nModels for this machine:")
    for m in r["models"]:
        what = {"gpu": "fits the GPU", "cpu": "fits in RAM, runs on the CPU", None: "too big for this machine"}[m["runs_on"]]
        if "v5" in MODELS[m["alias"]]:
            what = "needs an NVIDIA GPU with enough memory" if not m["runs_on"] else what if r["build"]["nabi_qwen4_cuda"] else \
                   f"fits the GPU after: {qwen4_build_command(r['gpu']['compute_cap'])}"
        print(f"  {m['alias']:20} {m['size']:>13}  {what if m['published'] else 'not published yet'}")
    for f in r["fixes"]:
        print("\n" + two_lines(f["problem"], f["fix"]))
    if r["ready"]:
        # The biggest model that fits the GPU. On the CPU the smallest, because speed is what is short there.
        on_gpu = [m["alias"] for m in r["models"] if m["recommended"] and m["runs_on"] == "gpu"]
        first = on_gpu[-1:] or r["recommended"][:1]
        print("\nReady to run on the " + ("GPU." if r["gpu_ready"] else "CPU."),
              f"Next: nabi pull {first[0]}" if first else "Try: nabi run --mock")
    else:
        print("\nNot ready: see the fixes above.")
    return 0 if r["ready"] else 1


# ---- errors ---------------------------------------------------------------------------------------------

def explain_error(stderr_text, gpu_info=None):
    """Two lines, "Problem: ..." and "Fix: ...", for what an engine wrote to stderr. gpu_info: an entry of detect_gpus()."""
    text, g = stderr_text or "", gpu_info or {}
    has = lambda pattern: re.search(pattern, text, re.I)
    card = g.get("name", "the GPU")
    cap = g.get("compute_cap", "")
    if has(r"libnabi_cuda\S*,? which does not exist|libnabi_cuda\S*: cannot open shared object|does not export nabi_cuda"
           r"|cuda-engine`?\.?\s*$|rebuild cuda-engine"):
        return two_lines("The GPU engine build/libnabi_cuda.so is missing or out of date.",
                         f"Install a CUDA 12 toolkit and run `{cuda_build_command(cap)}` in {ROOT}, or add --backend cpu.")
    if has(r"tokenizer\.json|needs --tokenizer") and has(r"no such file|not found|needs --tokenizer"):
        return two_lines("tokenizer.json is missing next to the model file.",
                         "Run `nabi pull <model>` again, or copy tokenizer.json of the base model into the model's folder.")
    old = has(r"is sm_(\d+); sm_61 is needed")
    if old:
        return two_lines(f"{card} is sm_{old[1]}, and the GPU engine needs sm_61 (Pascal, GTX 10 series) or newer.",
                         "Add --backend cpu, or use a newer NVIDIA card.")
    if has(r"no kernel image|invalid device kernel image|device kernel image is invalid"):
        what = f"`{cuda_build_command(cap)}`" if cap and cap not in DEFAULT_CUDA else "`make -B cuda-engine`"
        return two_lines(f"The GPU engine was built without code for {card}{f' (compute capability {cap})' if cap else ''}.",
                         f"Run {what} in {ROOT}, or add --backend cpu.")
    if has(r"not the tokenizer of|unsupported dimensions|unsupported arch|control tokens of no known chat"):
        return two_lines("This model's architecture is not supported. NaBi runs Qwen3, Llama 3, Mistral 7B v0.3 and Devstral Small 2 models.",
                         "Use a supported model, such as `nabi pull qwen3-14b`, with the tokenizer.json of its own base model.")
    if has(r"CUDA_ERROR_OUT_OF_MEMORY|cuda.*out of memory|bytes free, \d+ are needed|insufficient VRAM"
           r"|does not fit in \d+ bytes|more than the budget|behind PCIe"):
        free = f" ({g['vram_free_gb']:.1f} of {g['vram_total_gb']:.1f} GB free on {card})" if "vram_free_gb" in g else ""
        return two_lines(f"The model does not fit in GPU memory{free}.",
                         "Close other programs that use the GPU (see nvidia-smi), use a smaller model such as qwen3-14b, or add --backend cpu.")
    if has(r"out of memory|MemoryError|cannot allocate memory"):
        return two_lines("This machine ran out of RAM.", "Close other programs or use a smaller model such as qwen3-14b.")
    if has(r"libcuda|no CUDA-capable device|driver version is insufficient|unknown error.*cuda"):
        return two_lines("The NVIDIA driver is missing, too old for this build, or shows no GPU.",
                         "Update the NVIDIA driver and check that nvidia-smi works, or add --backend cpu.")
    if has(r"address already in use"):
        return two_lines("Another program already uses this port.", "Stop it, or choose another port with --port 8081.")
    if has(r"makes the server reachable|needs an API key"):
        return two_lines("A server that other machines can reach needs an API key.",
                         "Set one first: export NABI_API_KEY=$(openssl rand -hex 16)")
    if has(r"not a \.nabi file|truncated|bad safetensors header"):
        return two_lines("The model file is damaged or is not a .nabi file. GGUF and safetensors files do not work.",
                         "Download it again with `nabi rm <model>` and `nabi pull <model>`.")
    if has(r"cannot build lib|No such file or directory: 'cc'"):
        return two_lines("The CPU engine could not be compiled.", "sudo apt install build-essential zlib1g-dev libssl-dev")
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    last = re.sub(r"^(\S+\.py: )?error: ", "", lines[-1])[:300] if lines else "The engine stopped without a message."
    return two_lines(last, "Run `nabi doctor` to check this machine.")


# ---- tuning ---------------------------------------------------------------------------------------------

def auto_tune(name, path, gpus=None, backend=None, vram_target_gb=None, kv_quant=None, spec=True, cuda_lib=None):
    """Settings for this machine: backend, kv_quant, vram_target_gb, spec, the GPU, and notes that say why.
    What the caller gives is kept."""
    gpu = best_gpu(detect_gpus() if gpus is None else gpus)
    lib = Path(cuda_lib or CUDA_LIB)
    m = MODELS.get(name)
    need = m["device_gb"] if m else Path(path).stat().st_size / 1e9
    notes = []
    if backend is None:
        backend = "cpu"
        if gpu:
            if cap_number(gpu["compute_cap"]) < 61:
                notes.append(f"using the CPU: {gpu['name']} is older than Pascal")
            elif not lib.exists():
                notes.append("using the CPU: the GPU engine is not built, see `nabi doctor`")
            elif (vram_target_gb or vram_target(gpu)) < need + 0.3:
                notes.append(f"using the CPU: {name} needs about {need + 0.7:.1f} GB of GPU memory, {gpu['name']} has "
                             f"{gpu['vram_free_gb']:.1f} GB free")
            else:
                backend = "cuda"
    if backend == "cuda" and vram_target_gb is None and gpu:
        vram_target_gb = vram_target(gpu)
    return dict(backend=backend, kv_quant=kv_quant or "q8", spec=spec, gpu=gpu if backend == "cuda" else None,
                vram_target_gb=vram_target_gb if backend == "cuda" else None, notes=notes)


# GB per position of Qwen4's KV cache and index: the whole card at 524,288 and at 4,096 positions on an RTX 4090.
QWEN4_POSITION = {"pro-q4": 8.08e-6, "pro-q8": 12.91e-6, "fp32": 47.5e-6}
QWEN4_LEAST, QWEN4_USUAL = 8192, 524288  # positions; device_gb in nabi_pull.py is for the second. More, up to 1,048,576, only with --ctx


def qwen4_need(m, ctx, kv="pro-q4"):
    """GB of GPU memory."""
    return m["device_gb"] - QWEN4_USUAL * QWEN4_POSITION["pro-q4"] + ctx * QWEN4_POSITION[kv] + 0.3


def qwen4_tune(name, path, gpus=None, backend=None, vram_target_gb=None, kv=None, ctx=None, drafts=True):
    """auto_tune() for Qwen4, which only runs on a GPU: the longest context that fits."""
    gpu, kv = best_gpu(detect_gpus() if gpus is None else gpus), kv or "pro-q4"
    if backend == "cpu" or not gpu:
        raise UxError(f"{name} needs an NVIDIA GPU.", "Use qwen3-14b on the CPU, or see `nabi doctor`.")
    if not QWEN4_BIN.exists():
        raise UxError("The Qwen4 engine build/nabi_qwen4_cuda is not built.",
                      "The -cpu archive does not have it. Install the -cuda archive, which needs no compiler, or use the Docker image." if (ROOT / "RELEASE").is_file() else
                      f"Install a CUDA toolkit, then: cd {shlex.quote(str(ROOT))} && {qwen4_build_command(gpu['compute_cap'])}")
    # A file of another name is judged as the biggest published one.
    m = MODELS.get(name) if MODELS.get(name, {}).get("device_gb") else MODELS["qwen4-35b:2.9bit"]
    room = vram_target_gb or vram_target(gpu)
    if not ctx:
        ctx = QWEN4_USUAL
        while ctx > QWEN4_LEAST and qwen4_need(m, ctx, kv) > room:
            ctx //= 2
    if qwen4_need(m, ctx, kv) > room:
        smaller = "qwen4-35b:2.25bit, or " if m is not MODELS["qwen4-35b:2.25bit"] else ""
        raise UxError(f"{name} with {ctx} positions needs about {qwen4_need(m, ctx, kv):.1f} GB of GPU memory, {gpu['name']} has {room:.1f} GB to use.",
                      f"Use {smaller}a smaller --ctx, or free GPU memory.")
    return dict(backend="cuda", kv=kv, ctx=ctx, gpu=gpu, spec=False, drafts=drafts, notes=[] if ctx >= QWEN4_USUAL else [f"context {ctx}, what fits {gpu['name']}"])


def tune_args(tune):
    """The settings as options of nabi_run.py and nabi_serve.py."""
    if "kv" in tune:
        warm = ["--warm", tune["warm"]] if tune.get("warm") else []
        return ["--backend", "cuda", "--kv", tune["kv"], "--ctx", str(tune["ctx"]), *warm] + ["--drafts", "off"] * (not tune["drafts"])
    out = ["--backend", tune["backend"], "--kv-quant", tune["kv_quant"]]
    if tune.get("pro_kv"):
        out.append("--pro-kv")
    if tune["vram_target_gb"] is not None:
        out += ["--vram-target-gb", f"{tune['vram_target_gb']:g}"]
    return out + ["--spec"] * bool(tune["spec"])


def child_env(tune=None, api_key=None):
    env = dict(os.environ)
    if tune and tune["gpu"]:  # the engine takes the first device it sees
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(tune["gpu"]["index"]))
    if api_key:  # not on the command line, where other users can see it
        env["NABI_API_KEY"] = api_key
    return env


def build_serve_args(path=None, tune=None, name=None, host="127.0.0.1", port=8080, mock=False, no_think=False, extra=()):
    """Arguments of tools/nabi_serve.py."""
    for option in extra:
        if option.partition("=")[0] in ("--host", "--port", "--api-key", "--nabi", "--mock", "--warm"):
            raise UxError(f"{option.partition('=')[0]} is managed by the launcher.", "Set server options before -- in `nabi serve`.")
    args = ["--mock"] if mock else ["--nabi", str(path), *tune_args(tune)]
    if any(x.split("=")[0] in ("--hot-tokens", "--draft-model") for x in extra) and "--spec" in args:
        args.remove("--spec")  # cannot be combined
    if name:
        args.append(f"--model-name={name}")
    return [*args, "--host", host, "--port", str(port), *["--no-think"] * no_think, *extra]


def prepare(a):
    """(name, path, tune) for the options of run and serve."""
    if a.mock:
        return "nabi-mock", None, None
    if a.warm is not None:
        info = nabi_warm.metadata(a.warm)
        a.model = a.model or info["model"]
        a.kv = a.kv or info["kv"]
        if a.kv != info["kv"]:
            raise UxError(f"{a.warm} uses {info['kv']}.", "Omit --kv or use the same format.")
    if not a.model:
        raise UxError("No model given.", f"nabi {a.command} qwen3-14b, or nabi {a.command} --mock to try it without a model.")
    name, path = resolve_model(a.model)
    if q4.is_v5(path):
        if a.kv_quant or a.pro_kv:
            raise UxError("--kv-quant and --pro-kv are not for Qwen4.", "Use --kv pro-q4, pro-q8 or fp32.")
        tune = qwen4_tune(name, path, backend=a.backend, vram_target_gb=a.vram_target_gb, kv=a.kv, ctx=a.ctx, drafts=not a.no_spec)
        if a.warm:
            tune["warm"] = a.warm
        for note in tune["notes"]:
            say(f"note: {note}")
        return name, path, tune
    if a.warm:
        raise UxError("--warm requires a Qwen4 v5 model.", "Use the model that created this snapshot.")
    if a.kv == "fp32":
        raise UxError("--kv fp32 is only for Qwen4.", "Use --kv-quant fp16 for the most precise KV cache of this model.")
    if a.kv:
        a.pro_kv, a.kv_quant = True, a.kv.removeprefix("pro-")
    if a.ctx:
        a.extra = ["--ctx", str(a.ctx), *a.extra]
    tune = auto_tune(name, path, backend=a.backend, vram_target_gb=a.vram_target_gb, kv_quant=a.kv_quant, spec=not a.no_spec)
    tune["pro_kv"] = a.pro_kv
    for note in tune["notes"]:
        say(f"note: {note}")
    return name, path, tune


def cmd_warm(a):
    if a.list:
        return nabi_warm.list_snapshots()
    if a.rm is not None:
        return nabi_warm.remove(a.rm)
    nabi_warm.snapshot_dir(a.name)
    name, path = resolve_model(a.model)
    if not q4.is_v5(path):
        raise UxError("Repository snapshots need a Qwen4 v5 model.", "Use --model qwen4-35b.")
    tune = qwen4_tune(name, path, kv=a.kv, ctx=a.ctx)
    selector = name if path.parent.parent == models_dir() else str(path)
    return nabi_warm.create(a.path, a.name, selector, path, tune["kv"], tune["ctx"], QWEN4_BIN, child_env(tune))


# ---- the server as a child process ------------------------------------------------------------------------

class ServerProcess:
    """nabi_serve.py, from its first line of output to its end. Raises UxError with an explanation if it does not start."""

    def __init__(self, args, env, gpu=None, echo=False):
        self.port, self.tail, self.gpu = None, collections.deque(maxlen=60), gpu
        self.echo, self.ready = echo, threading.Event()
        # A session of its own: Ctrl-C at the prompt must stop a reply, not the server.
        self.proc = subprocess.Popen([sys.executable, "-B", str(TOOLS / "nabi_serve.py"), *args], env=env, start_new_session=True,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", errors="replace")
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()
        try:
            while not self.ready.wait(0.2):
                pass
            if self.port is None:
                self.proc.wait()
                raise self.failure()
        except BaseException:
            self.stop()
            raise

    def read(self):
        for line in self.proc.stderr:
            self.tail.append(line)
            m = None if self.port else re.search(r" on http://\S+:(\d+)/v1, context", line)
            if m:
                self.port = int(m[1])
                self.ready.set()
            elif line.startswith("warning:") or self.echo and self.port:
                say(line.rstrip())
        self.ready.set()

    def failure(self):
        self.reader.join(2)
        return UxError(explain_error("".join(self.tail), self.gpu))

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.reader.join(2)
        self.proc.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop()


def chat(server, key, messages, max_tokens, on_text):
    """One reply, streamed to on_text(kind, text) with kind "content" or "reasoning". Returns (answer, info)."""
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=600)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(dict(
            messages=messages, max_tokens=max_tokens, stream=True, stream_options={"include_usage": True})),
            {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        r = conn.getresponse()
        if r.status != 200:
            raise RuntimeError(error_text(r.read()))
        answer, first, reason, usage = [], None, None, {}
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if line == "data: [DONE]":
                break
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(error_text(line[6:]))
            usage = event.get("usage") or usage
            for c in event.get("choices", ()):
                reason = c.get("finish_reason") or reason
                for field, kind in (("reasoning_content", "reasoning"), ("content", "content")):
                    text = c["delta"].get(field)
                    if text:
                        first = first or time.monotonic()
                        if kind == "content":
                            answer.append(text)
                        on_text(kind, text)
        else:
            raise RuntimeError("the server ended the reply before [DONE]")
        if reason is None:
            raise RuntimeError("the server ended the reply without a finish reason")
        tokens, seconds = usage.get("completion_tokens", 0), time.monotonic() - first if first else 0
        return "".join(answer), dict(tokens=tokens, reason=reason, tok_s=(tokens - 1) / seconds if tokens > 1 and seconds else None)
    except (OSError, http.client.HTTPException) as e:
        if server.proc.poll() is not None:
            raise server.failure() from None
        raise RuntimeError(f"the connection to the engine broke: {e}") from None
    finally:
        conn.close()


def error_text(body):
    try:
        return json.loads(body)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return str(body)[:300]


# ---- run ------------------------------------------------------------------------------------------------

class Printer:
    """Answers go to stdout. Reasoning goes to stderr, dimmed, and only to a terminal."""

    def __init__(self):
        self.show, self.kind = sys.stderr.isatty(), None

    def __call__(self, kind, text):
        if kind == "reasoning":
            if self.show:
                print(f"\x1b[2m{text}\x1b[0m", end="", file=sys.stderr, flush=True)
        else:
            if self.kind == "reasoning" and self.show:
                print("\n", file=sys.stderr, flush=True)
            print(text, end="", flush=True)
        self.kind = kind


def report(info):
    if info["reason"] == "length":
        say("[stopped: the token limit or the context is used up; see --max-tokens, or /clear in a chat]")
    if info["tok_s"] and sys.stderr.isatty():
        say(f"\x1b[2m[{info['tokens']} tokens, {info['tok_s']:.1f} tok/s]\x1b[0m")


def repl(server, key, name, max_tokens, read=input):
    print(f"Chatting with {name}. /clear starts over, /bye or Ctrl-D ends, Ctrl-C stops a reply.")
    messages = []
    while True:
        try:
            text = read(">>> ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\nUse /bye or Ctrl-D to leave.")
            continue
        if text in ("/bye", "/exit", "/quit"):
            return 0
        if text == "/clear":
            messages = []
            print("Started over.")
        elif text.startswith("/"):
            print("Commands: /clear, /bye")
        elif text:
            question = {"role": "user", "content": text}
            try:
                answer, info = chat(server, key, [*messages, question], max_tokens, Printer())
            except KeyboardInterrupt:
                print("\n[stopped; this question and its reply are forgotten]")
                continue
            except RuntimeError as e:
                print(f"\n{two_lines(e, 'Use /clear to start over, or ask something shorter.')}")
                continue
            print()
            report(info)
            messages += [question, {"role": "assistant", "content": answer}]


def cmd_run(a):
    if a.mock and a.model and a.prompt is None and a.model not in MODELS and not a.model.endswith(".nabi"):
        a.prompt = a.model  # nabi run --mock "Hello"
    prompt = a.prompt
    if prompt is None and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip() or ("Hello" if a.mock else "")
    if prompt is not None and not prompt.strip():
        raise UxError("The prompt is empty.", f"nabi run {a.model or 'qwen3-14b'} 'Why is the sky blue?'")
    name, path, tune = prepare(a)
    key = secrets.token_hex(16)
    if a.mock:
        say("note: mock mode, no model is loaded and replies are canned")
    else:
        say(f"loading {name} on the {'GPU' if tune['backend'] == 'cuda' else 'CPU'}...")
    args = build_serve_args(path, tune, name, port=0, mock=a.mock, no_think=a.no_think, extra=a.extra)
    with ServerProcess(args, child_env(tune, key), tune and tune["gpu"]) as server:
        if prompt is None:
            try:
                import readline  # noqa: F401  line editing and history for input()
            except ImportError:
                pass
            return repl(server, key, name, a.max_tokens)
        try:
            _, info = chat(server, key, [{"role": "user", "content": prompt}], a.max_tokens, Printer())
        except RuntimeError as e:
            raise UxError(e, "Shorten the prompt, or give the cache more memory: nabi run ... -- --kv-budget-mb 960") from None
        print()
        report(info)
    return 0


# ---- serve ----------------------------------------------------------------------------------------------

def reachable(port, path, host, key):
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("GET", path, headers={"Authorization": f"Bearer {key}"} if key else {})
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def serve_urls(host, port):
    host = "localhost" if host in ("0.0.0.0", "::") else f"[{host}]" if ":" in host else host
    base = f"http://{host}:{port}"
    return {"Web UI": f"{base}/", "OpenAI": f"{base}/v1", "Ollama": base}


def cmd_serve(a):
    from nabi_serve import check_listener

    key = a.api_key or os.environ.get("NABI_API_KEY")
    try:
        check_listener(a.host, a.port, key)
    except ValueError as e:
        fix = "Set a key with: export NABI_API_KEY=$(openssl rand -hex 16)" if "API key" in str(e) else "Check `nabi serve --help`."
        raise UxError(e, fix) from None
    name, path, tune = prepare(a)
    say(f"starting {name}...")
    args = build_serve_args(path, tune, name, a.host, a.port, a.mock, a.no_think, a.extra)
    with ServerProcess(args, child_env(tune, key), tune and tune["gpu"], echo=True) as server:
        print(f"{name} is running" + (" (mock replies, no model)" if a.mock else f" on the {'GPU' if tune['backend'] == 'cuda' else 'CPU'}"))
        for label, url in serve_urls(a.host, server.port).items():
            print(f"  {label:7} {url}")
        print(("Clients need the API key. " if key else "") + "Ctrl-C stops the server.", flush=True)
        try:
            code = server.proc.wait()
        except KeyboardInterrupt:
            say("\nstopping...")
            return 0
        if code:
            raise server.failure()
    return 0


# ---- bench ----------------------------------------------------------------------------------------------

class PowerMeter:
    """Samples the power draw of one GPU while a command runs."""

    def __init__(self, gpu):
        self.gpu, self.samples, self.done = gpu, [], threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.done.wait(0.25):
            for r in nvidia_smi(["index", "power.draw"]) or []:
                watts = to_float(r["power.draw"])
                if r["index"] == str(self.gpu["index"]) and watts:
                    self.samples.append((time.monotonic(), watts))

    def __enter__(self):
        if self.gpu:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        if self.gpu:
            self.thread.join()

    def average(self, begin, end):
        inside = [w for t, w in self.samples if begin <= t <= end]
        return sum(inside) / len(inside) if inside else None


BENCH_PROMPT = "Explain step by step how a refrigerator moves heat from a cold place to a warm one."


def bench_mock():
    key, question, start = secrets.token_hex(16), "nabi bench", time.monotonic()
    with ServerProcess(build_serve_args(name="nabi-mock", port=0, mock=True), child_env(None, key)) as server:
        try:
            answer, info = chat(server, key, [{"role": "user", "content": question}], 256, lambda *_: None)
        except RuntimeError as e:
            raise UxError(e, "Check the server with `nabi serve --mock`.") from None
    ok = answer.strip() == f"Mock reply to: {question}"
    return dict(mock=True, model="nabi-mock", backend="mock", new_tokens=info["tokens"], prefill_tok_s=None,
                decode_tok_s=info["tok_s"], gpu=None, seconds=time.monotonic() - start,
                verification=dict(ok=ok, method="the server's reply was compared with the expected text", sha256=None, published=None))


def bench_model(a):
    what = a.model
    if not what:
        ready = [folder_name(d) for d in installed() if not (d / INCOMPLETE).exists() and (d / "tokenizer.json").is_file()
                 and sum(p.is_file() for p in d.glob("*.nabi")) == 1]
        if len(ready) != 1:
            raise UxError("No model given.", f"nabi bench {ready[0] if ready else 'qwen3-14b'}, or nabi bench --mock")
        what = ready[0]
    name, path = resolve_model(what)
    if q4.is_v5(path):
        return bench_qwen4(a, name, path)
    tune = auto_tune(name, path, backend=a.backend, spec=False)  # greedy, without guesses: comparable between machines
    for note in tune["notes"]:
        say(f"note: {note}")
    tokens = a.max_tokens or (512 if tune["backend"] == "cuda" else 32)
    say(f"measuring {name} on the {'GPU' if tune['backend'] == 'cuda' else 'CPU'}, {tokens} tokens...")
    start = time.monotonic()
    with PowerMeter(tune["gpu"]) as meter:
        r = subprocess.run([sys.executable, "-B", str(TOOLS / "nabi_run.py"), "--nabi", str(path), "--bench", "--temperature", "0",
                            "--max-tokens", str(tokens), "--prompt", BENCH_PROMPT, *tune_args(tune)],
                           capture_output=True, text=True, env=child_env(tune))
        end = time.monotonic()
    if r.returncode:
        raise UxError(explain_error(r.stderr, tune["gpu"]))
    b = json.loads(r.stdout)
    speed, gpu = b["decode_tok_s"], None
    if tune["gpu"]:
        # The run ends with decoding, so its last seconds leave out loading and prefill.
        watts = meter.average(end - (b["new_tokens"] - 1) / speed, end) if speed else None
        gpu = dict(name=tune["gpu"]["name"], average_power_w=watts, tok_s_per_w=speed / watts if watts else None)
    say("checking the file...")
    v = subprocess.run([sys.executable, "-B", str(TOOLS / "nabi_inspect.py"), "--no-data", "--json", str(path)],
                       capture_output=True, text=True)
    try:
        audit = json.loads(v.stdout)[0]
    except (ValueError, IndexError):
        audit = dict(ok=False, sha256=None)
    want = MODELS.get(name, {}).get("sha256")
    return dict(mock=False, model=name, backend=tune["backend"], new_tokens=b["new_tokens"], prefill_tok_s=b["prefill_tok_s"],
                decode_tok_s=speed, gpu=gpu, seconds=time.monotonic() - start,
                verification=dict(ok=audit["ok"], method="header, shapes and SHA-256 of the file", sha256=audit.get("sha256"),
                                  published=audit.get("sha256") == want if want else None))


def bench_qwen4(a, name, path):
    """Greedy, one token per pass, as for the other models."""
    import nabi_run
    from nabi_inspect import file_sha256
    tune = qwen4_tune(name, path, backend=a.backend, ctx=QWEN4_LEAST)
    tokens, start = a.max_tokens or 512, time.monotonic()
    say(f"measuring {name} on the GPU, {tokens} tokens...")
    tok = nabi_run.Tokenizer(path.parent)
    ids = tok.encode("".join(text for text, _ in q4.render([dict(role="user", content=BENCH_PROMPT)], [], "off")))
    if not 1 < tokens <= tune["ctx"] - len(ids):
        raise UxError("This number of tokens does not fit.", f"Use --max-tokens from 2 to {tune['ctx'] - len(ids)}.")
    try:
        engine = q4.Engine(path, program=QWEN4_BIN, kv=tune["kv"], max_seq=tune["ctx"], env=child_env(tune))
    except q4.EngineError as e:
        raise UxError(e, "See the message above, and `nabi doctor`.") from None
    try:
        with PowerMeter(tune["gpu"]) as meter:
            engine.bench(ids, tokens, 0)  # captures the CUDA Graphs
            r = engine.bench(ids, tokens, 0)
            end = time.monotonic()
    except q4.EngineError as e:
        raise UxError(e, "See the message above, and `nabi doctor`.") from None
    finally:
        engine.close()
    watts, speed = meter.average(end - r["wall_decode_s"], end), r["wall_tok_s"]
    say("checking the file...")
    with path.open("rb") as f:
        sha = file_sha256(f)
    want = MODELS.get(name, {}).get("v5", {}).get(path.name)
    return dict(mock=False, model=name, backend="cuda", new_tokens=r["tokens"], prefill_tok_s=r["prompt"] / r["prefill_s"], decode_tok_s=speed,
                gpu=dict(name=tune["gpu"]["name"], average_power_w=watts, tok_s_per_w=speed / watts if watts else None),
                seconds=time.monotonic() - start,
                verification=dict(ok=want is None or sha == want, method="SHA-256 of the file", sha256=sha, published=sha == want if want else None))


def cmd_bench(a):
    r = bench_mock() if a.mock else bench_model(a)
    v, g = r["verification"], r["gpu"]
    if a.json:
        print(json.dumps(r, indent=1))
        return 0 if v["ok"] else 1
    show = lambda x, unit, digits=1: "-" if x is None else f"{x:.{digits}f} {unit}"
    print("NaBi receipt" + (" (MOCK: no model, the speed means nothing)" if r["mock"] else ""))
    print(f"  Model       {r['model']} on {g['name'] if g else r['backend']}")
    print(f"  Decode      {show(r['decode_tok_s'], 'tok/s')}, {r['new_tokens']} tokens, greedy")
    print(f"  Prefill     {show(r['prefill_tok_s'], 'tok/s')}")
    if g:
        print(f"  Power       {show(g['average_power_w'], 'W')} average while decoding, {show(g['tok_s_per_w'], 'tok/s/W', 2)}")
    print(f"  Check       {'passed' if v['ok'] else 'FAILED'}: {v['method']}")
    if v["sha256"]:
        print(f"  SHA-256     {v['sha256']}" + {True: " (the published file)", False: " (differs from the published file)", None: ""}[v["published"]])
    print(f"  Took        {r['seconds']:.0f} s")
    return 0 if v["ok"] else 1


# ---- command line ---------------------------------------------------------------------------------------

def parse_args(argv):
    extra = []
    if "--" in argv:
        at = argv.index("--")
        argv, extra = argv[:at], argv[at + 1:]
    ap = argparse.ArgumentParser(prog="nabi", description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", metavar="COMMAND", required=True)

    def command(name, function, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(function=function)
        return p

    def positive(text):
        n = int(text)
        if n < 1:
            raise argparse.ArgumentTypeError("must be at least 1")
        return n

    p = command("doctor", cmd_doctor, "check this machine")
    p.add_argument("--json", action="store_true")
    p = command("pull", cmd_pull, "download and verify a model")
    p.add_argument("alias", metavar="MODEL[:TAG]", help=", ".join(MODELS))
    p.add_argument("--dry-run", action="store_true", help="show what would be downloaded")
    command("list", cmd_list, "downloaded and available models")
    p = command("rm", cmd_rm, "delete a downloaded model")
    p.add_argument("alias", metavar="MODEL")
    nabi_setup.add_options(command("setup", nabi_setup.cmd_setup, "print client settings for a NaBi server"))
    warm = command("warm", cmd_warm, "save or manage persistent Qwen4 repository prefixes")
    warm.add_argument("path", nargs="?", metavar="PATH", help="directory of UTF-8 source files, respecting .gitignore")
    action = warm.add_mutually_exclusive_group(required=True)
    action.add_argument("--name", metavar="NAME", help="create or replace this snapshot")
    action.add_argument("--list", action="store_true", help="list saved snapshots")
    action.add_argument("--rm", metavar="NAME", help="remove a snapshot")
    warm.add_argument("--model", help="name, .nabi file or folder (default qwen4-35b)")
    warm.add_argument("--ctx", type=positive, help="context positions (default: what fits)")
    warm.add_argument("--kv", choices=nabi_warm.FORMATS, help="default pro-q4")

    run = command("run", cmd_run, "chat with a model, or answer one prompt")
    serve = command("serve", cmd_serve, "serve a model over HTTP")
    for p in (run, serve):
        p.add_argument("model", nargs="?", metavar="MODEL", help="name, .nabi file or folder")
        p.add_argument("--warm", metavar="NAME", help="restore a named repository prefix (defaults to its model and KV format)")
    run.add_argument("prompt", nargs="?", metavar="PROMPT", help="one question; default: a chat, or the text piped in")
    run.add_argument("--max-tokens", type=positive, default=1024, help="per reply (default %(default)s)")
    serve.add_argument("--host", default="127.0.0.1", help="default %(default)s; network access needs an API key")
    serve.add_argument("--port", type=int, default=8080, help="default %(default)s; 0 picks a free one")
    serve.add_argument("--api-key", help="prefer NABI_API_KEY to keep the key out of the command line")
    for p in (run, serve):
        p.add_argument("--mock", action="store_true", help="canned replies, without a model")
        p.add_argument("--no-think", action="store_true", help="answer without reasoning first")
        p.add_argument("--backend", choices=("cpu", "cuda"), help="default: the GPU if the model fits")
        p.add_argument("--kv", choices=q4.KV, help="centered KV cache; Qwen4's default is pro-q4, and fp32 is only for Qwen4")
        p.add_argument("--ctx", type=positive, help="positions (default: what fits)")
        p.add_argument("--kv-quant", choices=("fp16", "q8", "q4"), help="KV cache format of other models (default q8)")
        p.add_argument("--pro-kv", action="store_true", help="center Q8 or Q4 keys before RoPE and retain calibration in vaults")
        p.add_argument("--vram-target-gb", type=float, help="GPU memory limit (default: what is free, less a reserve)")
        p.add_argument("--no-spec", action="store_true", help="no speculative decoding")

    p = command("bench", cmd_bench, "speed, power and file check")
    p.add_argument("model", nargs="?", metavar="MODEL", help="name, .nabi file or folder (default: the only one downloaded)")
    p.add_argument("--mock", action="store_true", help="test the server without a model")
    p.add_argument("--json", action="store_true")
    p.add_argument("--backend", choices=("cpu", "cuda"))
    p.add_argument("--max-tokens", type=positive, help="default 512 on a GPU, 32 on a CPU")
    if argv and argv[0] == "run":
        # Only the leaf parser supports intermixing flags between MODEL and PROMPT.
        a = run.parse_intermixed_args(argv[1:])
        a.command = "run"
    else:
        a = ap.parse_args(argv)
    if a.command == "warm":
        if a.name is not None:
            if not a.path:
                warm.error("--name requires PATH")
            if a.ctx is not None and not 64 <= a.ctx <= q4.POSITIONS:
                warm.error(f"--ctx must be from 64 to {q4.POSITIONS}")
            a.model = a.model or "qwen4-35b"
        elif a.path or a.model or a.kv or a.ctx:
            warm.error("PATH, --model, --kv and --ctx apply only to --name")
    if a.command in ("run", "serve") and a.warm is not None and (a.mock or a.backend == "cpu" or a.kv == "fp32"):
        ap.error("--warm needs a Qwen4 CUDA model with pro-q4 or pro-q8")
    if a.command in ("run", "serve") and a.vram_target_gb is not None and not 0 <= a.vram_target_gb < 1e9:
        ap.error("--vram-target-gb is out of range")
    if a.command in ("run", "serve") and a.kv and (a.mock or a.kv_quant or a.pro_kv):
        ap.error("--kv needs a real model and replaces --kv-quant and --pro-kv")
    if a.command in ("run", "serve") and a.pro_kv and (a.mock or a.kv_quant == "fp16"):
        ap.error("--pro-kv needs a real model with --kv-quant q8 or q4")
    if extra and a.command not in ("run", "serve"):
        ap.error("only run and serve take options after --")
    a.extra = extra
    return a


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else list(argv))

    def terminate(signum, _frame):
        # The REPL handles Ctrl-C locally. TERM and HUP must leave the REPL and
        # unwind the ServerProcess context so that its child exits as well.
        raise SystemExit(0 if a.command == "serve" else 128 + signum)

    if threading.current_thread() is threading.main_thread():
        for s in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, terminate)
    try:
        return a.function(a)
    except UxError as e:
        say(e)
        return 1
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except OSError as e:
        say(explain_error(str(e)))
        return 1


if __name__ == "__main__":
    sys.exit(main())
