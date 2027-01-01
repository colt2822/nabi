# Reproduce the Qwen4 comparison

Use `tools/nabi_bakeoff.py` on **one Linux x86-64 NVIDIA host**. It runs
NaBi, two llama.cpp GGUFs and ExLlamaV3 sequentially. Each engine sees
the same Qwen4 token IDs. It writes `NAME.md` and `NAME.json` after each
completed measurement. Choose a fresh `--out NAME` for each experiment.

## Check the pipeline without a GPU

```bash
python3 tools/nabi_bakeoff.py --mock --out /tmp/smoke

# In a Python 3.12 environment, prepare ~20 MB of public data and check the real prompts.
python3 -m pip install numpy tokenizers pyarrow huggingface_hub
python3 tools/nabi_bakeoff.py --root bakeoff-data --prepare-data --dry-run \
  --needles --out /tmp/prompt-plan
```

The mock needs only the standard library. A dry run hashes real prompts
without loading any models. Neither reports performance or pass rates.
`--prepare-data` downloads the pinned
[WikiText-2 raw train split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1),
[HumanEval](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf/data)
and the Qwen4 tokenizer, checks SHA-256 and recreates the 700,000-token
stream in 2,000-row batches. It reuses matching files on subsequent runs.
`--ids FILE` accepts other little-endian uint32 Qwen4 IDs. Supply enough
varied text for the longest prompt. Short files are rejected.

## Prepare a single pod

Start in this checkout with a CUDA toolkit, build tools, CMake, Git and zlib
headers. These commands target a 4090 and CUDA 12.8. Reserve disk for about
112 GB of model files plus build products and download caches. Allow at
least 32 GB host RAM for the OS, runtime and host tables. Leave the chosen
GPU idle and record any manual power or clock caps with the results.

```bash
make -B qwen4-cuda QWEN4_ARCH=89
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama.cpp
git -C /tmp/llama.cpp checkout 2836c22f36f803f83b7bf6804f52f3d8ace96562
cmake -S /tmp/llama.cpp -B /tmp/llama-build -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF
cmake --build /tmp/llama-build --target llama-server -j4

# Use a CUDA build of torch that matches the host.
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python3 -m pip install git+https://github.com/turboderp-org/exllamav3.git@a7c9ade2940f58281d77a556699ccb3c1bfe8454
```

See the [ExLlamaV3 installation options](https://github.com/turboderp-org/exllamav3/tree/a7c9ade2940f58281d77a556699ccb3c1bfe8454)
for other toolkits, wheels and build prerequisites. The adapter uses
`Cache`, `Generator` and `Job` directly. The llama.cpp adapter starts its own
[`llama-server`](https://github.com/ggml-org/llama.cpp/blob/2836c22f36f803f83b7bf6804f52f3d8ace96562/tools/server/README.md)
on an ephemeral loopback port and verifies its unique alias.

| Pack | Cache | Decoding |
|---|---|---|
| [NaBi 2.9-bit](https://huggingface.co/colt2822/Qwen4-35B-A3B-NABI-2.9bit/tree/53bccd985864bfc5bd8e02d25f70e9e66b984209) | PRO-Q4 | Plain and a separate hybrid speed run |
| [Unsloth UD-IQ2_XXS and UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda) | q8_0 K and V | Plain, one slot, all layers on GPU |
| [Mia-AiLab EXL3 v3 3.0 bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw/tree/f7c5839de6577fb6723eac00c14ced5256812128) | 4-bit K and V | Greedy, one job, no draft model |

[The manifest](../tools/nabi_bakeoff_models.json) specifies Hub revisions,
relative paths and hashes. `--fetch-models` downloads the listed files to
`--root`. Omit this flag to use an already staged directory. Use `--only nabi`,
`--only llama.cpp` or `--only exl3` to limit both downloads and runs. To
compare a different conversion of this checkpoint, copy the manifest and
pass `--manifest FILE` with the new pack's pins. Verify the source model
and token mapping independently before comparing a custom pack. The
harness checks every listed file before starting any engine. A missing file
or hash mismatch fails the run without a comparison table.

## Run the comparison

```bash
# Include --prepare-data if you skipped the dry run.
python3 tools/nabi_bakeoff.py --root bakeoff-data --fetch-models \
  --llama-server /tmp/llama-build/bin/llama-server --gpu 0 \
  --needles --split-on-oom --out /workspace/qwen4
```

This generates HumanEval answers. **It leaves them ungraded by default.**
Follow the grading step below for pass@1. To test one pack first, add
`--only nabi --contexts 4K --runs 1 --he-limit 2` and use another output name.
For all powers of two, pass `--contexts 4K 8K 16K 32K 64K 128K 256K 512K`.
`--suite ladder` and `--suite humaneval` run one part in isolation.

- **Prompt lengths** are total positions minus `--tokens` (512 by default).
  At 4K, 64K, 256K and 512K the defaults use 3,584, 65,024, 261,632
  and 523,776 prompt tokens. Each input fingerprint hashes the exact
  little-endian uint32 bytes. Speed runs ignore EOS and require the full
  output count. All engines get an untimed 128 + 16 warmup unless disabled.
- **Memory** is allocated afresh per pack, mode and window. NaBi prewarms
  its n-gram table and embeddings. llama.cpp keeps the per-layer token
  embedding on the host, disables auto-fit and checks the GPU layer count.
  EXL3 uses one visible device and reserves an extra 256-token page for
  the generator's spare position. Host page caches can be warm after file
  checks. The README's original runner table used a fixed 512K allocation.
- **Timings** use NaBi's wall decode and prefill counters, llama.cpp's
  `/completion` timings and EXL3's synchronized generation loop through
  the first and last tokens. Decode divides new tokens minus one by decode
  seconds. Compare the plain rows first. Hybrid rows include output hashes,
  draft acceptance and the fraction of distinct 8-grams. A token mismatch
  is flagged. The first two rungs take medians of three runs, larger ones a
  single run unless `--runs` overrides this.
- **Telemetry** uses `nvidia-smi` at roughly 100 ms intervals. Peak MiB
  covers the board during requests, excluding load. Mean watts cover the
  decode interval estimated backwards from request completion. Missing
  samples yield nulls. The JSON records the GPU UUID, driver, host specs,
  binary and input hashes, software versions, UTC times and per-run results.
- **Failures** keep their own rows. `--split-on-oom` retries a llama.cpp
  allocation failure using auto-fit and reports it separately. No silent
  context reduction, prompt reuse or wrapping is allowed. `--timeout`
  defaults to 3,600 seconds per pack, window and mode. A timeout or worker
  error leaves an incomplete receipt. Inspect status even on success, since
  an OOM is a valid fit observation.
- **Retrieval** with `--needles` uses a separate prompt at the longest
  window. Three seeded codes at 10%, 50% and 90% of the filler count only
  if returned with the right city. This measures recall on a single prompt.

## Grade HumanEval

Each pack gets one greedy, plain, thinking-off attempt per task. The harness
uses the one-turn runner template, a 4,096-position window and at most 2,048
new tokens. It asks for a complete Python function, extracts a matching code
block or continuation and runs the official `check(entry_point)`. A subset
score is only a smoke test.

**Generated Python is untrusted.** Follow the
[HumanEval execution warning](https://github.com/openai/human-eval#usage).
Use a disposable Linux x86-64 evaluation host without secrets. Grading
requires [bubblewrap](https://github.com/containers/bubblewrap), unprivileged
user namespaces and `/usr/bin/python3`. Each answer runs with a fresh
namespace, isolated networking, system libraries mounted read-only,
a temporary filesystem, resource limits and a 15-second timeout. A random
marker must be printed after the tests. If isolation is unavailable the
self-test fails and there is no host execution fallback.

```bash
# Copy the generation JSON and HumanEval.jsonl.gz to the grading host.
python3 tools/nabi_bakeoff.py --grade /workspace/qwen4.json \
  --humaneval bakeoff-data/HumanEval.jsonl.gz --allow-code --out /workspace/graded
```

Alternatively add `--allow-code` to the live command on an isolated host.
The JSON contains generated code. Review it before sharing. The Markdown
omits the code. The scored receipt preserves per-task verdicts so that a
change in pass@1 can be traced to individual tasks.
