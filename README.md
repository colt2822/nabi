<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/nabi_wordmark.svg">
    <img src="assets/nabi_wordmark_light.svg" alt="NaBi" width="420">
  </picture>
</p>

# Qwen4-35B-A3B at 512K on one 24 GB GPU

NaBi runs quantized language models locally. On **one RTX 4090**, the
[2.9-bit Qwen4-35B-A3B](https://huggingface.co/colt2822/Qwen4-35B-A3B-NABI-2.9bit)
runner read **523,776 tokens in 80.3 seconds** and decoded at **174 tokens/s
without drafts**. That leaves 512 output tokens in the 524,288-position
window. On HumanEval the same pack solved **146/164** problems (89.0%).

The [3.25-bit pack](https://huggingface.co/colt2822/Qwen4-35B-A3B-NABI-3.25bit) solved **152/164** (92.7%) and peaked at
**19,806 MiB** for the whole card at 512K, where hybrid drafts decoded at **288 tokens/s**: `nabi pull qwen4-35b:3.25bit`.
[Devstral Small 2 24B](#devstral-small-2-24b) also runs, from a 10.12 GB file.

Use it for a large repository or document that needs to stay in one
conversation. Keep Ollama for your model library and point your coding
client at NaBi when you need the longer context. The engine is MIT licensed.
Public weights are free. [Custom calibration and private deployments](mailto:Colt@elyraon.com.co)
are available separately.

[Docker](#docker) · [RunPod template](docs/RUNPOD_TEMPLATE.md) · [Warm a repository](#persistent-repository-warmup) ·
[Run on a 4090](#run-qwen4-on-one-gpu) · [Connect a coding client](docs/CLIENTS.md) ·
[Reproduce the comparison](docs/BAKEOFF.md) · [Qwen3 on CPU or CUDA](#qwen3-quickstart)

## Run Qwen4 on one GPU

**No compiler or CUDA toolkit is needed.** The `-cuda` archive of the
[v0.5.1 release](https://github.com/colt2822/nabi/releases/tag/v0.5.1) has the Qwen4 engine with
kernels for RTX 30, 40 and 50. It needs Linux x86-64, an NVIDIA driver, Python 3.10+, glibc 2.35 or newer, libgomp and zlib.
The RTX 4090 is the only card the speeds below were measured on. For Qwen3 on a GPU use the
[Docker image](#docker) or `make cuda-engine`: this archive has the GPU engine for Qwen4 only.

```bash
for f in nabi-v0.5.1-linux-x86_64-cuda.tar.gz nabi-v0.5.1-linux-x86_64-cpu.tar.gz install.sh SHA256SUMS; do
  curl -fLO https://github.com/colt2822/nabi/releases/download/v0.5.1/$f
done
sha256sum -c SHA256SUMS && sh install.sh --cuda
export PATH="$HOME/.local/bin:$PATH"
python3 -m pip install -U huggingface_hub nvidia-cublas-cu12   # the download, and cuBLAS for fast prompts
nabi pull qwen4-35b:2.9bit     # verifies weights, n-gram table and tokenizer
nabi serve qwen4-35b --ctx 524288 --kv pro-q4 --no-think
```

Without cuBLAS the engine reads prompts 32 tokens at a time, which is slower.
To build this checkout instead, install a C++17 compiler, Make, zlib headers and a CUDA toolkit,
run `make -B qwen4-cuda QWEN4_ARCH=89` (86 for a 3090, 120 for a 5090 with CUDA 12.8+) and use `./bin/nabi`.

Allow about **26 GB on disk** and preferably **32 GB or more of host RAM**.
The 10.56 GB n-gram table and token embeddings use host memory. Reads from
disk can stall decoding. A 16 GB GPU cannot hold the 2.9-bit model at 512K.
Omit `--ctx` to let the launcher choose a window that fits.

Open [the chat page](http://127.0.0.1:8080/) or run one of these from a
second terminal. The default OpenAI base is `http://127.0.0.1:8080/v1`.

```bash
./bin/nabi setup cline --check-tools
./bin/nabi setup aider --check --output nabi.aider.yml
./bin/nabi setup openclaw --check-tools --output nabi.openclaw.json
./bin/nabi setup cursor --base-url https://your-gateway.example/v1
```

[Client setup](docs/CLIENTS.md) covers credentials, timeouts and Cursor's
hosted requests, which need a reachable HTTPS endpoint. **The Qwen4 server
handles one request at a time, chooses tokens on the GPU and drafts up to three per pass.**
Over HTTP on one RTX 4090 it wrote code at **412.8 tokens/s** greedy and **393.7 tokens/s** with the
default sampling, explanations at 288.8 and 268.4, and a story at 254.8 and 232.5. These are medians of
three replies at 512K positions. With `--ctx 1048576` the card peaked at **22,066 MiB**.
[Details](docs/QWEN4_NABI_V5.md#serving). The table below measures the standalone runner.

## Qwen4 speed and coding quality

| RTX 4090, 3.25-bit, PRO-Q4 | 4K | 64K | 512K |
|---|---:|---:|---:|
| Prefill, tokens/s | 8,426 | 7,942 | 6,557 |
| Plain decode, tokens/s | 192 | 190 | 176 |
| Hybrid decode, tokens/s | 259 | 302 | 288 |

Measured with commit `8631a86`, which v0.5.0 and later contain; the v0.5.1 build was not benchmarked. Medians of three runs,
one run at 512K. Plain and hybrid decoding gave the same tokens at all three lengths, and a 512K prompt returned three of three
hidden codes. The 2.9-bit pack:

| RTX 4090, 2.9-bit, PRO-Q4 | 4K | 64K | 256K | 512K |
|---|---:|---:|---:|---:|
| Prefill, tokens/s | 8,589 | 8,082 | 7,307 | 6,521 |
| Plain decode, tokens/s | 190.8 | 189.2 | 182.3 | 173.7 |
| Hybrid decode, tokens/s | 288.1 | 265.4 | 264.1 | 286.8 |

The v0.4.1 runner used WikiText, a prewarmed n-gram table, 1,024-token
prefill chunks and a 512K KV allocation. Short columns show medians of three
runs, 256K and 512K one run each. Prefill is for plain decode. Hybrid drafts
in `tools/qwen4_run.py` matched the plain output here. They depend on the text.
At 512K only 51% of output 8-grams were distinct, which favors copying.

Whole-card peak was **18,432 MiB** in speed runs and **18,797 MiB** in a
separate 512K retrieval run that recovered three of three codes. That tests
recall on one prompt. [Qwen's native window](https://huggingface.co/Qwen/Qwen4-35B-A3B)
is 1,048,576 positions. NaBi's measured limit is **524,288**.

| HumanEval, one greedy attempt, thinking off | Solved | pass@1 |
|---|---:|---:|
| NaBi 3.25-bit, fast prefill | 152/164 | 92.7% |
| NaBi 2.9-bit, fast prefill | 146/164 | 89.0% |
| NaBi 2.25-bit, old prefill | 139/164 | 84.8% |
| llama.cpp UD-IQ2_XXS | 151/164 | 92.1% |
| llama.cpp UD-Q4_K_M | 153/164 | 93.3% |

All used the same prompts and grader, 4,096 positions and up to 2,048 new
tokens. The 3.25-bit and 2.9-bit results used greedy hybrid decoding. The scores
come from different pods, and those of NaBi from different engine versions.
3.25 bits beat 2.9 bits on 12 tasks and lost on 6 (exact McNemar p = 0.24), and
beat 2.25 bits 16 to 3 (p = 0.004). These runs cannot tell it apart from either GGUF.

On the earlier 4090, UD-Q4_K_M ran out of GPU memory at 256K and 512K. UD-IQ2_XXS
reached 512K with q8 KV. The [same-pod benchmark](docs/BAKEOFF.md) compares
current builds of NaBi, llama.cpp and ExLlamaV3 (EXL3) on identical token
IDs and records out-of-memory results separately.

### Qwen4 packs and runner

| Name | Routed experts at 3.25 bits | Download | GPU memory at 512K, PRO-Q4 |
|---|---:|---:|---:|
| `qwen4-35b:2.9bit`, `qwen4-35b` | 65% | 25.57 GB | 19.71 GB |
| `qwen4-35b:2.25bit` | 25% | 23.96 GB | 17.73 GB |
| `qwen4-35b:3.25bit` | 100% | 26.98 GB | 20.77 GB |

For terminal chat run `./bin/nabi run qwen4-35b` after stopping the server.
The old names `qwen4-35b-a3b` (2.25 bits) and `qwen4-35b-a3b-2.9bit` still
work. `--kv pro-q8` uses 2.4 GiB more at 512K and scored 145/164 on HumanEval.

With 2.25 bits on a 4090, chunked prefill raised 512K throughput to 6,596
tokens/s (79 seconds, previously 9 minutes). It can change the last digits
of logits and occasionally the decoded text. The [standalone runner guide](docs/QWEN4_NABI_V5.md)
covers hybrid generation, token files and `--prefill-chunk 0` for the older
path, which saves about 0.7 GB of GPU memory.

### v0.4.0 measurements at 512K on three cards

These used the 2.25-bit model and the old prefill, which is why their prefill takes minutes.

The v0.4.0 runner decoded **142, 175 and 189 tokens/s** without drafts on the RTX 3090, 4090 and 5090.
Each run used one GPU, a 523,776-token prompt and 512 output tokens. The table separates prompt
processing (prefill) from wall-clock decode throughput in tokens/s. MTP uses the model's
multi-token prediction layer. Hybrid mode also proposes tokens from earlier text.

| GPU | No drafts | MTP | Hybrid | Prefill | Peak VRAM | Decode power, no drafts |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 142 | 181† | 177† | 16–17 min | 16,120 MiB | 305 W |
| RTX 4090 | 175 | 236 | 255 | 9.0–9.4 min | 16,249 MiB | 240 W |
| RTX 5090 | 189 | 254 | 284 | 8.9–9.3 min | 16,408 MiB | 237 W |

These are single runs per card and mode on the same text, with greedy decoding, CUDA Graphs,
PRO-Q4 KV and a prewarmed INT4 n-gram table. Peak VRAM is the highest session sample at 100 ms
intervals. Power is the average during decode. All three modes produced identical tokens on each
card. Draft acceptance varies with the text. † The 3090 ran at reduced clocks during both draft runs.

The 4090 recovered all three codes in one 512K retrieval prompt. The separate kernel comparison
suite had unresolved reference or driver issues on these RTX hosts. See the
[runner guide and measurement details](docs/QWEN4_NABI_V5.md) for the commands and limitations.

### Qwen4 in `nabi run` and `nabi serve`

With the engine from the `-cuda` archive, the Docker image or `make -B qwen4-cuda`, the ordinary commands work with Qwen4 too. They need no Python packages
besides the Hugging Face downloader.

```bash
./bin/nabi pull qwen4-35b            # the default tag, qwen4-35b:2.9bit; checks the SHA-256 of every file
./bin/nabi run qwen4-35b "Why is the sky blue?"
./bin/nabi serve qwen4-35b --kv pro-q8 --ctx 131072
```

| Name | Experts at 3.25 bits | Download | GPU memory at 512K, PRO-Q4 |
|---|---:|---:|---:|
| `qwen4-35b:2.9bit`, `qwen4-35b` | 65% | 25.57 GB | 19.71 GB |
| `qwen4-35b:2.25bit` | 25% | 23.96 GB | 17.73 GB |
| `qwen4-35b:3.25bit` | 100% | 26.98 GB | 20.77 GB |

The names of v0.4, `qwen4-35b-a3b` (2.25 bits) and `qwen4-35b-a3b-2.9bit`, still work and use the same folders.
`--kv pro-q8` stores keys and values with 8 bits and takes 2.4 GiB more at 512K; on HumanEval it scored like PRO-Q4 (145 and 146 of 164).
Without `--ctx` the launcher takes the longest context that fits the card.

**The server uses the hybrid drafts above, also with a temperature.** They change the speed and not the reply; `--no-spec`, or `--drafts off` for `tools/nabi_serve.py`, turns them off.

## Qwen3 on CPU and CUDA

NaBi runs Qwen3-14B, Qwen3-32B and Qwen3-30B-A3B with 3.25-bit weights in C11 and CUDA. The 14B fits an 8 GB card and the 32B a 24 GB one.
The native command-line program runs without Python. The server includes a chat page, an OpenAI-compatible API and an Ollama-compatible API subset. It needs only Python's standard library.

| | Qwen3-14B | Qwen3-32B |
|---|---:|---:|
| File | 6.63 GB | 13.94 GB |
| Objective probes passed | 24/26 | **26/26** |
| of these, code that runs | 7/8 | 8/8 |
| of these, exact answers | 17/18 | 18/18 |
| Perplexity (20,245-tok suite) | 7.81 | **5.94** |
| WikiText-2 PPL (raw test, ctx=2048, q8 KV) | **9.75** | **8.27** |
| Measured on | RTX 3060 Ti, 8 GB | Tesla P40, 24 GB |
| Decode, greedy | 61.7 tok/s | 15.9 tok/s |
| Decode, `--spec`, editing code | 165.6 tok/s | 37.6 tok/s |
| RTX 4090 (24 GB, greedy / `--spec`) | **125.0** / 126.9–138.2 tok/s | **60.0** / 64.1–71.9 tok/s |
| NVIDIA L4 (24 GB, greedy / `--spec`) | **35.7** / 38.0–41.5 tok/s | **16.7** / 18.3–20.9 tok/s |

See [About the numbers](#about-the-numbers) for what they do and do not show.

### Measured GPU power and efficiency

| GPU | Decode speed | Average power | Efficiency |
| --- | ---: | ---: | ---: |
| RTX 3060 Ti | 59.7 tok/s | 167.9–183.2 W | 0.33–0.36 tok/s/W |
| Tesla P40 | — | 129 W | 0.12 tok/s/W |

The RTX 3060 Ti ran at 59.7 tok/s during power measurements. The other decode speeds above come from separate benchmarks. No decode speed was reported for the P40 power measurement.

## Qwen3 quickstart

### Install a Linux x86-64 release

Download [the v0.5.1 CPU archive](https://github.com/colt2822/nabi/releases/download/v0.5.1/nabi-v0.5.1-linux-x86_64-cpu.tar.gz),
[install.sh](https://github.com/colt2822/nabi/releases/download/v0.5.1/install.sh) and
[SHA256SUMS](https://github.com/colt2822/nabi/releases/download/v0.5.1/SHA256SUMS) into one directory.
The installer checks the archive before unpacking. It also works inside an already extracted release.
Installation requires no network, compiler, toolkit or root access.

```bash
sha256sum -c SHA256SUMS
sh install.sh
export PATH="$HOME/.local/bin:$PATH"
nabi doctor
nabi bench --mock
```

The installer uses standard GNU/Linux tools including `tar`, `gzip` and `sha256sum`.
The launcher needs Python 3.10+, glibc, libgomp and zlib. The kernels select AVX2/FMA/F16C at
runtime with a scalar fallback. CUDA bundles also need a compatible NVIDIA driver, GPU and
OpenSSL runtime. Model weights and the optional `hf` downloader are separate. To try a release
without installing, run `./bin/nabi` from its extracted directory. Keep `build/nabi` together
with its sibling libraries for the native CLI.

`--prefix DIR` changes the default `~/.local`. The installer creates
`DIR/lib/nabi/<release>` and updates `DIR/bin/nabi`. Reinstalling the same bytes is safe.
Use a fresh version name for changed files. To roll back, rerun the older installer. To uninstall,
remove the launcher symlink and the corresponding release directory. Models stay in `~/.nabi`.

### Build from source

You need Linux on x86-64 with AVX2, FMA and F16C, a C compiler, make, zlib and Python 3.10 or newer. For a GPU, also a CUDA 12 toolkit and OpenSSL.

One-line installer (clones, builds CPU or CUDA, and prints the quickstart):

```bash
curl -fsSL https://elyraon.com.co/nabi/install.sh | sh
```

Or build from source:

```bash
sudo apt install build-essential zlib1g-dev libssl-dev
git clone https://github.com/colt2822/nabi && cd nabi
```

### Using `bin/nabi`

Try the chat page without weights or a GPU. From the repository root, run `./bin/nabi serve --mock` and open
[http://127.0.0.1:8080/](http://127.0.0.1:8080/). Press Ctrl-C to stop. Mock replies are canned.

For inference from a checkout, build with `make -j2 nabi` (CPU) or `make -j2 nabi-cuda` (NVIDIA GPU). Install
`huggingface_hub` for downloads with `pip install -U huggingface_hub`.

| Command | What it does |
|---|---|
| `./bin/nabi doctor --json` | Check CPU, RAM, GPU, build status and model fit. Omit `--json` for setup advice. |
| `./bin/nabi pull qwen3-14b` | Download weights and tokenizer, check the model file and compare its SHA-256 with the pinned value. Add `--dry-run` to preview. |
| `./bin/nabi list` | Show installed models, incomplete downloads and available aliases. |
| `./bin/nabi run qwen3-14b` | Chat in the terminal. Append a quoted prompt for one reply, or pipe text to stdin. |
| `./bin/nabi serve qwen3-14b` | Start the Web UI and both APIs on one port. Set `--port` to change it. |
| `./bin/nabi setup cline --check` | [Configure Cursor, Cline, Aider or OpenClaw](docs/CLIENTS.md) and verify the endpoint. |
| `./bin/nabi bench qwen3-14b --json` | Measure greedy prefill and decode, sample GPU power when available, and report file checks. |
| `./bin/nabi rm qwen3-14b` | Delete that alias and its files from the local store. |

The published Qwen3 aliases are `qwen3-14b` and `qwen3-32b`. Models live under `~/.nabi/models` or
`$NABI_HOME/models`. The `run`, `serve` and `bench` commands also accept a local `.nabi` path or a directory
containing one model. Keep `tokenizer.json` beside it. Use `./bin/nabi bench --mock --json` to check the
server's reply without measuring model performance.

`run` and `serve` select CUDA when the GPU engine is built and the model fits, otherwise CPU. They default
to a q8 KV cache and speculative decoding. Use `--backend cpu`, `--backend cuda` or `--no-spec` to override.
Pass additional server settings after `--`, as in `./bin/nabi serve qwen3-14b -- --kv-budget-mb 960`.

### Qwen3-30B-A3B

The CPU and CUDA engines read [v4 mixture-of-experts files](docs/NABI_V4_SPEC.md). Each layer routes
a token to 8 of 128 experts. All experts need to fit in memory. A 3.25-bit file is about 12.68 GB,
and the full 40,960-position FP16 cache brings the CUDA engine to about 16.55 GB plus the CUDA context.
Use a local file with its matching `tokenizer.json`. There is no public download alias yet.

```bash
python3 tools/nabi_inspect.py --verify /path/to/model.nabi
./bin/nabi run /path/to/model.nabi "What is the capital of France?"
./bin/nabi serve /path/to/model.nabi
```

## Qwen3 manual setup

### 1. Build

CPU only:

```bash
make -j2 nabi
```

CPU and NVIDIA GPU:

```bash
make -j2 nabi-cuda
```

The default build has code for Pascal (`sm_61`: Tesla P40, GTX 10 series), Ampere (`sm_86`), and Ada (`sm_89`: RTX 4090, NVIDIA L4). For
another generation, or to build for one card only, set `NVCCFLAGS`:

```bash
# Pascal only. CUDA 13 dropped Pascal, so use a 12.x toolkit.
make -j2 nabi-cuda NVCCFLAGS='-O3 -gencode arch=compute_61,code=sm_61'
```

CUDA 12.0 does not accept g++ 13. If nvcc reports an unsupported GNU version, install `g++-12` and add `-ccbin g++-12` to `NVCCFLAGS`.

### 2. Get a model

The engine reads `.nabi` files only, not GGUF or safetensors. Put the base model's `tokenizer.json` next to the file.

```bash
pip install -U huggingface_hub
hf download colt2822/Qwen3-14B-NABI-3.25bit --include '*.nabi' --local-dir models/14b
hf download Qwen/Qwen3-14B tokenizer.json --local-dir models/14b
MODEL=$(ls models/14b/*.nabi)
python3 tools/nabi_inspect.py --verify "$MODEL"
```

For the 32B, replace `14B` with `32B` and `14b` with `32b`.

### 3. Run it

```bash
# GPU
python3 tools/nabi_run.py --nabi "$MODEL" --backend cuda --kv-quant q8 --chat --spec --prompt 'Why is the sky blue?'

# CPU
python3 tools/nabi_run.py --nabi "$MODEL" --chat --prompt 'Why is the sky blue?'

# Without Python. The prompt is used as it is, without a chat template.
./build/nabi --nabi "$MODEL" --backend cuda --prompt 'The sky is blue because'
```

For the 32B on a 24 GB card, add `--vram-target-gb 23`.

### 4. Serve it

```bash
python3 tools/nabi_serve.py --nabi "$MODEL" --backend cuda --kv-quant q8 --spec --model-name nabi
```

The API is at `http://127.0.0.1:8080/v1`. To try a client before you have a model, run `python3 tools/nabi_serve.py --mock --model-name nabi`.

For persistent loopback endpoints, see the [systemd user service guide](deploy/README.md)
for the RTX 3060 Ti on port 8081 and Tesla P40 on port 8082.

**curl**

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "nabi", "messages": [{"role": "user", "content": "Hello"}]}'
```

**Python** (`pip install openai`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
stream = client.chat.completions.create(
    model="nabi",
    messages=[{"role": "user", "content": "Hello"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

**TypeScript** (`npm install openai`)

```typescript
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8080/v1", apiKey: "none" });
const reply = await client.chat.completions.create({
  model: "nabi",
  messages: [{ role: "user", content: "Hello" }],
});
console.log(reply.choices[0].message.content);
```

- **Thinking** is on by default and arrives as `reasoning_content`. Turn it off with `--no-think`, or per request with `"reasoning_effort": "none"`.
- **Sampling** defaults to Qwen3's thinking settings: temperature 0.6, top-p 0.95, top-k 20, and for Qwen4 to temperature 1. `min_p` is not supported and must be 0.
- **Tools and JSON Schema** (`tools`, `tool_choice`, `response_format` with `json_object` or `json_schema`) are enforced by a grammar
  while decoding, for Qwen3 and Qwen4. Qwen4 gets its own format, `<function=..><parameter=..>`; clients see OpenAI's `tool_calls` either way.
- **Prefix cache:** a prompt pays only for what follows its longest common beginning with the last conversation, also after an edit
  or when the client leaves out earlier reasoning. `cached_tokens` in `usage`, `nabi_prefix_cache_*` in `/metrics` and a tile on the chat page show it.
  Send `"cache_prompt": false` to measure a cold prompt.
- **Network access** defaults to loopback. A bind outside `127.0.0.1`, `localhost` or `::1` requires
  `NABI_API_KEY` or `--api-key`. When set, send `Authorization: Bearer <key>` for `/v1/*`, `/api/*` and
  `/metrics`, even on loopback. The static page and `/health` stay public. Use HTTPS at a reverse proxy
  for remote access. Allow additional browser origins explicitly, for example with
  `./bin/nabi serve qwen3-14b -- --cors-origin http://localhost:3000`.

## Built-in Web UI

Open [http://127.0.0.1:8080/](http://127.0.0.1:8080/) or `/ui` while the server runs. The page streams
chat, separates thinking from answers, and shows speed, time to first token, KV cache use and memory.
**Connect Your Tools** gives client settings for this server. If prompted, enter the API key. The page
keeps it in the tab's session storage and keeps the conversation in memory.

### PRO-KV restores

Start the server with a local model and either Q4 or Q8 KV.

```bash
./bin/nabi serve /path/to/model.nabi --pro-kv --kv-quant q4
```

Send a chat message, clear the chat and repeat the same message. The **PRO-KV restore** tile shows
the latest successful restore time and the fraction of vault lookups that restored at least one token.
Single-slot CPU and CUDA chat with 128-wide heads keep up to four private temporary prompt snapshots.
Explicit vault paths, KV tiering and batch scheduling disable automatic snapshots. A missing or damaged
automatic snapshot triggers fresh prefill. An invalid explicit load returns an error.

`GET /metrics?format=json` exposes these fields under `pro_kv` when the server is running.

| Field | Meaning |
|---|---|
| `enabled` | Whether the engine is using PRO-KV |
| `lookups`, `hits` | All automatic and explicit lookups since startup, including misses and rejected loads, and the number of successful nonempty restores |
| `hit_rate` | `hits / lookups` from 0 to 1, or 0 before the first lookup |
| `restore_seconds` | `last`, `p50` and `p95` over the latest 1,024 hits, all `null` before the first hit, plus lifetime `count` and `sum` |

Timing includes prefix lookup and engine restore through CUDA completion. It excludes snapshot writes
and the remaining prompt prefill. Live continuations, attention page hits and batch prefix reuse have
separate accounting. The Prometheus endpoint at `/metrics` also reports the `nabi_pro_kv_*` metrics.

## Ollama API compatibility

Use the server root as the Ollama base URL. `GET /api/version`, `GET /api/tags` and `POST /api/show`
describe the server and its one loaded model. `POST /api/chat` and `POST /api/generate` stream
[newline-delimited JSON](https://docs.ollama.com/api/streaming) by default. A successful stream ends with
`"done": true`. Use `"stream": false` for a single JSON response.

With `./bin/nabi serve --mock` running, try both forms.

```bash
curl -fsS http://127.0.0.1:8080/api/tags
curl -fsSN http://127.0.0.1:8080/api/chat -H 'Content-Type: application/json' \
  -d '{"model":"nabi-mock","messages":[{"role":"user","content":"Hello"}]}'
curl -fsS http://127.0.0.1:8080/api/generate -H 'Content-Type: application/json' \
  -d '{"model":"nabi-mock","prompt":"Hello","stream":false}'
```

Use the name from `/api/tags` for a real model. Generation accepts `options` such as `temperature`,
`num_predict` and `stop`. Unsupported options such as `num_ctx` appear in `X-Nabi-Ignored-Options`.
The model stays loaded regardless of `keep_alive`. Use the CLI for downloads and removal. The `digest` in
`/api/tags` identifies model metadata. Use `bench` or `nabi_inspect.py` for the file's SHA-256.

## Docker

The [NaBi image](https://github.com/colt2822/nabi/pkgs/container/nabi) ships
the release kit, cuBLAS and the Qwen4 runner for **Linux x86-64 and RTX 30, 40 and 50**. Only the RTX 4090 was measured.
Use Docker Compose with the NVIDIA Container Toolkit or the
[RunPod template](docs/RUNPOD_TEMPLATE.md). Set `NABI_GPU_ID` to the UUID
of one GPU allocated to this server. Compose requires an explicit selection.

```bash
export NABI_GPU_ID='GPU-REPLACE-WITH-YOUR-ALLOCATED-UUID'
export NABI_API_KEY="$(openssl rand -hex 32)"
docker compose up -d
docker compose logs -f nabi
# After startup, from another terminal with the same key
curl -fsS http://127.0.0.1:8080/health
curl -fsS -H "Authorization: Bearer $NABI_API_KEY" http://127.0.0.1:8080/v1/models
```

Compose pulls `ghcr.io/colt2822/nabi:latest` after the first stable tag is
published. Set `NABI_TAG` to pin a published tag. The server listens on
`0.0.0.0:8080` inside the container and Compose publishes only
`127.0.0.1:8080`. First start pulls and verifies `qwen4-35b:2.9bit` (25.57 GB).
The named `nabi-cache` volume keeps models and warm snapshots under `/data`
across `docker compose down`. The process runs as UID/GID 1000.
The defaults are `NABI_CTX=524288`, `NABI_KV=pro-q4` and thinking off.
Override `NABI_MODEL`, `NABI_CTX` or `NABI_KV` before starting Compose.
A command after the image name invokes the CLI directly, for example
`docker run --rm ghcr.io/colt2822/nabi:latest run --mock Hello`.

## Persistent repository warmup

Use Git and a current Qwen4 v5 CUDA runner with PRO-Q4 or PRO-Q8. Start with
a downloaded model and stop any server occupying the same GPU before warming.

```bash
bin/nabi warm ./project --name project
bin/nabi warm --list
bin/nabi run qwen4-35b --warm project "Where is the cache initialized?"
bin/nabi serve --warm project       # Ctrl-C to stop
bin/nabi warm --rm project
```

`warm` defaults to `--model qwen4-35b` and `--kv pro-q4`. Use `--ctx` to
limit the window. A prefix must leave room for the question and reply.
The snapshot records the selected model and KV format. To use the same
volume from Compose, start with the server stopped and the model pulled.

```bash
docker compose run --rm -v "$PWD/project:/repo:ro" nabi warm /repo --name project
NABI_WARM=project docker compose up -d
```

Files are ordered by relative path. Git applies nested `.gitignore` rules
even to tracked files. Symlinks, binary and non-UTF-8 files, Git metadata,
`.env` and `.env.*`, `.ssh`, `.key` and `.pem` files are skipped. **Exclude
other credentials and private material yourself.** Anyone who can query the
warmed server can ask about the included content.

Each name lives in `~/.cache/nabi/warm/<name>/`. The manifest hashes relative
paths and file contents. `state.bin` contains token IDs, PRO-KV, the sparse
index and recurrent state. Treat it like a copy of your code. Loading checks
the state, model, tokenizer and n-gram table, then restores the prefix before
the first request. It needs no checkout. Re-run `warm` with the same name
to capture edits and restart the server to pick up the replacement.
OpenAI responses include reused positions in
`usage.prompt_tokens_details.cached_tokens`. The prefix still counts
toward the context limit. See [Qwen4 serving](docs/QWEN4_NABI_V5.md#serving).

## Options worth knowing

| Option | Effect |
|---|---|
| `--kv-quant q8`, `q4` | 1.88 or 3.56 times the context in the same memory. Neither is bit-exact, and q4 loses more. |
| `--pro-kv` | Center Q8 or Q4 keys before RoPE. The first 16 tokens calibrate the mean for each layer and KV head. |
| `--kv-vault-save PATH`, `--kv-vault-load PATH` | Save or restore all prompt tokens before the last one. The model, KV format and prefix must match. |
| `--kv-budget-mb N` | Size of the KV cache, 240 by default. This limits the context length. |
| `--vram-target-gb X` | Hard limit for GPU memory. |
| `--spec` | Drafts tokens from text already in the prompt or reply. It helps most when the reply repeats the prompt. |
| `--hot-tokens 4096 --max-seq 262144` | Long context on the GPU, with most of the KV cache in host RAM. Attention becomes approximate. |

For example, save a prompt prefix on the CPU, then use it on a GPU with the same model and tokenizer.

```bash
build/nabi --nabi "$MODEL" --chat --prompt "Summarize the water cycle." --kv-quant q4 --pro-kv --kv-vault-save prefix.nabi_kv
build/nabi --nabi "$MODEL" --chat --prompt "Summarize the water cycle." --kv-quant q4 --pro-kv --kv-vault-load prefix.nabi_kv --backend cuda
```

A PRO-KV vault stores the calibration keys and means alongside the quantized pages. Keep it private because
it also contains the prompt token IDs. Use the same `--pro-kv` setting on both ends. Independent document
mounts are incompatible with PRO-KV. The first save or load on an engine also hashes the model file.

`--help` lists the rest.

## Compare local inference servers

For the Qwen4 **4K to 512K ladder and HumanEval** on NaBi, llama.cpp and EXL3, use
[`tools/nabi_bakeoff.py`](docs/BAKEOFF.md). The streaming client below measures existing HTTP servers.

Run the standard-library-only client from the checkout or an unpacked release.

```bash
# Offline, deterministic test of both streaming formats and receipt writers
python3 tools/nabi_bench_compare.py --mock --out /tmp/example

# Already-running servers on the same inference machine
python3 tools/nabi_bench_compare.py --nabi-url http://127.0.0.1:8081 --nabi-model qwen3-14b \
  --ollama-url http://127.0.0.1:11434 --ollama-model qwen3:14b \
  --llama-url http://127.0.0.1:8080 --llama-model qwen3-14b \
  --warmup 1 --runs 3 --max-tokens 128 --seed 42 --gpu 0 --out /tmp/comparison
```

Omit either peer's URL and model to skip it. Use the actual model tags and comparable weights,
context and cache settings. Requests run serially with a rotating start order, the same user
message, temperature zero and thinking disabled. The client uses OpenAI streaming chat for
NaBi and llama.cpp, and Ollama's `/api/chat`. Set `NABI_API_KEY`, `NABI_PROKV_API_KEY`, `OLLAMA_API_KEY` or
`LLAMA_CPP_API_KEY` only for the corresponding trusted endpoints.

`comparison.json` includes the **full prompt**, request settings, counts, timings, output hashes
and samples. `comparison.md` shows medians and peak VRAM. TTFT runs from request start to the
first text or reasoning chunk. Decode tok/s divides the server's completion count minus one by
the time between first and last text chunks. A single chunk cannot measure decode speed.
Warmups can populate prompt caches. Use `--warmup 0` for first-request measurements.

`--gpu` samples one local physical index or full GPU UUID with `nvidia-smi`. Keep other work off
that card. Peak memory covers the request and mean watts cover decode, both for the entire board.
Omit `--gpu` on CPU or a remote client. Unavailable measurements are `null` in JSON and dashes in
Markdown. No estimates are substituted.

If the models cannot share one card, run **one server at a time** and stop each before starting
the next. Use the same client, prompt, GPU, token limit, seed, warmups and repeat count.

```bash
python3 tools/nabi_bench_compare.py --only nabi --nabi-model qwen3-14b --gpu 0 --out /tmp/nabi
python3 tools/nabi_bench_compare.py --only ollama --ollama-model qwen3:14b --gpu 0 --out /tmp/ollama
python3 tools/nabi_bench_compare.py --only llama.cpp --llama-model qwen3-14b --gpu 0 --out /tmp/llama
python3 tools/nabi_bench_compare.py --merge /tmp/nabi.json /tmp/ollama.json /tmp/llama.json --out /tmp/comparison
```

The offline merge checks the controls, rejects known GPU UUID mismatches and retains source
hashes and timestamps. The default ports are 8081, 11434 and 8080 respectively.

For **PRO-KV**, pass `--prokv-json FILE` for each existing `nabi_prokv_longctx.json` or
`nabi_prokv_cuda.json`. For separate runs add these files to the `--merge` command. The tool
reports bit-exact prefill/restore ratios in a separate table.
For a live comparison, `--prokv-url URL` requires a second NaBi endpoint configured with a matching
PRO-KV vault on a build that supports it. Use the exact `--prompt-file` that matches its prefix.
The client verifies uncached and cached token counts, model, prompt length and reply hash, then
compares median TTFT. The operator must verify the vault type. Ordinary prompt reuse alone
cannot identify PRO-KV.

## About the numbers

- **Probes** are 26 short tasks with a checkable answer: 8 run the generated code and 18 compare an exact answer. This is a small test, not a general benchmark.
- **Perplexity** is over 128 private passages (20,245 tokens). Compare it only with other numbers from this project.
- **Loss from quantization:** on the same tests, the 14B in FP16 passes 25/26 with perplexity 7.37. The 32B in FP16 was not run, so its loss is not known.
- **Greedy vs. interactive sampling:** greedy decoding was used solely for reproducible throughput and perplexity benchmarks. Interactive CLI (`nabi_run.py --chat`) and server (`nabi_serve.py`) runs default to Qwen3's recommended thinking settings (temperature 0.6, top-p 0.95, top-k 20) to avoid repetition loops.
- **32B speeds** were measured on the file from before its final tuning, which has the same size and layout.
- **`--spec` speeds** in the table are the best of five prompts. Over all five, the 14B averages 89.2 tok/s and the 32B 22.8.

## Devstral Small 2 24B

[Devstral Small 2 24B](https://huggingface.co/colt2822/Devstral-Small-2-24B-NABI-3.25bit) is Mistral's coding model, here text only and with
3.25-bit projections in a **10.12 GB** file. It needs NaBi v0.5.1 or newer: the file carries the model's own YaRN positions and query
scaling behind the flag `NABI_FILE_YARN`, which older versions refuse with "unknown flags".

```bash
./bin/nabi pull devstral-24b
./bin/nabi serve devstral-24b        # on a GPU with the Docker image or `make cuda-engine`; otherwise on the CPU
```

| RTX 4090, FP16 KV, greedy | 4K | 32K |
|---|---:|---:|
| Prefill, tokens/s | 1,325 | 894 |
| Decode, tokens/s | 79 | 53 |
| Decode with prompt lookup, tokens/s | 152 | 81 |

- **HumanEval: 138/164 (84.1%)**, one greedy attempt. The original FP8 model was not run, so the loss from quantization is unknown.
- The whole card peaked at 15,225 MiB with 32,768 positions and 10,354 MiB with 4,096. The file declares 393,216 positions; nothing above 32K was run.
- These numbers are from the development engine (`fc84dbc`) that v0.5.1 takes this support from. **The v0.5.1 build has not run this model on a GPU.**
- The server takes chat without tools. The native `build/nabi` cannot read this tokenizer; `nabi run`, `nabi serve` and `tools/nabi_run.py` can.

## Other architectures

The engines also run Llama 3 and Mistral 7B v0.3: the same block as Qwen3, without the RMS norms of queries and keys. The file says so
with the flag `NABI_FILE_NO_QK_NORM`, and `rope_theta` is read from its header. There are no published files of these two yet.

Text prompts work as they do for Qwen3. Put the base model's `tokenizer.json` next to the file; its contents decide the tokenizer, the
first token (`<|begin_of_text|>` or `<s>`), the end tokens and the chat format:

```bash
build/nabi --nabi model.nabi --chat --prompt 'Why is the sky blue?'
python3 tools/nabi_run.py --nabi model.nabi --chat --prompt 'Why is the sky blue?'
```

- `python3 tools/nabi_inspect.py arch path/to/config.json --json` shows the header of a model, and under `unsupported` what the format cannot hold:
  the RoPE scaling of Llama 3.1 and later, and sliding windows. YaRN of Ministral 3 models such as Devstral Small 2 fits.
- The chat formats are those of Qwen3 (`<|im_start|>`), Llama 3 (`<|start_header_id|>`) and Mistral 7B v0.3 (`[INST]`). A tokenizer of
  another kind is refused, and `build/nabi` also refuses the "tekken" files of newer Mistral models; give `--prompt` token ids, such as `1,2,3`, instead.
- Tools, JSON-schema tool calls and thinking in `tools/nabi_serve.py` are for the chat formats of Qwen3 and Qwen4 only.
- The GPU engine needs a `head_dim` of 128.

## Build release archives

On a Linux x86-64 builder with GCC, zlib development headers, Python 3.10+ and GNU utilities,
run `scripts/build_release.sh`. The default version comes from Git. Use `--version v0.5.1` and
`--out-dir DIR` to override the name and `dist/` destination. Build on the oldest glibc you
intend to support. For repeat builds use the same toolchain, source and `SOURCE_DATE_EPOCH`
(defaults to the last commit time).

The builder writes `nabi-<version>-linux-x86_64-cpu.tar.gz`, `install.sh` and `SHA256SUMS`.
To add a CUDA tarball with the Qwen4 engine, pass `--qwen4-engine build`. It compiles one program for RTX 30, 40 and 50 with nvcc 12.8 or newer.
For the other models supply `--cuda-lib build/libnabi_cuda.so` from a matching `make cuda-engine`
build. The Docker image needs the Qwen4 engine. `--qwen4-engine` also takes a program that was built before, for the same four architectures.

```bash
make -j2 cuda-engine
scripts/build_release.sh --cuda-lib build/libnabi_cuda.so --qwen4-engine build
docker build -t nabi:local .
docker run --rm nabi:local run --mock Hello
```

The Dockerfile consumes the verified kit in `dist/`. `--target cpu` needs only the CPU kit.
The [tag workflow](.github/workflows/docker.yml) builds and tests the image before publishing.
No CUDA library is picked up implicitly. Each archive is extracted under `/tmp` and
checked with `doctor` and `bench --mock` on a Python-only PATH. These checks cover the CPU
runtime. Validate CUDA inference separately on the intended cards. Verify all outputs with
`(cd dist && sha256sum -c SHA256SUMS)`.

## Tests

```bash
make -j2 test     # CPU, no model needed
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
make nabi-cuda cuda-test    # GPU kernels against the C reference, no model needed
NABI_GPU=0 make test_nabi_moe.run test_nabi_prokv_cuda.run test_nabi_prokv_serve.run
```

NumPy enables the Qwen4 launcher and sidecar tests. The operation tests also use PyTorch and
a Transformers release with Qwen4-MoE support. To compare with the GPU kernels on an RTX 4090,
run `NABI_GPU=0 NVCC=nvcc NABI_Q4_ARCH=sm_89 make test_nabi_qwen4_ops.run`.

`.github/workflows/ci.yml` runs `make test` on every push and pull request. It has no GPU.

## Layout

| Path | Content |
|---|---|
| `src/`, `include/` | CPU engine, CUDA engine, tokenizer, KV cache, command-line program |
| `tools/nabi_run.py` | Run one prompt |
| `tools/qwen4_run.py`, `src/nabi_qwen4_cuda.cu` | Standalone [Qwen4 v5](docs/QWEN4_NABI_V5.md) text runner and benchmarks |
| `bin/nabi`, `tools/nabi_ux.py` | Chat, serving and benchmarks |
| `tools/nabi_warm.py`, `src/nabi_qwen4_warm.h` | Named, persistent Qwen4 repository snapshots |
| `tools/nabi_setup.py` | Client configuration and live API checks |
| `tools/nabi_bakeoff.py` | Same-pod Qwen4 benchmarks and receipts |
| `tools/nabi_pull.py` | Model names and tags, download, verification |
| `tools/nabi_qwen4.py`, `src/nabi_qwen4_session.h` | Qwen4 behind the server: chat format, tool calls, conversations |
| `tools/nabi_serve.py`, `tools/nabi_webui.py` | OpenAI and Ollama endpoints, built-in chat page |
| `tools/nabi_inspect.py` | Check a file, or plan memory for a model |
| `tools/nabi_gain.py` | Print local VRAM, speed, and RunPod downgrade savings (zero telemetry) |
| `docs/NABI_V3_SPEC.md`, `docs/NABI_V4_SPEC.md` | Dense and mixture-of-experts file formats |

## License

The code is under the [MIT license](LICENSE). The Qwen3 and [Qwen4 weights](https://huggingface.co/colt2822/Qwen4-35B-A3B-NABI-2.9bit/blob/main/LICENSE) are distributed separately under Apache 2.0.

Need custom 3.25-bit quantization or air-gapped local inference? Email Colt@elyraon.com.co.
