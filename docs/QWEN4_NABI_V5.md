# `.nabi` version 5: Qwen4-35B-A3B

The NaBi Qwen4 models ([3.25 bits](https://huggingface.co/colt2822/Qwen4-35B-A3B-NABI-3.25bit), [2.9 bits](https://huggingface.co/colt2822/Qwen4-35B-A3B-NABI-2.9bit), [2.25 bits](https://huggingface.co/colt2822/Qwen4-35B-A3B-NABI-2.25bit))
are text-only conversions of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8).
They have a separate CUDA executable, `build/nabi_qwen4_cuda`, and a Python launcher, `tools/qwen4_run.py`.
`bin/nabi run`, `bin/nabi serve` and `tools/nabi_serve.py` use the same executable, see [Serving](#serving). `tools/nabi_run.py`, the
inspector, `build/nabi` and the CPU binary release handle earlier formats only.

## Build and run

**The `-cuda` release archive needs no build.** Its `build/nabi_qwen4_cuda` has kernels for sm_80, sm_86, sm_89 and sm_120, which
covers RTX 30, 40 and 50. It needs an NVIDIA driver and glibc 2.35 (Ubuntu 22.04) or newer, and no CUDA toolkit. cuBLAS is looked up at
run time, see [Prompts in chunks](#prompts-in-chunks). The rest of this section is for a build from source.

Use Linux x86-64 with a CUDA toolkit and compatible driver, a C++17 compiler, GNU Make,
zlib development headers and Python 3.10+. Choose the architecture for your card. The three
RTX builds used the following settings for the measured runs.

| GPU | `QWEN4_ARCH` | CUDA toolkit |
|---|---:|---:|
| RTX 3090 | 86 | 12.4 |
| RTX 4090 | 89 | 12.4 |
| RTX 5090 | 120 | 12.8 |

Run these commands from the [NaBi v0.5.1 source tree](https://github.com/colt2822/nabi/tree/v0.5.1).
The example builds for the RTX 4090. Use `-B` when changing cards to rebuild the executable.

```bash
make -B qwen4-cuda QWEN4_ARCH=89
python3 -m pip install numpy tokenizers huggingface_hub
hf download colt2822/Qwen4-35B-A3B-NABI-2.9bit --local-dir models/qwen4
(cd models/qwen4 && sha256sum -c SHA256SUMS)
M=models/qwen4
ENGINE=(--engine build/nabi_qwen4_cuda --nabi $M/qwen4_35b_a3b_65_35.nabi --ngram $M/qwen4_35b_a3b_25_75.ngram_q4
        --prewarm-ngram --kv pro-q4 --max-seq 524288)
python3 tools/qwen4_run.py chat "${ENGINE[@]}" --tokenizer models/qwen4/tokenizer.json \
  --spec hybrid --tokens 128 --prompt "What is the capital of France?"
```

The default GPU is 0. To select another, set `CUDA_VISIBLE_DEVICES` before running Python, or pass `--device N`.
Use the same tokenizer and both weight files from one revision. Allow about 26 GB of disk
space and enough host RAM for the 10.56 GB sidecar, the token embeddings and the OS.
At 512K the measured peak on an RTX 4090 was 18,797 MiB (16,912 MiB for the 2.25-bit model, 19,806 MiB for the 3.25-bit model), so leave GPU memory headroom. A shorter
`--max-seq` reduces the cache allocation. The 512K limit includes generated tokens.

## Measure decode and check the output

`--ids` takes a flat file of little-endian unsigned 32-bit token IDs. For example,
encode a UTF-8 text file named `sample.txt` using the downloaded tokenizer.

```bash
python3 - <<'PY'
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
tok = Tokenizer.from_file("models/qwen4/tokenizer.json")
ids = tok.encode(Path("sample.txt").read_text(encoding="utf-8"), add_special_tokens=False).ids
np.asarray(ids, dtype="<u4").tofile("sample.u32")
PY
python3 tools/qwen4_run.py speed "${ENGINE[@]}" --keep-cached --ids sample.u32 \
  --contexts 523776 --tokens 512 --repeats 0 --spec hybrid off mtp --out speed.json
python3 tools/qwen4_run.py bits "${ENGINE[@]}" --ids sample.u32 --contexts 12 64 2040 --tokens 32
```

Short inputs wrap to fill the requested context. For meaningful throughput comparisons use
enough varied text to fill the prompt. Repetition can make speculative decoding look faster.
`speed` reports wall-clock decode and prefill separately, plus whether all modes emitted
the same tokens. `bits` checks logits across pass widths and CUDA Graphs settings.
The `probes` command skips three code questions by default. Its `--allow-code` flag runs
generated Python with the current user's privileges. Only use it in an isolated, disposable environment.

### Scope of the 512K measurements

The [v0.4.0 results for three cards](../README.md#v040-measurements-at-512k-on-three-cards) come from the December 31, 2026
RunPod sessions with the runner at `28ad16d`. Each card ran the same single prompt once
per mode with a prewarmed Q4 sidecar. The 3090 ran at lower clocks in both draft modes.
At 12, 64 and 2,040 prompt tokens the three cards matched the P40 logit hashes for
one- through four-token passes. The original 21-question smoke test scored 20/21 on
each card with drafting on and off. The sorting judge rejected bold formatting.
One 4090 hybrid run retrieved all three codes inserted near 5%, 50% and 95% of the context.
These checks cover specific inputs and do not establish general long-context accuracy.

The separate per-operation tests did not pass on those RTX hosts. The 3090 and 4090
comparisons diverged after square roots, and the 5090 test library lacked an exported
symbol. The public test harness computes reference square roots in double precision
before rounding to FP32 and keeps internal C++ types out of its C interface.
The full GPU comparisons still need a rerun.

## File format

The container follows versions 1 to 4 in `include/nabi_block.h`. It has a 256-byte header,
a table of 128-byte entries with a CRC-32 each, 64-byte alignment and little-endian fields.
Older readers refuse the file by its version. The expert fields of the header are those of
[version 4](NABI_V4_SPEC.md).

The two weight files are described below. The GPU gets everything in the first one except
`embed_tokens.weight` and `ngram.*`. The released model uses the INT4 sidecar.

## `MODEL.nabi`

Names are those of the checkpoint without `model.language_model.`. New dtypes: 9 = expert bank, 10 = int32, 11 = int64.

| Tensor | Type | Content |
|---|---|---|
| `layers.N.mlp.bank`, `mtp.layers.0.mlp.bank` | 9 | 256 routed experts and the shared one. An expert is gate and up, `[16][32]` panels, then down, `[4][64]` panels, all of one format |
| `layers.N.mlp.refs` | 10 | `[257]`: offset in the bank in units of 64 bytes; bit 31 marks 2.25 bits. The shared expert is last |
| `layers.N.mlp.router` | BF16 | `[257][2048]`: `mlp.gate`, then `mlp.shared_expert_gate` |
| `*.nabi_panels` | 8 | 3.25-bit attention projections, `[cols/128][rows/32]` |
| `*hyper_connection*`, `in_proj_a`, `in_proj_b`, `index_qk_proj`, `ple.*_proj`, `mtp.fc_*` | BF16 | as in the checkpoint |
| norms, `dt_bias` | F32 | as in the checkpoint; all but `linear_attn.norm` are offsets from one |
| `*.linear_attn.rate` | F32 | `exp(A_log)` |
| `*.conv1d.weight` | F32 | `[4][channels]`, oldest token first |
| `lm_head.weight` | Q8_0 | ggml blocks |
| `embed_tokens.weight` | BF16 | read on the host |
| `ngram.factor`, `ngram.size`, `ngram.offset` | 11 | hash constants |

**Panel order.** 3.25-bit panels follow `panel3` in `nabi3_cuda_ops.cuh`, including inside
`mlp.bank`. The exporter reordered the intermediate training panels for CUDA. The 2.25-bit
panels keep their original order. Each of the 40 backbone layers has 192 routed experts at
2.25 bits and 64 at 3.25 bits in the 2.25-bit model (`25_75`), or 90 and 166 in the 2.9-bit model (`65_35`). In the 3.25-bit model (`100_0`) all 256 use 3.25 bits. The shared expert uses 3.25 bits.

**Draft layer.** The exporter fitted its matrices to 3.25 bits in closed form, without calibration.

## `MODEL.ngram`

| Offset | Content |
|---:|---|
| 0 | `NABINGR1`; uint32 version 1, parts 128, width 128, dtype 4 (BF16); uint64 rows 160,003,584, rows per part 1,250,028, data offset 4,096 |
| 48 | uint32 CRC-32 of each of the 128 parts |
| 560 | uint32 CRC-32 of the bytes before |
| 4,096 | the rows, 256 bytes each |

A row never crosses a page. The runner maps the file, asks for the 16 pages of a token together and copies the rows to
pinned memory. The table has 41 GB: with less free memory the speed depends on the disk.

## `MODEL.ngram_q4`

The same rows in the same order, 66 bytes instead of 256. `tools/qwen4_quantize_ngram.py` writes it from `MODEL.ngram`.

| Offset | Content |
|---:|---|
| 0 | `NABINGQ4`; dtype 12; the other header fields as above, with CRCs of the Q4 parts |
| 4,096 | the rows: a little-endian FP16 scale, then 64 bytes of signed INT4 codes in -7..7, even columns in the low nibble |

There is one scale per row. The scale is the best of five clipping levels by squared error. A row may cross a page.
The table occupies 10.56 GB of host storage. A `--rows` file has BF16 values and is refused with this table.
`qwen4_quantize_ngram.py --verify` checks every CRC.

To verify the released model, run `sha256sum -c SHA256SUMS` in the download directory.
To check the sidecar's internal CRCs separately, run
`python3 tools/qwen4_quantize_ngram.py --verify $M/qwen4_35b_a3b_25_75.ngram_q4` from the source directory.

## Running with the INT4 sidecar

Pass `--ngram MODEL.ngram_q4 --prewarm-ngram --kv pro-q4 --max-seq 524288` to `tools/qwen4_run.py`.
The native executable takes `--prewarm-ngram 1`. It reads the table and token embeddings before the first prompt and
reports the number of resident pages at load time. The OS can reclaim those pages during inference.

The KV and index formats are independent of the sidecar. The default PRO-Q4 cache centers keys on the first 16
tokens and stores pooled index keys in INT8. `--kv pro-q8` stores keys and values with 8 bits instead: 6.27 GB at 512K rather than 3.32 GB,
21,260 MiB for the whole card with the 2.9-bit model, at the same speed. It solved 145 HumanEval problems, PRO-Q4 145 and 146, which is no difference. The FP32 reference path uses `--kv fp32` and defaults to 8,192 positions.
Both capacities include prompt and decode.

For `chat` and `probes`, `--spec hybrid` proposes up to three tokens from the draft layer or earlier text and verifies
them against the greedy decoder. `speed --spec off hybrid` compares those two modes on the same prefixes.
`wall_tok_s` includes graph capture and n-gram reads. Prefill produces the first token and is timed separately.

### Prompts in chunks

Builds for `QWEN4_ARCH` 80, 86, 89 and 120 read a prompt of more than 32 tokens in chunks of
1,024. This needs a PRO-KV cache and about 0.7 GB of work space. On an RTX 4090 it reads 64K tokens at about 8,200 tok/s
and 512K at about 6,600; passes of 32 reach about 1,000. Decoding runs the same kernels as before.

This needs `libcublas.so.12` with `libcublasLt.so.12` next to it. The program loads them when it starts, from `$NABI_CUBLAS`, its own
directory, the system's library path or a CUDA toolkit. `nabi` also finds `pip install nvidia-cublas-cu12`. Without them everything
works, and prompts are read in passes of 32, with a note at the start.

- `--prefill-chunk N` sets the chunk, a multiple of 32 up to 2,048. `--prefill-chunk 0` goes back to passes of 32.
- `--prefill-math int` computes the dense projections with the INT8 kernels instead of `cublasGemmEx`. It is slower.
- `--prefill-math full` also keeps what binary16 rounds away in the products. It costs speed, and the logits come no closer to passes of 32.

**The logits after a chunked prompt are not the bits of passes of 32.** Binary16 products and another order of sums change the
last digits, and INT8 activations, routing and group selection amplify that. Changing the embeddings by 0.01% has an effect
of the same size. Use `--prefill-chunk 0` where bits must match, for example against a P40, whose build has no chunks.

## Serving

```bash
make -B qwen4-cuda QWEN4_ARCH=89
bin/nabi serve qwen4-35b                     # or: python3 tools/nabi_serve.py --nabi MODEL.nabi --kv pro-q4 --ctx 131072
python3 tools/qwen4_run.py session "${ENGINE[@]}" --ids sample.u32
```

The last command checks a card. It continues and rewinds conversations and compares the logits
with those of the same prompt read afresh: identical bits with passes of 32, its default. It passed on an RTX 4090 at
64, 2,040 and 5,000 tokens. With chunks, the default of the server, a prompt that goes on from an earlier one is cut elsewhere than a fresh one, so
a greedy reply may use other words than without the cache.

The server sends the executable `match`, `open`, `step`, `pick` and `keep`; the head of `src/nabi_qwen4_cuda.cu` describes them. Keys and values stay at their positions, so returning to an earlier
token is free for them. The DeltaNet states exist only for the last token, so the executable copies them to host RAM
(64 MB each, four at most) after the system messages and after the last complete message of every prompt. A prompt
that goes on from the last one, edits the last answer, or starts another chat with the same system prompt and tools
reads only what is new. Returning to an older, different conversation reads it again.

The chat format is that of `encoding_qwen4.py` in the original repository: the reasoning effort in front (`off`, `low`, `high`, `xhigh`;
OpenAI's `none`, `minimal`, `medium` become `off`, `low`, `high`), reasoning of earlier turns kept if the client sends `reasoning_content`, and
tool calls as `<function=NAME><parameter=KEY>`. Defaults are temperature 1, top-p 0.95, top-k 20.

**Tokens are chosen on the card.** `src/nabi_qwen4_sample.cuh` does temperature, top-k and top-p there, and no logits come to the
host. For a grammar the server sends the shorter of two lists, the ids that are allowed or those that are not; for a penalty it sends the
changes. The random number of a token depends on the seed, the position and the id only. A test holds the tokens that can be drawn, and
how often they are, against `src/nabi_sample.c`. The two do not draw the same token for the same seed.

**Hybrid drafts are on.** A pass checks up to three guesses, from the model's own draft layer or copied from the text. A guess counts
only if it is the token that is drawn at its position anyway, so a seed gives the same reply with `--drafts off`. Where a grammar is in force
with a temperature above 0, and with penalties, a pass has one token. A conversation keeps the state of the draft layer as well.

Measured over HTTP on one RTX 4090 with the 2.9-bit model, 512K positions, PRO-Q4 and replies of 342 to 400 tokens, in tok/s, medians of three.
Defaults are temperature 1, top-p 0.95 and top-k 20. "Before" took the logits to the host and had no drafts.

| Prompt | Setting | Before | Drafts off | Hybrid drafts |
|---|---|---:|---:|---:|
| Explanation | greedy | 190.1 | 193.7 | 288.8 |
| Explanation | defaults | 136.8 | 189.5 | 268.4 |
| Code | greedy | 190.6 | 194.7 | 412.8 |
| Code | defaults | 139.0 | 191.7 | 393.7 |
| Story | greedy | 190.4 | 194.6 | 254.8 |
| Story | defaults | 141.5 | 191.4 | 232.5 |

`--ctx 1048576` holds the 1,048,576 positions that the model declares. On the 4090 the card then used 22,066 MiB at most. A prompt of a million
tokens took 224 s, and the model found the three codes hidden in it. That is one run. Without `--ctx` the launcher takes 524,288 at most.

Limits: one request at a time, no `--batch-scheduler` and no KV vault files.

### Persistent prefixes

`bin/nabi warm ./project --name code` prefills a separate reference message once.
`bin/nabi serve --warm code` and `bin/nabi run qwen4-35b --warm code "What does this project do?"`
restore it ahead of the per-request reasoning, tools and messages. Only
`pro-q4` and `pro-q8` support this path. A server uses the version it opened
until it exits. Rebuilding or removing that name leaves existing sessions intact.

The runner's `warm-save FILE` writes the token history, the live mark (DeltaNet,
convolution history and index rings), the centering means and calibration keys,
the occupied PRO-KV pages and the pooled Q8 index. The same goes for the draft
layer, so a restored prefix has hybrid drafts as well. `--no-spec` can read it too.
`warm-load IDS FILE` reads those bytes into the matching allocations, restores
the two preceding token IDs for the n-gram layer, writes the prefix IDs to
`IDS` and pins the first mark. New requests can rewind to it after diverging.
The manifest records the input file identities and a SHA-256 of the native file.
Keep both files private. The state format is versioned in `src/nabi_qwen4_warm.h`.
