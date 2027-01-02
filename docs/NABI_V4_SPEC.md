# NABI version 4 mixture of experts

**Draft format.** The engine reads local Qwen3-MoE files. The format may change before publication.
[Version 3](NABI_V3_SPEC.md) remains frozen. Its reserved bytes are zero and old readers refuse version 4.
The flag `NABI_FILE_YARN` of version 3 uses the same header bytes as the expert fields, so a version 4 file must not have it.

Version 4 uses Qwen3-MoE blocks in every layer. It preserves the version 3 layout, tensor table,
checksums, dtypes, 3-bit panels and INT8 activations except for the changes below. A single file
cannot mix dense and expert layers.

## Header

| Offset | Type | Field | Qwen3-30B-A3B |
|---:|---|---|---:|
| 8 | u32 | `version` | 4 |
| 64 | u32 | `intermediate` equals `num_experts_per_tok * moe_intermediate`, the active width | 6,144 |
| 124 | u32 | `num_experts`, 1 to 65,535 (the CUDA engine takes up to 1,024) | 128 |
| 128 | u32 | `num_experts_per_tok`, 1 to 8 | 8 |
| 132 | u32 | `moe_intermediate`, a multiple of 128 | 768 |
| 136 | u8[120] | Reserved bytes must all be zero | 0 |

## Tensors

These replace `mlp.gate_proj`, `mlp.up_proj` and `mlp.down_proj` of each layer. E = `num_experts`, M = `moe_intermediate`, H = `hidden`.

| Name after `model.layers.N.` | Type | Rows x cols | Order |
|---|---|---|---|
| `mlp.gate.weight` | BF16 | E x H | rows, as in the checkpoint |
| `mlp.experts.gate_up_proj.nabi_panels` | panels | 2EM x H | `[E][H / 128][M / 32 of gate, then M / 32 of up]` |
| `mlp.experts.down_proj.nabi_panels` | panels | EH x M | `[E][M / 128][H / 32]` |

Each stack uses the expert as its outermost index. The panels for one expert form a contiguous version 3 matrix.

## Execution

`x` is the output of `post_attention_layernorm`.

1. `logit = router . x` in binary32, without the Hadamard transform and without rounding `x`.
2. Take the `num_experts_per_tok` largest logits, best first. Of equal logits the lower id comes first.
3. `weight = exp(logit - max)`, divided by the sum over the chosen experts. This is Hugging Face's softmax over all experts followed by
   `norm_topk_prob = true`. A model with `norm_topk_prob = false` cannot be stored.
4. For each chosen expert, `gate` and `up` read the INT8 codes of `x`, which are the same for all experts. `down` reads the codes of
   `silu(gate) * up`, with its activation scales multiplied by `weight`.
5. Add the outputs.

For a nonfinite logit, the engine uses experts 0, 1, 2, ... with NaN weights. This keeps reads within
the file and propagates the error to the output.

## Loading a model

Use a packed v4 `.nabi` file and keep the matching Qwen3 tokenizer in the same directory.
Check the header, tensor shapes and checksums with `python3 tools/nabi_inspect.py --verify model.nabi`.
Use `python3 tools/nabi_inspect.py arch model.nabi --json` for the weight and KV sizes.

The C11 engine calls `nabi3_moe_ffn()` from the full model and individual blocks.
The CUDA engine uses `src/nabi_moe_cuda_ops.cuh`. The external weight backend and
`nabi_mixed_cuda` only support dense models.

For Qwen3-30B-A3B, the 3.25 bits apply to projection weights. A 32 × 128 panel holds 1,536 bytes of codes and 128 bytes of binary16 scales.
The BF16 routers, FP32 norms, Q4_0 input embedding and Q8_0 output head are separate.

## Running and measuring

Build the CPU program with `make nabi` or both engines with `make nabi-cuda`.
The command line and Python binding read the same file. The CUDA engine keeps the embedding in host memory and all
attention, router, expert and output matrices on the device. The default v4 engine budget is 17 GB. The CLI plans for
the requested context and checks available VRAM. For the full 40,960 positions use `--max-seq 40960 --kv-budget-mb 4027`
with FP16 KV. A 2,048-token context fits the default 240 MB KV budget.

```bash
build/nabi --nabi model.nabi --backend cuda --chat --prompt 'Name the capital of France. /no_think' \
  --temperature 0 --max-tokens 64 --json
build/nabi --nabi model.nabi --backend cuda --bench --temperature 0 --max-tokens 129 --json
build/nabi --nabi model.nabi --backend cuda --ppl test.txt --max-seq 2048 --kv-quant fp16 --stats --json
```

`--bench` ignores stop tokens. The last prompt step produces the first output token, so 129 outputs time 128 decode
steps. Provide a specific prompt or a comma-separated list of token IDs to benchmark a particular prefix.

`--ppl` tokenizes the entire file once. It resets KV and positions every `--max-seq` inputs and scores each next token
once, including the target after the last input in a window. That target becomes the first input of the next window.
The final partial window counts. The result is the exponential of total negative log likelihood divided by the number of
targets. The scorer uses all vocabulary logits, double-precision log-sum-exp and no sampling. JSON includes the
token count, CRC32 over the token IDs, target count, number of windows, NLL, perplexity and scoring rate.
With `--stats`, stderr reports per-window NLL and progress. Use `--backend cpu` for the same scoring protocol on CPU.
