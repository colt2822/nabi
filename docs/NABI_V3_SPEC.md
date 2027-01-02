# NABI version 3 file format

**Status: frozen.** A version 3 file written today must stay readable. Any change to the bytes described here needs a new `version`.
A new flag changes no existing file, and readers that do not know it refuse the file.

A `.nabi` file holds one dense decoder model and is read in place with mmap: Qwen3, or Llama 3 and Mistral with the flag
`NABI_FILE_NO_QK_NORM`, or Ministral 3 and the text model of Devstral Small 2 with `NABI_FILE_YARN` as well. Version 3 stores the projection weights in 3.125 or 3.25 bits.
The C definitions are in `include/nabi_block.h` (file) and `include/nabi_3bit_cpu.h` (panels).
`tools/nabi_inspect.py` checks files against them.

## 1. Layout

Everything is little-endian. Every tensor starts at a multiple of 64 bytes, and gaps are filled with zeros.

| Position | Content |
|---|---|
| 0 | header, 256 bytes |
| 256 | tensor table, `n_tensors` entries of 128 bytes |
| `data_offset` | tensor data |

`data_offset` is the end of the table rounded up to 64. The file ends at `file_bytes`, which includes the padding of the last tensor.

## 2. Header

| Offset | Type | Field | Version 3 value |
|---:|---|---|---|
| 0 | char[8] | `magic` | `NABIBIN1`, no terminator |
| 8 | u32 | `version` | 3 |
| 12 | u32 | `header_bytes` | 256 |
| 16 | u32 | `endian` | 0x01020304 |
| 20 | u32 | `flags` | see below |
| 24 | u64 | `file_bytes` | size of the whole file |
| 32 | u64 | `toc_offset` | 256 |
| 40 | u32 | `n_tensors` | entries in the table |
| 44 | u32 | `tensor_bytes` | 128 |
| 48 | u64 | `data_offset` | start of the data, multiple of 64 |
| 56 | u32 | `n_layers` | |
| 60 | u32 | `hidden` | multiple of 128 |
| 64 | u32 | `intermediate` | multiple of 128 |
| 68 | u32 | `heads` | multiple of `kv_heads` |
| 72 | u32 | `kv_heads` | |
| 76 | u32 | `head_dim` | even |
| 80 | u32 | `vocab` | |
| 84 | u32 | `max_positions` | positions the model declares |
| 88 | f64 | `rms_eps` | not negative |
| 96 | f64 | `rope_theta` | positive |
| 104 | u32 | `panel_rows` | 32 |
| 108 | u32 | `panel_cols` | 128 |
| 112 | u32 | `panel_bytes` | 1600 (3.125 bits) or 1664 (3.25 bits) |
| 116 | u32 | `align` | 64 |
| 120 | u32 | `toc_crc32` | CRC-32 of the tensor table |
| 124 | u32 | `yarn_original` | this field and the next six: 0 without `NABI_FILE_YARN` |
| 128 | f64 | `yarn_factor` | at least 1 |
| 136 | f64 | `yarn_beta_fast` | above `yarn_beta_slow` |
| 144 | f64 | `yarn_beta_slow` | positive |
| 152 | f64 | `yarn_mscale` | not negative |
| 160 | f64 | `yarn_mscale_all_dim` | not negative |
| 168 | f64 | `query_beta` | not negative |
| 176 | u8[80] | `reserved` | 0 |

`heads * head_dim` must be a multiple of 128, and `kv_heads * head_dim` a multiple of 32.

The magic is the same in versions 1 and 3: read `version` to tell them apart. Version 1 has 2.125-bit panels of 1088 bytes.
`.nabi2` files are another container with another magic.

| Flag | Value | Meaning |
|---|---:|---|
| `NABI_FILE_HADAMARD` | 1 | inputs of a projection pass through a Hadamard transform first, section 5 |
| `NABI_FILE_TIED_EMBED` | 2 | there is no `lm_head.weight`; the head is `model.embed_tokens.weight` |
| `NABI_FILE_NO_QK_NORM` | 4 | there are no `q_norm` and `k_norm` tensors, and queries and keys are not normalized |
| `NABI_FILE_YARN` | 8 | YaRN and scaled queries, see below |

A reader must refuse a file with any other flag.

Without `NABI_FILE_YARN` positions are plain RoPE with `rope_theta`. The header cannot hold the RoPE scaling of Llama 3.1 and later or a
sliding window (Mistral 7B v0.1), so a writer must refuse such models.

With `NABI_FILE_YARN` the seven fields from offset 124 are `original_max_position_embeddings`, `factor`, `beta_fast`, `beta_slow`, `mscale`,
`mscale_all_dim` and `llama_4_scaling_beta` of the model's `rope_parameters`, and `rope_theta` is above 1. A reader that does not know
the flag refuses the file. With `d = head_dim`, `o = yarn_original` and `channel(n) = d ln(o / (2 pi n)) / (2 ln rope_theta)`:

- `low = max(floor(channel(yarn_beta_fast)), 0)`, `high = min(ceil(channel(yarn_beta_slow)), d - 1)`; if they are equal, `high` grows by 0.001.
- Frequency `i` of `d / 2` is `f (1 - r) + f r / yarn_factor`, where `f = rope_theta^(-2i/d)` and `r = (i - low) / (high - low)` limited to [0, 1].
- cos and sin are multiplied by `m(yarn_mscale) / m(yarn_mscale_all_dim)`, or by `m(1)` if either is 0. `m(s) = 0.1 s ln(yarn_factor) + 1`.
- After RoPE, the queries at position `p` are multiplied by `1 + query_beta ln(1 + floor(p / o))`. Keys and values are not.

## 3. Tensor table

| Offset | Type | Field | Content |
|---:|---|---|---|
| 0 | char[64] | `name` | NUL-terminated, padded with zeros |
| 64 | u32 | `dtype` | see below |
| 68 | u32 | `crc32` | CRC-32 of the `bytes` bytes of data, without padding |
| 72 | u64 | `offset` | from the start of the file, multiple of 64 |
| 80 | u64 | `bytes` | size of the data |
| 88 | u64 | `rows` | outputs; 1 for a vector |
| 96 | u64 | `cols` | inputs |
| 104 | u8[24] | `reserved` | 0 |

Both CRCs are the common one of zlib (`zlib.crc32`).

| Type | Value | Size in bytes |
|---|---:|---|
| `NABI_DTYPE_PANELS` | 1 | 1088 per 32 x 128 weights; version 1 only |
| `NABI_DTYPE_F32` | 2 | 4 per value |
| `NABI_DTYPE_F16` | 3 | 2 per value |
| `NABI_DTYPE_BF16` | 4 | 2 per value |
| `NABI_DTYPE_Q4_0` | 5 | 18 per 32 values |
| `NABI_DTYPE_Q8_0` | 6 | 34 per 32 values |
| `NABI_DTYPE_P3125` | 7 | 1600 per 32 x 128 weights |
| `NABI_DTYPE_P3250` | 8 | 1664 per 32 x 128 weights |

All panels of a file have the `panel_bytes` of the header, so types 7 and 8 never occur together.

Tensors keep their Hugging Face names. A projection is named `<module>.nabi_panels` instead of `<module>.weight`:

| Name | Type | Rows x cols |
|---|---|---|
| `model.embed_tokens.weight` | Q4_0, Q8_0, F16, BF16 or F32 | `vocab` x `hidden` |
| `model.layers.N.input_layernorm.weight` | F32 | 1 x `hidden` |
| `model.layers.N.self_attn.q_norm.weight`, `k_norm` | F32; absent with `NABI_FILE_NO_QK_NORM` | 1 x `head_dim` |
| `model.layers.N.post_attention_layernorm.weight` | F32 | 1 x `hidden` |
| `model.layers.N.self_attn.q_proj.nabi_panels` | panels | `heads * head_dim` x `hidden` |
| `model.layers.N.self_attn.k_proj.nabi_panels`, `v_proj` | panels | `kv_heads * head_dim` x `hidden` |
| `model.layers.N.self_attn.o_proj.nabi_panels` | panels | `hidden` x `heads * head_dim` |
| `model.layers.N.mlp.gate_proj.nabi_panels`, `up_proj` | panels | `intermediate` x `hidden` |
| `model.layers.N.mlp.down_proj.nabi_panels` | panels | `hidden` x `intermediate` |
| `model.norm.weight` | F32 | 1 x `hidden` |
| `lm_head.weight` | as the embedding; absent if tied | `vocab` x `hidden` |

Find tensors by name. The order in the file is not part of the format.

**Q4_0 and Q8_0** are the ggml blocks: `[rows][cols / 32]`, each a binary16 scale followed by its codes. Q8_0 has 32 signed bytes.
Q4_0 has 16 bytes: the low nibble of byte `j` is value `j`, the high nibble is value `j + 16`, and a nibble `n` means `n - 8`.

## 4. 3-bit panels

A projection is an array of panels `[cols / 128][rows / 32]`: all panels that read the same 128 inputs are contiguous.
A panel holds 32 rows x 128 inputs:

| Offset | Type | Content |
|---:|---|---|
| 0 | u32[3][8][4][4] | codes, 1536 bytes |
| 1536 | binary16[S][32] | scales; S = 1 for 3.125 bits, S = 2 for 3.25 bits |

With S = 1 a row has one scale. With S = 2 the first applies to inputs 0-63 and the second to inputs 64-127. Scales are finite and
not negative. A weight is `scale * level`, with a level from {-7, -5, -3, -1, 1, 3, 5, 7}. The 3-bit code is `(level - 1) / 2` in
two's complement.

**Words of a row.** Each row has 12 words of 32 bits. Word `n` of row `r` is `code[n >> 2][r & 7][r >> 3][n & 3]`. Words `3c`,
`3c + 1` and `3c + 2` hold inputs `32c` to `32c + 31`.

**Bits of a word.** Byte `o` of these three words holds octet `o` of the 32 inputs. Input `b` of an octet is at position
`i = 4 * (b & 1) + (b >> 1)`:

- Positions 0-5 are in word `i / 2` of the three: in bits 7-5 if `i` is even, in bits 4-2 if it is odd.
- Positions 6 and 7 use bits 1-0 of the three words. Those six bits, first word on top and bit 1 before bit 0, are the code of
  position 6 followed by the code of position 7, each with its top bit first.

This decoder follows the text literally:

```python
def level(panel, row, col):
    """Level of one weight; panel is 1600 or 1664 bytes."""
    def byte(n):  # byte `octet` of word n of the row
        return panel[512 * (n >> 2) + 64 * (row & 7) + 16 * (row >> 3) + 4 * (n & 3) + octet]
    first, octet, b = 3 * (col // 32), col % 32 // 8, col % 8
    i = 4 * (b & 1) + (b >> 1)
    if i < 6:
        code = byte(first + i // 2) >> (2 if i & 1 else 5) & 7
    else:
        spare = (byte(first) & 3) << 4 | (byte(first + 1) & 3) << 2 | byte(first + 2) & 3
        code = spare >> (0 if i & 1 else 3) & 7
    return 2 * (code - 8 if code & 4 else code) + 1
```

## 5. Executing a projection

These rules are part of the format, because the weights were fitted for them. For `y = W x`, take each group of 128 inputs:

1. With `NABI_FILE_HADAMARD`, replace the group by `H x`, where `H` is the orthonormal Sylvester matrix of order 128 (entries +-1/sqrt(128)).
2. `ax = max(|x|) / 127`, and `q = x / ax` rounded to the nearest integer, ties to even, limited to [-127, 127]. If the group is all zero, `q` is zero.
   If a value is not finite, `q` is zero and `ax` is NaN, so that the error reaches the output.
3. For each row and each scale of the panel: `y[row] = fma(dot, scale * ax, y[row])`, where `dot` is the integer sum of `level * q`
   over the inputs of that scale, and the arithmetic is binary32. Start with `y = 0`; go through the groups in ascending order, and through the two halves of a 3.25-bit
   panel in ascending order.

Version 1 rounds activations to [-31, 31]. The file does not store the range: version 3 means [-127, 127].

The largest `|dot|` is 128 * 7 * 127 = 113,792. It is exact in binary32 and does not fit in 16 bits.

## 6. Checking a file

A reader must refuse a file that breaks any rule for the header, the table, sizes or bounds. `nabi_file_open()` checks these without
reading the tensors, and does not check the CRCs. To check every CRC, code and scale:

```bash
python3 tools/nabi_inspect.py --verify model.nabi
```

The CRCs do not cover the header or the padding, and they do not protect against tampering. Compare the SHA-256 of the file with the
one on the model card.

## 7. Not in the file

- **The tokenizer.** Put `tokenizer.json` of the base model next to the file.
- **The KV cache format, the context length and RoPE scaling beyond the model's own.** The engine chooses them. Above `max_positions`
  the CUDA engine stretches a file without `NABI_FILE_YARN` with YaRN (`include/nabi_rope.h`), with factor `max_seq / 32768` for a model that declares 40,960 positions.
- **How the weights were fitted.** See the model card.

## 8. Released files

| | Qwen3-14B-NABI-3.25bit | Qwen3-32B-NABI-3.25bit |
|---|---:|---:|
| `file_bytes` | 6,633,262,720 | 13,944,189,568 |
| `n_tensors` | 443 | 707 |
| `data_offset` | 56,960 | 90,752 |
| `flags` | 1 | 1 |
| Panels | 5,367,398,400 | 12,677,283,840 |
| Embedding, Q4_0 | 437,575,680 | 437,575,680 |
| Head, Q8_0 | 826,531,840 | 826,531,840 |
| Norms, F32 | 1,699,840 | 2,707,456 |
