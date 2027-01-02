"""Constants and shapes of the .nabi file format; see docs/NABI_V3_SPEC.md and docs/NABI_V4_SPEC.md."""
import struct

ROWS, COLS, PANEL_BYTES, ALIGN = 32, 128, 1088, 64
MAGIC, VERSION, ENDIAN = b"NABIBIN1", 1, 0x01020304
HADAMARD, TIED_EMBED, NO_QK_NORM, YARN_FLAG = 1, 2, 4, 8
PANELS, F32, F16, BF16, Q4_0, Q8_0, P3125, P3250 = 1, 2, 3, 4, 5, 6, 7, 8
VERSION3, CODES3 = 3, 1536  # bytes of codes in a 3-bit panel; then 32 scales, or 32 per 64 inputs
PANEL3 = {P3125: 1600, P3250: 1664}  # bytes per panel
VERSION_MOE = 4
MOE_FIELDS = ("num_experts", "num_experts_per_tok", "moe_intermediate")
MOE_HEADER, MOE_AT = struct.Struct("<3I"), 124  # start of the reserved bytes in v3
# With YARN_FLAG, in place of the fields of v4: these rope_parameters of the model's config. See include/nabi_rope.h.
YARN, YARN_AT = struct.Struct("<I6d"), 124
YARN_FIELDS = ("original_max_position_embeddings", "factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim",
               "llama_4_scaling_beta")
HEADER = struct.Struct("<8s4I2Q2IQ8I2d4II132x")
ENTRY = struct.Struct("<64s2I4Q24x")


def projections(d):
    """{name inside a layer: (rows, cols)}. With experts, their matrices are stacked: see include/nabi_block.h."""
    att, kv = d["heads"] * d["head_dim"], d["kv_heads"] * d["head_dim"]
    h, inter = d["hidden"], d["intermediate"]
    attention = {"self_attn.q_proj": (att, h), "self_attn.k_proj": (kv, h), "self_attn.v_proj": (kv, h),
                 "self_attn.o_proj": (h, att)}
    if d.get("num_experts"):
        n, inter = d["num_experts"], d["moe_intermediate"]
        return {**attention, "mlp.experts.gate_up_proj": (n * 2 * inter, h), "mlp.experts.down_proj": (n * h, inter)}
    return {**attention, "mlp.gate_proj": (inter, h), "mlp.up_proj": (inter, h),
            "mlp.down_proj": (h, inter)}


def routers(d):
    """{name inside a layer: (rows, cols)} of the BF16 matrices."""
    return {"mlp.gate": (d["num_experts"], d["hidden"])} if d.get("num_experts") else {}


def norms(d, qk_norm=True):
    """{name inside a layer: length}; Llama 3 and Mistral have no norms of queries and keys"""
    qk = {"self_attn.q_norm": d["head_dim"], "self_attn.k_norm": d["head_dim"]} if qk_norm else {}
    return {"input_layernorm": d["hidden"], **qk, "post_attention_layernorm": d["hidden"]}


def valid_v3_count(layers, count, qk_norm=True):
    # Four norms, or two, and seven projections (six and a router in v4) per layer, plus up to three global tensors.
    least = (11 if qk_norm else 9) * layers
    return layers > 0 and least <= count <= least + 3


def yarn_problem(y):
    """Why nabi_file_open() would refuse these parameters, or None."""
    if any(type(v) not in (int, float) or not 0 <= v < 2.0 ** 127 for v in y.values()):
        return f"bad YaRN parameters {y}"
    original = y["original_max_position_embeddings"]
    if type(original) is not int or not 0 < original < 2 ** 32 or y["factor"] < 1 or not 0 < y["beta_slow"] < y["beta_fast"]:
        return f"bad YaRN parameters {y}"
    return None


def align(n):
    return -(-n // ALIGN) * ALIGN
