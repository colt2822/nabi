"""Constants and shapes of the .nabi file format; see docs/NABI_V3_SPEC.md."""
import struct

ROWS, COLS, PANEL_BYTES, ALIGN = 32, 128, 1088, 64
MAGIC, VERSION, ENDIAN = b"NABIBIN1", 1, 0x01020304
HADAMARD, TIED_EMBED, NO_QK_NORM = 1, 2, 4
PANELS, F32, F16, BF16, Q4_0, Q8_0, P3125, P3250 = 1, 2, 3, 4, 5, 6, 7, 8
VERSION3, CODES3 = 3, 1536  # bytes of codes in a 3-bit panel; then 32 scales, or 32 per 64 inputs
PANEL3 = {P3125: 1600, P3250: 1664}  # bytes per panel
HEADER = struct.Struct("<8s4I2Q2IQ8I2d4II132x")
ENTRY = struct.Struct("<64s2I4Q24x")


def projections(d):
    """{name inside a layer: (rows, cols)}"""
    att, kv = d["heads"] * d["head_dim"], d["kv_heads"] * d["head_dim"]
    h, inter = d["hidden"], d["intermediate"]
    return {"self_attn.q_proj": (att, h), "self_attn.k_proj": (kv, h), "self_attn.v_proj": (kv, h),
            "self_attn.o_proj": (h, att), "mlp.gate_proj": (inter, h), "mlp.up_proj": (inter, h),
            "mlp.down_proj": (h, inter)}


def norms(d, qk_norm=True):
    """{name inside a layer: length}; Llama 3 and Mistral have no norms of queries and keys"""
    qk = {"self_attn.q_norm": d["head_dim"], "self_attn.k_norm": d["head_dim"]} if qk_norm else {}
    return {"input_layernorm": d["hidden"], **qk, "post_attention_layernorm": d["hidden"]}


def valid_v3_count(layers, count, qk_norm=True):
    # Four norms, or two, and seven projections per layer, plus up to three global tensors.
    least = (11 if qk_norm else 9) * layers
    return layers > 0 and least <= count <= least + 3


def align(n):
    return -(-n // ALIGN) * ALIGN
