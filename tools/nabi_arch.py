"""Dense decoder profiles and .nabi v3 planning. No model weights required."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

if __package__:
    from . import nabi_format as fmt
else:
    import nabi_format as fmt

QK_NORMS = {"self_attn.q_norm", "self_attn.k_norm"}
FAMILIES = {"qwen3", "llama", "mistral", "ministral", "ministral3"}
DIMS = dict(n_layers="num_hidden_layers", hidden="hidden_size", intermediate="intermediate_size",
            heads="num_attention_heads", kv_heads="num_key_value_heads", head_dim="head_dim",
            vocab="vocab_size", max_positions="max_position_embeddings")


def positive(key, value, *, integer=True):
    if integer:
        valid = type(value) is int and 0 < value < 2**32
    else:
        valid = type(value) in (int, float) and 0 < value < float("inf")
    if not valid:
        raise ValueError(f"invalid {key}: {value!r}")
    return value


@dataclass(frozen=True)
class LlamaScaling:
    factor: float
    original_max_position_embeddings: int = 8192
    low_freq_factor: float = 1.0
    high_freq_factor: float = 4.0
    rope_type: str = "llama3"

    def __post_init__(self):
        positive("original_max_position_embeddings", self.original_max_position_embeddings)
        for k in ("factor", "low_freq_factor", "high_freq_factor"):
            positive(k, getattr(self, k), integer=False)
        if self.rope_type != "llama3" or self.factor < 1 or self.high_freq_factor <= self.low_freq_factor:
            raise ValueError("invalid llama3 rope_scaling")


@dataclass(frozen=True)
class YarnScaling:
    """YaRN as in Ministral 3. llama_4_scaling_beta > 0 also scales the queries by position."""
    factor: float
    original_max_position_embeddings: int
    beta_fast: float
    beta_slow: float
    mscale: float
    mscale_all_dim: float
    llama_4_scaling_beta: float
    rope_type: str = "yarn"

    def __post_init__(self):
        positive("original_max_position_embeddings", self.original_max_position_embeddings)
        for k in ("factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim"):
            positive(k, getattr(self, k), integer=False)
        if self.llama_4_scaling_beta != 0:
            positive("llama_4_scaling_beta", self.llama_4_scaling_beta, integer=False)
        if self.rope_type != "yarn" or self.factor < 1 or self.beta_fast <= self.beta_slow:
            raise ValueError("invalid yarn rope_scaling")


SCALINGS = {"llama": LlamaScaling, "ministral3": YarnScaling}


@dataclass(frozen=True)
class Architecture:
    family: str
    n_layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    max_positions: int
    rms_eps: float
    rope_theta: float
    tied: bool = False
    rope_scaling: LlamaScaling | YarnScaling | None = None
    sliding_window: int | None = None
    layer_types: tuple[str, ...] | None = None

    @property
    def qk_norm(self):
        return self.family == "qwen3"

    @property
    def yarn(self):
        """The YaRN fields of the header, or None."""
        if not isinstance(self.rope_scaling, YarnScaling):
            return None
        return {k: getattr(self.rope_scaling, k) for k in fmt.YARN_FIELDS}

    @property
    def unsupported(self):
        """What the engines would compute differently, because the header cannot say it."""
        out = []
        if self.rope_scaling and not self.yarn:
            out.append(f"{self.rope_scaling.rope_type} rope_scaling")
        if self.sliding_window and self.sliding_window < self.max_positions and (
                self.layer_types is None or "sliding_attention" in self.layer_types):
            out.append(f"sliding window of {self.sliding_window}")
        return tuple(out)

    def header(self):
        """Only fields with a representation in the existing binary header."""
        flags = ((fmt.TIED_EMBED if self.tied else 0) | (0 if self.qk_norm else fmt.NO_QK_NORM)
                 | (fmt.YARN_FLAG if self.yarn else 0))
        return dict(version=fmt.VERSION3, flags=flags,
                    rms_eps=self.rms_eps, rope_theta=self.rope_theta,
                    **{key: getattr(self, key) for key in DIMS}, **({"yarn": self.yarn} if self.yarn else {}))

    def metadata(self):
        return dict(header=self.header(), family=self.family, qk_norm=self.qk_norm,
                    rope_scaling=asdict(self.rope_scaling) if self.rope_scaling else None,
                    sliding_window=self.sliding_window, layer_types=self.layer_types,
                    unsupported=self.unsupported)

    def __post_init__(self):
        if self.family not in FAMILIES or type(self.tied) is not bool:
            raise ValueError("invalid family or tie_word_embeddings")
        for key, hf in DIMS.items():
            positive(hf, getattr(self, key))
        for key in ("rms_eps", "rope_theta"):
            positive(key, getattr(self, key), integer=False)
        if self.heads % self.kv_heads or self.head_dim % 2:
            raise ValueError("KV heads must divide attention heads and head_dim must be even")
        if max(self.hidden, self.intermediate, self.heads * self.head_dim) > 1 << 24:
            raise ValueError("projection dimension exceeds .nabi limit")
        for name, (rows, cols) in fmt.projections(self.header()).items():
            if rows % fmt.ROWS or cols % fmt.COLS:
                raise ValueError(f"{name} shape {rows}x{cols} does not fit .nabi panels")
        if self.rope_scaling is not None:
            if type(self.rope_scaling) is not SCALINGS.get(self.family):
                raise ValueError("unsupported rope_scaling")
            if self.rope_scaling.original_max_position_embeddings >= self.max_positions:
                raise ValueError("original context must be shorter than scaled context")
        if self.sliding_window is not None:
            positive("sliding_window", self.sliding_window)
        if self.layer_types is not None:
            allowed = ("full_attention", "sliding_attention") if self.sliding_window else ("full_attention",)
            if len(self.layer_types) != self.n_layers or any(t not in allowed for t in self.layer_types):
                raise ValueError("layer_types must match layers and sliding_window")


def _profiles():
    profiles = {}
    for size, layers, hidden, ff, heads, tied in [
        ("0.6", 28, 1024, 3072, 16, True), ("1.7", 28, 2048, 6144, 16, True),
        ("4", 36, 2560, 9728, 32, True), ("8", 36, 4096, 12288, 32, False),
        ("14", 40, 5120, 17408, 40, False), ("32", 64, 5120, 25600, 64, False),
    ]:
        profiles[f"qwen3-{size}b"] = Architecture("qwen3", layers, hidden, ff, heads, 8, 128,
                                                  151936, 40960, 1e-6, 1_000_000, tied)
    for version, size, layers, hidden, ff, heads, kv in [
        ("3.2", 1, 16, 2048, 8192, 32, 8), ("3.2", 3, 28, 3072, 8192, 24, 8),
        ("3", 8, 32, 4096, 14336, 32, 8), ("3", 70, 80, 8192, 28672, 64, 8),
        ("3.1", 8, 32, 4096, 14336, 32, 8), ("3.1", 70, 80, 8192, 28672, 64, 8),
    ]:
        scaling = None if version == "3" else LlamaScaling(32 if version == "3.2" else 8)
        profiles[f"llama-{version}-{size}b"] = Architecture(
            "llama", layers, hidden, ff, heads, kv, hidden // heads, 128256,
            131072 if scaling else 8192, 1e-5, 500_000, version == "3.2", scaling)
    profiles["mistral-7b"] = Architecture("mistral", 32, 4096, 14336, 32, 8, 128, 32000,
                                           32768, 1e-5, 1_000_000, sliding_window=4096)
    profiles["ministral-8b"] = Architecture(
        "ministral", 36, 4096, 12288, 32, 8, 128, 131072, 131072, 1e-5, 1_000_000,
        sliding_window=32768, layer_types=("full_attention", *("sliding_attention",) * 3) * 9)
    profiles["mistral-24b"] = Architecture("mistral", 40, 5120, 32768, 32, 8, 128, 131072,
                                            32768, 1e-5, 1_000_000)
    profiles["devstral-small-2-24b"] = Architecture(  # its text model
        "ministral3", 40, 5120, 32768, 32, 8, 128, 131072, 393216, 1e-5, 1e8,
        rope_scaling=YarnScaling(48.0, 8192, 32.0, 1.0, 1.0, 1.0, 0.1))
    return profiles


PROFILES = _profiles()


def from_hf_config(config):
    """Parse a dense HF text config. Explicit head dimensions can differ from hidden / heads."""
    if not isinstance(config, dict):
        raise ValueError("expected a config object")
    family = config.get("model_type")
    if family == "mistral3":  # a vision-language wrapper, of which a .nabi file holds the text model
        text = config.get("text_config")
        if not isinstance(text, dict) or text.get("model_type") not in ("mistral", "ministral3"):
            raise ValueError("unsupported text_config")
        return from_hf_config(dict(dict(tie_word_embeddings=config.get("tie_word_embeddings", False)), **text))
    if family is None:
        classes = config.get("architectures")
        if isinstance(classes, list) and classes and isinstance(classes[0], str):
            family = classes[0].removesuffix("ForCausalLM").lower()
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError(f"unsupported model_type: {family!r}")
    if config.get("hidden_act", "silu") != "silu" or any(
        config.get(k) for k in ("attention_bias", "mlp_bias", "num_local_experts", "num_experts")
    ):
        raise ValueError("expected dense bias-free SiLU projections")
    for key in ("qk_norm", "use_qk_norm", "qk_layernorm"):
        if key in config and config[key] is not (family == "qwen3"):
            raise ValueError(f"{key} is inconsistent with {family}")
    dims = {key: config.get(hf) for key, hf in DIMS.items()}
    heads = positive("num_attention_heads", dims["heads"])
    hidden = positive("hidden_size", dims["hidden"])
    if dims["kv_heads"] is None:
        dims["kv_heads"] = heads
    if dims["head_dim"] is None:
        # Some configs omit head_dim even when the projection width differs.
        for profile in PROFILES.values():
            if profile.family == family and all(dims[k] == getattr(profile, k)
                                                for k in ("n_layers", "hidden", "heads", "intermediate")):
                dims["head_dim"] = profile.head_dim
                break
    if dims["head_dim"] is None:
        if hidden % heads:
            raise ValueError("cannot infer head_dim")
        dims["head_dim"] = hidden // heads

    rope = config.get("rope_parameters") or {}
    if not isinstance(rope, dict):
        raise ValueError("invalid rope_parameters")
    scaling = config.get("rope_scaling")
    if rope.get("rope_type", "default") != "default":
        scaling = rope
    if scaling is not None:
        cls = SCALINGS.get(family, LlamaScaling)
        fields = cls.__dataclass_fields__
        if not isinstance(scaling, dict) or scaling.get("rope_type", scaling.get("type")) != fields["rope_type"].default:
            raise ValueError("unsupported rope_scaling")
        scaling = cls(**{k: scaling.get(k) for k in fields if k != "rope_type"})
    window = config.get("sliding_window")
    enabled = config.get("use_sliding_window", window is not None)
    if type(enabled) is not bool or (enabled and window is None):
        raise ValueError("invalid use_sliding_window")
    layers = config.get("layer_types")
    if layers is not None and not isinstance(layers, list):
        raise ValueError("expected layer_types array")
    return Architecture(family, **dims, tied=config.get("tie_word_embeddings", False),
                        rms_eps=config.get("rms_norm_eps", 1e-6 if family == "qwen3" else 1e-5),
                        rope_theta=rope.get("rope_theta", config.get("rope_theta", 500_000 if family == "llama" else 1_000_000)),
                        rope_scaling=scaling, sliding_window=window if enabled else None,
                        layer_types=None if layers is None else tuple(layers))


def load_arch(source):
    path = Path(source)
    if path.is_dir():
        path /= "config.json"
    if path.is_file():
        return from_hf_config(json.loads(path.read_text(encoding="utf-8")))
    key = re.sub(r"^llama3", "llama-3", str(source).lower())
    if key not in PROFILES:
        raise ValueError(f"unknown profile or missing config: {source}")
    return PROFILES[key]


def map_tensor_name(name, arch):
    """Return a v3 TOC name, skipping a redundant tied output table."""
    if name in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        return None if arch.tied and name == "lm_head.weight" else name
    match = re.fullmatch(r"model\.layers\.(0|[1-9][0-9]*)\.(.+)\.weight", name)
    if match and int(match[1]) < arch.n_layers:
        part = match[2]
        if part in fmt.projections(arch.header()):
            return name.removesuffix(".weight") + ".nabi_panels"
        if part in fmt.norms(arch.header(), arch.qk_norm):
            return name
    raise ValueError(f"unexpected {arch.family} tensor: {name}")


def matching_profiles(header):
    """Shape candidates only. The binary format says whether there are QK norms and YaRN, not which family it is."""
    return [name for name, arch in PROFILES.items()
            if not header.get("num_experts")  # every profile is dense
            and arch.yarn == header.get("yarn")
            and all(header[k] == getattr(arch, k) for k in DIMS if k != "max_positions")
            and arch.qk_norm == (not header["flags"] & fmt.NO_QK_NORM)]


def memory_budget(arch, context=4096, kv_bytes=2, panel_bytes=fmt.PANEL3[fmt.P3125], batch=1):
    """Resident payload estimate with FP16 tables, FP32 norms and a rolling KV cache."""
    if panel_bytes not in fmt.PANEL3.values():
        raise ValueError("invalid v3 panel size")
    h = arch.header()
    matrices = sum(r * c for r, c in fmt.projections(h).values()) * arch.n_layers
    tables = arch.vocab * arch.hidden * (1 if arch.tied else 2)
    norms = arch.hidden + arch.n_layers * sum(fmt.norms(h, arch.qk_norm).values())
    weights = matrices // (fmt.ROWS * fmt.COLS) * panel_bytes + 2 * tables + 4 * norms
    sliding = arch.layer_types.count("sliding_attention") if arch.layer_types else arch.n_layers
    return dict(parameters=matrices + tables + norms,
                **resident_budget(h, weights, context, kv_bytes, batch, panel_bytes,
                                  arch.sliding_window, sliding))


def resident_budget(header, weights, context, kv_bytes, batch, panel_bytes, window=None, sliding=0):
    """Combine a measured or planned payload with the selected cache policy."""
    for key, value in (("context", context), ("kv_bytes", kv_bytes), ("batch", batch)):
        positive(key, value)
    if header["max_positions"] and context > header["max_positions"]:
        raise ValueError("context exceeds max_positions")
    layers = header["n_layers"]
    per_layer = 2 * header["kv_heads"] * header["head_dim"] * kv_bytes
    retained = min(context, window or context)
    cache = batch * per_layer * ((layers - sliding) * context + sliding * retained)
    return dict(weight_bytes=weights, panel_bytes=panel_bytes, context=context, batch=batch,
                kv_element_bytes=kv_bytes, kv_bytes_per_token=per_layer * layers,
                kv_cache_bytes=cache, vram_bytes=weights + cache)
