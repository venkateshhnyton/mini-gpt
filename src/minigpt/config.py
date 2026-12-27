"""Model configuration, presets, and exact parameter accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

VOCAB_SIZE = 50257  # tiktoken "gpt2" BPE vocabulary


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = VOCAB_SIZE
    context_length: int = 256
    emb_dim: int = 768
    n_heads: int = 12
    n_layers: int = 12
    drop_rate: float = 0.1
    qkv_bias: bool = False
    norm_type: Literal["layernorm", "rmsnorm"] = "layernorm"
    tie_weights: bool = False
    attn_impl: Literal["eager", "sdpa"] = "eager"
    grad_checkpointing: bool = False
    ffn_multiplier: int = 4

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        if self.context_length < 1:
            raise ValueError("context_length must be >= 1")
        if self.emb_dim < 1 or self.emb_dim % self.n_heads != 0:
            raise ValueError("emb_dim must be positive and divisible by n_heads")
        if self.n_heads < 1 or self.n_layers < 1:
            raise ValueError("n_heads and n_layers must be >= 1")
        if not 0.0 <= self.drop_rate < 1.0:
            raise ValueError("drop_rate must be in [0, 1)")
        if self.ffn_multiplier < 1:
            raise ValueError("ffn_multiplier must be >= 1")

    @property
    def head_dim(self) -> int:
        return self.emb_dim // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GPTConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    @property
    def parameter_counts(self) -> dict[str, int]:
        """Exact trainable parameter count matching the PyTorch module layout."""
        e, v, c, n = self.emb_dim, self.vocab_size, self.context_length, self.n_layers
        ffn_dim = self.ffn_multiplier * e
        qkv_bias = e if self.qkv_bias else 0
        tok_emb = v * e
        pos_emb = c * e
        attn = 3 * (e * e + qkv_bias) + (e * e + e)  # q,k,v + outproj(with bias)
        ffn = (e * ffn_dim + ffn_dim) + (ffn_dim * e + e)
        norm_params = 2 * e if self.norm_type == "layernorm" else e
        norms = 2 * norm_params  # norm1, norm2
        block = attn + ffn + norms
        final_norm = norm_params
        out_head = e * v
        tied_total = tok_emb + pos_emb + n * block + final_norm
        return {
            "total": tied_total + out_head,
            "tied": tied_total,
            "token_embedding": tok_emb,
            "position_embedding": pos_emb,
            "blocks": n * block,
            "final_norm": final_norm,
            "output_head": out_head,
        }

    @property
    def num_parameters(self) -> int:
        counts = self.parameter_counts
        return counts["tied"] if self.tie_weights else counts["total"]


# Configuration used by the final training cell (cell 48) of mini_gpt.ipynb.
NOTEBOOK_TRAINING_CONFIG: dict[str, Any] = {
    "vocab_size": VOCAB_SIZE,
    "context_length": 256,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

# Configuration used by the parameter-count cells (cell 18) of mini_gpt.ipynb.
NOTEBOOK_INITIAL_CONFIG: dict[str, Any] = {**NOTEBOOK_TRAINING_CONFIG, "context_length": 1024}


def preset_config(name: str, **overrides: Any) -> GPTConfig:
    """Named, hardware-conscious model presets."""
    presets: dict[str, dict[str, Any]] = {
        "tiny": dict(
            context_length=64, emb_dim=128, n_heads=4, n_layers=2, drop_rate=0.0,
            norm_type="rmsnorm", tie_weights=True, attn_impl="sdpa",
        ),
        "micro": dict(
            context_length=128, emb_dim=256, n_heads=4, n_layers=4, drop_rate=0.1,
            norm_type="rmsnorm", tie_weights=True, attn_impl="sdpa",
        ),
        "small": dict(
            context_length=192, emb_dim=384, n_heads=6, n_layers=6, drop_rate=0.1,
            norm_type="rmsnorm", tie_weights=True, attn_impl="sdpa",
        ),
        "medium": dict(
            context_length=256, emb_dim=512, n_heads=8, n_layers=8, drop_rate=0.1,
            norm_type="rmsnorm", tie_weights=True, attn_impl="sdpa",
        ),
        "gpt2_small": dict(
            context_length=256, emb_dim=768, n_heads=12, n_layers=12, drop_rate=0.1,
            qkv_bias=False, norm_type="layernorm", tie_weights=False, attn_impl="sdpa",
        ),
        "gpt2_small_tied": dict(
            context_length=256, emb_dim=768, n_heads=12, n_layers=12, drop_rate=0.1,
            qkv_bias=False, norm_type="layernorm", tie_weights=True, attn_impl="sdpa",
        ),
    }
    if name not in presets:
        raise ValueError(f"Unknown preset '{name}'. Choose from: {', '.join(presets)}")
    base = {**NOTEBOOK_TRAINING_CONFIG, **presets[name], **overrides}
    return GPTConfig.from_dict(base)


PRESET_NAMES = ("tiny", "micro", "small", "medium", "gpt2_small", "gpt2_small_tied")


def config_summary(cfg: GPTConfig) -> dict[str, Any]:
    counts = cfg.parameter_counts
    return {
        **cfg.to_dict(),
        "head_dim": cfg.head_dim,
        "params_total": counts["total"],
        "params_tied": counts["tied"],
        "params_active": cfg.num_parameters,
    }
