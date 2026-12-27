"""Improved GPT-2-style decoder-only Transformer.

Compatible with the preserved notebook baseline (`baseline.GPTModel`) when configured with
`norm_style="post", tie_weights=False, attn_impl="eager", ffn_multiplier=4`. Improvements:
dynamic causal masking, working attention dropout, SDPA/Flash attention where supported,
Pre-LN option, weight tying, KV-cached incremental decoding, gradient checkpointing,
and real attention-weight extraction for visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .config import GPTConfig

__all__ = [
    "GPTModel", "MultiHeadAttention", "TransformerBlock", "FeedForward",
    "LayerNorm", "RMSNorm", "build_norm",
]


class LayerNorm(nn.Module):
    """Same parameterization as the notebook: scale/shift with unbiased variance."""

    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True)
        return self.scale * (x - mean) / torch.sqrt(variance + self.eps) + self.shift


class RMSNorm(nn.Module):
    """Root-mean-square normalization (Llama-style), one scale parameter per dimension."""

    def __init__(self, emb_dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ms = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(ms + self.eps) * self.weight


def build_norm(norm_type: str, emb_dim: int) -> nn.Module:
    if norm_type == "layernorm":
        return LayerNorm(emb_dim)
    if norm_type == "rmsnorm":
        return RMSNorm(emb_dim)
    raise ValueError(f"Unknown norm_type '{norm_type}'")


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = cfg.ffn_multiplier * cfg.emb_dim
        self.layers = nn.Sequential(
            nn.Linear(cfg.emb_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, cfg.emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


@dataclass
class AttentionResult:
    output: torch.Tensor
    present: tuple[torch.Tensor, torch.Tensor]
    weights: torch.Tensor | None = None


class MultiHeadAttention(nn.Module):
    """Vectorized causal multi-head attention with optional SDPA, KV cache, and weight capture."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
        attn_impl: Literal["eager", "sdpa"] = "eager",
    ) -> None:
        super().__init__()
        if d_out % num_heads != 0:
            raise ValueError("d_out must be divisible by num_heads")
        self.d_in = d_in
        self.d_out = d_out
        self.context_length = context_length
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.dropout_p = dropout
        self.attn_impl = attn_impl

        self.query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.outproj = nn.Linear(d_out, d_out)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def _causal_mask(self, q_len: int, k_len: int, past_len: int, device: torch.device) -> torch.Tensor:
        """True where a query position is *allowed* to attend to a key position."""
        q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
        k_pos = torch.arange(k_len, device=device).unsqueeze(0)
        return k_pos <= q_pos

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        return_attn: bool = False,
    ) -> torch.Tensor | AttentionResult:
        b, q_len, _ = x.shape
        q = self._split_heads(self.query(x))
        k = self._split_heads(self.key(x))
        v = self._split_heads(self.value(x))

        past_len = 0 if past_kv is None else past_kv[0].shape[2]
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        k_len = k.shape[2]
        present = (k, v)

        scale = self.head_dim ** 0.5
        attn_weights: torch.Tensor | None = None
        use_sdpa = self.attn_impl == "sdpa" and not return_attn and hasattr(F, "scaled_dot_product_attention")

        if use_sdpa:
            if past_len == 0 and q_len == k_len:
                # Fast path: fused causal kernel (Flash Attention on CUDA, efficient kernel on MPS).
                try:
                    context = F.scaled_dot_product_attention(
                        q, k, v,
                        dropout_p=self.dropout_p if self.training else 0.0,
                        is_causal=True,
                    )
                except RuntimeError:
                    # Some MPS/CPU builds reject fused is_causal; fall back to explicit mask.
                    mask = self._causal_mask(q_len, k_len, past_len, x.device)[None, None, :, :]
                    context = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=mask,
                        dropout_p=self.dropout_p if self.training else 0.0,
                    )
            else:
                mask = self._causal_mask(q_len, k_len, past_len, x.device)[None, None, :, :]
                context = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask,
                    dropout_p=self.dropout_p if self.training else 0.0,
                )
        else:
            scores = (q @ k.transpose(2, 3)) / scale
            mask = self._causal_mask(q_len, k_len, past_len, x.device)
            scores = scores.masked_fill(~mask[None, None, :, :], -torch.inf)
            attn_weights = F.softmax(scores, dim=-1)
            if self.training and self.dropout_p > 0:
                attn_weights = F.dropout(attn_weights, p=self.dropout_p, training=True)
            context = attn_weights @ v

        context = context.transpose(1, 2).contiguous().view(b, q_len, self.d_out)
        output = self.outproj(context)
        if use_cache or return_attn:
            return AttentionResult(output=output, present=present, weights=attn_weights)
        return output


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg.emb_dim,
            d_out=cfg.emb_dim,
            context_length=cfg.context_length,
            dropout=cfg.drop_rate,
            num_heads=cfg.n_heads,
            qkv_bias=cfg.qkv_bias,
            attn_impl=cfg.attn_impl,
        )
        self.ff = FeedForward(cfg)
        self.norm1 = build_norm(cfg.norm_type, cfg.emb_dim)
        self.norm2 = build_norm(cfg.norm_type, cfg.emb_dim)
        self.dropout = nn.Dropout(cfg.drop_rate)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None, torch.Tensor | None]:
        # Pre-LN residual structure (identical to the notebook baseline when norm_type="layernorm").
        res = self.att(
            self.norm1(x), past_kv=past_kv, use_cache=use_cache, return_attn=return_attn
        )
        present = res.present if isinstance(res, AttentionResult) else None
        weights = res.weights if isinstance(res, AttentionResult) else None
        out = res.output if isinstance(res, AttentionResult) else res
        x = x + self.dropout(out)

        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, present, weights


class GPTModel(nn.Module):
    """Configurable GPT-2 decoder with KV cache, attention extraction, and checkpoint I/O."""

    def __init__(self, cfg: GPTConfig | dict[str, Any]):
        super().__init__()
        self.cfg = GPTConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
        cfg = self.cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.emb_dim)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.emb_dim)
        self.dropout = nn.Dropout(cfg.drop_rate)
        self.trf_blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = build_norm(cfg.norm_type, cfg.emb_dim)
        self.out_head = nn.Linear(cfg.emb_dim, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.out_head.weight = self.tok_emb.weight
        if cfg.norm_type == "rmsnorm":
            # RMSNorm does not center or rescale to unit variance like LayerNorm;
            # small embedding init keeps initial logits at a sane magnitude (CE ~ ln(vocab)).
            nn.init.normal_(self.tok_emb.weight, std=0.02)
            nn.init.normal_(self.pos_emb.weight, std=0.02)

    @property
    def context_size(self) -> int:
        return self.cfg.context_length

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        in_idx: torch.Tensor,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        return_attn: bool = False,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        _, seq_len = in_idx.shape
        if seq_len > self.cfg.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.cfg.context_length}"
            )
        past_len = 0 if past_kv is None else past_kv[0][0].shape[2]
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + seq_len, device=in_idx.device)
        if position_ids.max().item() >= self.cfg.context_length:
            raise ValueError("Position exceeds configured context_length")

        x = self.tok_emb(in_idx) + self.pos_emb(position_ids)
        x = self.dropout(x)

        present_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        attentions: list[torch.Tensor] = []
        use_checkpointing = (
            self.cfg.grad_checkpointing and self.training and not use_cache and not return_attn
        )
        for i, block in enumerate(self.trf_blocks):
            layer_past = past_kv[i] if past_kv is not None else None
            if use_checkpointing:
                x, _, _ = grad_checkpoint(
                    block, x, layer_past, use_cache, return_attn, use_reentrant=False
                )
            else:
                x, present, weights = block(
                    x, past_kv=layer_past, use_cache=use_cache, return_attn=return_attn
                )
                if use_cache and present is not None:
                    present_kv.append(present)
                if return_attn and weights is not None:
                    attentions.append(weights)

        x = self.final_norm(x)
        logits = self.out_head(x)
        if use_cache or return_attn:
            info: dict[str, Any] = {}
            if use_cache:
                info["past_kv"] = present_kv
            if return_attn:
                info["attentions"] = attentions  # list[n_layers] of [B, H, Q, K]
            return logits, info
        return logits

    def load_state_dict_compatible(self, state_dict: dict[str, Any], strict: bool = True) -> None:
        """Load a baseline notebook state dict (which contains persistent `.att.mask` buffers)."""
        cleaned = {k: v for k, v in state_dict.items() if not k.endswith(".att.mask")}
        self.load_state_dict(cleaned, strict=strict)

    def save_checkpoint(
        self, path: str | Path, metadata: dict[str, Any] | None = None
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "minigpt-checkpoint-v1",
            "config": self.cfg.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
            "metadata": metadata or {},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(
        cls, path: str | Path, map_location: str | torch.device = "cpu"
    ) -> tuple["GPTModel", dict[str, Any]]:
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if payload.get("format") != "minigpt-checkpoint-v1":
            raise ValueError("Unrecognized checkpoint format")
        cfg = GPTConfig.from_dict(payload["config"])
        model = cls(cfg)
        model.load_state_dict(payload["state_dict"], strict=True)
        return model, payload.get("metadata", {})
