"""Real attention-weight extraction and causal-mask inspection from loaded models."""

from __future__ import annotations

from typing import Any

import torch

from .model import GPTModel
from .tokenizer import encode_text, get_tokenizer


def causal_mask_matrix(size: int) -> list[list[bool]]:
    """Return the exact allowed-attention matrix used by the model (True = attend)."""
    return [[j <= i for j in range(size)] for i in range(size)]


@torch.no_grad()
def extract_attention(
    model: GPTModel,
    text: str,
    layer: int | None = None,
    head: int | None = None,
    device: str | torch.device = "auto",
    max_tokens: int = 64,
) -> dict[str, Any]:
    """Run a real forward pass and return attention probabilities.

    Uses `return_attn=True`, which computes the explicit softmax(QKᵀ/sqrt(d)) rather than
    the fused SDPA kernel. Values are genuine model attention weights (not simulated).
    """
    from .hardware import torch_device

    tok = get_tokenizer()
    ids = encode_text(text, tok)[:max_tokens]
    if not ids:
        raise ValueError("Text produced no tokens")
    dev = torch_device(device if isinstance(device, str) else str(device))
    model = model.to(dev).eval()
    x = torch.tensor([ids], dtype=torch.long, device=dev)
    logits, info = model(x, return_attn=True)
    attentions = info["attentions"]  # list of [1, H, T, T]
    n_layers = len(attentions)
    n_heads = attentions[0].shape[1]
    layer = 0 if layer is None else min(max(0, layer), n_layers - 1)
    head = 0 if head is None else min(max(0, head), n_heads - 1)

    selected = attentions[layer][0, head].float().cpu()
    # Average across heads for a summary map.
    head_mean = attentions[layer][0].float().mean(dim=0).cpu()
    top_next = torch.topk(torch.softmax(logits[0, -1].float(), dim=-1), 8)
    return {
        "tokens": [
            {"id": tid, "piece": tok.decode([tid]), "index": i}
            for i, tid in enumerate(ids)
        ],
        "n_layers": n_layers,
        "n_heads": n_heads,
        "layer": layer,
        "head": head,
        "attention": selected.tolist(),
        "head_mean": head_mean.tolist(),
        "causal_mask": causal_mask_matrix(len(ids)),
        "next_token_top_k": [
            {"id": int(i), "piece": tok.decode([int(i)]), "prob": round(float(p), 5)}
            for i, p in zip(top_next.indices.tolist(), top_next.values.tolist())
        ],
        "source": "Explicit softmax(QKᵀ/sqrt(d_head)) from a real forward pass of the loaded checkpoint",
    }
