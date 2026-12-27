"""Advanced autoregressive decoding: temperature, top-k, top-p, repetition penalty, KV cache, streaming."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import tiktoken
import torch
import torch.nn.functional as F

from .tokenizer import EOS_ID, decode_ids, encode_text, get_tokenizer


@dataclass
class GenerationParams:
    prompt: str = "Every effort moves you"
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    repetition_window: int = 64
    method: str = "multinomial"  # "greedy" | "multinomial"
    seed: int | None = None
    stop_sequences: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1 or self.max_new_tokens > 512:
            raise ValueError("max_new_tokens must be in [1, 512]")
        if self.temperature < 0 or self.temperature > 3.0:
            raise ValueError("temperature must be in [0, 3]")
        if self.top_k < 0 or self.top_k > 50257:
            raise ValueError("top_k must be in [0, 50257]")
        if not 0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.repetition_penalty < 1.0 or self.repetition_penalty > 3.0:
            raise ValueError("repetition_penalty must be in [1, 3]")
        if self.method not in ("greedy", "multinomial"):
            raise ValueError("method must be 'greedy' or 'multinomial'")
        self.stop_sequences = [s for s in self.stop_sequences if s]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationResult:
    prompt: str
    generated_text: str
    full_text: str
    prompt_ids: list[int]
    generated_ids: list[int]
    finish_reason: str
    elapsed_seconds: float
    tokens_per_second: float
    step_entropies: list[float] = field(default_factory=list)
    top_tokens: list[list[dict[str, Any]]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def apply_repetition_penalty(
    logits: torch.Tensor, generated_ids: list[int], penalty: float, window: int
) -> torch.Tensor:
    """CTRL-style penalty: divide positive logits, multiply negative logits for recent tokens."""
    if penalty <= 1.0 or not generated_ids:
        return logits
    recent = set(generated_ids[-window:])
    for tid in recent:
        val = logits[0, tid]
        logits[0, tid] = val / penalty if val > 0 else val * penalty
    return logits


def logits_to_probs(
    logits: torch.Tensor,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    generated_ids: list[int] | None = None,
    repetition_window: int = 64,
) -> torch.Tensor:
    """Return a normalized next-token probability distribution [vocab_size]."""
    row = logits[0, -1, :].float().clone()
    if generated_ids is not None:
        row = apply_repetition_penalty(row.unsqueeze(0), generated_ids,
                                       repetition_penalty, repetition_window)[0]
    if temperature <= 0:
        probs = torch.zeros_like(row)
        probs[torch.argmax(row)] = 1.0
        return probs
    row = row / temperature
    if top_k > 0:
        k = min(top_k, row.numel())
        cutoff = torch.topk(row, k).values[-1]
        row = row.masked_fill(row < cutoff, -torch.inf)
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(row, descending=True)
        probs_sorted = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs_sorted, dim=-1)
        remove = cum - probs_sorted > top_p
        remove[0] = False  # always keep the most likely token
        sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
        row = torch.full_like(row, -torch.inf)
        row[sorted_idx] = sorted_logits
    return F.softmax(row, dim=-1)


@torch.no_grad()
def generate(
    model,
    prompt_ids: list[int] | torch.Tensor,
    params: GenerationParams,
    tokenizer: tiktoken.Encoding | None = None,
    device: torch.device | str | None = None,
    stream_callback: Callable[[str, int], None] | None = None,
    collect_top_tokens: int = 0,
) -> GenerationResult:
    """Generate a continuation with KV-cached incremental decoding."""
    tok = tokenizer or get_tokenizer()
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval()

    if params.seed is not None:
        torch.manual_seed(params.seed)

    ids = [int(t) for t in prompt_ids] if isinstance(prompt_ids, (list, tuple)) else prompt_ids.tolist()
    max_ctx = model.cfg.context_length
    truncated_prompt = False
    if len(ids) > max_ctx:
        ids = ids[-max_ctx:]
        truncated_prompt = True
    if not ids:
        raise ValueError("Prompt must contain at least one token")

    start = time.perf_counter()
    input_t = torch.tensor([ids], dtype=torch.long, device=dev)
    logits, info = model(input_t, use_cache=True)
    past_kv = info["past_kv"]
    generated: list[int] = []
    entropies: list[float] = []
    top_tokens: list[list[dict[str, Any]]] = []
    finish_reason = "length"

    budget = min(params.max_new_tokens, max_ctx - len(ids))
    for step in range(budget):
        probs = logits_to_probs(
            logits, params.temperature, params.top_k, params.top_p,
            params.repetition_penalty, generated, params.repetition_window,
        )
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum().item()
        entropies.append(round(entropy, 4))
        if collect_top_tokens > 0:
            vals, idxs = torch.topk(probs, min(collect_top_tokens, probs.numel()))
            top_tokens.append([
                {"id": int(i), "piece": tok.decode([int(i)]), "prob": round(float(p), 5)}
                for i, p in zip(idxs.tolist(), vals.tolist())
            ])
        if params.method == "greedy" or params.temperature <= 0:
            next_id = int(torch.argmax(probs).item())
        else:
            next_id = int(torch.multinomial(probs, 1).item())
        if next_id == EOS_ID:
            finish_reason = "endoftext"
            break

        generated.append(next_id)
        if stream_callback is not None:
            stream_callback(tok.decode([next_id]), next_id)

        decoded_tail = tok.decode(generated[-8:])
        if any(stop and stop in decoded_tail for stop in params.stop_sequences):
            finish_reason = "stop_sequence"
            break
        if step + 1 < budget:
            next_t = torch.tensor([[next_id]], dtype=torch.long, device=dev)
            logits, info = model(next_t, past_kv=past_kv, use_cache=True)
            past_kv = info["past_kv"]

    if truncated_prompt and finish_reason == "length":
        finish_reason = "context_limit"
    elapsed = time.perf_counter() - start
    if was_training:
        model.train()

    full_ids = ids + generated
    generated_text = tok.decode(generated)
    full_text = tok.decode(full_ids)
    return GenerationResult(
        prompt=tok.decode(ids),
        generated_text=generated_text,
        full_text=full_text,
        prompt_ids=ids,
        generated_ids=generated,
        finish_reason=finish_reason,
        elapsed_seconds=round(elapsed, 4),
        tokens_per_second=round(len(generated) / max(elapsed, 1e-6), 2),
        step_entropies=entropies,
        top_tokens=top_tokens,
    )


def generate_from_text(
    model,
    prompt: str,
    params: GenerationParams | None = None,
    tokenizer: tiktoken.Encoding | None = None,
    device: torch.device | str | None = None,
    stream_callback: Callable[[str, int], None] | None = None,
    collect_top_tokens: int = 0,
) -> GenerationResult:
    p = params or GenerationParams()
    tok = tokenizer or get_tokenizer()
    return generate(
        model, encode_text(prompt, tok), p, tok, device, stream_callback, collect_top_tokens
    )
