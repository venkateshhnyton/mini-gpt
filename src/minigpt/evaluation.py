"""Model evaluation, reproducibility, baseline comparison, and inference benchmarking."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import GPTConfig
from .generation import GenerationParams, generate_from_text
from .hardware import amp_dtype_for, torch_device
from .model import GPTModel
from .training import evaluate_loss, perplexity

LIMITATIONS = [
    "The bundled corpus (the_verdict.txt) contains only 5,146 GPT-2 tokens, roughly 4,600 "
    "training tokens — far too little to pretrain a competitive language model.",
    "Metrics reported here are exact cross-entropy/perplexity on this tiny in-domain split; "
    "they are NOT standard LM benchmark scores (WikiText, PTB, HellaSwag, etc.).",
    "A 124M-parameter model trained for a few epochs on one short story will overfit and "
    "produce incoherent continuations; this is expected and is documented honestly.",
    "No external pretrained weights are loaded into the from-scratch Mini GPT model.",
]


def evaluate_model(
    model: GPTModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str | torch.device = "auto",
    amp_dtype: str | None = "auto",
    max_batches: int | None = None,
) -> dict[str, Any]:
    dev = torch_device(device if isinstance(device, str) else str(device))
    amp = amp_dtype_for(dev, amp_dtype)
    model.to(dev)
    train_loss = evaluate_loss(model, train_loader, dev, amp, max_batches)
    val_loss = evaluate_loss(model, val_loader, dev, amp, max_batches)
    return {
        "train_loss": round(train_loss, 5),
        "val_loss": round(val_loss, 5),
        "train_perplexity": perplexity(train_loss),
        "val_perplexity": perplexity(val_loss),
        "val_tokens": sum(y.numel() for _, y in val_loader),
        "train_tokens": sum(y.numel() for _, y in train_loader),
        "parameters": model.num_parameters(),
        "config": model.cfg.to_dict(),
        "device": dev.type,
        "amp_dtype": str(amp).split(".")[-1] if amp else "float32",
        "limitations": LIMITATIONS,
    }


def compare_models(
    baseline_model: GPTModel,
    improved_model: GPTModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    prompts: list[str] | None = None,
    device: str | torch.device = "auto",
    gen_params: GenerationParams | None = None,
) -> dict[str, Any]:
    """Evaluate two actual checkpoints on identical data and prompts."""
    prompts = prompts or ["Every effort moves you"]
    gp = gen_params or GenerationParams(max_new_tokens=40, temperature=0.8, top_k=40, top_p=0.9)
    baseline_eval = evaluate_model(baseline_model, train_loader, val_loader, device)
    improved_eval = evaluate_model(improved_model, train_loader, val_loader, device)
    generations = {}
    for name, m in (("baseline", baseline_model), ("improved", improved_model)):
        generations[name] = [
            {"prompt": p, **generate_from_text(m, p, gp, device=device).to_dict()}
            for p in prompts
        ]
    return {
        "baseline": baseline_eval,
        "improved": improved_eval,
        "val_loss_delta": round(improved_eval["val_loss"] - baseline_eval["val_loss"], 5),
        "generations": generations,
        "limitations": LIMITATIONS,
    }


@torch.no_grad()
def benchmark_inference(
    model: GPTModel,
    seq_len: int = 64,
    batch_size: int = 1,
    iterations: int = 10,
    warmup: int = 2,
    device: str | torch.device = "auto",
    amp_dtype: str | None = "auto",
) -> dict[str, Any]:
    """Measure real forward-pass latency and throughput on the current hardware."""
    dev = torch_device(device if isinstance(device, str) else str(device))
    amp = amp_dtype_for(dev, amp_dtype)
    model = model.to(dev).eval()
    seq_len = min(seq_len, model.cfg.context_length)
    x = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len), device=dev)
    t0 = time.perf_counter()
    with torch.autocast(device_type=dev.type, dtype=amp) if (
        amp is not None and dev.type != "cpu"
    ) else torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            _ = model(x)
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    total_ms = elapsed * 1000
    return {
        "device": dev.type,
        "amp_dtype": str(amp).split(".")[-1] if amp else "float32",
        "batch_size": batch_size,
        "seq_len": seq_len,
        "iterations": iterations,
        "total_seconds": round(time.perf_counter() - t0, 4),
        "mean_forward_ms": round(total_ms / iterations, 3),
        "tokens_per_second": round(batch_size * seq_len * iterations / max(elapsed, 1e-6), 1),
        "parameters": model.num_parameters(),
        "method": "Full forward pass with fixed random token IDs; includes AMP and device synchronization.",
    }
