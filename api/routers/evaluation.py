"""Evaluation laboratory: real loss/perplexity, baseline comparison, and benchmarks."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

import api.schemas as schemas
from api.deps import resolve_checkpoint_path, resolve_model
from minigpt.config import GPTConfig
from minigpt.data import build_dataloaders, load_corpus
from minigpt.evaluation import LIMITATIONS, benchmark_inference, compare_models, evaluate_model
from minigpt.generation import GenerationParams
from minigpt.model import GPTModel

router = APIRouter()


@router.post("/evaluate")
def evaluate(req: schemas.EvaluateRequest) -> dict[str, Any]:
    model, info = resolve_model(req.checkpoint_id)
    cfg = model.cfg
    data = build_dataloaders(load_corpus(), max_length=min(cfg.context_length, 128), batch_size=2)
    result: dict[str, Any] = {
        "active_model": info,
        "evaluation": evaluate_model(model, data["train_loader"], data["val_loader"]),
        "limitations": LIMITATIONS,
    }
    if req.benchmark:
        result["benchmark"] = benchmark_inference(
            model, seq_len=min(cfg.context_length, 64), iterations=req.benchmark_iterations
        )
    if req.compare_baseline:
        # Compare against a freshly initialized notebook-equivalent baseline (exact config),
        # or against another real checkpoint if provided.
        if req.baseline_checkpoint_id:
            base, base_info = resolve_model(req.baseline_checkpoint_id)
        else:
            base_cfg = GPTConfig.from_dict(cfg.to_dict())
            base = GPTModel(base_cfg)
            base_info = {"path": "in-memory:baseline-same-config-random-init"}
        gp = GenerationParams(max_new_tokens=req.max_new_tokens, temperature=0.8, top_k=40, top_p=0.9)
        comp = compare_models(
            base, model, data["train_loader"], data["val_loader"],
            prompts=req.prompts, gen_params=gp,
        )
        comp["baseline_model"] = base_info
        result["comparison"] = comp
    return result
