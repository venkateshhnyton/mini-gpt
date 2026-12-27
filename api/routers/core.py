"""System, hardware, tokenizer, architecture, and settings endpoints."""

from __future__ import annotations

import os
from typing import Any

import torch
from fastapi import APIRouter, HTTPException

import api.schemas as schemas
from api.deps import load_settings, save_settings
from minigpt.config import PRESET_NAMES, config_summary, preset_config
from minigpt.hardware import detect_hardware, estimate_training_memory_gb
from minigpt.model import GPTModel
from minigpt.tokenizer import inspect_tokens

router = APIRouter()


@router.get("/health")
def health() -> dict[str, Any]:
    hw = detect_hardware()
    return {
        "status": "ok",
        "app": "Mini GPT Engineering Platform",
        "pytorch": torch.__version__,
        "device": hw.device,
        "model_origin": "from-scratch PyTorch GPT-2 (no external pretrained weights)",
        "settings": load_settings(),
    }


@router.get("/hardware")
def hardware() -> dict[str, Any]:
    return detect_hardware().to_dict()


@router.get("/presets")
def presets() -> dict[str, Any]:
    return {
        name: {
            **config_summary(preset_config(name)),
            "memory_fp32_amp_gb": estimate_training_memory_gb(
                preset_config(name), batch_size=2, amp=True
            ),
        }
        for name in PRESET_NAMES
    }


@router.post("/estimate")
def estimate(req: schemas.EstimateRequest) -> dict[str, Any]:
    cfg = req.config.to_dataclass()
    return {
        "config": config_summary(cfg),
        "memory": estimate_training_memory_gb(cfg, req.batch_size, req.amp),
    }


@router.post("/tokenize")
def tokenize(req: schemas.TokenizeRequest) -> dict[str, Any]:
    return inspect_tokens(req.text)


@router.post("/architecture")
def architecture(req: schemas.ArchitectureRequest) -> dict[str, Any]:
    if req.checkpoint_id or req.checkpoint_path:
        from api.deps import resolve_model

        model, info = resolve_model(req.checkpoint_id, req.checkpoint_path)
        cfg = model.cfg
        source = info["path"]
    elif req.preset:
        cfg = preset_config(req.preset)
        model = GPTModel(cfg)
        source = f"preset:{req.preset}"
    elif req.config:
        cfg = req.config.to_dataclass()
        model = GPTModel(cfg)
        source = "custom config"
    else:
        raise HTTPException(400, "Provide checkpoint_id, preset, or config")
    summary = config_summary(cfg)
    return {
        "source": source,
        "summary": summary,
        "parameter_breakdown": cfg.parameter_counts,
        "forward_pass": [
            {"stage": "Token embedding", "shape": [1, cfg.context_length, cfg.emb_dim],
             "params": cfg.parameter_counts["token_embedding"]},
            {"stage": "Position embedding", "shape": [1, cfg.context_length, cfg.emb_dim],
             "params": cfg.parameter_counts["position_embedding"]},
            *[
                {"stage": f"Transformer block {i+1} (norm → MHA → residual → norm → FFN → residual)",
                 "shape": [1, cfg.context_length, cfg.emb_dim],
                 "params": cfg.parameter_counts["blocks"] // cfg.n_layers}
                for i in range(cfg.n_layers)
            ],
            {"stage": "Final normalization", "shape": [1, cfg.context_length, cfg.emb_dim],
             "params": cfg.parameter_counts["final_norm"]},
            {"stage": "Output head → logits", "shape": [1, cfg.context_length, cfg.vocab_size],
             "params": cfg.parameter_counts["output_head"]},
        ],
        "attention": {
            "heads": cfg.n_heads,
            "head_dim": cfg.head_dim,
            "causal_mask_shape": [cfg.context_length, cfg.context_length],
            "scale": cfg.head_dim ** 0.5,
            "implementation": cfg.attn_impl,
        },
        "trainable_parameters": model.num_parameters(),
        "weight_tied": cfg.tie_weights,
        "norm_type": cfg.norm_type,
    }


@router.get("/settings")
def get_settings() -> dict[str, Any]:
    return load_settings()


@router.put("/settings")
def update_settings(req: schemas.SettingsUpdate) -> dict[str, Any]:
    patch = req.model_dump(exclude_unset=True)
    if patch.get("default_checkpoint"):
        ckpt_path = patch["default_checkpoint"]
        if not os.path.isfile(ckpt_path):
            raise HTTPException(404, f"Checkpoint file not found: {ckpt_path}")
    return save_settings(patch)
