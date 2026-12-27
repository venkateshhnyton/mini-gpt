"""Attention visualization laboratory endpoint (real model attention weights)."""

from __future__ import annotations

from fastapi import APIRouter

import api.schemas as schemas
from api.deps import resolve_model
from minigpt.attention import extract_attention

router = APIRouter()


@router.post("/attention")
def attention(req: schemas.AttentionRequest) -> dict:
    model, info = resolve_model(req.checkpoint_id, req.checkpoint_path)
    return {
        **extract_attention(
            model, req.text, layer=req.layer, head=req.head, max_tokens=req.max_tokens
        ),
        "model": info,
    }
