"""Model checkpoint management, loading, and import/export endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from fastapi import APIRouter, File, HTTPException, UploadFile

from api.deps import load_settings, resolve_model, save_settings
from minigpt.experiments import store
from minigpt.model import GPTModel
from minigpt.registry import registry

router = APIRouter()


@router.get("/active")
def active_model() -> dict[str, Any]:
    model, info = resolve_model()
    return info


@router.get("/checkpoints")
def list_checkpoints() -> dict[str, Any]:
    return {"checkpoints": store.list_checkpoints(), "active": registry.active_path}


@router.post("/load")
def load_checkpoint(payload: dict[str, Any]) -> dict[str, Any]:
    ckpt_id = payload.get("checkpoint_id")
    path = payload.get("checkpoint_path")
    model, info = resolve_model(ckpt_id, path)
    if payload.get("set_default", False):
        save_settings({"default_checkpoint": info["path"]})
    return info


@router.post("/import")
async def import_checkpoint(file: UploadFile = File(...)) -> dict[str, Any]:
    """Import either a Mini GPT checkpoint (.pt) or a raw baseline state_dict (.pt/.pth)."""
    name = Path(file.filename or "upload.pt").name
    if not name.endswith((".pt", ".pth")):
        raise HTTPException(400, "Checkpoint must have .pt or .pth extension")
    data = await file.read(400 * 1024 * 1024)
    dest = Path("artifacts/checkpoints") / f"imported_{Path(name).name}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    try:
        payload = torch.load(dest, map_location="cpu", weights_only=True)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"Invalid PyTorch checkpoint: {exc}") from exc

    if isinstance(payload, dict) and payload.get("format") == "minigpt-checkpoint-v1":
        model, meta = GPTModel.load_checkpoint(dest)
        info = registry._info(model, str(dest), meta, cached=False)
    elif isinstance(payload, dict) and "tok_emb.weight" in payload:
        # Raw baseline state dict: infer config from tensor shapes, defaulting to notebook dims.
        e = payload["tok_emb.weight"].shape[1]
        vocab = payload["tok_emb.weight"].shape[0]
        ctx = payload["pos_emb.weight"].shape[0]
        n_layers = sum(1 for k in payload if k.startswith("trf_blocks.") and k.endswith(".norm1.scale"))
        n_heads = 12 if e == 768 else max(1, e // 64)
        cfg = {
            "vocab_size": vocab, "context_length": ctx, "emb_dim": e,
            "n_heads": n_heads, "n_layers": n_layers, "drop_rate": 0.1,
            "qkv_bias": False, "norm_type": "layernorm", "tie_weights": False,
            "attn_impl": "sdpa",
        }
        model = GPTModel(cfg)
        try:
            model.load_state_dict_compatible(payload)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, f"Incompatible baseline state_dict: {exc}") from exc
        out = dest.with_suffix(".minigpt.pt")
        model.save_checkpoint(out, metadata={"imported_from_baseline": name})
        dest.unlink(missing_ok=True)
        meta = {"imported_from_baseline": name, "trained": False}
        info = registry._info(model, str(out), meta, cached=False)
    else:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "Unrecognized checkpoint format")

    ckpt = store.register_checkpoint(
        info["path"], is_best=False, model_config=info["config"],
    )
    return {**info, "checkpoint": ckpt}


@router.post("/checkpoints/prune")
def prune_checkpoints() -> dict[str, Any]:
    """Delete superseded epoch checkpoints to reclaim disk space."""
    return store.prune_checkpoints(keep_best_per_run=True)


@router.get("/checkpoints/{checkpoint_id}/download")
def download_checkpoint(checkpoint_id: str) -> Any:
    from fastapi.responses import FileResponse

    ckpt = store.get_checkpoint(checkpoint_id)
    if not ckpt or not Path(ckpt["path"]).is_file():
        raise HTTPException(404, "Checkpoint not found")
    return FileResponse(ckpt["path"], filename=Path(ckpt["path"]).name)
