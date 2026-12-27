"""Shared API helpers: checkpoint resolution and persisted settings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from minigpt.experiments import store
from minigpt.model import GPTModel
from minigpt.registry import registry

SETTINGS_FILE = Path("artifacts/settings.json")

DEFAULT_SETTINGS: dict[str, Any] = {
    "default_checkpoint": os.getenv("MINIGPT_DEFAULT_CHECKPOINT") or None,
    "default_device": os.getenv("MINIGPT_DEVICE", "auto"),
    "default_amp": "auto",
    "max_generation_tokens": 512,
    "show_hardware_warnings": True,
}


def load_settings() -> dict[str, Any]:
    if SETTINGS_FILE.is_file():
        try:
            return {**DEFAULT_SETTINGS, **json.loads(SETTINGS_FILE.read_text())}
        except Exception:
            return dict(DEFAULT_SETTINGS)
    return dict(DEFAULT_SETTINGS)


def save_settings(patch: dict[str, Any]) -> dict[str, Any]:
    current = load_settings()
    current.update({k: v for k, v in patch.items() if v is not None})
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(current, indent=2))
    return current


def resolve_checkpoint_path(
    checkpoint_id: str | None = None,
    checkpoint_path: str | None = None,
) -> str | None:
    if checkpoint_id:
        ckpt = store.get_checkpoint(checkpoint_id)
        if not ckpt:
            raise HTTPException(404, f"Checkpoint '{checkpoint_id}' not found")
        p = Path(ckpt["path"])
        if not p.is_file():
            raise HTTPException(404, f"Checkpoint file missing: {p}")
        return str(p)
    if checkpoint_path:
        p = Path(checkpoint_path)
        # Allow only checkpoints inside the artifacts directory to avoid arbitrary file reads.
        root = Path("artifacts").resolve()
        if not p.resolve().is_relative_to(root):
            raise HTTPException(400, "checkpoint_path must be inside artifacts/")
        if not p.is_file():
            raise HTTPException(404, f"Checkpoint file not found: {p}")
        return str(p)
    settings = load_settings()
    if settings.get("default_checkpoint"):
        return settings["default_checkpoint"]
    return None


def resolve_model(
    checkpoint_id: str | None = None,
    checkpoint_path: str | None = None,
) -> tuple[GPTModel, dict[str, Any]]:
    path = resolve_checkpoint_path(checkpoint_id, checkpoint_path)
    model, meta, info = registry.load(path)
    return model, info
