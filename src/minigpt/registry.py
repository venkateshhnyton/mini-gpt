"""In-process model registry with bounded checkpoint caching and baseline import/export."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

from .config import GPTConfig, preset_config
from .hardware import torch_device
from .model import GPTModel

DEFAULT_CHECKPOINT = Path("artifacts/checkpoints/trained_mini.pt")


class ModelRegistry:
    def __init__(self, max_cached: int = 2) -> None:
        self.max_cached = max_cached
        self._cache: OrderedDict[str, tuple[GPTModel, dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()
        self.active_path: str | None = None

    def load(
        self,
        path: str | Path | None = None,
        device: str | torch.device = "auto",
    ) -> tuple[GPTModel, dict[str, Any], dict[str, Any]]:
        """Return (model, metadata, info). Never silently substitutes a pretrained model."""
        dev = torch_device(device if isinstance(device, str) else str(device))
        p = Path(path) if path is not None else self._default_path()
        key = f"{p.resolve()}@{dev.type}"

        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                model, meta = self._cache[key]
                model.to(dev)
                self.active_path = str(p)
                return model, meta, self._info(model, str(p), meta, cached=True)

            if not p.is_file():
                cfg = preset_config("tiny")
                model = GPTModel(cfg).to(dev)
                meta = {
                    "trained": False,
                    "source": "freshly initialized (random weights)",
                    "note": "Train a run or load a checkpoint to obtain meaningful continuations.",
                }
                self.active_path = None
                return model, meta, self._info(model, "in-memory:random-init", meta, cached=False)

            model, meta = GPTModel.load_checkpoint(p, map_location=dev)
            model.to(dev)
            meta.setdefault("trained", True)
            meta.setdefault("source", str(p))
            self._cache[key] = (model, meta)
            while len(self._cache) > self.max_cached:
                self._cache.popitem(last=False)
            self.active_path = str(p)
            return model, meta, self._info(model, str(p), meta, cached=False)

    def _default_path(self) -> Path:
        env = os.getenv("MINIGPT_DEFAULT_CHECKPOINT")
        if env:
            return Path(env)
        if DEFAULT_CHECKPOINT.is_file():
            return DEFAULT_CHECKPOINT
        return Path("__uninitialized__")

    @staticmethod
    def _info(model: GPTModel, path: str, meta: dict[str, Any], cached: bool) -> dict[str, Any]:
        return {
            "path": path,
            "config": model.cfg.to_dict(),
            "parameters": model.num_parameters(),
            "metadata": meta,
            "cached": cached,
            "is_external_pretrained": False,
        }

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
        self.active_path = None


registry = ModelRegistry()
