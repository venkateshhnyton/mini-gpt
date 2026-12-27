"""Reproducible, hardware-aware training loop with AMP, accumulation, clipping, and LR scheduling."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import GPTConfig
from .hardware import amp_dtype_for, detect_hardware, torch_device
from .model import GPTModel

CHECKPOINT_DIR = Path("artifacts/checkpoints")


@dataclass
class TrainingConfig:
    learning_rate: float = 0.0004
    batch_size: int = 2
    epochs: int = 10
    weight_decay: float = 0.1
    optimizer: str = "adamw"
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    warmup_steps: int = 5
    scheduler: str = "cosine"  # cosine | linear | constant
    min_lr_ratio: float = 0.1
    amp_dtype: str = "auto"  # auto | float16 | bfloat16 | none
    device: str = "auto"
    seed: int = 42
    train_ratio: float = 0.9
    split_by_tokens: bool = False
    stride: int | None = None
    eval_every: int = 1
    save_every_epochs: int = 0
    checkpoint_dir: str = str(CHECKPOINT_DIR)

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.batch_size < 1 or self.epochs < 1 or self.grad_accum_steps < 1:
            raise ValueError("batch_size, epochs, grad_accum_steps must be >= 1")
        if self.optimizer not in ("adamw", "sgd"):
            raise ValueError("optimizer must be 'adamw' or 'sgd'")
        if self.scheduler not in ("cosine", "linear", "constant"):
            raise ValueError("scheduler must be 'cosine', 'linear', or 'constant'")
        if self.amp_dtype not in ("auto", "float16", "bfloat16", "none"):
            raise ValueError("Unsupported amp_dtype")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EpochMetrics:
    epoch: int
    step: int
    train_loss: float
    val_loss: float
    train_perplexity: float | None
    val_perplexity: float | None
    learning_rate: float
    tokens_seen: int
    duration_seconds: float
    checkpoint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingResult:
    history: list[EpochMetrics] = field(default_factory=list)
    best_val_loss: float = float("inf")
    best_checkpoint: str | None = None
    last_checkpoint: str | None = None
    total_seconds: float = 0.0
    total_tokens: int = 0
    cancelled: bool = False
    device: str = "cpu"
    amp_dtype: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "history": [h.to_dict() for h in self.history],
        }


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_multiplier(step: int, total_steps: int, warmup_steps: int,
                  scheduler: str, min_lr_ratio: float) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if scheduler == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    if scheduler == "linear":
        return min_lr_ratio + (1 - min_lr_ratio) * (1 - progress)
    return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def perplexity(loss: float) -> float | None:
    if not math.isfinite(loss) or loss > 20:
        return None
    return round(math.exp(loss), 3)


@torch.no_grad()
def evaluate_loss(
    model: GPTModel,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_batches: int | None = None,
) -> float:
    """Token-weighted cross-entropy loss over the evaluation loader."""
    if len(loader) == 0:
        return float("nan")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    n_batches = len(loader) if max_batches is None else min(max_batches, len(loader))
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype) if (
            amp_dtype is not None and device.type != "cpu"
        ) else torch.no_grad():
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
        n_tokens = y.numel()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    if was_training:
        model.train()
    return total_loss / max(1, total_tokens)


class Trainer:
    def __init__(
        self,
        model: GPTModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        experiment_id: str | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: Any = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.experiment_id = experiment_id
        self.progress_callback = progress_callback
        self.cancel_event = cancel_event
        self.device = torch_device(config.device)
        self.model.to(self.device)
        self.amp_dtype = amp_dtype_for(self.device, config.amp_dtype)
        self.ckpt_dir = Path(config.checkpoint_dir)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        if self.config.optimizer == "sgd":
            return torch.optim.SGD(params, lr=self.config.learning_rate, momentum=0.9)
        return torch.optim.AdamW(
            params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay
        )

    def _autocast(self):
        if self.amp_dtype is not None and self.device.type in ("mps", "cuda"):
            return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)
        return torch.autocast(device_type="cpu", enabled=False)

    def train(self) -> TrainingResult:
        cfg = self.config
        set_seed(cfg.seed)
        result = TrainingResult(
            device=self.device.type,
            amp_dtype=(str(self.amp_dtype).split(".")[-1] if self.amp_dtype else "float32"),
        )
        optimizer = self._build_optimizer()
        use_scaler = self.device.type == "cuda" and self.amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        total_steps = len(self.train_loader) * cfg.epochs
        global_step = 0
        tokens_seen = 0
        start = time.perf_counter()

        for epoch in range(1, cfg.epochs + 1):
            epoch_start = time.perf_counter()
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            n_batches = len(self.train_loader)
            for b_idx, (x, y) in enumerate(self.train_loader):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    result.cancelled = True
                    break
                x, y = x.to(self.device), y.to(self.device)
                with self._autocast():
                    logits = self.model(x)
                    loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
                scaled = loss / cfg.grad_accum_steps
                if use_scaler:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                tokens_seen += int(y.numel())
                is_step = (b_idx + 1) % cfg.grad_accum_steps == 0 or (b_idx + 1) == n_batches
                if is_step:
                    mult = lr_multiplier(
                        global_step, total_steps, cfg.warmup_steps,
                        cfg.scheduler, cfg.min_lr_ratio,
                    )
                    lr = cfg.learning_rate * mult
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), cfg.max_grad_norm
                    )
                    if use_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
            if result.cancelled:
                break

            if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
                train_loss = evaluate_loss(self.model, self.train_loader, self.device, self.amp_dtype)
                val_loss = evaluate_loss(self.model, self.val_loader, self.device, self.amp_dtype)
                ckpt_path: str | None = None
                should_save = (
                    (cfg.save_every_epochs > 0 and epoch % cfg.save_every_epochs == 0)
                    or epoch == cfg.epochs
                    or val_loss < result.best_val_loss
                )
                if should_save:
                    tag = f"epoch{epoch:03d}"
                    ckpt_path = str(self.ckpt_dir / f"run_{self.experiment_id or 'default'}_{tag}.pt")
                    self.model.save_checkpoint(ckpt_path, metadata={
                        "epoch": epoch, "step": global_step,
                        "train_loss": train_loss, "val_loss": val_loss,
                        "training_config": cfg.to_dict(),
                    })
                    result.last_checkpoint = ckpt_path
                    if val_loss < result.best_val_loss:
                        result.best_val_loss = val_loss
                        result.best_checkpoint = ckpt_path
                point = EpochMetrics(
                    epoch=epoch,
                    step=global_step,
                    train_loss=round(train_loss, 5),
                    val_loss=round(val_loss, 5),
                    train_perplexity=perplexity(train_loss),
                    val_perplexity=perplexity(val_loss),
                    learning_rate=round(optimizer.param_groups[0]["lr"], 9),
                    tokens_seen=tokens_seen,
                    duration_seconds=round(time.perf_counter() - epoch_start, 3),
                    checkpoint=ckpt_path,
                )
                result.history.append(point)
                if self.progress_callback:
                    self.progress_callback({"type": "epoch", **point.to_dict()})
            if self.progress_callback:
                last = result.history[-1] if result.history else None
                self.progress_callback({
                    "type": "progress", "epoch": epoch, "epochs": cfg.epochs,
                    "train_loss": last.train_loss if last else None,
                    "val_loss": last.val_loss if last else None,
                    "elapsed_seconds": round(time.perf_counter() - start, 2),
                })

        result.total_seconds = round(time.perf_counter() - start, 3)
        result.total_tokens = tokens_seen
        if self.progress_callback:
            self.progress_callback({"type": "done", **result.to_dict()})
        return result
