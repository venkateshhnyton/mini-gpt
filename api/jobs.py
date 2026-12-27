"""Background training job manager (single worker to protect Apple Silicon unified memory)."""

from __future__ import annotations

import glob
import re
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import torch

from minigpt.config import GPTConfig
from minigpt.data import build_dataloaders, load_corpus
from minigpt.experiments import store
from minigpt.model import GPTModel
from minigpt.training import Trainer, TrainingConfig

_jobs: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="minigpt-train")


def create_job(
    model_config: GPTConfig,
    training_config: TrainingConfig,
    experiment_id: str | None = None,
    corpus_text: str | None = None,
    corpus_path: str | None = None,
) -> dict[str, Any]:
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    cancel_event = threading.Event()
    job = {
        "id": job_id,
        "experiment_id": experiment_id,
        "run_id": None,
        "status": "queued",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cancel_event": cancel_event,
        "events": [],
        "result": None,
        "error": None,
    }
    with _lock:
        _jobs[job_id] = job
    _executor.submit(
        _run_job, job, model_config, training_config, corpus_text, corpus_path
    )
    return public_job(job)


def public_job(job: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": job["id"],
        "experiment_id": job["experiment_id"],
        "run_id": job["run_id"],
        "status": job["status"],
        "created_at": job["created_at"],
        "events": job["events"][-30:],
        "result": job["result"],
        "error": job["error"],
    }


def get_job(job_id: str) -> dict[str, Any] | None:
    with _lock:
        job = _jobs.get(job_id)
    return public_job(job) if job else None


def list_jobs() -> list[dict[str, Any]]:
    with _lock:
        return [public_job(j) for j in reversed(list(_jobs.values()))]


def cancel_job(job_id: str) -> dict[str, Any] | None:
    with _lock:
        job = _jobs.get(job_id)
    if not job:
        return None
    job["cancel_event"].set()
    if job["status"] == "queued":
        job["status"] = "cancelled"
    return public_job(job)


def _run_job(
    job: dict[str, Any],
    model_config: GPTConfig,
    training_config: TrainingConfig,
    corpus_text: str | None,
    corpus_path: str | None,
) -> None:
    job["status"] = "running"
    run = None
    try:
        corpus = corpus_text if corpus_text is not None else load_corpus(corpus_path or "the_verdict.txt")
        data = build_dataloaders(
            corpus,
            max_length=model_config.context_length,
            stride=training_config.stride,
            batch_size=training_config.batch_size,
            train_ratio=training_config.train_ratio,
            split_by_tokens=training_config.split_by_tokens,
            seed=training_config.seed,
        )
        if job["experiment_id"]:
            run = store.start_run(
                job["experiment_id"], training_config.to_dict(), model_config.to_dict()
            )
            job["run_id"] = run["id"]
        model = GPTModel(model_config)

        def on_progress(event: dict[str, Any]) -> None:
            job["events"].append(event)
            if event.get("type") == "epoch" and run:
                store.add_metric(run["id"], event)

        trainer = Trainer(
            model, data["train_loader"], data["val_loader"], training_config,
            experiment_id=run["id"] if run else job["id"],
            progress_callback=on_progress,
            cancel_event=job["cancel_event"],
        )
        result = trainer.train()
        job["result"] = result.to_dict()
        # Register produced checkpoints (all epoch checkpoints in run directory)
        ckpt_files = sorted(glob.glob(
            f"{training_config.checkpoint_dir}/run_{run['id'] if run else job['id']}_epoch*.pt"
        ))
        for path in ckpt_files:
            m = re.search(r"epoch(\d+)", path)
            epoch = int(m.group(1)) if m else None
            meta = torch.load(path, map_location="cpu", weights_only=True).get("metadata", {})
            store.register_checkpoint(
                path,
                run_id=run["id"] if run else None,
                experiment_id=job["experiment_id"],
                epoch=epoch,
                train_loss=meta.get("train_loss"),
                val_loss=meta.get("val_loss"),
                is_best=(path == result.best_checkpoint),
                model_config=model_config.to_dict(),
            )
        status = "cancelled" if result.cancelled else "completed"
        if run:
            store.finish_run(run["id"], status, result.to_dict())
        job["status"] = status
    except Exception as exc:
        job["error"] = f"{type(exc).__name__}: {exc}"
        job["status"] = "failed"
        job["events"].append({"type": "error", "message": job["error"], "trace": traceback.format_exc()[-2000:]})
        if run:
            store.finish_run(run["id"], "failed", error=job["error"])
