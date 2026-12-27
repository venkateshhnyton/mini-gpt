"""Training job control and analytics endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

import api.jobs as jobs
import api.schemas as schemas
from minigpt.config import config_summary
from minigpt.experiments import store
from minigpt.training import TrainingConfig

router = APIRouter()


def build_training_config(req: schemas.TrainingParams, checkpoint_dir: str | None = None) -> TrainingConfig:
    data = req.model_dump(exclude={"corpus_text", "corpus_path"})
    if checkpoint_dir:
        data["checkpoint_dir"] = checkpoint_dir
    return TrainingConfig(**data)


@router.post("/train")
def start_training(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = schemas.ConfigModel(**payload.get("model_config", {})).to_dataclass()
    tcfg = build_training_config(schemas.TrainingParams(**payload.get("training_config", {})))
    experiment_id = payload.get("experiment_id")
    if experiment_id and not store.get_experiment(experiment_id):
        raise HTTPException(404, "Experiment not found")
    job = jobs.create_job(
        cfg, tcfg, experiment_id,
        corpus_text=payload.get("corpus_text"),
        corpus_path=payload.get("corpus_path"),
    )
    return {"job": job, "model_config": config_summary(cfg), "training_config": tcfg.to_dict()}


@router.get("/train/jobs")
def list_jobs() -> dict[str, Any]:
    return {"jobs": jobs.list_jobs()}


@router.get("/train/status/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    job = jobs.get_job(job_id)
    if not job:
        raise HTTPException(404, "Training job not found")
    return job


@router.post("/train/cancel/{job_id}")
def cancel_job(job_id: str) -> dict[str, Any]:
    job = jobs.cancel_job(job_id)
    if not job:
        raise HTTPException(404, "Training job not found")
    return job


@router.get("/analytics/metrics")
def analytics() -> dict[str, Any]:
    runs = store.list_runs()
    metrics = store.get_all_metrics()
    return {
        "runs": runs,
        "metrics": metrics,
        "experiments": {e["id"]: e["name"] for e in store.list_experiments()},
    }
