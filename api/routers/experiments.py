"""Experiment CRUD and experiment-scoped training runs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

import api.jobs as jobs
import api.schemas as schemas
from api.routers.training import build_training_config
from minigpt.experiments import store

router = APIRouter()


@router.get("/experiments")
def list_experiments() -> dict[str, Any]:
    return {"experiments": store.list_experiments(), "runs": store.list_runs()}


@router.post("/experiments")
def create_experiment(req: schemas.ExperimentCreate) -> dict[str, Any]:
    exp = store.create_experiment(
        name=req.name,
        model_config=req.gpt_config.to_dataclass().to_dict(),
        training_config=req.training_params.model_dump(),
        description=req.description,
        tags=req.tags,
        corpus=req.corpus,
    )
    job = None
    if req.start_training:
        job = jobs.create_job(
            req.gpt_config.to_dataclass(),
            build_training_config(req.training_params),
            experiment_id=exp["id"],
            corpus_text=req.training_params.corpus_text,
            corpus_path=req.training_params.corpus_path,
        )
    return {"experiment": exp, "job": job}


@router.get("/experiments/{exp_id}")
def get_experiment(exp_id: str) -> dict[str, Any]:
    exp = store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(404, "Experiment not found")
    return {
        "experiment": exp,
        "runs": store.list_runs(exp_id),
        "checkpoints": store.list_checkpoints(exp_id),
    }


@router.patch("/experiments/{exp_id}")
def update_experiment(exp_id: str, req: schemas.ExperimentUpdate) -> dict[str, Any]:
    if not store.get_experiment(exp_id):
        raise HTTPException(404, "Experiment not found")
    patch = req.model_dump(exclude_unset=True)
    if "tags" in patch:
        patch["tags"] = patch["tags"] or []
    return {"experiment": store.update_experiment(exp_id, **patch)}


@router.delete("/experiments/{exp_id}")
def delete_experiment(exp_id: str) -> dict[str, Any]:
    if not store.delete_experiment(exp_id):
        raise HTTPException(404, "Experiment not found")
    return {"deleted": exp_id}


@router.post("/experiments/{exp_id}/runs")
def start_run(exp_id: str, req: schemas.RunCreate) -> dict[str, Any]:
    exp = store.get_experiment(exp_id)
    if not exp:
        raise HTTPException(404, "Experiment not found")
    from minigpt.config import GPTConfig

    tcfg = build_training_config(req.training_params or schemas.TrainingParams(**exp["training_config"]))
    mcfg = (req.gpt_config.to_dataclass() if req.gpt_config
            else GPTConfig.from_dict(exp["model_config"]))
    job = jobs.create_job(mcfg, tcfg, experiment_id=exp_id)
    return {"job": job}
