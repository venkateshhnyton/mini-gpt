"""Generation studio: standard, streaming (SSE), comparison, history, and embedding projection."""

from __future__ import annotations

import json
from typing import Any

import tiktoken
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

import api.schemas as schemas
from api.deps import resolve_model
from minigpt.experiments import store
from minigpt.generation import GenerationParams, generate_from_text
from minigpt.tokenizer import encode_text

router = APIRouter()


def _params(req: schemas.GenerationRequest) -> GenerationParams:
    return GenerationParams(
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        method=req.method,
        seed=req.seed,
        stop_sequences=req.stop_sequences,
    )


@router.post("/generate")
def generate(req: schemas.GenerationRequest) -> dict[str, Any]:
    model, info = resolve_model(req.checkpoint_id, req.checkpoint_path)
    ckpt = store.get_checkpoint_by_path(info["path"]) if info["path"] != "in-memory:random-init" else None
    result = generate_from_text(
        model, req.prompt, _params(req), collect_top_tokens=req.collect_top_tokens
    )
    record = store.add_generation(
        req.prompt, result.to_dict(), _params(req).to_dict(),
        checkpoint_id=ckpt["id"] if ckpt else None,
    )
    return {**result.to_dict(), "id": record["id"], "model": info}


@router.post("/generate/stream")
def generate_stream(req: schemas.GenerationRequest) -> StreamingResponse:
    model, info = resolve_model(req.checkpoint_id, req.checkpoint_path)
    ckpt = store.get_checkpoint_by_path(info["path"]) if info["path"] != "in-memory:random-init" else None
    params = _params(req)

    import queue
    import threading

    q: queue.Queue[dict[str, Any]] = queue.Queue()

    def worker() -> None:
        try:
            result = generate_from_text(
                model, req.prompt, params,
                stream_callback=lambda p, i: q.put({"type": "token", "piece": p, "id": i}),
                collect_top_tokens=req.collect_top_tokens,
            )
            record = store.add_generation(
                req.prompt, result.to_dict(), params.to_dict(),
                checkpoint_id=ckpt["id"] if ckpt else None,
            )
            q.put({"type": "done", "result": {**result.to_dict(), "id": record["id"]}, "model": info})
        except Exception as exc:
            q.put({"type": "error", "message": str(exc)})

    def event_stream():
        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = q.get()
            yield f"data: {json.dumps(item)}\n\n"
            if item["type"] in ("done", "error"):
                break

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.post("/generate/compare")
def compare_generations(req: schemas.CompareRequest) -> dict[str, Any]:
    outputs = []
    for variant in req.variants:
        model, info = resolve_model(variant.checkpoint_id, variant.checkpoint_path)
        result = generate_from_text(
            model, req.prompt, _params(variant), collect_top_tokens=variant.collect_top_tokens
        )
        store.add_generation(req.prompt, result.to_dict(), _params(variant).to_dict())
        outputs.append({
            "label": variant.method + (f" T={variant.temperature} k={variant.top_k} p={variant.top_p}"
                                      if variant.method == "multinomial" else ""),
            "params": _params(variant).to_dict(),
            "model_path": info["path"],
            **result.to_dict(),
        })
    return {"prompt": req.prompt, "variants": outputs}


@router.get("/generate/history")
def generation_history(limit: int = 30) -> dict[str, Any]:
    return {"history": store.list_generations(min(max(limit, 1), 100))}


@router.post("/embeddings")
def embedding_projection(payload: dict[str, Any]) -> dict[str, Any]:
    """Project real token-embedding rows of the active model to 2D via PCA (numpy)."""
    import numpy as np

    text = payload.get("text", "Every effort moves you")
    ckpt_id = payload.get("checkpoint_id")
    model, info = resolve_model(ckpt_id)
    ids = list(dict.fromkeys(encode_text(text)))
    if len(ids) < 2:
        raise HTTPException(400, "Provide at least 2 distinct tokens")
    emb = model.tok_emb.weight.detach().cpu().float()[ids].numpy()
    centered = emb - emb.mean(axis=0, keepdims=True)
    # Power iteration for top-2 principal components (no scikit-learn dependency).
    def component(mat: np.ndarray) -> np.ndarray:
        v = np.random.default_rng(0).normal(size=mat.shape[1])
        v /= np.linalg.norm(v)
        for _ in range(50):
            v = mat.T @ (mat @ v)
            norm = np.linalg.norm(v)
            if norm < 1e-12:
                break
            v /= norm
        return v
    pc1 = component(centered)
    residual = centered - np.outer(centered @ pc1, pc1)
    pc2 = component(residual)
    pc2 = pc2 - np.dot(pc2, pc1) * pc1
    pc2 /= max(np.linalg.norm(pc2), 1e-12)
    coords = np.stack([centered @ pc1, centered @ pc2], axis=1)
    scale = max(float(np.abs(coords).max()), 1e-6)
    norm = coords / scale
    tok = tiktoken.get_encoding("gpt2")
    return {
        "method": "PCA projection of real tok_emb.weight rows from the active Mini GPT model",
        "source": info["path"],
        "points": [
            {"id": tid, "token": tok.decode([tid]),
             "x": round(float(x), 4), "y": round(float(y), 4)}
            for tid, (x, y) in zip(ids, norm)
        ],
    }
