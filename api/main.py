"""FastAPI application for the Mini GPT LLM Engineering Platform."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.routers import (
    attention, core, documents, evaluation, experiments, generation, model, training,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("minigpt.api")

WEB_DIST = Path("web/dist")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Mini GPT API")
    yield
    logger.info("Shutting down Mini GPT API")


app = FastAPI(
    title="Mini GPT — LLM Engineering Platform",
    version="0.1.0",
    description=(
        "From-scratch GPT-2 experimentation platform: training, evaluation, attention "
        "visualization, tokenization inspection, and experiment tracking on Apple Silicon."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(core.router, prefix="/api")
app.include_router(model.router, prefix="/api/model")
app.include_router(generation.router, prefix="/api")
app.include_router(attention.router, prefix="/api")
app.include_router(training.router, prefix="/api")
app.include_router(experiments.router, prefix="/api")
app.include_router(evaluation.router, prefix="/api")
app.include_router(documents.router, prefix="/api")


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


if WEB_DIST.is_dir():
    assets = WEB_DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        candidate = WEB_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(WEB_DIST / "index.html")
