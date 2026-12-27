# Installation & configuration

## Requirements

- **Python 3.11+** (tested on 3.13)
- **Node.js 18+** and npm (only to build the frontend; no Node runtime is needed afterward)
- Apple Silicon (MPS), NVIDIA GPU (CUDA), or CPU

## 1. Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Key dependencies: `torch`, `tiktoken`, `numpy`, `fastapi`, `uvicorn[standard]`, `pydantic`, `python-multipart`, `pytest`, `httpx`. No external model weights, embedding services, or vector databases are required.

## 2. Build the web frontend

```bash
cd web
npm install
npm run build
cd ..
```

This produces `web/dist/` (static HTML/JS/CSS), which FastAPI mounts at `/` and `/assets`. For frontend development with hot reload, run `npm run dev` in `web/` (Vite proxies to the API; see `web/vite.config.ts`) and configure `VITE_API_BASE` if needed.

## 3. Start the server

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- App: http://127.0.0.1:8000
- Interactive OpenAPI docs (Swagger): http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health check: http://127.0.0.1:8000/api/health

`api/__init__.py` inserts `src/` into `sys.path`, so no `PYTHONPATH` is needed to launch the server.

## 4. Environment variables

Copy `.env.example` to `.env` and adjust as desired (the app works with defaults):

| Variable | Default | Effect |
| --- | --- | --- |
| `MINIGPT_DB_PATH` | `artifacts/experiments.db` | SQLite database path for experiments, runs, metrics, checkpoints, generations, and uploaded documents |
| `MINIGPT_DEFAULT_CHECKPOINT` | from `artifacts/settings.json` | Overrides the checkpoint loaded at startup and in the UI |
| `MINIGPT_DEVICE` | `auto` | Preferred compute device: `auto`, `mps`, `cuda`, `cpu` |

Runtime settings are also editable through `PUT /api/settings` and the Settings & Retrieval UI; they persist in `artifacts/settings.json`.

## 5. Run tests

```bash
PYTHONPATH=src pytest -q
```

The suite uses `tests/conftest.py` to point `MINIGPT_DB_PATH` at `artifacts/test_experiments.db`, keeping the real experiment database untouched. Tests cover exact baseline parity, parameter accounting, KV-cache equivalence, causal attention, tokenization offsets, generation determinism, training and checkpoint round-trip, LR schedules, hardware estimation, experiment CRUD/pruning, RAG upload validation/search, and all major FastAPI endpoints (including a real training job via `TestClient`).

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `ModuleNotFoundError: minigpt` when importing from a script | Add `src` to `PYTHONPATH` (`PYTHONPATH=src python script.py`); the FastAPI app does this automatically. |
| `No module named 'minigpt'` in `uvicorn` from another working directory | Run `uvicorn` from the repository root so `api/` and `artifacts/` resolve. |
| MPS errors on large models | Lower preset, batch size, or context length; set `amp_dtype="float16"` explicitly; see [HARDWARE.md](HARDWARE.md). |
| Stale UI after rebuilding | Hard-refresh the browser; `web/dist` is served directly from disk. |
| `RuntimeError` loading a checkpoint | Checkpoints use `format="minigpt-checkpoint-v1"` and `weights_only=True`; use `/api/model/import` for compatible state dicts, or `/api/model/checkpoints/prune` to remove stale rows. |
| Disk space low | Call `POST /api/model/checkpoints/prune` or use the Prune button in Experiment Manager; only the best checkpoint per run is kept. |

## Runtime artifacts & GitHub clone

`artifacts/` (checkpoints, `experiments.db`, `settings.json`) is gitignored. The genuinely trained `artifacts/checkpoints/trained_mini.pt` is ~110 MB, above GitHub's 100 MB per-file limit, so it is not committed. On a fresh clone the app starts with a clearly labeled random-initialized `tiny` model (no pretrained substitution). To get a trained model:

1. Train a `micro` run from the Training Dashboard or `POST /api/train`, or
2. Copy an existing `trained_mini.pt` into `artifacts/checkpoints/` (or set `MINIGPT_DEFAULT_CHECKPOINT` to its path).

`artifacts/` is created automatically on first launch.

## Cleanup of development artifacts

`artifacts/test_experiments.db` and `artifacts/run_default_epoch*.pt` are created by tests/smoke runs and can be deleted safely. Do **not** delete `artifacts/experiments.db`, `artifacts/settings.json`, or `artifacts/checkpoints/trained_mini.pt` if you want to keep the genuine trained default model and its metrics.
