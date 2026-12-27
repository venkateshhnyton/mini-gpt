# Mini GPT — LLM Engineering Platform

A from-scratch GPT-2-style Transformer in PyTorch, evolved into a full local LLM engineering workbench: real training, generation, tokenization, attention visualization, experiment tracking, evaluation, and a dark-mode web UI — designed to run comfortably on an Apple Silicon M4 with 16 GB unified memory.

> **Origin and attribution.** The original `mini_gpt.ipynb` notebook (64 cells, "Let's build GPT: from scratch, in code, spelled out" style) is **preserved untouched** in this repository. All new capabilities are additive: `src/minigpt/` contains a verbatim copy of the notebook model (`baseline.py`) for parity verification plus the improved `model.py`, a FastAPI backend (`api/`), and a React/TypeScript dashboard (`web/`). **No pretrained model weights are downloaded or substituted.** Every generated token, loss value, embedding point, and attention heatmap comes from the PyTorch model implemented here and trained on the bundled `the_verdict.txt` corpus (20,480 characters / 5,146 GPT-2 BPE tokens).

![Overview](docs/screenshots/overview.png)

## What works

| Area | Capability |
| --- | --- |
| **Core model** | GPT-2 decoder-only Transformer; configurable context/dims/layers/heads/dropout; Post-LN (exact baseline parity) or Pre-RMSNorm; optional QKV bias, weight tying, gradient checkpointing, SDPA/Flash or eager attention; dynamic causal masking; KV-cached incremental decoding. |
| **Training** | AdamW/SGD, AMP (fp16/bf16), gradient accumulation and clipping, warmup + cosine/linear/constant LR schedules, reproducible seeding, checkpoint best-model retention, cancellable single-worker background jobs on MPS / CUDA / CPU. |
| **Generation Studio** | Streaming SSE tokens, temperature/top-k/top-p/repetition-penalty, greedy or multinomial sampling, stop sequences, seed control, top-token probabilities, side-by-side variant comparison, SQLite generation history. |
| **Explainability** | GPT-2 BPE tokenizer explorer with byte offsets and vocab lookup; parameter-exact architecture explorer; real attention-weight heatmaps (layer/head selectable, causal mask, head mean) and token-embedding PCA scatter from the active checkpoint. |
| **Experiment tracking** | SQLite store (`artifacts/experiments.db`) for experiments, runs, per-epoch metrics, checkpoints (import/export/prune/download), and generation logs. |
| **Evaluation & benchmarks** | Exact cross-entropy/perplexity on the in-domain split, baseline comparison, sample generations, and wall-clock inference throughput — with explicit limitations. |
| **Optional retrieval** | Local TF-IDF lexical document search with safe text-upload validation. Clearly labeled as **non-neural** and completely separate from the from-scratch GPT. |
| **Web UI** | Vite + React + TypeScript + Tailwind + Recharts, 10 functional sections, bundled into `web/dist` and served by FastAPI. |

## License

[MIT](LICENSE) — free to use, modify, and distribute with attribution.

## Quick start

```bash
# 1. Python environment (Python 3.11+ recommended)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Build the frontend (requires Node 18+)
cd web && npm install && npm run build && cd ..

# 3. Launch the platform
uvicorn api.main:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000  ·  interactive API docs at /docs
```

Run the automated test suite:

```bash
PYTHONPATH=src pytest -q
```

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for environment variables and troubleshooting.

## Active model and honest results

> **Runtime artifacts in git:** `artifacts/` (checkpoints, SQLite database, settings) is gitignored because the genuine 110 MB trained checkpoint exceeds GitHub's 100 MB per-file limit. A fresh clone starts with a clearly labeled random-initialized model; use the Training Dashboard to train a checkpoint, or place a trained `trained_mini.pt` at `artifacts/checkpoints/` (or set `MINIGPT_DEFAULT_CHECKPOINT`) to reproduce the exact numbers below.

The default checkpoint in this workspace (`artifacts/checkpoints/trained_mini.pt`) was genuinely trained from random initialization on `the_verdict.txt` — **micro** preset (16,052,736 active parameters, context 128, emb_dim 256, 4 layers / 4 heads, RMSNorm, weight-tied, SDPA), 25 epochs, batch 8, AdamW lr 0.001, cosine schedule, stride 64, seed 42, on Apple Silicon MPS.

- **Best validation loss:** `6.32391` (cross-entropy on the held-out 10% split)
- **Validation perplexity:** `557.75`
- **Epoch 1 → 25:** val loss `9.49087 → 6.33657`; training loss `9.40792 → 5.11212`
- **Reproducibility note:** MPS SDPA is not bit-deterministic; an otherwise identical config produced best val loss `6.3239` and `6.4499` on two runs.

This is **not** a competitively trained language model: the corpus contains only ~4,600 training tokens. The platform is an engineering laboratory for inspecting and exercising every stage of a GPT implementation, not a claim of chat-quality generation. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Documentation

- [Technical audit & baseline cell map](docs/AUDIT.md)
- [System & model architecture](docs/ARCHITECTURE.md)
- [Attention math & KV caching](docs/ATTENTION_MATH.md)
- [Installation & configuration](docs/INSTALLATION.md)
- [Apple Silicon M4 / 16 GB guide](docs/HARDWARE.md)
- [REST API reference](docs/API.md)
- [Benchmark methodology & measured results](docs/BENCHMARKS.md)
- [Limitations, safety & attribution](docs/LIMITATIONS.md)
- [Roadmap](docs/ROADMAP.md)

## UI screenshots

| Overview | GPT Playground |
| --- | --- |
| ![Overview](docs/screenshots/overview.png) | ![Playground](docs/screenshots/playground.png) |

| Attention Laboratory | Training Dashboard | Experiment Manager |
| --- | --- | --- |
| ![Attention](docs/screenshots/attention-lab.png) | ![Training](docs/screenshots/training-dashboard.png) | ![Experiments](docs/screenshots/experiment-manager.png) |

## Repository layout

```text
mini_gpt.ipynb                  # preserved original notebook (untouched)
the_verdict.txt                 # bundled training corpus
src/minigpt/                    # importable core package
  baseline.py                   # verbatim notebook GPT model (parity reference)
  config.py, model.py           # configuration, presets, improved GPT
  training.py, generation.py    # training loop and KV-cached decoding
  tokenizer.py, data.py         # tiktoken BPE inspection and data loading
  attention.py, evaluation.py   # real attention extraction, evaluation, inference benchmark
  experiments.py, registry.py   # SQLite tracking and active-checkpoint registry
  hardware.py, rag.py           # MPS/CUDA/CPU detection, local TF-IDF retrieval
api/                            # FastAPI app, Pydantic schemas, job manager, 8 routers
web/                            # Vite + React + TypeScript + Tailwind UI
tests/                          # unit, core-integration, and API tests
artifacts/                      # SQLite DB, settings, trained checkpoint (runtime state)
docs/                           # engineering documentation and screenshots
```
