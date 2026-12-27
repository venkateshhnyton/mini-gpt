# Roadmap

## Delivered (Phases 1–10)

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Technical audit of `mini_gpt.ipynb` (64-cell map, forward pass, 124M/163M parameter reconciliation, bugs) → [AUDIT.md](AUDIT.md) | ✅ Complete |
| 2 | Improved core GPT: configurable context/dims, SDPA/eager, AMP, grad accumulation/clipping, warmup + LR schedules, weight tying, gradient checkpointing, reproducibility, MPS/CUDA/CPU | ✅ Complete + exact baseline parity verified |
| 3 | Ten interactive workbench capabilities: Generation Studio, Tokenizer Explorer, Architecture Explorer, Attention Laboratory (real weights), Training Dashboard, Evaluation Lab | ✅ Complete |
| 4 | SQLite experiment tracking (experiments, runs, per-epoch metrics, checkpoints, generation history) | ✅ Complete |
| 5 | Optional local TF-IDF document retrieval, safe upload/search, checkpoint export/import/prune/download, inference API, inference benchmark — clearly separated from the from-scratch GPT | ✅ Complete |
| 6 | FastAPI + Pydantic backend, React + TypeScript + Tailwind + Recharts frontend built to `web/dist` and served by FastAPI | ✅ Complete |
| 7 | Premium dark UI with 10 functional sections and live controls (all verified in browser with zero console errors) | ✅ Complete |
| 8 | Apple Silicon M4 / 16 GB optimization: hardware detection, memory estimator, `micro` recommended preset, fp32 automatic AMP on MPS, best-checkpoint pruning, no automatic 124M training | ✅ Complete |
| 9 | Modular `src/minigpt/` + `api/` structure, structured logging, Pydantic validation, secure uploads, env vars, 21 unit/integration/API tests | ✅ Complete (`pytest -q`: 21 passed) |
| 10 | Professional documentation: architecture diagram, attention math, installation, hardware guide, API reference, benchmark methodology, honest limitations, roadmap, attribution, UI screenshots | ✅ Complete |

## Future work (not implemented)

- Larger, genuinely pretraining-grade corpora (TinyStories / FineWeb-Edu subsets) with streaming tokenization and multi-GB training runs on suitable hardware.
- RoPE / ALiBi positional schemes and GQA/MQA attention variants as selectable options alongside learned absolute positions.
- Deterministic MPS kernels or CPU reference mode for bit-exact reproducibility tests.
- Standard evaluation suites (held-out WikiText/PTB perplexity, tiny HellaSwag) with explicit, versioned dataset provenance.
- Multi-user authentication, job queues across processes, and tensorboard-style metric export.
- Neural retrieval / embeddings only if explicitly separated from the from-scratch model with clear provenance.
