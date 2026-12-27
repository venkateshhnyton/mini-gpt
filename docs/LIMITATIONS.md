# Limitations, safety & attribution

## Model honesty

- **Tiny corpus.** `the_verdict.txt` has 20,480 characters / 5,146 GPT-2 BPE tokens (~4,600 training tokens after the 90/10 split). A 16M-parameter model trained on this will overfit and produce weak, often incoherent continuations. This is expected and is stated in the UI and evaluation output.
- **No pretrained weights.** No external GPT checkpoint, Hugging Face model, or pretrained embedding model is downloaded or substituted. Every parameter in `artifacts/checkpoints/trained_mini.pt` was trained from random initialization using `src/minigpt/training.py`.
- **No standard benchmarks.** Reported cross-entropy and perplexity are exact on the in-domain held-out split only, not WikiText/PTB/HellaSwag/MMLU scores. `benchmark_inference` measures wall-clock forward passes on fixed random token IDs, not chat latency or quality.
- **MPS non-determinism.** MPS SDPA is not bit-deterministic: identical configs have produced best validation losses `6.3239` and `6.4499`. Seeding controls data order and sampling but not bitwise kernel outputs.
- **Not a production inference server.** The FastAPI backend runs a single background training worker and serves the built SPA; it has no authentication, rate limiting, multi-user isolation, or horizontal scaling.

## Optional retrieval (clearly separate)

The document upload / search feature in Settings & Retrieval is **local TF-IDF lexical retrieval** (`src/minigpt/rag.py`). It does not use the GPT model, does not generate embeddings from a neural network, and is not a semantic vector database. It is labeled as such in the API response (`"method": "TF-IDF lexical retrieval (local, no external model)"`) and in the UI so it can never be mistaken for a capability of the from-scratch GPT.

## Security & upload handling

- Uploads are restricted to `.txt`, `.md`, `.markdown`, `.csv`, max 1,000,000 bytes, UTF-8 text, with NUL/binary control bytes rejected.
- Filenames are sanitized with `Path(name).name` and further restricted (`sanitize_filename`) before storage.
- Checkpoints are loaded with `torch.load(..., weights_only=True)` to avoid arbitrary pickle execution. Checkpoint import validates the `minigpt-checkpoint-v1` format and state-dict compatibility.
- CORS is restricted to the local Vite dev origins (`http://localhost:5173`, `http://127.0.0.1:5173`).
- Configuration is read from environment variables (`.env.example`) and `artifacts/settings.json`; no secrets are required or stored.
- **Local use only:** do not expose the server to untrusted networks without adding authentication and reverse-proxy protections.

## Hardware / resource limits

- On 16 GB Apple Silicon, unified memory is shared with the OS. Full 124M-parameter training is possible only with careful batch/context/AMP/gradient-checkpointing settings and is **never started automatically**. `/api/estimate` provides a pre-flight estimate (not a profiler).
- Checkpoint pruning keeps only the best checkpoint per run; old epoch checkpoints under `artifacts/checkpoints/` are deleted to conserve disk.

## Attribution

- `mini_gpt.ipynb`, `readme.txt`, and `the_verdict.txt` are the preserved original teaching notebook, notes, and corpus that this project builds upon; they remain unmodified. The original notes cite Sebastian Raschka's *Build a Large Language Model (From Scratch)* and the *Attention Is All You Need* paper as references.
- `src/minigpt/baseline.py` is a verbatim copy of the notebook's GPT implementation used solely as the exact parity reference.
- `tiktoken` `"gpt2"` BPE vocabulary (50,257 tokens) is the standard OpenAI GPT-2 tokenizer encoding used by the original notebook; it is a tokenizer, not a pretrained model.
- PyTorch, FastAPI, Pydantic, React, Tailwind CSS, Recharts, and Lucide are third-party libraries used under their respective licenses.
