# Benchmark methodology & measured results

All numbers below are **measured locally on this machine** (Apple Silicon M4, 16 GB unified memory, PyTorch MPS backend) using the code in this repository. Nothing is estimated, extrapolated, or copied from external model cards.

## 1. Correctness / parity checks

Defined in `tests/test_core.py` and run with `PYTHONPATH=src pytest -q`:

| Measurement | Method | Result |
| --- | --- | --- |
| Parameter-count formula vs PyTorch modules | `sum(p.numel() for p in model.parameters())` across 4 configs incl. `micro` and GPT-2 baseline | **Exact match** (0 difference) |
| Baseline (`baseline.GPTModel`) vs improved eager | Identical seeded weights, same `[2, 32]` random token batch, max abs logit diff | **0.0** |
| Baseline vs improved SDPA | Same inputs | **2.6e-6** |
| KV-cached incremental decode vs full forward | `micro`-like config, 5-token prefill + 7-step cached decode | **5.96e-7** |
| Causal attention upper triangle | Explicit softmax attention from real forward pass | **0.0** |
| Attention row sums | Sum over keys per query | **1.0 ± 1e-4** |
| GPT-2 124M reconciliation | `NOTEBOOK_TRAINING_CONFIG` at ctx 256 / 1024, tied / untied | **162,419,712 / 163,009,536 / 123,822,336 / 124,412,160** |

## 2. In-domain language-modeling evaluation

**Corpus:** `the_verdict.txt` — 20,480 characters, 5,146 GPT-2 BPE tokens. Deterministic 90/10 split (by sequence, default `train_ratio=0.9`), sliding-window blocks of length `context_length` with stride 64. Validation loss is exact mean cross-entropy over the held-out split, **not** a standard LM benchmark (no WikiText/PTB/HellaSwag).

**Default trained checkpoint** (`artifacts/checkpoints/trained_mini.pt`, experiment `exp_0fa52d339b8a`, run `run_53b7f45c039c`):

- Config: `micro` — `context_length=128`, `emb_dim=256`, `n_layers=4`, `n_heads=4`, `drop_rate=0.1`, `rmsnorm`, `tie_weights=True`, `attn_impl="sdpa"`, 16,052,736 active parameters.
- Training: AdamW, lr `0.001`, weight decay `0.1`, batch `8`, cosine schedule with 5 warmup steps, `min_lr_ratio=0.1`, max grad norm `1.0`, `stride=64`, `epochs=25`, `seed=42`, MPS with `amp_dtype="auto"` (which at the time resolved to fp16 autocast).
- **Best validation loss: `6.32391`**, corresponding to **validation perplexity `557.752`** (epoch 24).
- Epoch 1: train `9.40792`, val `9.49087` → Epoch 25: train `5.11212`, val `6.33657`.
- Wall-clock: 25 epochs completed in ~31 s total (per-epoch durations ~1.27–1.75 s).

When `POST /api/evaluate` re-evaluates this checkpoint today with automatic MPS AMP (now fp32), it reports validation loss **`6.34798`** — a genuine ~0.024 difference from the fp16 training-time validation value. Both numbers are real; the difference comes from evaluating under fp32 instead of the fp16 autocast used during that run.

## 3. MPS AMP comparison (identical tiny-model setup)

To choose the automatic AMP policy on MPS, two identical training runs (same seed, config, data, optimizer) were compared with fp32 vs explicit fp16 autocast:

| AMP on MPS | Best val loss | Runtime |
| --- | ---: | ---: |
| **fp32** | **6.5895** | **5.34 s** |
| fp16 | 6.6053 | 5.87 s |

fp32 was both more accurate and faster on this small model, so `amp_dtype_for(mps, "auto")` returns `None` (fp32). fp16 remains available as explicit opt-in for larger models where memory dominates.

## 4. Inference throughput

`benchmark_inference` in `src/minigpt/evaluation.py` runs a fixed number of full forward passes with fixed random token IDs on the active checkpoint and synchronizes the device before/after timing:

| Model | Device | AMP | `seq_len` | Iterations | Mean forward | Throughput |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `micro` (16.05M) | MPS | fp32 | 64 | 5 | **5.469 ms** | **11,703 tokens/s** |

This is raw forward-pass throughput, not end-to-end token generation latency (which includes per-step Python overhead and KV-cache updates) and not a comparison against any external model.

## 5. Run-to-run variability

MPS SDPA kernels are not bit-deterministic. Two runs with identical `micro` config, seed 42, data order, and hyperparameters produced best validation losses **`6.3239`** and **`6.4499`** (~0.126 spread). Treat small loss differences (< ~0.15 on this setup) as noise rather than improvement.

## 6. What is *not* benchmarked

- No standard academic LM benchmarks (WikiText-103, PTB, HellaSwag, MMLU, etc.) — the bundled corpus is far too small.
- No comparison with OpenAI GPT-2 or other pretrained checkpoints; no pretrained weights are loaded.
- No distributed training, multi-GPU scaling, or quantized inference.
- `/api/documents/search` is local TF-IDF lexical retrieval and is not benchmarked as a neural embedding or RAG quality metric.
