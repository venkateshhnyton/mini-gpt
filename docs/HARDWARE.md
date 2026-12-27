# Hardware guide — Apple Silicon M4 / 16 GB

The platform is tuned for a local Apple Silicon M4 with 16 GB unified memory. It detects hardware at runtime (`src/minigpt/hardware.py`) and exposes the result at `GET /api/hardware` and in the Overview / Training Dashboard.

## Detected defaults on M4 / 16 GB

| Setting | Value | Rationale |
| --- | --- | --- |
| Device | `mps` | PyTorch MPS backend on Apple Silicon GPU |
| Automatic AMP dtype | **fp32** (`amp_dtype="auto"` → no autocast) | Measured on identical tiny-model runs: fp32 gave lower loss (`6.5895` vs `6.6053`) and shorter runtime (`5.34 s` vs `5.87 s`) than fp16 autocast on MPS. `float16` remains an explicit opt-in. |
| SDPA | enabled | Fused attention kernels on MPS; `eager` available for exact parity inspection |
| Recommended preset | `micro` (16.05M active params) | Fast, memory-safe interactive training on 16 GB unified memory |
| Memory reporting | `total_memory_gb` from `sysctl hw.memsize` | Shown as a hardware note; unified memory is shared with the OS |

## Preset memory policy

`POST /api/estimate` calls `estimate_training_memory_gb(config, batch_size, amp)` for a **pre-flight estimate** (weights + master weights + grads + AdamW moments + logits + approximate activations). It is an analytical heuristic, not a profiler, but it prevents accidental OOM on unified memory. The largest GPU tensor is the `[batch × context × 50,257]` logits tensor — e.g. `batch=8, context=128` in fp16 is ~105 MB, while `batch=8, context=1024` is ~823 MB.

| Preset | Active params | Typical safe batch (ctx as listed, M4 16 GB) |
| --- | ---: | --- |
| `tiny` | 6.84M | 8–16 |
| `micro` *(recommended)* | 16.05M | 4–8 |
| `small` | 30.01M | 2–4 |
| `medium` | 51.06M | 1–2 |
| `gpt2_small_tied` | 123.82M | 1, with `amp_dtype="float16"` and `grad_checkpointing=True` |
| `gpt2_small` | 162.42M | Avoid interactive training on 16 GB; use external hardware |

**No automatic full 124M training.** Starting a training job does not silently launch GPT-2-small training. The UI warns about unified memory, the estimator runs before a job, and the user explicitly selects a preset and batch size.

## Memory conservation

- **Best-checkpoint-only retention:** `Trainer` overwrites the current best checkpoint, and `ExperimentStore.prune_checkpoints()` deletes superseded checkpoint files under `artifacts/checkpoints/` and their DB rows (repointing epoch metrics to the surviving file). This turned 21 epoch checkpoints into 1 for the default training run.
- **Weight tying:** `micro` and other presets tie `out_head.weight` to `tok_emb.weight`, saving `V·E` parameters (12.85M for `micro`).
- **Gradient checkpointing:** `grad_checkpointing=True` trades compute for activation memory when trying larger contexts.
- **Explicit AMP:** `amp_dtype="float16"` halves activation/logits memory on MPS at a possible numerical-accuracy cost.

## Numerical behavior on MPS

- MPS SDPA kernels are **not bit-deterministic** across repeated runs. Two otherwise identical `micro` runs produced best validation loss `6.3239` and `6.4499`. Set `seed` for reproducible data order and sampling, but do not expect bitwise-identical training trajectories on MPS.
- Automatic AMP on MPS is fp32 by design (see measured comparison above). CUDA uses bf16 when available, else fp16; CPU disables autocast.

## Other devices

- **CUDA:** bf16 AMP when supported, else fp16; recommended preset `small` for ≥12 GB VRAM, `micro` otherwise.
- **CPU:** no AMP; use `tiny`/`micro`, small batches, and short runs for functional testing. All 21 automated tests run on CPU/MPS in ~10 s.

## Training job isolation

`api/jobs.py` runs a **single background training worker at a time**, with status/progress polling (`GET /api/train/status/{job_id}`) and cancellation (`POST /api/train/cancel/{job_id}`). Starting a second job while one is active is rejected rather than competing for unified memory.
