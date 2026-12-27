# Architecture

## System overview

```mermaid
flowchart TB
    subgraph Browser["Web UI (Vite + React + TypeScript + Tailwind + Recharts)"]
        UI["10 sections<br/>Overview · Playground · Tokenizer · Architecture<br/>Attention Lab · Training · Experiments<br/>Evaluation · Settings · Documentation"]
    end

    subgraph API["FastAPI backend (api/)"]
        ROUTERS["8 routers + Pydantic validation"]
        JOBS["Single-worker training job manager<br/>start / status / cancel / SSE"]
        DEPS["Checkpoint registry & settings<br/>env var overrides"]
    end

    subgraph CORE["From-scratch PyTorch core (src/minigpt/)"]
        BASE["baseline.py<br/>verbatim notebook model"]
        MODEL["model.py<br/>GPTModel · SDPA/eager · Pre-RMSNorm/Post-LN<br/>weight tying · KV cache · grad checkpointing"]
        TRAIN["training.py<br/>AMP · accumulation · clipping · LR schedule"]
        GEN["generation.py<br/>temperature/top-k/top-p · KV-cached decode"]
        TOOLS["tokenizer.py · data.py · attention.py<br/>evaluation.py · hardware.py"]
        RAG["rag.py (optional, non-neural TF-IDF)"]
    end

    subgraph STORE["Local state (artifacts/)"]
        DB[("experiments.db<br/>experiments · runs · metrics<br/>checkpoints · generations · documents")]
        CKPT[("checkpoints/*.pt<br/>minigpt-checkpoint-v1")]
        CFG["settings.json"]
    end

    UI -->|"JSON / SSE / multipart"| ROUTERS
    ROUTERS --> DEPS
    ROUTERS --> JOBS
    ROUTERS --> CORE
    JOBS --> TRAIN
    TRAIN --> MODEL
    GEN --> MODEL
    TOOLS --> MODEL
    MODEL -.->|"exact parity reference"| BASE
    CORE --> DB
    TRAIN --> CKPT
    DEPS --> CFG
    DEPS --> CKPT
    ROUTERS --> RAG
    RAG --> DB
```

## Model forward pass

`GPTModel` in `src/minigpt/model.py` implements a GPT-2-style decoder-only Transformer:

1. **Embed**: `tok_emb = Embedding(V, E)` on token IDs `x ∈ [B, T]`, `pos_emb = Embedding(C, E)` on positions `0..T-1`; sum and apply dropout.
2. **Blocks** (`L` ×): with `norm_type="layernorm"` (Post-LN, baseline order):
   `x ← x + attn_dropout(attn(norm1(x)))` then `x ← x + ffn_dropout(ff(norm2(x)))`.
   With `norm_type="rmsnorm"` (Pre-LN, modern variant): norms are applied before the residual branches. `RMSNorm(x) = x / sqrt(mean(x²) + eps) * weight`.
3. **Attention**: multi-head causal self-attention with `H` heads, `d_head = E / H`, `QKV = Linear(E, 3E)` (no bias by default), optional `outproj` bias, fused `scaled_dot_product_attention` (`attn_impl="sdpa"`) or explicit softmax (`attn_impl="eager"` / `return_attn=True`). See [ATTENTION_MATH.md](ATTENTION_MATH.md).
4. **Feed-forward**: `Linear(E, 4E) → GELU (tanh approx) → Linear(4E, E)`, configurable `ffn_multiplier`.
5. **Head**: final norm, then `out_head = Linear(E, V, bias=False)`. When `tie_weights=True`, `out_head.weight is tok_emb.weight` (shared storage, saved once in checkpoints).

### Exact parameter accounting

`GPTConfig.parameter_counts` computes the trainable parameter count analytically, and `tests/test_core.py` asserts it equals `sum(p.numel() for p in model.parameters())`:

| Component | Count |
| --- | --- |
| Token embedding | `V · E` |
| Position embedding | `C · E` |
| Attention per block | `3(E² + E·qkv_bias) + (E² + E)` |
| FFN per block | `(E · 4E + 4E) + (4E · E + E)` |
| Norms per block | `2 · (2E if layernorm else E)` |
| Final norm | `2E if layernorm else E` |
| Output head | `E · V` (omitted from active count when `tie_weights=True`) |

Baseline reconciliation (`NOTEBOOK_TRAINING_CONFIG`: `V=50257, E=768, H=12, L=12, qkv_bias=False, layernorm`, untied):
`162,419,712` parameters at `C=256`, `163,009,536` at `C=1024`; tied at `C=256`: `123,822,336`. These match the notebook's printed counts exactly.

### Presets

| Preset | Context | `emb_dim` | Layers | Heads | Norm | Tied | Active params |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `tiny` | 64 | 128 | 2 | 4 | RMSNorm | yes | 6,836,480 |
| `micro` *(default on 16 GB M4)* | 128 | 256 | 4 | 4 | RMSNorm | yes | 16,052,736 |
| `small` | 192 | 384 | 6 | 6 | RMSNorm | yes | 30,008,064 |
| `medium` | 256 | 512 | 8 | 8 | RMSNorm | yes | 51,061,760 |
| `gpt2_small` | 256 | 768 | 12 | 12 | LayerNorm | no | 162,419,712 |
| `gpt2_small_tied` | 256 | 768 | 12 | 12 | LayerNorm | yes | 123,822,336 |

All presets use `attn_impl="sdpa"` and `ffn_multiplier=4`. With `norm_type="rmsnorm"`, embedding weights are initialized with `std=0.02` so initial logits stay near `ln(V)`; with `layernorm`, initialization matches the notebook (`std=0.02` on embeddings, `N(0, 0.02)` for other linear weights unless stated otherwise in `baseline.py`).

## Baseline parity

`baseline.GPTModel` is a verbatim copy of the notebook's model class (including its fixed `register_buffer("att.mask", ...)` and dropout behavior). `GPTModel.load_state_dict_compatible` strips the persistent `.att.mask` buffer when importing baseline weights.

Verified in `tests/test_core.py` on identical seeded weights and inputs:

| Check | Max absolute difference |
| --- | ---: |
| Baseline vs improved (`eager`, Post-LN, untied) | `0.0` |
| Baseline vs improved (`sdpa`, Post-LN, untied) | `2.6e-6` |
| KV-cache incremental decode vs full forward | `5.96e-7` |
| Causal upper-triangle attention weights | `0.0` |

## Module map

| File | Responsibility |
| --- | --- |
| `src/minigpt/config.py` | `GPTConfig`, validation, exact parameter counts, presets, notebook config constants |
| `src/minigpt/baseline.py` | Preserved notebook GPT implementation for parity checks |
| `src/minigpt/model.py` | Improved `GPTModel`, attention/FFN/norm modules, KV-cached forward, checkpoint save/load |
| `src/minigpt/tokenizer.py` | `tiktoken` `"gpt2"` BPE encoding, token byte offsets, probability/top-token inspection |
| `src/minigpt/data.py` | Corpus loading, sliding-window dataset, deterministic train/val split, `DataLoader`s |
| `src/minigpt/training.py` | `Trainer`, `TrainingConfig`, AMP/accumulation/clipping/LR schedules, best-checkpoint retention |
| `src/minigpt/generation.py` | `GenerationParams`, KV-cached sampling, entropy, top-k distributions |
| `src/minigpt/attention.py` | Real softmax attention extraction, causal mask, head-mean map |
| `src/minigpt/evaluation.py` | Loss/perplexity, baseline comparison, wall-clock inference benchmark, honest limitations |
| `src/minigpt/hardware.py` | MPS/CUDA/CPU detection, AMP dtype policy, memory estimator |
| `src/minigpt/experiments.py` | SQLite schema and CRUD for experiments, runs, metrics, checkpoints, generations, documents |
| `src/minigpt/registry.py` | Active checkpoint resolution, settings persistence |
| `src/minigpt/rag.py` | Optional local TF-IDF chunked document retrieval (non-neural) |
| `api/` | FastAPI app, Pydantic schemas, job manager, 8 routers |
| `web/` | Ten-section React dashboard, charts, and static build served by FastAPI |

## Checkpoint format

`minigpt-checkpoint-v1` (loaded with `torch.load(..., weights_only=True)`):

```python
{
  "format": "minigpt-checkpoint-v1",
  "config": {...},            # GPTConfig.to_dict()
  "state_dict": {...},        # PyTorch module state_dict
  "metadata": {...},          # epoch, step, train_loss, val_loss, training_config
}
```

Only the best-validation checkpoint per run is retained to conserve disk on 16 GB machines (`ExperimentStore.prune_checkpoints()`).
