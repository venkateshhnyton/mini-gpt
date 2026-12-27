# REST API reference

Base URL: `http://127.0.0.1:8000` · Interactive docs: `/docs` · OpenAPI JSON: `/openapi.json`.

All request bodies are validated with Pydantic (`api/schemas.py`); validation failures return `422`, and domain errors (`ValueError`) return `400` with `{"detail": "..."}`.

## System & configuration

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Status, active device, active checkpoint, resolved settings, `model_origin` |
| `GET` | `/api/hardware` | MPS/CUDA/CPU detection, AMP policy, SDPA support, memory, recommended preset, notes |
| `GET` | `/api/presets` | All 6 named presets with full config and exact parameter counts |
| `POST` | `/api/estimate` | Pre-flight training memory estimate for a config + batch size |
| `GET` | `/api/settings` | Current persisted settings |
| `PUT` | `/api/settings` | Update `default_checkpoint`, `default_device`, `default_amp`, `max_generation_tokens`, `show_hardware_warnings` |

```json
// POST /api/estimate
{"config": {"context_length": 128, "emb_dim": 256, "n_heads": 4, "n_layers": 4,
            "norm_type": "rmsnorm", "tie_weights": true, "attn_impl": "sdpa"},
 "batch_size": 8, "amp": true}
```

## Tokenization & architecture

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/tokenize` | GPT-2 BPE IDs, decoded pieces, byte offsets, token count, vocab size |
| `POST` | `/api/architecture` | Forward-pass stage breakdown and parameter accounting for a preset, config, or checkpoint |

```json
// POST /api/tokenize
{"text": "Every effort moves you"}
// → {"token_ids": [2141, 6209, 779, 345], "tokens": [...], "decoded": "Every effort moves you", ...}

// POST /api/architecture
{"preset": "micro"}
// → {"trainable_parameters": 16052736, "weight_tied": true, "forward_pass": [...], "attention": {...}}
```

## Checkpoints & model management

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/model/active` | Active checkpoint path, config, metadata, parameter count |
| `GET` | `/api/model/checkpoints` | All registered checkpoints with validation loss and run IDs |
| `POST` | `POST /api/model/load` | Set active checkpoint by `checkpoint_id` or `checkpoint_path`, or load a compatible `state_dict` from a standalone file |
| `POST` | `/api/model/import` | Import an external/baseline checkpoint into the registry |
| `POST` | `/api/model/checkpoints/prune` | Delete superseded checkpoints, retaining the best per run |
| `GET` | `/api/model/checkpoints/{checkpoint_id}/download` | Download a `.pt` checkpoint file |

> Note: `POST /api/model/load` body is `{"checkpoint_id": "ckpt_..."}` or `{"checkpoint_path": "artifacts/checkpoints/..."}`.

## Generation

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/generate` | KV-cached generation; returns generated text/IDs, step entropies, top tokens, latency, and a persisted history `id` |
| `POST` | `/api/generate/stream` | Same generation as **Server-Sent Events** (`text/event-stream`): `data: {"type": "token", ...}` events followed by `data: {"type": "done", ...}` |
| `POST` | `/api/generate/compare` | Run 1–4 generation variants on the same prompt side by side |
| `GET` | `/api/generate/history` | Recent persisted generations |
| `POST` | `/api/embeddings` | Token embedding vectors from the active model projected to 2-D with PCA for the EmbeddingScatter chart |

```json
// POST /api/generate
{"prompt": "Every effort moves you", "max_new_tokens": 24, "temperature": 0.8,
 "top_k": 40, "top_p": 0.9, "repetition_penalty": 1.0, "method": "multinomial",
 "seed": 42, "stop_sequences": [], "collect_top_tokens": 5}
```

Sampling parameters: `temperature ∈ [0, 3]`, `top_k ∈ [0, 50257]`, `top_p ∈ (0, 1]`, `repetition_penalty ∈ [1, 3]`, `method ∈ {"greedy", "multinomial"}`, `max_new_tokens ∈ [1, 512]`.

## Attention & embeddings

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/attention` | Real attention probabilities from a forward pass of the active checkpoint |

```json
// POST /api/attention
{"text": "Every effort moves you", "layer": 0, "head": 0, "max_tokens": 16}
// → {"tokens": [...], "n_layers": 4, "n_heads": 4, "layer": 0, "head": 0,
//    "attention": [[...]], "head_mean": [[...]], "causal_mask": [[...]],
//    "next_token_top_k": [...], "source": "Explicit softmax(QKᵀ/sqrt(d_head)) ..."}
```

## Training

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/train` | Start a background training job (single active worker) |
| `GET` | `/api/train/jobs` | List job states |
| `GET` | `/api/train/status/{job_id}` | Status (`queued`/`running`/`completed`/`failed`/`cancelled`), progress, result, `run_id` |
| `POST` | `/api/train/cancel/{job_id}` | Request cancellation at the next epoch boundary |

`POST /api/train` accepts either an existing `experiment_id` or inline `model_config` + `training_config` (see `ExperimentCreate` for field names `gpt_config` and `training_params`; note that Pydantic reserves `model_config`, so experiment/run payloads use `gpt_config`).

`training_config` / `training_params` fields: `learning_rate`, `batch_size`, `epochs`, `weight_decay`, `optimizer` (`adamw`/`sgd`), `grad_accum_steps`, `max_grad_norm`, `warmup_steps`, `scheduler` (`cosine`/`linear`/`constant`), `min_lr_ratio`, `amp_dtype` (`auto`/`float16`/`bfloat16`/`none`), `device` (`auto`/`mps`/`cuda`/`cpu`), `seed`, `train_ratio`, `split_by_tokens`, `stride`, `eval_every`, `save_every_epochs`, plus optional `corpus_text` / `corpus_path`.

## Experiment tracking

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/experiments` | List experiments (with runs and summary) |
| `POST` | `/api/experiments` | Create an experiment (`name`, `description`, `tags`, `gpt_config`, `training_params`, `corpus`, optional `start_training`) |
| `GET` | `/api/experiments/{exp_id}` | Experiment detail, runs, checkpoint rows |
| `PATCH` | `/api/experiments/{exp_id}` | Update name/description/tags/status |
| `DELETE` | `/api/experiments/{exp_id}` | Delete experiment and associated runs/metrics |
| `POST` | `/api/experiments/{exp_id}/runs` | Start a new run for an experiment |
| `GET` | `/api/analytics/metrics` | Per-epoch metrics across runs for dashboard charts |

## Evaluation

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/evaluate` | Validation/train loss, perplexity, optional baseline comparison, sample generations, optional wall-clock inference benchmark, and explicit limitations |

```json
// POST /api/evaluate
{"benchmark": true, "benchmark_iterations": 10, "compare_baseline": false,
 "prompts": ["Every effort moves you"], "max_new_tokens": 40}
```

## Optional retrieval (non-neural RAG)

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/documents` | List indexed text documents |
| `POST` | `/api/documents/upload` | Multipart upload (`file`), validated for extension, size, and non-binary content; chunked and TF-IDF indexed |
| `POST` | `/api/documents/search` | Lexical TF-IDF retrieval (`query`, `top_k`) with cosine similarity scores; response `method` clearly states TF-IDF |
| `DELETE` | `/api/documents/{doc_id}` | Delete document and its chunks |

Allowed upload extensions: `.txt`, `.md`, `.markdown`, `.csv`; maximum 1,000,000 bytes (1000 KB); UTF-8 text only. Uploads are filename-sanitized and rejected if they contain NUL/binary control bytes. This feature is **independent of the from-scratch GPT** and does not use an external embedding model.
