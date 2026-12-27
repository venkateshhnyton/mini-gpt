# Phase 1 — Technical Audit of Mini GPT

Audit date: 2026-12-27. No source files were modified during the audit; `mini_gpt.ipynb` is retained
verbatim as the preserved baseline.

## 1. Repository inventory

| File | Size | Role |
| --- | --- | --- |
| `mini_gpt.ipynb` | 107,799 B | Complete notebook implementation (64 cells: 46 code, 18 markdown) |
| `the_verdict.txt` | 20,480 B | Training corpus (The Verdict by Edith Wharton, public domain), 5,146 GPT-2 tokens |
| `readme.txt` | 1,981 B | Short description + claimed results |
| `image1.png` | 22,640 B | Training loss plot referenced by readme |

There is no Python package, `requirements.txt`, API, database, test suite, checkpoint, or frontend.

## 2. Cell-by-cell architecture map

### Part 1 — Attention pedagogy (cells 0–15)
- Cell 2–3: toy 6×3 input tensor, manual dot-product attention score for token 2.
- Cell 5 `SelfAttention`: `d_in -> d_out` Q/K/V linear layers, `softmax(QKᵀ / sqrt(d_k)) V`, no mask.
- Cell 8 `CasualAttention` (sic): adds `nn.Dropout` and upper-triangular causal mask buffer
  `torch.triu(torch.ones(context_length, context_length), diagonal=1)`, `masked_fill_(..., -inf)`.
  **Bug:** `dropout = self.dropout(attn_weights)` creates a dropout result that is discarded;
  `context = attn_weights @ value` uses the *un-dropped* weights.
- Cell 11 `MultiheadAttentionWrapper`: `ModuleList` of `num_heads` independent `CasualAttention`
  heads, concatenation only (no output projection) — pedagogical, parameter-inefficient.
- Cell 14 `MultiHeadAttention`: fused Q/K/V projections, reshape/transpose into `(b, heads, T, head_dim)`,
  causal mask, `softmax(QKᵀ/sqrt(d_head))`, `outproj = nn.Linear(d_out, d_out)`.
  **Issues:** same unused `dropout` bug (not even instantiated), fixed `mask` buffer sized to
  `context_length` (raises on longer sequences), in-place `masked_fill_` on a non-leaf tensor,
  no flash/SDPA kernel.

### Part 2 — GPT-2 decoder (cells 16–42)
- Cell 18 `GPT_CONFIG_124M`: `vocab_size=50257, context_length=1024, emb_dim=768, n_heads=12,
  n_layers=12, drop_rate=0.1, qkv_bias=False`.
- Cell 19: `tiktoken.get_encoding("gpt2")`; tokenizes two demo strings.
- Cell 21 `LayerNorm`: custom `scale`/`shift` parameters, `eps=1e-5`, `x.var(dim=-1)` uses
  unbiased (`correction=1`) variance by default; PyTorch `nn.LayerNorm` uses biased variance.
- Cell 24 `GELU`: approximate `0.5x(1+tanh(sqrt(2/π)(x+0.044715x³)))` — used only for a plot;
  `FeedForward` uses exact `nn.GELU()`.
- Cell 27 `FeedForward`: `emb_dim -> 4*emb_dim -> emb_dim`, GELU, biases enabled.
- Cell 30 `TransformerBlock`: **post-LN** (`norm1(x) -> att -> dropout -> +shortcut`,
  `norm2(x) -> ff -> dropout -> +shortcut`).
- Cell 33 `GPTModel`: `tok_emb + pos_emb(torch.arange(seq_len)) -> dropout -> 12 blocks ->
  final_norm -> out_head(emb_dim, vocab_size, bias=False)`.
- Cell 36–37: parameter count `163,009,536` and tied estimate `124,412,160`.
- Cell 39 `generate_text_simple`: greedy argmax of `softmax(logits[:, -1, :])` (softmax is
  redundant for argmax); crops `idx[:, -context_size:]`; recomputes full forward every token —
  O(T²) with no KV cache; no temperature/top-k/top-p/repetition penalty/streaming.

#### Parameter count reconciliation (important)
With the cell-18 config (`context_length=1024`):
`2*50257*768 (tok_emb + out_head) + 1024*768 (pos_emb) + 12*(qkv 3*768² + outproj 768²+768
+ ffn 2*(768*3072 + 3072 + 768) + 2 LayerNorms*1536) + final_norm 1536 = 163,009,536`.
Subtracting `out_head` gives `124,412,160` — the "124M GPT-2 Small" number.

Cell 48 **redefines** `GPT_CONFIG_124M` with `context_length=256`. Under that final training config
the real counts are **162,419,712 untied / 123,822,336 tied** (difference = `768 * (1024 - 256)
= 589,824`). The readme's "124 million" refers to the earlier 1024-context configuration.

### Part 3 — Training & inference (cells 43–62)
- Cell 44: `text_to_token_ids` / `token_ids_to_text` using `allowed_special={'<|endoftext|>'}`.
- Cell 45–46: reads `the_verdict.txt` (20,480 chars / 5,146 tokens), splits at 90% **characters**
  (`train_data = text[:split]`, `val_data = text[split:]`). Tokenization is then performed per split,
  so the JSON/BPE token at the boundary is not identical to the whole-corpus tokenization.
- Cell 50 `GPTDatasetV1`: pre-tokenizes the split, builds Python lists of `(input_chunk,
  target_chunk)` shifted by 1, window `max_length`, stride.
- Cell 51 `create_dataloader_v1`: instantiates `tiktoken.get_encoding("gpt2")` internally rather
  than accepting the tokenizer. Default `stride=128`, `num_workers=0`.
- Cell 52: `batch_size=2`, `max_length=256`, `stride=256` → 9 train batches (`drop_last=True`),
  **1 validation batch** (`drop_last=False`). Validation loss therefore measures 512 tokens only.
- Cell 55 `calc_loss_batch`: `F.cross_entropy(logits.flatten(0,1), target.flatten())`, fp32,
  allocates `(B, T, 50257)` logits = ~98.4 MB at B=2,T=256.
- Cell 57: `device = cuda if available else cpu` — **no MPS support on Apple Silicon**.
- Cell 58 `train_model_simple`: plain AdamW (`lr=0.001, weight_decay=0.1`), no gradient
  accumulation, clipping, LR schedule, AMP, checkpointing, seeding beyond `torch.manual_seed`,
  or cancellation. `global_step` starts at `-1`; `eval_freq=5`, `eval_iter=5` (val loader has
  length 1 so all eval iterations re-evaluate the same batch).
- Cell 61: cached run of 10 epochs produced train loss 4.339 / val loss 6.534 and repetitive
  output — expected severe overfitting on ~4,600 training tokens with a 124M-parameter model.
  readme.txt quotes a different run (`lr=0.0004`) with more coherent output; that artifact is
  not reproducible from the saved notebook state.
- Cell 62: `plot_losses` dual-axis loss vs epochs/tokens.

## 3. Complete forward pass (as implemented)

```
in_idx [B, T]
  ├─ tok_emb = Embedding(50257, 768)(in_idx)
  ├─ pos_emb = Embedding(256, 768)(arange(T))
  ├─ x = Dropout(0.1)(tok_emb + pos_emb)
  ├─ for layer in 1..12:
  │    h = LayerNorm(x)
  │    q,k,v = Linear(768,768)(h) split into 12 heads of dim 64
  │    w = softmax(mask(qkᵀ / 8), dim=-1)        # causal, no attn dropout
  │    a = Linear(768,768)((w @ v) merged heads)
  │    x = x + Dropout(0.1)(a)
  │    f = Linear(3072,768)(GELU(Linear(768,3072)(LayerNorm(x))))
  │    x = x + Dropout(0.1)(f)
  ├─ x = LayerNorm(x)
  └─ logits = Linear(768, 50257, bias=False)(x)   # [B, T, 50257]
```

Causal mask: `mask[i, j] = 1` for `j > i`, so position `i` can attend only to `0..i`.

## 4. Dependency compatibility

| Dependency | Notebook version | Current machine |
| --- | --- | --- |
| Python | 3.10.12 (kernel metadata) | 3.13.4 |
| torch | unpinned | installed in `.venv` (2.16.0) |
| tiktoken | unpinned | installed in `.venv` |
| matplotlib | unpinned | 3.x (system) |
| fastapi / uvicorn / pydantic | absent | 0.120.2 / 0.38.0 / 2.12.3 (system) |
| Node / npm | absent | 24.13.0 / 11.6.2 |

Hardware: Apple Silicon MacBook Air (16 GB unified memory). `torch.backends.mps` is the relevant
accelerator; CUDA remains optional. Full 124M fp32 training needs ~0.65 GB weights + ~0.65 GB
grads + ~1.3 GB AdamW states + activation memory, so it is feasible but must not be the implicit
default for interactive experimentation.

## 5. Prioritized improvement list

**P0 (correctness & foundation)**
1. Extract the notebook into an importable, preserved `baseline` module with exact parity tests.
2. Add config dataclass, validation, parameter estimator, device/MPS detection and seeding.
3. Fix unused attention dropout, unbounded mask buffer, redundant softmax in generation.

**P1 (measured efficiency)**
4. Improved GPT variant: SDPA/Flash attention where supported, Pre-LN option, weight tying,
   KV-cached generation, gradient checkpointing option, AMP, grad accumulation, gradient clipping,
   cosine LR schedule with warmup, checkpoint/resume.
5. Reproducible trainer with metric history and SQLite experiment tracking.

**P2 (platform capabilities)**
6. Advanced generation studio (temperature, top-k, top-p, repetition penalty, streaming, history,
   side-by-side comparison).
7. Real tokenizer explorer, architecture explorer, attention laboratory (real weights), training
   analytics, evaluation lab, experiment manager, settings, docs.
8. Full-stack FastAPI + React/TypeScript/Tailwind application with premium dark UI.

**P3 (optional / clearly separated)**
9. RAG over uploaded documents (local lexical/semantic retrieval, no external model required),
   model export/import, inference API, benchmarking, optional external pretrained comparison
   clearly labeled as *not* the Mini GPT implementation.

## 6. Things that must NOT be fabricated

- No invented accuracy/benchmark numbers; every displayed metric comes from a real forward/backward
  pass or a real checkpoint.
- Attention heatmaps use actual attention probabilities from the loaded model.
- Evaluation Limitation notice: 5k tokens of a single public-domain novel cannot produce
  competitive language-modeling scores; a 124M model trained for a few epochs is an educational
  artifact, not a pretrained LLM.
