# Attention mathematics & implementation

## Causal scaled dot-product self-attention

For a sequence of `T` token embedding vectors `X ∈ ℝ^(T×E)` (after token + positional embedding and normalization), each of `H` heads with `d_k = E / H` computes:

```text
Q = X W_Q ,   K = X W_K ,   V = X W_V          W_Q, W_K, W_V ∈ ℝ^(E×E)
Q_h, K_h, V_h ∈ ℝ^(T×d_k)   for head h = 1..H

S_h = (Q_h K_hᵀ) / √d_k  +  M                  S_h ∈ ℝ^(T×T)
A_h = softmax(S_h, dim=-1)                     (row-wise)
O_h = A_h V_h                                  O_h ∈ ℝ^(T×d_k)
O   = concat(O_1, …, O_H) W_O                  W_O ∈ ℝ^(E×E)
```

The causal mask `M` is `0` for `j ≤ i` and `-∞` for `j > i`:

```text
M[i, j] = 0        if j ≤ i     (token i may attend to itself and all earlier tokens)
        = -∞       if j > i     (future tokens are masked)
```

Each row of `A_h` therefore sums to 1, and the upper triangle (excluding the diagonal) is exactly zero. The scaling by `√d_k` keeps dot-product variance near 1 at initialization so softmax does not saturate.

`causal_mask_matrix(size)` in `src/minigpt/attention.py` returns the boolean allowed-attention matrix (`True` = allowed) displayed in the Attention Laboratory; it matches the mask used by the model.

## Eager vs SDPA

- `attn_impl="eager"` computes `softmax(QKᵀ / √d_k + M)` explicitly, matching the notebook's `MultiHeadAttention.forward`. It is the exact parity reference.
- `attn_impl="sdpa"` calls `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=...)`. On Apple Silicon MPS this dispatches to PyTorch's fused attention kernels; on CUDA with FlashAttention support it can use FlashAttention. It produces the same mathematics with `≤ 2.6e-6` max absolute logit difference from eager in parity tests, and avoids materializing the `T×T` attention matrix.

Both paths apply attention dropout (`p = drop_rate`) only during training. Because eager and SDPA use different kernels and RNG consumption, training runs can diverge numerically; see [LIMITATIONS.md](LIMITATIONS.md).

## Extracting real attention weights

The Attention Laboratory does not simulate or fabricate heatmaps. `/api/attention` calls `extract_attention(model, text, layer, head, ...)` in `src/minigpt/attention.py`:

1. Encode the prompt with `tiktoken` `"gpt2"` BPE (truncated to `max_tokens ≤ 64`).
2. Run a real forward pass with `return_attn=True`, which explicitly computes `softmax(QKᵀ/√d_k + M)` at every block and returns `[1, H, T, T]` tensors.
3. Select the requested `(layer, head)` matrix and also return the mean across all heads in that layer.
4. Return `causal_mask` and the top-8 next-token probabilities from `softmax(logits[:, -1])`.

The frontend Heatmap renders the selected head matrix, shows a causal-mask overlay, and lets the user switch layers/heads for the **currently active checkpoint**.

## KV-cached incremental decoding

Full-sequence generation would recompute `K` and `V` for all previous tokens at every step (`O(T²)` per token). `GPTModel.forward(..., use_cache=True, past_kv=..., position_ids=...)` caches `(K, V)` per layer:

- **Prefill**: process the prompt once, store `past_kv = [(K_l, V_l)]` for each layer `l`.
- **Decode step `t`**: pass only the new token ID and `position_ids = [t]`; append the new `K_t, V_t` to the cache; compute attention over `K_{≤t}, V_{≤t}`.

Because `position_ids` are explicit, the positional embedding for the new token is correct even though the input tensor has length 1. `tests/test_core.py` verifies that cached incremental decoding matches a single full forward pass to `5.96e-7` max absolute logit difference.

## Sampling mathematics

`GenerationParams` in `src/minigpt/generation.py` supports:

- **Greedy**: `argmax p(x_t | x_{<t})`.
- **Multinomial**: divide logits by `temperature τ > 0`, apply `repetition_penalty` (divide logits of previously seen tokens by `r ≥ 1`), then apply top-k (keep `k` largest logits) and/or nucleus top-p (smallest set whose cumulative probability ≥ `p`), renormalize with softmax, and sample with `torch.multinomial` using the seeded generator.
- Per-step entropy `H(p) = -Σ p_i log p_i` is recorded when `collect_entropy=True` so the UI can display uncertainty over the generation.

## Tokenization

`src/minigpt/tokenizer.py` uses the original `tiktoken` `"gpt2"` byte-pair encoding (`V = 50,257`, including `<|endoftext|>` = 50256). `inspect_tokens` returns each token's ID, decoded piece, and exact UTF-8 byte start/end offsets in the input string so the Tokenization Explorer can highlight BPE boundaries and show how whitespace/punctuation merges affect the token stream.
