import React, { useState } from 'react'
import { BookOpen, Code2, Cpu, ExternalLink, Sigma, ShieldCheck } from 'lucide-react'
import { useApp } from '../App'
import { Badge, Card, CardHeader, Notice, PageHeader } from '../components/ui'

const TABS = [
  'Architecture', 'Attention math', 'Installation', 'Hardware (M4)',
  'API reference', 'Benchmark methodology', 'Limitations', 'Roadmap', 'Attribution',
] as const

type Tab = typeof TABS[number]

export function Documentation() {
  const { hardware, activeModel } = useApp()
  const [tab, setTab] = useState<Tab>('Architecture')

  return (
    <>
      <PageHeader
        title="Documentation"
        description="Technical reference for the from-scratch GPT-2 implementation, training pipeline, API, hardware guidance, and honest limitations."
        badge="Engineering docs"
      />
      <div className="mb-5 flex flex-wrap gap-1.5">
        {TABS.map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`rounded-xl px-3 py-2 text-xs font-medium transition ${tab === t
              ? 'bg-indigo-500/20 text-indigo-200 ring-1 ring-indigo-400/40'
              : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'}`}>
            {t}
          </button>
        ))}
      </div>

      {tab === 'Architecture' && (
        <div className="space-y-5">
          <Card>
            <CardHeader title="Decoder-only GPT-2 data flow" icon={<BookOpen className="h-4 w-4" />} />
            <div className="p-5">
              <pre className="overflow-x-auto rounded-xl border border-white/[0.06] bg-surface-0/70 p-4 font-mono text-[11px] leading-relaxed text-cyan-200/90">{`UTF-8 text
   │  tiktoken gpt2 BPE (50,257 vocab)
   ▼
token IDs [B, T] ────────► token embedding  E_tok  [50257, d_model]  ─┐
   │                                                                    ├── (+)  [B, T, d_model]
   └──► position indices [0..T-1] ──► pos embedding E_pos [ctx, d_model]┘
                                       │
                                       ▼
        ┌─────────────────────────────────────────────────────────────┐
        │  × n_layers  TransformerBlock                               │
        │    x ← x + Dropout( MHA( Norm(x), causal_mask ) )           │
        │    x ← x + Dropout( FFN( Norm(x) ) )  [4·d → GELU → d]      │
        └─────────────────────────────────────────────────────────────┘
                                       │
                                       ▼
                            Norm (LayerNorm / RMSNorm)
                                       │
                                       ▼
                       Linear head (optionally tied to E_tok)
                                       │
                                       ▼
                      logits [B, T, 50257] → cross-entropy / sampling`}</pre>
              <div className="mt-4 grid gap-3 sm:grid-cols-3 text-xs text-slate-400">
                <div className="rounded-xl border border-white/[0.06] bg-surface-2/40 p-3">
                  <div className="font-medium text-indigo-300">Exact baseline parity</div>
                  <p className="mt-1">With <code>norm_type="layernorm"</code>, <code>attn_impl="eager"</code>, and untied weights, logits match the original notebook to 0.0 max absolute difference.</p>
                </div>
                <div className="rounded-xl border border-white/[0.06] bg-surface-2/40 p-3">
                  <div className="font-medium text-cyan-300">SDPA / KV cache</div>
                  <p className="mt-1"><code>torch.nn.functional.scaled_dot_product_attention</code> fuses QKᵀ, softmax, and AV; inference caches K/V per layer for O(T) per step.</p>
                </div>
                <div className="rounded-xl border border-white/[0.06] bg-surface-2/40 p-3">
                  <div className="font-medium text-emerald-300">RMSNorm option</div>
                  <p className="mt-1">Modern scale-only normalization with std 0.02 embedding init, giving stable training without a center bias.</p>
                </div>
              </div>
            </div>
          </Card>
          <Card>
            <CardHeader title="Exact parameter accounting" subtitle="The formula implemented in src/minigpt/config.py" />
            <div className="p-5 text-xs text-slate-300">
              <pre className="overflow-x-auto rounded-xl bg-surface-0/70 p-4 font-mono text-cyan-200/90">{`E_tok   = vocab_size × emb_dim
E_pos   = context_length × emb_dim
block   = 4·emb_dim² (Q,K,V,O) + 8·emb_dim² (FFN) + 4·emb_dim (norms)
        = 12·emb_dim² + 4·emb_dim
total   = E_tok + E_pos + n_layers·block + 2·emb_dim (final norm)
untied  = total + vocab_size × emb_dim  (output head)
tied    = total                         (head shares E_tok)`}</pre>
              <p className="mt-3 text-slate-400">
                At <code>context_length=256, emb_dim=768, n_layers=12, n_heads=12</code>: 162,419,712 untied
                and 123,822,336 tied. The original notebook's commonly quoted 124,412,160 / 163,009,536
                figures use <code>context_length=1024</code>. See <code>docs/AUDIT.md</code> for the full reconciliation.
              </p>
            </div>
          </Card>
        </div>
      )}

      {tab === 'Attention math' && (
        <Card>
          <CardHeader title="Scaled dot-product causal attention" icon={<Sigma className="h-4 w-4" />} />
          <div className="space-y-4 p-5 text-sm text-slate-300">
            <pre className="overflow-x-auto rounded-xl bg-surface-0/70 p-4 font-mono text-[12px] leading-relaxed text-cyan-200/90">{`Q = x W_Q ,  K = x W_K ,  V = x W_V          [B, H, T, d_k]
scores = (Q Kᵀ) / sqrt(d_k) + M               [B, H, T, T]
M[i, j] = 0     if j ≤ i
        = -∞    if j > i                     (causal mask)
A = softmax(scores, dim=-1)                  (rows sum to 1)
out = A V                                    [B, H, T, d_k]
out = Concat(head_1, ..., head_H) W_O`}</pre>
            <p className="text-xs leading-relaxed text-slate-400">
              Dividing by <span className="font-mono text-indigo-300">√dₖ</span> keeps dot-product variance near 1 so
              softmax does not saturate at initialization. The causal mask makes position <span className="font-mono">i</span>
              depend only on positions <span className="font-mono">0..i</span>, enabling autoregressive decoding with a KV cache.
              The <strong>Attention Laboratory</strong> computes <span className="font-mono">A</span> explicitly from real
              weights (not the fused SDPA kernel) so every heatmap cell is an actual probability.
            </p>
            <p className="text-xs leading-relaxed text-slate-400">
              Sampling applies temperature <span className="font-mono">T</span> to logits, then top-K and top-P (nucleus)
              filtering, optional repetition penalty on recent tokens, and multinomial or greedy argmax selection.
            </p>
          </div>
        </Card>
      )}

      {tab === 'Installation' && (
        <Card>
          <CardHeader title="Local installation & usage" icon={<Code2 className="h-4 w-4" />} />
          <div className="space-y-4 p-5 text-xs text-slate-300">
            <pre className="overflow-x-auto rounded-xl bg-surface-0/70 p-4 font-mono leading-relaxed text-cyan-200/90">{`# Python 3.10+ (tested on 3.13)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# API + prebuilt frontend on http://localhost:8000
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Development mode (hot reload on port 5173, proxies /api to 8000)
uvicorn api.main:app --reload --port 8000
cd web && npm install && npm run dev

# Tests
PYTHONPATH=src pytest -q`}</pre>
            <Notice tone="indigo">Open <code>http://localhost:8000/docs</code> for the interactive OpenAPI schema of every endpoint.</Notice>
          </div>
        </Card>
      )}

      {tab === 'Hardware (M4)' && (
        <Card>
          <CardHeader title="Apple Silicon M4 / 16 GB guidance" icon={<Cpu className="h-4 w-4" />} />
          <div className="space-y-4 p-5 text-xs text-slate-300">
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-xl bg-surface-2/50 p-3"><div className="label">Detected device</div>
                <div className="font-mono text-emerald-300">{hardware?.device}</div></div>
              <div className="rounded-xl bg-surface-2/50 p-3"><div className="label">Unified memory</div>
                <div className="font-mono text-emerald-300">{hardware?.total_memory_gb ?? '—'} GB</div></div>
              <div className="rounded-xl bg-surface-2/50 p-3"><div className="label">AMP dtype</div>
                <div className="font-mono text-emerald-300">{hardware?.amp_dtype}</div></div>
            </div>
            <ul className="list-disc space-y-1.5 pl-5 leading-relaxed text-slate-400">
              <li>Unified memory is shared between CPU and GPU — a 16 GB M4 Air should start with the <strong>micro</strong> (16.06M) preset at batch 4–8, context 128, stride 64.</li>
              <li>On MPS, <code>torch.autocast</code> supports float16, not bfloat16; bfloat16 requests fall back to fp32. fp16 AMP can be slightly less numerically accurate than fp32 on some MPS ops, so <code>amp_dtype="none"</code> is available for parity runs.</li>
              <li>Training uses a single background worker to avoid memory contention; gradient accumulation simulates larger batches without proportional activation memory.</li>
              <li>Automatic full 124M pretraining is intentionally <strong>not</strong> performed — the bundled corpus has 5,146 tokens and would overfit immediately.</li>
              <li>Activation checkpointing (<code>grad_checkpointing</code>) and weight tying are available for larger configurations.</li>
            </ul>
          </div>
        </Card>
      )}

      {tab === 'API reference' && (
        <Card>
          <CardHeader title="HTTP API surface" subtitle="Full OpenAPI docs at /docs" />
          <div className="overflow-auto p-5">
            <table className="w-full text-left text-xs">
              <thead className="text-[10px] uppercase tracking-wider text-slate-500">
                <tr><th className="py-2">Method</th><th className="py-2">Endpoint</th><th className="py-2">Purpose</th></tr>
              </thead>
              <tbody className="font-mono">
                {[
                  ['GET', '/api/health', 'Status, PyTorch version, active settings'],
                  ['GET', '/api/hardware', 'Device, AMP support, memory, recommended preset'],
                  ['GET', '/api/presets', 'Exact parameter counts and memory estimates'],
                  ['POST', '/api/tokenize', 'Exact GPT-2 BPE tokens, IDs, char/byte offsets'],
                  ['POST', '/api/architecture', 'Shapes, parameter breakdown, attention config'],
                  ['POST', '/api/estimate', 'Memory estimate for a custom config'],
                  ['GET', '/api/model/active', 'Currently loaded checkpoint and metadata'],
                  ['GET', '/api/model/checkpoints', 'Registered checkpoints from SQLite'],
                  ['POST', '/api/model/load', 'Load a checkpoint by ID or path'],
                  ['POST', '/api/model/import', 'Import Mini GPT or baseline state_dict .pt'],
                  ['GET', '/api/model/checkpoints/{id}/download', 'Download a checkpoint file'],
                  ['POST', '/api/generate', 'Sample from the active/selected checkpoint'],
                  ['POST', '/api/generate/stream', 'Server-sent event token streaming'],
                  ['POST', '/api/generate/compare', 'Side-by-side sampling variants'],
                  ['GET', '/api/generate/history', 'Persisted generation log'],
                  ['POST', '/api/embeddings', 'PCA projection of real tok_emb.weight rows'],
                  ['POST', '/api/attention', 'Real attention matrices and top-k next tokens'],
                  ['POST', '/api/train', 'Start a background training job'],
                  ['GET', '/api/train/status/{job_id}', 'Poll live job progress and history'],
                  ['POST', '/api/train/cancel/{job_id}', 'Request cooperative cancellation'],
                  ['GET', '/api/analytics/metrics', 'All runs and epoch metrics'],
                  ['GET/POST/PATCH/DELETE', '/api/experiments', 'Experiment CRUD and runs'],
                  ['POST', '/api/evaluate', 'Loss, perplexity, benchmark, baseline comparison'],
                  ['GET/PUT', '/api/settings', 'Persisted runtime preferences'],
                  ['GET/POST/DELETE', '/api/documents', 'Optional local TF-IDF document retrieval'],
                ].map(([m, p, d]) => (
                  <tr key={p} className="border-t border-white/[0.05]">
                    <td className="py-2 pr-4 text-indigo-300 whitespace-nowrap">{m}</td>
                    <td className="py-2 pr-4 text-cyan-200 whitespace-nowrap">{p}</td>
                    <td className="py-2 font-sans text-slate-400">{d}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {tab === 'Benchmark methodology' && (
        <Card>
          <CardHeader title="Benchmark methodology" />
          <div className="space-y-3 p-5 text-xs leading-relaxed text-slate-400">
            <p>Inference latency is measured by <code>benchmark_inference</code> in <code>src/minigpt/evaluation.py</code>:
            warm up the model, then time N real forward passes at a fixed batch and sequence length on the selected device
            with <code>torch.no_grad()</code>, reporting mean milliseconds and tokens/second = batch × seq / mean seconds.</p>
            <p>Training loss and perplexity are computed on a deterministic 90/10 character split of <code>the_verdict.txt</code>
            with exact cross-entropy over target tokens. Tokens that fall outside the context window are excluded;
            perplexity is <code>exp(cross_entropy)</code>.</p>
            <Notice tone="amber">All numbers you see are produced live from the active checkpoint and this machine. There are no pre-filled leaderboard numbers or estimated public benchmark scores.</Notice>
          </div>
        </Card>
      )}

      {tab === 'Limitations' && (
        <Card>
          <CardHeader title="Honest limitations" />
          <ul className="list-disc space-y-2 p-5 pl-9 text-xs leading-relaxed text-slate-400">
            <li><strong>Tiny educational corpus:</strong> 20,480 characters / 5,146 GPT-2 tokens. A model trained here learns character-and-word statistics of one short story, not general language or factual knowledge.</li>
            <li><strong>Overfitting:</strong> Validation loss will eventually rise after repeated epochs; watch the dashboard and select the best checkpoint, not the last one.</li>
            <li><strong>No pretrained weights:</strong> The from-scratch model starts from random initialization. Coherent general-purpose text requires pretraining on a much larger corpus and substantially more compute.</li>
            <li><strong>Tokenizer is external:</strong> GPT-2 BPE via <code>tiktoken</code> is used as the encoder (exactly as in the original notebook); the Transformer weights are trained from scratch.</li>
            <li><strong>Document retrieval is lexical:</strong> TF-IDF keyword matching, not neural semantic embeddings, and is explicitly separated from the GPT model.</li>
            <li><strong>Single training worker:</strong> Long jobs block other training starts to protect unified memory on a 16 GB Mac.</li>
          </ul>
        </Card>
      )}

      {tab === 'Roadmap' && (
        <Card>
          <CardHeader title="Completed phases & next improvements" />
          <div className="space-y-3 p-5 text-xs text-slate-400">
            {[
              ['Phase 1', 'Complete technical audit of the 64-cell baseline notebook', 'done'],
              ['Phase 2', 'Improved configurable GPT core (SDPA, AMP, scheduler, KV cache, checkpointing)', 'done'],
              ['Phase 3', 'Interactive labs: generation, tokenizer, architecture, attention, analytics, evaluation', 'done'],
              ['Phase 4', 'SQLite experiment tracking (experiments, runs, metrics, checkpoints, generations)', 'done'],
              ['Phase 5', 'Optional TF-IDF retrieval, upload, import/export, inference API, benchmarking', 'done'],
              ['Phase 6–7', 'FastAPI + React/TypeScript/Tailwind/Recharts dark engineering workbench', 'done'],
              ['Phase 8', 'Apple Silicon M4 / 16 GB safeguards and hardware probing', 'done'],
              ['Phase 9', 'Modular code, logging, validation, secure uploads, automated tests', 'done'],
              ['Phase 10', 'Architecture docs, math, API reference, limitations, roadmap', 'done'],
              ['Future', 'Larger public corpus streaming, RoPE/LLaMA-style blocks, distributed data parallel', 'planned'],
            ].map(([phase, text, status]) => (
              <div key={phase} className="flex items-center gap-3 rounded-xl border border-white/[0.05] bg-surface-2/40 px-4 py-2.5">
                <Badge tone={status === 'done' ? 'emerald' : 'indigo'}>{status}</Badge>
                <span className="font-mono text-slate-500 w-16">{phase}</span>
                <span className="text-slate-300">{text}</span>
              </div>
            ))}
          </div>
        </Card>
      )}

      {tab === 'Attribution' && (
        <Card>
          <CardHeader title="What is ours vs external" icon={<ShieldCheck className="h-4 w-4" />} />
          <div className="grid gap-4 p-5 md:grid-cols-2 text-xs">
            <div className="rounded-xl border border-emerald-400/20 bg-emerald-500/[0.06] p-4">
              <div className="font-semibold text-emerald-300">From scratch in this project</div>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-slate-400">
                <li>GPT-2 decoder Transformer (all layers, attention, norms, FFN, losses)</li>
                <li>Training loop, AMP, LR schedules, gradient clipping/accumulation, checkpointing</li>
                <li>KV-cache generation, sampling controls, attention extraction</li>
                <li>Experiment store, evaluation, benchmarking, API, and frontend</li>
              </ul>
            </div>
            <div className="rounded-xl border border-indigo-400/20 bg-indigo-500/[0.06] p-4">
              <div className="font-semibold text-indigo-300">External components / references</div>
              <ul className="mt-2 list-disc space-y-1 pl-5 text-slate-400">
                <li><code>mini_gpt.ipynb</code> — preserved original notebook (Sebastian Raschka's "Building a Large Language Model from Scratch" GPT-2 implementation)</li>
                <li><code>the_verdict.txt</code> — bundled public-domain training corpus</li>
                <li><code>tiktoken</code> (gpt2 BPE encoder), PyTorch, FastAPI, React, Recharts, Tailwind</li>
                <li>No external pretrained model weights are loaded anywhere in the GPT path.</li>
              </ul>
            </div>
          </div>
          <div className="px-5 pb-5 text-[11px] text-slate-500">
            Currently active: <span className="font-mono text-slate-300">{activeModel?.path}</span>
          </div>
        </Card>
      )}
    </>
  )
}
