import React, { useEffect, useState } from 'react'
import { ArrowRight, Cpu, Database, HardDrive, Layers, ShieldCheck, Sparkles } from 'lucide-react'
import { useApp } from '../App'
import { get, formatNum } from '../lib/api'
import { Badge, Card, CardHeader, Notice, PageHeader, Stat } from '../components/ui'

export function Overview() {
  const { hardware, activeModel, setSection } = useApp()
  const [analytics, setAnalytics] = useState<any>(null)

  useEffect(() => {
    get('/api/analytics/metrics').then(setAnalytics).catch(() => {})
  }, [])

  const runs = analytics?.runs ?? []
  const best = runs.reduce((acc: any, r: any) => {
    const v = r.result?.best_val_loss
    return v !== undefined && v !== null && (acc === null || v < acc) ? v : acc
  }, null as number | null)

  return (
    <>
      <PageHeader
        title="LLM Engineering Laboratory"
        description="A from-scratch GPT-2 decoder-only Transformer implemented in PyTorch, extended into a full training, evaluation, visualization, and deployment workbench."
        badge="Mini GPT v0.1"
      />

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Active parameters" value={formatNum(activeModel?.parameters)}
          sub={activeModel?.config?.tie_weights ? 'Weight-tied embeddings' : 'Untied output head'} accent="indigo" />
        <Stat label="Context length" value={activeModel?.config?.context_length ?? '—'}
          sub={`${activeModel?.config?.n_layers ?? '—'} blocks · ${activeModel?.config?.n_heads ?? '—'} heads`} accent="cyan" />
        <Stat label="Compute device" value={hardware?.device?.toUpperCase() ?? '—'}
          sub={hardware?.device_name ?? ''} accent="emerald" />
        <Stat label="Best validation loss" value={best !== null ? best.toFixed(3) : '—'}
          sub={best !== null ? `Perplexity ≈ ${Math.exp(best).toFixed(0)}` : 'Run a training experiment'} accent="amber" />
      </div>

      <div className="mt-6 grid gap-5 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader title="Active model" subtitle="All outputs on this platform come from this PyTorch implementation"
            icon={<Layers className="h-4 w-4" />} />
          <div className="p-5">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={activeModel?.metadata?.trained ? 'emerald' : 'amber'}>
                {activeModel?.metadata?.trained ? 'Trained checkpoint' : 'Random initialization'}
              </Badge>
              <Badge tone="indigo">norm: {activeModel?.config?.norm_type}</Badge>
              <Badge tone="cyan">attention: {activeModel?.config?.attn_impl}</Badge>
              <Badge tone="slate">AMP: {hardware?.amp_dtype}</Badge>
            </div>
            <div className="mt-4 rounded-xl border border-white/[0.06] bg-surface-2/70 p-4 mono text-slate-300 break-all">
              {activeModel?.path}
            </div>
            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
              {[
                ['Embedding dim', activeModel?.config?.emb_dim],
                ['Blocks', activeModel?.config?.n_layers],
                ['Heads', activeModel?.config?.n_heads],
                ['Head dim', activeModel?.config?.emb_dim && activeModel?.config?.emb_dim / activeModel?.config?.n_heads],
              ].map(([k, v]) => (
                <div key={String(k)} className="rounded-lg border border-white/[0.05] bg-surface-2/40 p-3">
                  <div className="text-[10px] uppercase tracking-wider text-slate-500">{k}</div>
                  <div className="mt-1 font-mono text-sm text-slate-100">{v ?? '—'}</div>
                </div>
              ))}
            </div>
            {!activeModel?.metadata?.trained && (
              <div className="mt-4">
                <Notice tone="amber">
                  No trained checkpoint is selected. Generations from a randomly initialized model are
                  gibberish by design. Use <strong>Training Dashboard</strong> to train a real checkpoint,
                  or load an existing one in <strong>Settings</strong>.
                </Notice>
              </div>
            )}
          </div>
        </Card>

        <Card>
          <CardHeader title="Hardware profile" subtitle="Apple Silicon optimized"
            icon={<Cpu className="h-4 w-4" />} />
          <div className="space-y-3 p-5 text-xs">
            {[
              ['Device', hardware?.device_name],
              ['Unified / VRAM memory', hardware?.total_memory_gb ? `${hardware.total_memory_gb} GB` : '—'],
              ['MPS available', String(hardware?.mps_available)],
              ['CUDA available', String(hardware?.cuda_available)],
              ['Mixed precision', hardware?.amp_dtype],
              ['SDPA / Flash path', String(hardware?.sdpa_supported)],
              ['Recommended preset', hardware?.recommended_preset],
            ].map(([k, v]) => (
              <div key={String(k)} className="flex items-center justify-between border-b border-white/[0.04] pb-2 last:border-0">
                <span className="text-slate-500">{k}</span>
                <span className="font-mono text-slate-200">{String(v ?? '—')}</span>
              </div>
            ))}
            {hardware?.notes?.map((n: string, i: number) => (
              <p key={i} className="rounded-lg bg-amber-500/10 p-2.5 text-[11px] text-amber-200/90">{n}</p>
            ))}
          </div>
        </Card>
      </div>

      <div className="mt-6 grid gap-5 lg:grid-cols-3">
        <Card>
          <CardHeader title="Quick launch" icon={<Sparkles className="h-4 w-4" />} />
          <div className="grid gap-2 p-4">
            {[
              ['Generate text & compare sampling', 'playground'],
              ['Inspect GPT-2 BPE boundaries', 'tokenizer'],
              ['Explore real attention heatmaps', 'attention'],
              ['Train a checkpoint on MPS', 'training'],
              ['Run reproducible evaluation', 'evaluation'],
            ].map(([label, target]) => (
              <button key={target} onClick={() => setSection(target as any)}
                className="flex items-center justify-between rounded-xl border border-white/[0.05] bg-surface-2/50 px-3.5 py-2.5 text-left text-xs text-slate-300 transition hover:border-indigo-400/40 hover:bg-indigo-500/10 hover:text-white">
                {label}<ArrowRight className="h-3.5 w-3.5 text-accent-soft" />
              </button>
            ))}
          </div>
        </Card>

        <Card>
          <CardHeader title="Corpus & tokenizer" icon={<Database className="h-4 w-4" />} />
          <div className="space-y-3 p-5 text-xs">
            <div className="flex justify-between"><span className="text-slate-500">Training file</span><span className="font-mono text-slate-200">the_verdict.txt</span></div>
            <div className="flex justify-between"><span className="text-slate-500">Characters</span><span className="font-mono text-slate-200">20,480</span></div>
            <div className="flex justify-between"><span className="text-slate-500">GPT-2 tokens</span><span className="font-mono text-slate-200">5,146</span></div>
            <div className="flex justify-between"><span className="text-slate-500">Tokenizer</span><span className="font-mono text-slate-200">tiktoken · gpt2 (50,257)</span></div>
            <div className="flex justify-between"><span className="text-slate-500">Train / val split</span><span className="font-mono text-slate-200">90% / 10% (characters)</span></div>
            <Notice>Only 5,146 tokens — an educational corpus, not a pretraining dataset. Metrics are exact on this split, not public benchmark scores.</Notice>
          </div>
        </Card>

        <Card>
          <CardHeader title="Experiment activity" icon={<HardDrive className="h-4 w-4" />} />
          <div className="space-y-3 p-5 text-xs">
            <div className="flex justify-between"><span className="text-slate-500">Tracked experiments</span><span className="font-mono text-slate-200">{analytics?.experiments ? Object.keys(analytics.experiments).length : 0}</span></div>
            <div className="flex justify-between"><span className="text-slate-500">Completed / total runs</span><span className="font-mono text-slate-200">{runs.filter((r: any) => r.status === 'completed').length} / {runs.length}</span></div>
            <div className="flex justify-between"><span className="text-slate-500">Logged metric points</span><span className="font-mono text-slate-200">{analytics?.metrics?.length ?? 0}</span></div>
            <div className="mt-4 flex items-center gap-2 rounded-lg border border-emerald-400/20 bg-emerald-500/[0.06] p-3 text-emerald-300">
              <ShieldCheck className="h-4 w-4 shrink-0" />
              <span>No fabricated scores or external pretrained weights in the from-scratch model.</span>
            </div>
          </div>
        </Card>
      </div>
    </>
  )
}
