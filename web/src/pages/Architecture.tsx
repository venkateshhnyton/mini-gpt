import React, { useEffect, useState } from 'react'
import { Boxes, Calculator, Cpu, Layers } from 'lucide-react'
import { get, post, formatNum } from '../lib/api'
import { Badge, Card, CardHeader, ErrorBox, Loading, Notice, PageHeader, Slider, Stat } from '../components/ui'

export function Architecture() {
  const [presets, setPresets] = useState<any>(null)
  const [preset, setPreset] = useState('micro')
  const [arch, setArch] = useState<any>(null)
  const [estimate, setEstimate] = useState<any>(null)
  const [batchSize, setBatchSize] = useState(4)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function loadArchitecture(p: string) {
    setBusy(true); setError(null)
    try { setArch(await post('/api/architecture', { preset: p })) }
    catch (e: any) { setError(e.message) }
    finally { setBusy(false) }
  }

  async function loadEstimate() {
    if (!arch?.summary) return
    const { summary } = arch
    try {
      setEstimate(await post('/api/estimate', { config: summary, batch_size: batchSize, amp: true }))
    } catch (e: any) { setError(e.message) }
  }

  useEffect(() => {
    get('/api/presets').then(setPresets).catch(() => {})
    loadArchitecture('micro')
  }, [])

  useEffect(() => { if (arch) loadEstimate() }, [arch, batchSize])

  const summary = arch?.summary

  return (
    <>
      <PageHeader
        title="Transformer Architecture Explorer"
        description="Inspect the actual GPT-2-style decoder blocks, tensor shapes, causal attention setup, and exact parameter accounting for any configuration."
        badge="From-scratch PyTorch"
      />
      {error && <div className="mb-5"><ErrorBox message={error} /></div>}

      <div className="mb-5 flex flex-wrap items-end gap-4">
        <div>
          <label className="label">Model preset</label>
          <select className="input !w-64" value={preset}
            onChange={e => { setPreset(e.target.value); loadArchitecture(e.target.value) }}>
            {Object.keys(presets ?? { micro: 1 }).map(k => <option key={k} value={k}>{k}</option>)}
          </select>
        </div>
        <div className="text-xs text-slate-500 pb-3">
          Presets are real model configurations; select one to compute exact shapes and parameter counts.
        </div>
      </div>

      {busy && !arch ? <Loading /> : arch && (
        <>
          <div className="mb-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Active parameters" value={formatNum(arch.trainable_parameters)}
              sub={`Untied: ${formatNum(summary.params_total)} · Tied: ${formatNum(summary.params_tied)}`} accent="indigo" />
            <Stat label="Transformer blocks" value={summary.n_layers}
              sub={`${summary.n_heads} heads × ${arch.attention.head_dim} dim/head`} accent="cyan" />
            <Stat label="Context / vocab" value={`${summary.context_length} / ${formatNum(summary.vocab_size)}`}
              sub="Positions / BPE tokens" accent="emerald" />
            <Stat label="Est. training memory" value={estimate ? `${estimate.memory.total_approx} GB` : '—'}
              sub={`At batch ${batchSize}, AMP fp16`} accent="amber" />
          </div>

          <div className="grid gap-5 lg:grid-cols-[1fr_380px]">
            <Card>
              <CardHeader title="Forward pass pipeline" subtitle="Real module sequence and output tensor shapes"
                icon={<Layers className="h-4 w-4" />}
                action={<Badge tone="indigo">{arch.forward_pass.length} stages</Badge>} />
              <div className="space-y-2 p-5">
                {arch.forward_pass.map((stage: any, i: number) => (
                  <div key={i} className="flex flex-wrap items-center gap-3 rounded-xl border border-white/[0.06] bg-surface-2/50 px-4 py-3">
                    <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-indigo-500/20 font-mono text-[11px] text-indigo-300">
                      {i + 1}
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-medium text-slate-200">{stage.stage}</div>
                      {stage.stage.includes('block 1') && (
                        <div className="mt-1 flex flex-wrap gap-1.5">
                          <Badge tone="slate">LayerNorm/RMSNorm</Badge>
                          <Badge tone="indigo">Causal Multi-Head Attention</Badge>
                          <Badge tone="cyan">Residual + Dropout</Badge>
                          <Badge tone="emerald">FFN 4× (GELU)</Badge>
                        </div>
                      )}
                    </div>
                    <span className="mono text-cyan-300">[{stage.shape.join(', ')}]</span>
                    <span className="mono text-slate-500 w-24 text-right">{formatNum(stage.params)} params</span>
                  </div>
                ))}
              </div>
            </Card>

            <div className="space-y-5">
              <Card>
                <CardHeader title="Parameter breakdown" icon={<Calculator className="h-4 w-4" />} />
                <div className="space-y-2.5 p-5 text-xs">
                  {Object.entries(arch.parameter_breakdown).map(([k, v]) => (
                    <div key={k} className="flex items-center justify-between border-b border-white/[0.04] pb-2 last:border-0">
                      <span className="text-slate-400">{k.replace('_', ' ')}</span>
                      <span className="font-mono text-slate-100">{formatNum(v as number)}</span>
                    </div>
                  ))}
                  <div className="flex justify-between pt-1 font-semibold">
                    <span className="text-indigo-300">Active (configured)</span>
                    <span className="font-mono text-indigo-300">{formatNum(arch.trainable_parameters)}</span>
                  </div>
                </div>
              </Card>

              <Card>
                <CardHeader title="Attention configuration" icon={<Cpu className="h-4 w-4" />} />
                <div className="space-y-2.5 p-5 text-xs">
                  {[
                    ['Heads', arch.attention.heads],
                    ['Head dimension', arch.attention.head_dim],
                    ['Scale √dₖ', arch.attention.scale],
                    ['Causal mask', `${arch.attention.causal_mask_shape.join(' × ')} (lower-triangular)`],
                    ['Kernel', arch.attention.implementation],
                    ['Normalization', summary.norm_type],
                    ['Weight tying', String(arch.weight_tied)],
                  ].map(([k, v]) => (
                    <div key={String(k)} className="flex justify-between border-b border-white/[0.04] pb-2 last:border-0">
                      <span className="text-slate-500">{k}</span><span className="font-mono text-slate-200">{String(v)}</span>
                    </div>
                  ))}
                </div>
              </Card>

              <Card>
                <CardHeader title="Memory estimator" subtitle="Pre-flight check for Apple Silicon" />
                <div className="space-y-4 p-5">
                  <Slider label="Training batch size" value={batchSize} min={1} max={32} step={1} onChange={setBatchSize} />
                  {estimate && (
                    <div className="space-y-1.5 text-xs">
                      {Object.entries(estimate.memory).map(([k, v]) => (
                        <div key={k} className="flex justify-between">
                          <span className="text-slate-500">{k}</span>
                          <span className="font-mono text-slate-200">{String(v)} GB</span>
                        </div>
                      ))}
                    </div>
                  )}
                  <Notice>Rough estimate, not a profiler. The 124M GPT-2 Small preset requires careful batch sizing on a 16 GB MacBook Air.</Notice>
                </div>
              </Card>
            </div>
          </div>
        </>
      )}
    </>
  )
}
