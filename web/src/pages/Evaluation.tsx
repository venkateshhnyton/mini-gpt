import React, { useState } from 'react'
import { Gauge, Play, ShieldAlert } from 'lucide-react'
import { post, formatNum } from '../lib/api'
import { Badge, Card, CardHeader, ErrorBox, Notice, PageHeader, Stat } from '../components/ui'

export function Evaluation() {
  const [prompts, setPrompts] = useState('Every effort moves you\n"I had always thought"')
  const [benchmark, setBenchmark] = useState(true)
  const [compareBaseline, setCompareBaseline] = useState(true)
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function run() {
    setBusy(true); setError(null)
    try {
      setData(await post('/api/evaluate', {
        benchmark, compare_baseline: compareBaseline,
        prompts: prompts.split('\n').map(s => s.trim()).filter(Boolean),
        max_new_tokens: 40, benchmark_iterations: 10,
      }))
    } catch (e: any) { setError(e.message) } finally { setBusy(false) }
  }

  const ev = data?.evaluation
  const bench = data?.benchmark
  const comp = data?.comparison

  return (
    <>
      <PageHeader
        title="Model Evaluation Laboratory"
        description="Reproducible cross-entropy, perplexity, generation comparisons, and real hardware latency benchmarks — with explicit limitations for a small educational model."
        badge="No fabricated scores"
      />
      {error && <div className="mb-5"><ErrorBox message={error} /></div>}

      <Card className="mb-5">
        <CardHeader title="Evaluation configuration" icon={<Gauge className="h-4 w-4" />} />
        <div className="grid gap-4 p-5 lg:grid-cols-[1fr_auto]">
          <div>
            <label className="label">Comparison prompts (one per line)</label>
            <textarea className="input min-h-[70px] font-mono text-xs" value={prompts}
              onChange={e => setPrompts(e.target.value)} />
          </div>
          <div className="flex flex-col justify-center gap-3 text-xs text-slate-300">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={benchmark} onChange={e => setBenchmark(e.target.checked)} />
              Run inference benchmark (real latency)
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={compareBaseline} onChange={e => setCompareBaseline(e.target.checked)} />
              Compare against baseline-initialized model
            </label>
            <button className="btn-primary" onClick={run} disabled={busy}>
              <Play className="h-4 w-4" /> {busy ? 'Evaluating…' : 'Run evaluation'}
            </button>
          </div>
        </div>
      </Card>

      {ev && (
        <>
          <div className="mb-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Stat label="Train cross-entropy" value={ev.train_loss?.toFixed(4)} accent="indigo" />
            <Stat label="Validation cross-entropy" value={ev.val_loss?.toFixed(4)} accent="cyan" />
            <Stat label="Validation perplexity" value={ev.val_perplexity ? formatNum(ev.val_perplexity) : '> e²⁰'}
              sub={`evaluated over ${formatNum(ev.val_tokens)} target tokens`} accent="emerald" />
            <Stat label="Model parameters" value={formatNum(ev.parameters)} sub={`${ev.device} · AMP ${ev.amp_dtype}`} accent="amber" />
          </div>

          {bench && (
            <Card className="mb-5">
              <CardHeader title="Inference benchmark"
                subtitle={bench.method} />
              <div className="grid gap-4 p-5 sm:grid-cols-4 text-xs">
                <div><div className="label">Mean forward latency</div><div className="font-mono text-lg text-cyan-300">{bench.mean_forward_ms} ms</div></div>
                <div><div className="label">Throughput</div><div className="font-mono text-lg text-emerald-300">{formatNum(bench.tokens_per_second)} tok/s</div></div>
                <div><div className="label">Configuration</div><div className="font-mono text-slate-200">batch {bench.batch_size} × seq {bench.seq_len}</div></div>
                <div><div className="label">Iterations</div><div className="font-mono text-slate-200">{bench.iterations}</div></div>
              </div>
            </Card>
          )}

          {comp && (
            <Card className="mb-5">
              <CardHeader title="Baseline vs active checkpoint"
                subtitle="Identical data split and decoding parameters" />
              <div className="p-5 overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="text-[10px] uppercase tracking-wider text-slate-500">
                    <tr><th className="py-2">Model</th><th className="py-2">Val loss</th>
                      <th className="py-2">Val PPL</th><th className="py-2">Parameters</th></tr>
                  </thead>
                  <tbody>
                    <tr className="border-t border-white/[0.05]">
                      <td className="py-2.5 text-slate-300">Fresh baseline init (same config)</td>
                      <td className="py-2.5 font-mono text-slate-300">{comp.baseline.val_loss?.toFixed(4)}</td>
                      <td className="py-2.5 font-mono text-slate-300">{comp.baseline.val_perplexity ? formatNum(comp.baseline.val_perplexity) : '>'}</td>
                      <td className="py-2.5 font-mono text-slate-400">{formatNum(comp.baseline.parameters)}</td>
                    </tr>
                    <tr className="border-t border-white/[0.05]">
                      <td className="py-2.5 text-slate-100">Active trained checkpoint</td>
                      <td className="py-2.5 font-mono text-cyan-300">{comp.improved.val_loss?.toFixed(4)}</td>
                      <td className="py-2.5 font-mono text-cyan-300">{comp.improved.val_perplexity ? formatNum(comp.improved.val_perplexity) : '>'}</td>
                      <td className="py-2.5 font-mono text-slate-400">{formatNum(comp.improved.parameters)}</td>
                    </tr>
                  </tbody>
                </table>
                <div className="mt-4 flex items-center gap-2">
                  <Badge tone={comp.val_loss_delta < 0 ? 'emerald' : 'amber'}>
                    Δ val loss {comp.val_loss_delta > 0 ? '+' : ''}{comp.val_loss_delta.toFixed(4)}
                  </Badge>
                  <span className="text-[11px] text-slate-500">Negative delta = trained checkpoint beats random init.</span>
                </div>

                <div className="mt-5 grid gap-4 md:grid-cols-2">
                  {['baseline', 'improved'].map((key) => (
                    <div key={key}>
                      <div className="label">{key === 'baseline' ? 'Random init generation' : 'Trained checkpoint generation'}</div>
                      {(comp.generations[key] ?? []).map((g: any, i: number) => (
                        <div key={i} className="mb-2 rounded-xl border border-white/[0.06] bg-surface-2/50 p-3">
                          <div className="text-[11px] text-slate-500">Prompt: {g.prompt}</div>
                          <div className="mt-1.5 whitespace-pre-wrap font-mono text-xs text-slate-200">{g.generated_text || '(empty)'}</div>
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              </div>
            </Card>
          )}

          <Card className="mb-5">
            <CardHeader title="Evaluation limitations" icon={<ShieldAlert className="h-4 w-4" />} />
            <div className="space-y-2 p-5 text-xs text-amber-200/90">
              {(data?.limitations ?? []).map((l: string, i: number) => (
                <div key={i} className="flex gap-2"><span className="font-mono text-amber-400">{i + 1}.</span><span>{l}</span></div>
              ))}
            </div>
          </Card>
        </>
      )}
      {!ev && <Notice tone="indigo">Run evaluation to compute exact loss, perplexity, and latency from the active checkpoint. Nothing is pre-filled or estimated.</Notice>}
    </>
  )
}
