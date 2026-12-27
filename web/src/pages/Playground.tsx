import React, { useEffect, useRef, useState } from 'react'
import { Columns2, History, Play, Sparkles, Square, Trash2, Zap } from 'lucide-react'
import { get, post, formatDuration } from '../lib/api'
import { Badge, Card, CardHeader, Empty, ErrorBox, Notice, PageHeader, Slider } from '../components/ui'
import { useApp } from '../App'

type Params = {
  prompt: string
  max_new_tokens: number
  temperature: number
  top_k: number
  top_p: number
  repetition_penalty: number
  method: 'greedy' | 'multinomial'
  seed: number | null
  stop_sequences: string[]
  checkpoint_id?: string | null
}

const DEFAULT_PARAMS: Params = {
  prompt: 'Every effort moves you',
  max_new_tokens: 80,
  temperature: 0.8,
  top_k: 40,
  top_p: 0.9,
  repetition_penalty: 1.0,
  method: 'multinomial',
  seed: 42,
  stop_sequences: [],
}

async function streamGenerate(params: Params, onToken: (piece: string) => void, signal?: AbortSignal) {
  const res = await fetch('/api/generate/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  })
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail || `${res.status} ${res.statusText}`)
  }
  const reader = res.body?.getReader()
  if (!reader) throw new Error('Streaming not supported by browser')
  const decoder = new TextDecoder()
  let buffer = ''
  let final: any = null
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() ?? ''
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue
      const item = JSON.parse(line.slice(6))
      if (item.type === 'token') onToken(item.piece)
      if (item.type === 'done') final = item.result
      if (item.type === 'error') throw new Error(item.message)
    }
  }
  return final
}

export function Playground() {
  const { activeModel } = useApp()
  const [params, setParams] = useState<Params>(DEFAULT_PARAMS)
  const [streaming, setStreaming] = useState(true)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [output, setOutput] = useState<string>('')
  const [result, setResult] = useState<any>(null)
  const [compareMode, setCompareMode] = useState(false)
  const [variantB, setVariantB] = useState<Params>({ ...DEFAULT_PARAMS, temperature: 1.15, top_k: 80, top_p: 0.98, repetition_penalty: 1.15, seed: 7 })
  const [comparison, setComparison] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  const [checkpoints, setCheckpoints] = useState<any[]>([])
  const abortRef = useRef<AbortController | null>(null)

  const loadHistory = () => get('/api/generate/history?limit=25').then(d => setHistory(d.history)).catch(() => {})
  useEffect(() => { loadHistory(); get('/api/model/checkpoints').then(d => setCheckpoints(d.checkpoints)).catch(() => {}) }, [])

  const set = <K extends keyof Params>(k: K, v: Params[K]) => setParams(p => ({ ...p, [k]: v }))

  async function run() {
    abortRef.current = new AbortController()
    setBusy(true); setError(null); setOutput(''); setResult(null)
    try {
      if (streaming) {
        const final = await streamGenerate(params, (piece) => setOutput(prev => prev + piece), abortRef.current.signal)
        setResult(final); setOutput(final?.generated_text ?? '')
      } else {
        const r = await post('/api/generate', params)
        setResult(r); setOutput(r.generated_text)
      }
      loadHistory()
    } catch (e: any) {
      if (e.name !== 'AbortError') setError(e.message)
    } finally {
      setBusy(false)
      abortRef.current = null
    }
  }

  async function runCompare() {
    setBusy(true); setError(null); setComparison(null)
    try {
      const r = await post('/api/generate/compare', {
        prompt: params.prompt,
        variants: [
          { ...params, prompt: params.prompt },
          { ...variantB, prompt: params.prompt },
        ],
      })
      setComparison(r)
      loadHistory()
    } catch (e: any) { setError(e.message) } finally { setBusy(false) }
  }

  return (
    <>
      <PageHeader
        title="GPT Playground"
        description="Interactive decoding from your actual Mini GPT checkpoint. Stream tokens, tune sampling distributions, and compare configurations side by side."
        badge="KV-cached decoding"
      />

      {!activeModel?.metadata?.trained && (
        <div className="mb-5"><Notice tone="amber">
          Active model has <strong>randomly initialized weights</strong> — text will be incoherent until you
          train or load a checkpoint. Visit the Training Dashboard or Settings.
        </Notice></div>
      )}
      {error && <div className="mb-5"><ErrorBox message={error} /></div>}

      <div className="mb-5 flex flex-wrap items-center gap-2">
        <button className={!compareMode ? 'btn-primary' : 'btn-secondary'} onClick={() => setCompareMode(false)}>
          <Sparkles className="h-4 w-4" /> Single generation
        </button>
        <button className={compareMode ? 'btn-primary' : 'btn-secondary'} onClick={() => setCompareMode(true)}>
          <Columns2 className="h-4 w-4" /> Side-by-side comparison
        </button>
        <div className="ml-auto flex items-center gap-2">
          <label className="text-xs text-slate-400">Checkpoint</label>
          <select className="input !w-auto !py-1.5 !text-xs"
            value={params.checkpoint_id ?? ''}
            onChange={e => set('checkpoint_id', e.target.value || null)}>
            <option value="">Active model ({activeModel?.path?.split('/').pop() ?? 'default'})</option>
            {checkpoints.map(c => <option key={c.id} value={c.id}>
              {c.filename ? `${c.filename} · ` : ''}{c.epoch ? `ep${c.epoch} · ` : ''}val {c.val_loss?.toFixed(3) ?? '—'}
            </option>)}
          </select>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-[390px_1fr]">
        {/* Controls */}
        <Card className="self-start">
          <CardHeader title="Decoding parameters" subtitle="Every control affects real logits" icon={<Zap className="h-4 w-4" />} />
          <div className="space-y-4 p-5">
            <div>
              <label className="label">Prompt</label>
              <textarea className="input min-h-[84px] resize-y" value={params.prompt}
                onChange={e => set('prompt', e.target.value)} placeholder="Every effort moves you" />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <button className={params.method === 'multinomial' ? 'btn-primary !py-2 !text-xs' : 'btn-secondary !py-2 !text-xs'}
                onClick={() => set('method', 'multinomial')}>Multinomial</button>
              <button className={params.method === 'greedy' ? 'btn-primary !py-2 !text-xs' : 'btn-secondary !py-2 !text-xs'}
                onClick={() => set('method', 'greedy')}>Greedy (argmax)</button>
            </div>

            <Slider label="Max new tokens" value={params.max_new_tokens} min={1} max={256} step={1}
              onChange={v => set('max_new_tokens', v)} />
            <Slider label="Temperature" value={params.temperature} min={0} max={2} step={0.05}
              onChange={v => set('temperature', v)} format={v => v === 0 ? '0 (greedy)' : v.toFixed(2)}
              hint="Lower = sharper distribution; higher = more diverse." />
            <Slider label="Top-K" value={params.top_k} min={0} max={200} step={1}
              onChange={v => set('top_k', v)} format={v => v === 0 ? 'off' : String(v)} />
            <Slider label="Top-P (nucleus)" value={params.top_p} min={0.05} max={1} step={0.01}
              onChange={v => set('top_p', v)} format={v => v.toFixed(2)} />
            <Slider label="Repetition penalty" value={params.repetition_penalty} min={1} max={2} step={0.05}
              onChange={v => set('repetition_penalty', v)} format={v => v.toFixed(2)}
              hint="Penalizes tokens seen in the last 64 generated tokens." />

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="label">Seed</label>
                <input type="number" className="input !py-2" value={params.seed ?? ''}
                  placeholder="random" onChange={e => set('seed', e.target.value ? Number(e.target.value) : null)} />
              </div>
              <div>
                <label className="label">Stop sequence</label>
                <input className="input !py-2" value={params.stop_sequences[0] ?? ''}
                  placeholder='e.g. "\n\n"' onChange={e => set('stop_sequences', e.target.value ? [e.target.value] : [])} />
              </div>
            </div>

            <div className="flex items-center justify-between rounded-xl border border-white/[0.06] bg-surface-2/50 px-3 py-2">
              <span className="text-xs text-slate-300">Stream tokens (SSE)</span>
              <button onClick={() => setStreaming(!streaming)}
                className={`h-5 w-9 rounded-full transition ${streaming ? 'bg-indigo-500' : 'bg-surface-4'}`}>
                <span className={`block h-4 w-4 rounded-full bg-white transition-transform ${streaming ? 'translate-x-4' : 'translate-x-0.5'}`} />
              </button>
            </div>

            <button onClick={compareMode ? runCompare : run} disabled={busy || !params.prompt.trim()}
              className="btn-primary w-full">
              {busy ? <><Square className="h-4 w-4" /> Generating…</> : <><Play className="h-4 w-4" /> {compareMode ? 'Compare configurations' : 'Generate'}</>}
            </button>
            {busy && <button onClick={() => abortRef.current?.abort()} className="btn-secondary w-full !text-xs">Cancel request</button>}
          </div>
        </Card>

        {/* Output */}
        <div className="space-y-5">
          {!compareMode ? (
            <Card>
              <CardHeader title="Generated continuation"
                subtitle={result ? `${result.generated_ids?.length ?? 0} tokens · ${result.tokens_per_second} tok/s · ${formatDuration(result.elapsed_seconds)}` : 'Ready'}
                action={result && <Badge tone={result.finish_reason === 'length' ? 'indigo' : 'emerald'}>{result.finish_reason}</Badge>} />
              <div className="p-5">
                <div className="rounded-xl border border-white/[0.06] bg-surface-0/70 p-4">
                  <div className="mb-2 text-[10px] uppercase tracking-wider text-slate-600">Prompt</div>
                  <div className="whitespace-pre-wrap font-mono text-xs text-slate-400">{params.prompt}</div>
                  <div className="my-3 border-t border-white/[0.06]" />
                  <div className="mb-2 text-[10px] uppercase tracking-wider text-slate-600">Model continuation</div>
                  <div className="min-h-[140px] whitespace-pre-wrap font-mono text-sm leading-relaxed text-slate-100">
                    {output || <span className="text-slate-600">{busy ? 'Streaming…' : 'Run generation to see real model output.'}</span>}
                    {busy && <span className="ml-0.5 inline-block h-4 w-1.5 animate-pulse bg-indigo-400 align-middle" />}
                  </div>
                </div>
                {result?.step_entropies?.length > 0 && (
                  <div className="mt-4">
                    <div className="mb-1.5 text-[11px] text-slate-500">
                      Mean token entropy: <span className="font-mono text-cyan-300">
                        {(result.step_entropies.reduce((a: number, b: number) => a + b, 0) / result.step_entropies.length).toFixed(3)} nats
                      </span>
                      {' · '}Range: {Math.min(...result.step_entropies).toFixed(2)} – {Math.max(...result.step_entropies).toFixed(2)}
                    </div>
                  </div>
                )}
              </div>
            </Card>
          ) : (
            <div className="space-y-4">
              <Card>
                <CardHeader title="Variant B parameters" subtitle="Variant A uses the controls on the left" />
                <div className="grid gap-4 p-5 sm:grid-cols-2">
                  <Slider label="B · Temperature" value={variantB.temperature} min={0} max={2} step={0.05}
                    onChange={v => setVariantB(p => ({ ...p, temperature: v }))} format={v => v.toFixed(2)} />
                  <Slider label="B · Top-K" value={variantB.top_k} min={0} max={200} step={1}
                    onChange={v => setVariantB(p => ({ ...p, top_k: v }))} />
                  <Slider label="B · Top-P" value={variantB.top_p} min={0.05} max={1} step={0.01}
                    onChange={v => setVariantB(p => ({ ...p, top_p: v }))} format={v => v.toFixed(2)} />
                  <Slider label="B · Repetition penalty" value={variantB.repetition_penalty} min={1} max={2} step={0.05}
                    onChange={v => setVariantB(p => ({ ...p, repetition_penalty: v }))} format={v => v.toFixed(2)} />
                  <div>
                    <label className="label">B · Method</label>
                    <select className="input !py-2" value={variantB.method}
                      onChange={e => setVariantB(p => ({ ...p, method: e.target.value as any }))}>
                      <option value="multinomial">Multinomial</option><option value="greedy">Greedy</option>
                    </select>
                  </div>
                  <div>
                    <label className="label">B · Seed</label>
                    <input type="number" className="input !py-2" value={variantB.seed ?? ''}
                      onChange={e => setVariantB(p => ({ ...p, seed: e.target.value ? Number(e.target.value) : null }))} />
                  </div>
                </div>
              </Card>
              <div className="grid gap-4 md:grid-cols-2">
                {(comparison?.variants ?? []).length === 0 ? (
                  <div className="md:col-span-2"><Empty title="Run a comparison to inspect two sampling configurations" hint="Both variants use the same prompt and checkpoint." /></div>
                ) : comparison.variants.map((v: any, i: number) => (
                  <Card key={i}>
                    <CardHeader title={i === 0 ? 'Variant A' : 'Variant B'} subtitle={v.label}
                      action={<Badge tone="indigo">{v.tokens_per_second} tok/s</Badge>} />
                    <div className="p-4 whitespace-pre-wrap font-mono text-sm leading-relaxed text-slate-100 min-h-[160px]">
                      {v.generated_text}
                    </div>
                  </Card>
                ))}
              </div>
            </div>
          )}

          <Card>
            <CardHeader title="Generation history" subtitle="Persisted in SQLite"
              action={<button onClick={loadHistory} className="btn-ghost !py-1 !text-xs"><History className="h-3.5 w-3.5" /> Refresh</button>} />
            <div className="max-h-64 overflow-y-auto p-3">
              {history.length === 0 ? <Empty title="No generations yet" /> : history.map((h: any) => (
                <div key={h.id} className="mb-2 rounded-xl border border-white/[0.05] bg-surface-2/50 p-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-medium text-slate-200">{h.prompt}</span>
                    <span className="mono text-slate-500 shrink-0">{h.created_at?.slice(11, 19)}</span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 font-mono text-[11px] text-slate-400">{h.generated_text}</p>
                  <div className="mt-1.5 flex items-center gap-2 text-[10px] text-slate-500">
                    <span>T={h.params?.temperature}</span><span>k={h.params?.top_k}</span>
                    <span>p={h.params?.top_p}</span><span>pen={h.params?.repetition_penalty}</span>
                    <span>{h.result?.finish_reason}</span>
                  </div>
                </div>
              ))}
            </div>
          </Card>
        </div>
      </div>
    </>
  )
}
