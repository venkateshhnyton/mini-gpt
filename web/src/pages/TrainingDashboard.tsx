import React, { useCallback, useEffect, useState } from 'react'
import { BarChart3, Download, Play, RefreshCw, Square, Upload } from 'lucide-react'
import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { get, post, formatDuration, formatNum } from '../lib/api'
import { Badge, Card, CardHeader, ErrorBox, Loading, Notice, PageHeader, Slider, Stat } from '../components/ui'
import { useApp } from '../App'

const DEFAULT_MODEL = {
  context_length: 128, emb_dim: 256, n_heads: 4, n_layers: 4, drop_rate: 0.1,
  qkv_bias: false, norm_type: 'rmsnorm', tie_weights: true, attn_impl: 'sdpa',
}
const DEFAULT_TRAIN = {
  learning_rate: 0.001, batch_size: 8, epochs: 20, weight_decay: 0.1,
  optimizer: 'adamw', grad_accum_steps: 1, max_grad_norm: 1.0, warmup_steps: 5,
  scheduler: 'cosine', min_lr_ratio: 0.1, amp_dtype: 'auto', device: 'auto',
  seed: 42, train_ratio: 0.9, stride: 64, eval_every: 1, save_every_epochs: 0,
}

export function TrainingDashboard() {
  const { hardware, refreshModel, setSection } = useApp()
  const [presets, setPresets] = useState<any>(null)
  const [preset, setPreset] = useState('micro')
  const [modelCfg, setModelCfg] = useState<any>(DEFAULT_MODEL)
  const [trainCfg, setTrainCfg] = useState<any>(DEFAULT_TRAIN)
  const [jobId, setJobId] = useState<string | null>(null)
  const [job, setJob] = useState<any>(null)
  const [analytics, setAnalytics] = useState<any>(null)
  const [checkpoints, setCheckpoints] = useState<any[]>([])
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const [a, c] = await Promise.all([get('/api/analytics/metrics'), get('/api/model/checkpoints')])
      setAnalytics(a); setCheckpoints(c.checkpoints)
    } catch (e: any) { setError(e.message) }
  }, [])

  useEffect(() => { get('/api/presets').then(setPresets).catch(() => {}); refresh() }, [refresh])

  useEffect(() => {
    if (!jobId) return
    const poll = async () => {
      try {
        const j = await get(`/api/train/status/${jobId}`)
        setJob(j)
        if (j.status === 'completed' || j.status === 'failed' || j.status === 'cancelled') {
          setJobId(null)
          refresh(); refreshModel()
        }
      } catch (e: any) { setError(e.message) }
    }
    poll()
    const id = setInterval(poll, 1200)
    return () => clearInterval(id)
  }, [jobId, refresh, refreshModel])

  function choosePreset(name: string) {
    setPreset(name)
    if (presets?.[name]) {
      const { vocab_size, ...rest } = presets[name]
      setModelCfg({
        context_length: rest.context_length, emb_dim: rest.emb_dim,
        n_heads: rest.n_heads, n_layers: rest.n_layers, drop_rate: rest.drop_rate,
        qkv_bias: rest.qkv_bias, norm_type: rest.norm_type,
        tie_weights: rest.tie_weights, attn_impl: rest.attn_impl,
      })
      setTrainCfg((c: any) => ({ ...c, stride: Math.max(8, Math.floor(rest.context_length / 2)) }))
    }
  }

  async function start() {
    setBusy(true); setError(null)
    try {
      const r = await post('/api/train', { model_config: modelCfg, training_config: trainCfg })
      setJob(r.job); setJobId(r.job.id)
    } catch (e: any) { setError(e.message) } finally { setBusy(false) }
  }

  async function cancel() {
    if (!jobId) return
    await post(`/api/train/cancel/${jobId}`)
  }

  async function loadCheckpoint(id: string) {
    try {
      await post('/api/model/load', { checkpoint_id: id, set_default: true })
      await refreshModel()
      setSection('playground')
    } catch (e: any) { setError(e.message) }
  }

  const runs = analytics?.runs ?? []
  const selectedRun = runs.find((r: any) => r.id === selectedRunId)
    ?? runs.find((r: any) => r.id === job?.run_id) ?? runs[0]
  const metrics = analytics?.metrics?.filter((m: any) => m.run_id === selectedRun?.id) ?? []
  const chartData = metrics.map((m: any) => ({
    epoch: m.epoch, train: m.train_loss, val: m.val_loss,
    train_ppl: m.train_perplexity, val_ppl: m.val_perplexity,
    lr: m.learning_rate,
  }))

  return (
    <>
      <PageHeader
        title="Training Dashboard"
        description="Configure and run real training on MPS/CUDA/CPU with AMP, gradient clipping, cosine LR scheduling, checkpointing, and live loss analytics."
        badge={hardware?.device?.toUpperCase()}
      />
      {error && <div className="mb-5"><ErrorBox message={error} onRetry={refresh} /></div>}
      {hardware?.device === 'mps' && (
        <div className="mb-5"><Notice>
          Apple Silicon MPS uses unified memory. Start with <strong>micro</strong> (16M) or <strong>small</strong> (30M)
          presets; the 124M GPT-2 Small preset needs a smaller batch and longer runtime. Training is single-worker to protect memory.
        </Notice></div>
      )}

      <div className="grid gap-5 lg:grid-cols-[380px_1fr]">
        <Card className="self-start">
          <CardHeader title="Run configuration" icon={<Play className="h-4 w-4" />} />
          <div className="space-y-4 p-5">
            <div>
              <label className="label">Model preset</label>
              <select className="input" value={preset} onChange={e => choosePreset(e.target.value)}>
                {Object.keys(presets ?? { micro: 1 }).map(k => <option key={k} value={k}>{k}</option>)}
              </select>
              {presets?.[preset] && (
                <div className="mt-1.5 text-[11px] text-slate-500">
                  {formatNum(presets[preset].params_active)} active params · est. {presets[preset].memory_fp32_amp_gb?.total_approx} GB @ batch 2
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div><label className="label">Embedding dim</label>
                <input type="number" className="input !py-2" value={modelCfg.emb_dim}
                  onChange={e => setModelCfg({ ...modelCfg, emb_dim: Number(e.target.value) })} /></div>
              <div><label className="label">Heads</label>
                <input type="number" className="input !py-2" value={modelCfg.n_heads}
                  onChange={e => setModelCfg({ ...modelCfg, n_heads: Number(e.target.value) })} /></div>
              <div><label className="label">Blocks</label>
                <input type="number" className="input !py-2" value={modelCfg.n_layers}
                  onChange={e => setModelCfg({ ...modelCfg, n_layers: Number(e.target.value) })} /></div>
              <div><label className="label">Context length</label>
                <input type="number" className="input !py-2" value={modelCfg.context_length}
                  onChange={e => setModelCfg({ ...modelCfg, context_length: Number(e.target.value) })} /></div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div><label className="label">Learning rate</label>
                <input type="number" step="0.0001" className="input !py-2" value={trainCfg.learning_rate}
                  onChange={e => setTrainCfg({ ...trainCfg, learning_rate: Number(e.target.value) })} /></div>
              <div><label className="label">Batch size</label>
                <input type="number" className="input !py-2" value={trainCfg.batch_size}
                  onChange={e => setTrainCfg({ ...trainCfg, batch_size: Number(e.target.value) })} /></div>
              <div><label className="label">Epochs</label>
                <input type="number" className="input !py-2" value={trainCfg.epochs}
                  onChange={e => setTrainCfg({ ...trainCfg, epochs: Number(e.target.value) })} /></div>
              <div><label className="label">Stride</label>
                <input type="number" className="input !py-2" value={trainCfg.stride ?? ''}
                  onChange={e => setTrainCfg({ ...trainCfg, stride: e.target.value ? Number(e.target.value) : null })} /></div>
              <div><label className="label">Optimizer</label>
                <select className="input !py-2" value={trainCfg.optimizer}
                  onChange={e => setTrainCfg({ ...trainCfg, optimizer: e.target.value })}>
                  <option value="adamw">AdamW</option><option value="sgd">SGD+momentum</option>
                </select></div>
              <div><label className="label">Scheduler</label>
                <select className="input !py-2" value={trainCfg.scheduler}
                  onChange={e => setTrainCfg({ ...trainCfg, scheduler: e.target.value })}>
                  <option value="cosine">Cosine</option><option value="linear">Linear</option><option value="constant">Constant</option>
                </select></div>
              <div><label className="label">AMP dtype</label>
                <select className="input !py-2" value={trainCfg.amp_dtype}
                  onChange={e => setTrainCfg({ ...trainCfg, amp_dtype: e.target.value })}>
                  <option value="auto">Auto</option><option value="float16">fp16</option>
                  <option value="bfloat16">bf16</option><option value="none">Disabled (fp32)</option>
                </select></div>
              <div><label className="label">Seed</label>
                <input type="number" className="input !py-2" value={trainCfg.seed}
                  onChange={e => setTrainCfg({ ...trainCfg, seed: Number(e.target.value) })} /></div>
            </div>

            <Slider label="Gradient clipping (max norm)" value={trainCfg.max_grad_norm} min={0.1} max={5} step={0.1}
              onChange={v => setTrainCfg({ ...trainCfg, max_grad_norm: v })} format={v => v.toFixed(1)} />
            <Slider label="Gradient accumulation steps" value={trainCfg.grad_accum_steps} min={1} max={8} step={1}
              onChange={v => setTrainCfg({ ...trainCfg, grad_accum_steps: v })} />

            {job && (
              <div className="rounded-xl border border-indigo-400/30 bg-indigo-500/10 p-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-indigo-200">Job {job.id}</span>
                  <Badge tone={job.status === 'completed' ? 'emerald' : job.status === 'failed' ? 'rose' : 'indigo'}>
                    {job.status}
                  </Badge>
                </div>
                {job.error && <p className="mt-2 text-rose-300">{job.error}</p>}
                {job.result && <p className="mt-2 text-slate-300">
                  Best val loss {job.result.best_val_loss?.toFixed(3)} · {formatDuration(job.result.total_seconds)}
                </p>}
              </div>
            )}

            <div className="flex gap-2">
              <button className="btn-primary flex-1" onClick={start} disabled={busy || !!jobId}>
                <Play className="h-4 w-4" /> {jobId ? 'Training…' : 'Start training'}
              </button>
              {jobId && <button className="btn-secondary" onClick={cancel}><Square className="h-4 w-4" /></button>}
            </div>
          </div>
        </Card>

        <div className="space-y-5">
          {(jobId || job?.status === 'running') && <Loading label="Training in progress — polling live metrics…" />}

          {runs.length > 0 && (
            <Card>
              <CardHeader title="Training & validation loss" subtitle={`Run ${selectedRun?.id ?? ''} · ${selectedRun?.status ?? ''}`}
                icon={<BarChart3 className="h-4 w-4" />}
                action={<select className="input !w-auto !py-1 !text-xs"
                  value={selectedRun?.id ?? ''}
                  onChange={e => setSelectedRunId(e.target.value)}>
                  {runs.slice(0, 12).map((r: any) => <option key={r.id} value={r.id}>
                    {r.id} · {r.status} · {r.training_config?.learning_rate} lr
                  </option>)}
                </select>} />
              <div className="p-5">
                {chartData.length === 0 ? <Loading /> : (
                  <div className="h-72">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData}>
                        <CartesianGrid stroke="#1e2638" strokeDasharray="3 3" />
                        <XAxis dataKey="epoch" stroke="#64748b" fontSize={11} />
                        <YAxis stroke="#64748b" fontSize={11} />
                        <Tooltip contentStyle={{ background: '#141925', border: '1px solid #2a3348', borderRadius: 10, fontSize: 12 }} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Line type="monotone" dataKey="train" name="Train loss" stroke="#818cf8" strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="val" name="Validation loss" stroke="#22d3ee" strokeWidth={2} strokeDasharray="4 3" dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </div>
            </Card>
          )}

          {chartData.length > 0 && (
            <div className="grid gap-5 md:grid-cols-2">
              <Card>
                <CardHeader title="Perplexity" subtitle="exp(cross-entropy) on train / validation" />
                <div className="h-56 p-4">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <CartesianGrid stroke="#1e2638" strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" stroke="#64748b" fontSize={11} />
                      <YAxis stroke="#64748b" fontSize={11} />
                      <Tooltip contentStyle={{ background: '#141925', border: '1px solid #2a3348', borderRadius: 10, fontSize: 12 }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line type="monotone" dataKey="train_ppl" name="Train PPL" stroke="#818cf8" strokeWidth={2} dot={false} connectNulls />
                      <Line type="monotone" dataKey="val_ppl" name="Val PPL" stroke="#34d399" strokeWidth={2} dot={false} connectNulls />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Card>
              <Card>
                <CardHeader title="Learning rate schedule" subtitle={`${selectedRun?.training_config?.scheduler ?? ''} with warmup`} />
                <div className="h-56 p-4">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <CartesianGrid stroke="#1e2638" strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" stroke="#64748b" fontSize={11} />
                      <YAxis stroke="#64748b" fontSize={11} tickFormatter={(v: number) => v.toExponential(1)} />
                      <Tooltip contentStyle={{ background: '#141925', border: '1px solid #2a3348', borderRadius: 10, fontSize: 12 }} />
                      <Line type="monotone" dataKey="lr" name="Learning rate" stroke="#fbbf24" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Card>
            </div>
          )}

          {selectedRun?.result && (
            <div className="grid gap-4 sm:grid-cols-4">
              <Stat label="Best val loss" value={selectedRun.result.best_val_loss?.toFixed(3)} accent="indigo" />
              <Stat label="Duration" value={formatDuration(selectedRun.result.total_seconds)} accent="cyan" />
              <Stat label="Tokens seen" value={formatNum(selectedRun.result.total_tokens)} accent="emerald" />
              <Stat label="Compute" value={selectedRun.result.device?.toUpperCase()} sub={`AMP ${selectedRun.result.amp_dtype}`} accent="amber" />
            </div>
          )}

          <Card>
            <CardHeader title="Checkpoints" subtitle="Real saved weights — load into the active model or download"
              action={<button onClick={refresh} className="btn-ghost !py-1 !text-xs"><RefreshCw className="h-3.5 w-3.5" /> Refresh</button>} />
            <div className="max-h-72 overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-surface-2 text-[10px] uppercase tracking-wider text-slate-500">
                  <tr><th className="px-4 py-2.5">Epoch</th><th className="px-4 py-2.5">Train loss</th>
                    <th className="px-4 py-2.5">Val loss</th><th className="px-4 py-2.5">Size</th><th className="px-4 py-2.5">Actions</th></tr>
                </thead>
                <tbody>
                  {checkpoints.slice(0, 30).map((c: any) => (
                    <tr key={c.id} className="border-t border-white/[0.04] hover:bg-white/[0.02]">
                      <td className="px-4 py-2 font-mono text-slate-200">{c.epoch ?? '—'} {c.is_best ? <Badge tone="emerald">best</Badge> : null}</td>
                      <td className="px-4 py-2 font-mono text-slate-300">{c.train_loss?.toFixed(4) ?? '—'}</td>
                      <td className="px-4 py-2 font-mono text-cyan-300">{c.val_loss?.toFixed(4) ?? '—'}</td>
                      <td className="px-4 py-2 font-mono text-slate-500">{formatNum(c.file_size_bytes)} B</td>
                      <td className="px-4 py-2 flex gap-1.5">
                        <button onClick={() => loadCheckpoint(c.id)} className="btn-secondary !px-2 !py-1 !text-[11px]">
                          <Upload className="h-3 w-3" /> Load
                        </button>
                        <a href={`/api/model/checkpoints/${c.id}/download`} className="btn-ghost !px-2 !py-1 !text-[11px]">
                          <Download className="h-3 w-3" />
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      </div>
    </>
  )
}
