import React, { useCallback, useEffect, useState } from 'react'
import { FlaskConical, Play, Plus, Trash2, Upload } from 'lucide-react'
import {
  CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { del, get, post, formatNum } from '../lib/api'
import { Badge, Card, CardHeader, Empty, ErrorBox, Notice, PageHeader, Stat } from '../components/ui'
import { useApp } from '../App'

const EMPTY_GPT = {
  context_length: 128, emb_dim: 256, n_heads: 4, n_layers: 4, drop_rate: 0.1,
  qkv_bias: false, norm_type: 'rmsnorm', tie_weights: true, attn_impl: 'sdpa',
}
const EMPTY_TRAIN = {
  learning_rate: 0.001, batch_size: 8, epochs: 12, weight_decay: 0.1,
  optimizer: 'adamw', grad_accum_steps: 1, max_grad_norm: 1.0, warmup_steps: 5,
  scheduler: 'cosine', min_lr_ratio: 0.1, amp_dtype: 'auto', device: 'auto',
  seed: 42, train_ratio: 0.9, stride: 64, eval_every: 1,
}

export function Experiments() {
  const { refreshModel, setSection } = useApp()
  const [experiments, setExperiments] = useState<any[]>([])
  const [runs, setRuns] = useState<any[]>([])
  const [selected, setSelected] = useState<string | null>(null)
  const [detail, setDetail] = useState<any>(null)
  const [analytics, setAnalytics] = useState<any>({ runs: [], metrics: [], experiments: {} })
  const [showCreate, setShowCreate] = useState(false)
  const [form, setForm] = useState({ name: '', description: '', tags: '', start_training: false })
  const [gpt, setGpt] = useState<any>(EMPTY_GPT)
  const [train, setTrain] = useState<any>(EMPTY_TRAIN)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const [e, a] = await Promise.all([get('/api/experiments'), get('/api/analytics/metrics')])
      setExperiments(e.experiments); setRuns(e.runs); setAnalytics(a)
      if (selected) setDetail(await get(`/api/experiments/${selected}`))
    } catch (err: any) { setError(err.message) }
  }, [selected])

  useEffect(() => { refresh() }, [refresh])

  async function create() {
    setBusy(true); setError(null)
    try {
      const r = await post('/api/experiments', {
        name: form.name, description: form.description,
        tags: form.tags.split(',').map(s => s.trim()).filter(Boolean),
        gpt_config: gpt, training_params: train,
        start_training: form.start_training,
      })
      setSelected(r.experiment.id)
      setShowCreate(false)
      setForm({ name: '', description: '', tags: '', start_training: false })
      refresh()
    } catch (e: any) { setError(e.message) } finally { setBusy(false) }
  }

  async function remove(id: string) {
    if (!confirm('Delete this experiment and its run metadata? Saved checkpoint files remain on disk.')) return
    try { await del(`/api/experiments/${id}`); if (selected === id) setSelected(null); refresh() }
    catch (e: any) { setError(e.message) }
  }

  async function startRun(id: string) {
    try { await post(`/api/experiments/${id}/runs`, {}); refresh() }
    catch (e: any) { setError(e.message) }
  }

  async function loadCkpt(id: string) {
    try { await post('/api/model/load', { checkpoint_id: id, set_default: true }); await refreshModel(); setSection('playground') }
    catch (e: any) { setError(e.message) }
  }

  // Build multi-run comparison series from real logged metrics.
  const runIds = runs.slice(0, 4).map((r: any) => r.id)
  const compareData = runIds.length ? Array.from({ length: Math.max(1, ...runIds.map((id: string) =>
    analytics.metrics.filter((m: any) => m.run_id === id).length)) }, (_, i) => {
    const row: any = { epoch: i + 1 }
    runIds.forEach((id: string) => {
      const m = analytics.metrics.filter((x: any) => x.run_id === id)[i]
      row[id.slice(4, 10)] = m?.val_loss ?? null
    })
    return row
  }) : []

  return (
    <>
      <PageHeader
        title="Experiment Manager"
        description="Create reproducible experiments, persist hyperparameters in SQLite, track runs and checkpoints, and compare validation trajectories."
        badge="SQLite-backed"
      />
      {error && <div className="mb-5"><ErrorBox message={error} /></div>}

      <div className="mb-5 flex flex-wrap gap-2">
        <button className="btn-primary" onClick={() => setShowCreate(!showCreate)}>
          <Plus className="h-4 w-4" /> New experiment
        </button>
        <button className="btn-secondary" onClick={refresh}>Refresh</button>
      </div>

      {showCreate && (
        <Card className="mb-5">
          <CardHeader title="Configure experiment" subtitle="Hyperparameters are saved before any weights are trained"
            icon={<FlaskConical className="h-4 w-4" />} />
          <div className="space-y-4 p-5">
            <div className="grid gap-3 sm:grid-cols-2">
              <div><label className="label">Name</label>
                <input className="input" placeholder="e.g. RMSNorm 16M lr=1e-3" value={form.name}
                  onChange={e => setForm({ ...form, name: e.target.value })} /></div>
              <div><label className="label">Tags (comma separated)</label>
                <input className="input" placeholder="mps, amp, rmsnorm" value={form.tags}
                  onChange={e => setForm({ ...form, tags: e.target.value })} /></div>
            </div>
            <div><label className="label">Description</label>
              <input className="input" placeholder="What hypothesis does this run test?" value={form.description}
                onChange={e => setForm({ ...form, description: e.target.value })} /></div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {[
                ['emb_dim', 'Embedding dim'], ['n_layers', 'Blocks'], ['n_heads', 'Heads'], ['context_length', 'Context'],
              ].map(([key, label]) => (
                <div key={key}><label className="label">{label}</label>
                  <input type="number" className="input !py-2" value={gpt[key]}
                    onChange={e => setGpt({ ...gpt, [key]: Number(e.target.value) })} /></div>
              ))}
              {[
                ['learning_rate', 'Learning rate'], ['batch_size', 'Batch size'], ['epochs', 'Epochs'], ['seed', 'Seed'],
              ].map(([key, label]) => (
                <div key={key}><label className="label">{label}</label>
                  <input type="number" step={key === 'learning_rate' ? '0.0001' : '1'} className="input !py-2"
                    value={train[key]} onChange={e => setTrain({ ...train, [key]: Number(e.target.value) })} /></div>
              ))}
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input type="checkbox" checked={form.start_training}
                onChange={e => setForm({ ...form, start_training: e.target.checked })} />
              Start training immediately
            </label>
            <button className="btn-primary" onClick={create} disabled={busy || !form.name.trim()}>
              Save experiment{form.start_training ? ' & train' : ''}
            </button>
          </div>
        </Card>
      )}

      <div className="grid gap-5 lg:grid-cols-[1fr_420px]">
        <Card>
          <CardHeader title="Experiments" action={<Badge tone="indigo">{experiments.length} total</Badge>} />
          <div className="overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-surface-2 text-[10px] uppercase tracking-wider text-slate-500">
                <tr><th className="px-4 py-2.5">Name</th><th className="px-4 py-2.5">Config</th>
                  <th className="px-4 py-2.5">Status</th><th className="px-4 py-2.5">Runs</th><th className="px-4 py-2.5">Actions</th></tr>
              </thead>
              <tbody>
                {experiments.map((e: any) => (
                  <tr key={e.id} onClick={() => setSelected(e.id)}
                    className={`cursor-pointer border-t border-white/[0.04] hover:bg-white/[0.03] ${selected === e.id ? 'bg-indigo-500/10' : ''}`}>
                    <td className="px-4 py-3">
                      <div className="font-medium text-slate-100">{e.name}</div>
                      <div className="text-[10px] text-slate-500">{e.created_at?.slice(0, 16)}</div>
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-400">
                      {e.model_config.emb_dim}d · {e.model_config.n_layers}L · ctx{e.model_config.context_length}
                      <div>lr {e.training_config.learning_rate} · bs {e.training_config.batch_size}</div>
                    </td>
                    <td className="px-4 py-3"><Badge tone={e.status === 'completed' ? 'emerald' : e.status === 'failed' ? 'rose' : 'indigo'}>{e.status}</Badge></td>
                    <td className="px-4 py-3 font-mono text-slate-300">{runs.filter((r: any) => r.experiment_id === e.id).length}</td>
                    <td className="px-4 py-3" onClick={ev => ev.stopPropagation()}>
                      <button onClick={() => remove(e.id)} className="btn-ghost !p-1.5 !text-rose-400"><Trash2 className="h-3.5 w-3.5" /></button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {experiments.length === 0 && <div className="p-5"><Empty title="No experiments yet" hint="Create one to save a reproducible configuration." /></div>}
          </div>
        </Card>

        <Card>
          <CardHeader title="Experiment details" subtitle={selected ?? 'Select an experiment'} />
          <div className="space-y-3 p-5 text-xs">
            {!detail ? <Empty title="Select an experiment" /> : (
              <>
                <div className="font-medium text-slate-100">{detail.experiment.name}</div>
                <p className="text-slate-400">{detail.experiment.description || 'No description'}</p>
                <div className="flex flex-wrap gap-1.5">
                  {(detail.experiment.tags ?? []).map((t: string) => <Badge key={t} tone="slate">{t}</Badge>)}
                </div>
                <button className="btn-secondary w-full !py-2 !text-xs" onClick={() => startRun(detail.experiment.id)}>
                  <Play className="h-3.5 w-3.5" /> Run with saved config
                </button>
                <div className="pt-2 font-semibold text-slate-300">Runs ({detail.runs.length})</div>
                {detail.runs.map((r: any) => (
                  <div key={r.id} className="rounded-lg border border-white/[0.06] bg-surface-2/50 p-3">
                    <div className="flex justify-between"><span className="font-mono text-indigo-300">{r.id}</span>
                      <Badge tone={r.status === 'completed' ? 'emerald' : 'amber'}>{r.status}</Badge></div>
                    <div className="mt-1 text-slate-400">
                      Best val: <span className="font-mono text-cyan-300">{r.result?.best_val_loss?.toFixed(4) ?? '—'}</span>
                      {' · '}{r.started_at?.slice(11, 19)}
                    </div>
                  </div>
                ))}
                <div className="pt-2 font-semibold text-slate-300">Checkpoints ({detail.checkpoints.length})</div>
                {detail.checkpoints.slice(0, 8).map((c: any) => (
                  <div key={c.id} className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-surface-2/50 px-3 py-2">
                    <span className="font-mono text-slate-300">ep {c.epoch} · val {c.val_loss?.toFixed(3) ?? '—'}</span>
                    <button onClick={() => loadCkpt(c.id)} className="btn-ghost !p-1 !text-[11px]">
                      <Upload className="h-3 w-3" /> Load
                    </button>
                  </div>
                ))}
              </>
            )}
          </div>
        </Card>
      </div>

      <Card className="mt-5">
        <CardHeader title="Experiment comparison" subtitle="Validation loss trajectories across recent runs (real logged metrics)"
          action={<Badge tone="cyan">{runIds.length} runs</Badge>} />
        <div className="p-5">
          {compareData.length === 0 ? <Empty title="No metric history to compare yet" /> : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={compareData}>
                  <CartesianGrid stroke="#1e2638" strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} />
                  <Tooltip contentStyle={{ background: '#141925', border: '1px solid #2a3348', borderRadius: 10, fontSize: 12 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {runIds.map((id, i) => (
                    <Line key={id} type="monotone" dataKey={id.slice(4, 10)}
                      name={`${id.slice(4, 10)} · ${analytics.experiments[runs.find((r: any) => r.id === id)?.experiment_id] ?? 'run'}`}
                      stroke={['#818cf8', '#22d3ee', '#34d399', '#fbbf24'][i]} strokeWidth={2}
                      dot={false} connectNulls />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </Card>
      <div className="mt-5"><Notice>All experiment metrics come from real training passes on the bundled corpus. No synthetic or benchmark scores are generated.</Notice></div>
    </>
  )
}
