import React, { useCallback, useEffect, useState } from 'react'
import { FileText, Search, Settings as SettingsIcon, Trash2, Upload } from 'lucide-react'
import { api, get, post, put, del } from '../lib/api'
import { Badge, Card, CardHeader, ErrorBox, Notice, PageHeader } from '../components/ui'
import { useApp } from '../App'
import { EmbeddingScatter } from '../components/EmbeddingScatter'

export function Settings() {
  const { hardware, activeModel, refreshModel } = useApp()
  const [settings, setSettings] = useState<any>(null)
  const [checkpoints, setCheckpoints] = useState<any[]>([])
  const [error, setError] = useState<string | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const [docs, setDocs] = useState<any[]>([])
  const [docQuery, setDocQuery] = useState('')
  const [searchResult, setSearchResult] = useState<any>(null)
  const [embedText, setEmbedText] = useState('Every effort moves you Jack Gisburn picture London')
  const [embedding, setEmbedding] = useState<any>(null)

  const refresh = useCallback(async () => {
    const [s, c, d] = await Promise.all([
      get('/api/settings'), get('/api/model/checkpoints'), get('/api/documents'),
    ])
    setSettings(s); setCheckpoints(c.checkpoints); setDocs(d.documents)
  }, [])

  useEffect(() => { refresh().catch(e => setError(e.message)) }, [refresh])

  async function saveSettings(patch: any) {
    try { setSettings(await put('/api/settings', patch)); setMsg('Settings saved'); await refreshModel() }
    catch (e: any) { setError(e.message) }
  }

  async function importCheckpoint(file: File) {
    const fd = new FormData(); fd.append('file', file)
    setError(null); setMsg(null)
    try {
      const res = await fetch('/api/model/import', { method: 'POST', body: fd })
      const body = await res.json()
      if (!res.ok) throw new Error(body.detail || 'Import failed')
      setMsg(`Imported ${body.path} (${body.parameters?.toLocaleString()} params)`)
      await refresh(); await refreshModel()
    } catch (e: any) { setError(e.message) }
  }

  async function uploadDoc(file: File) {
    const fd = new FormData(); fd.append('file', file)
    setError(null); setMsg(null)
    try {
      const res = await fetch('/api/documents/upload', { method: 'POST', body: fd })
      const body = await res.json()
      if (!res.ok) throw new Error(body.detail || 'Upload failed')
      setMsg(`Indexed ${body.document.filename} (${body.document.chunk_count} chunks)`)
      const d = await get('/api/documents'); setDocs(d.documents)
    } catch (e: any) { setError(e.message) }
  }

  async function searchDocs() {
    if (!docQuery.trim()) return
    try { setSearchResult(await post('/api/documents/search', { query: docQuery, top_k: 5 })) }
    catch (e: any) { setError(e.message) }
  }

  async function projectEmbeddings() {
    try { setEmbedding(await post('/api/embeddings', { text: embedText })) }
    catch (e: any) { setError(e.message) }
  }

  return (
    <>
      <PageHeader
        title="Settings & Retrieval"
        description="Manage the active checkpoint, hardware preferences, optional local document retrieval, and real token-embedding projections."
        badge="System configuration"
      />
      {error && <div className="mb-5"><ErrorBox message={error} /></div>}
      {msg && <div className="mb-5 rounded-xl border border-emerald-400/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">{msg}</div>}

      <div className="grid gap-5 lg:grid-cols-2">
        <Card>
          <CardHeader title="Runtime settings" icon={<SettingsIcon className="h-4 w-4" />} />
          <div className="space-y-4 p-5 text-xs">
            <div>
              <label className="label">Default checkpoint</label>
              <select className="input !py-2" value={settings?.default_checkpoint ?? ''}
                onChange={e => saveSettings({ default_checkpoint: e.target.value || null })}>
                <option value="">In-memory random initialization</option>
                {checkpoints.map(c => <option key={c.id} value={c.path}>
                  {c.path.split('/').pop()} {c.val_loss != null ? `(val ${c.val_loss.toFixed(3)})` : ''}
                </option>)}
                <option value="artifacts/checkpoints/trained_mini.pt">artifacts/checkpoints/trained_mini.pt</option>
              </select>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div><label className="label">Preferred device</label>
                <select className="input !py-2" value={settings?.default_device ?? 'auto'}
                  onChange={e => saveSettings({ default_device: e.target.value })}>
                  <option value="auto">Auto ({hardware?.device})</option>
                  <option value="mps">MPS</option><option value="cuda">CUDA</option><option value="cpu">CPU</option>
                </select></div>
              <div><label className="label">AMP dtype</label>
                <select className="input !py-2" value={settings?.default_amp ?? 'auto'}
                  onChange={e => saveSettings({ default_amp: e.target.value })}>
                  <option value="auto">Auto</option><option value="float16">float16</option>
                  <option value="bfloat16">bfloat16</option><option value="none">Disabled</option>
                </select></div>
            </div>
            <div className="rounded-xl border border-white/[0.06] bg-surface-2/50 p-3">
              <div className="flex justify-between"><span className="text-slate-500">Active model</span>
                <span className="font-mono text-slate-200">{activeModel?.path?.split('/').pop()}</span></div>
              <div className="mt-1.5 flex justify-between"><span className="text-slate-500">Active params</span>
                <span className="font-mono text-slate-200">{activeModel?.parameters?.toLocaleString()}</span></div>
              <div className="mt-1.5 flex justify-between"><span className="text-slate-500">External pretrained models</span>
                <span className="font-mono text-emerald-300">None</span></div>
            </div>
            <div>
              <label className="label">Import a checkpoint (.pt / .pth)</label>
              <input type="file" accept=".pt,.pth" className="input !py-2"
                onChange={e => e.target.files?.[0] && importCheckpoint(e.target.files[0])} />
              <p className="mt-1 text-[11px] text-slate-500">Accepts Mini GPT checkpoints or raw baseline notebook state dictionaries.</p>
            </div>
          </div>
        </Card>

        <Card>
          <CardHeader title="Optional: Document retrieval (RAG)"
            subtitle="Local TF-IDF lexical search over uploaded UTF-8 text — no external model"
            icon={<FileText className="h-4 w-4" />} />
          <div className="space-y-4 p-5">
            <div>
              <label className="label">Upload document (.txt, .md, .csv · max 1 MB)</label>
              <input type="file" accept=".txt,.md,.markdown,.csv" className="input !py-2"
                onChange={e => e.target.files?.[0] && uploadDoc(e.target.files[0])} />
            </div>
            <div className="space-y-2">
              {docs.map((d: any) => (
                <div key={d.id} className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-surface-2/50 px-3 py-2 text-xs">
                  <span className="truncate text-slate-200">{d.filename}</span>
                  <span className="mono text-slate-500 mr-2">{d.chunk_count} chunks</span>
                  <button className="btn-ghost !p-1 !text-rose-400"
                    onClick={async () => { await del(`/api/documents/${d.id}`); refresh() }}>
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
              {docs.length === 0 && <p className="text-xs text-slate-500">No documents uploaded.</p>}
            </div>
            <div className="flex gap-2">
              <input className="input !py-2" placeholder="Search uploaded documents…" value={docQuery}
                onChange={e => setDocQuery(e.target.value)} onKeyDown={e => e.key === 'Enter' && searchDocs()} />
              <button className="btn-secondary !py-2" onClick={searchDocs}><Search className="h-4 w-4" /></button>
            </div>
            {(searchResult?.results ?? []).map((r: any, i: number) => (
              <div key={i} className="rounded-xl border border-white/[0.06] bg-surface-2/40 p-3 text-xs">
                <div className="flex justify-between"><span className="font-medium text-indigo-300">{r.filename} · chunk {r.chunk_index}</span>
                  <span className="mono text-slate-500">score {r.score}</span></div>
                <p className="mt-1.5 line-clamp-4 font-mono text-[11px] text-slate-400">{r.text}</p>
              </div>
            ))}
            <Notice tone="indigo">Retrieval is lexical TF-IDF, clearly distinct from the from-scratch GPT model. It does not use pretrained embeddings.</Notice>
          </div>
        </Card>
      </div>

      <Card className="mt-5">
        <CardHeader title="Token embedding projection (PCA)"
          subtitle="Real rows of the active model's tok_emb.weight projected to 2D"
          action={<Badge tone="cyan">numpy PCA</Badge>} />
        <div className="space-y-4 p-5">
          <div className="flex flex-wrap gap-2">
            <input className="input flex-1" value={embedText} onChange={e => setEmbedText(e.target.value)} />
            <button className="btn-secondary" onClick={projectEmbeddings}>Project tokens</button>
          </div>
          {embedding ? <EmbeddingScatter points={embedding.points} /> :
            <p className="text-xs text-slate-500">Run projection to inspect the geometry of the model's learned (or initialized) token embeddings.</p>}
        </div>
      </Card>
    </>
  )
}
