import React, { useEffect, useState } from 'react'
import { Activity, Eye } from 'lucide-react'
import { post } from '../lib/api'
import { Badge, Card, CardHeader, ErrorBox, Notice, PageHeader, Slider } from '../components/ui'
import { Heatmap } from '../components/Heatmap'

export function AttentionLab() {
  const [text, setText] = useState('Every effort moves you')
  const [layer, setLayer] = useState(0)
  const [head, setHead] = useState(0)
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function run(t = text, l = layer, h = head) {
    setBusy(true); setError(null)
    try {
      setData(await post('/api/attention', { text: t, layer: l, head: h, max_tokens: 32 }))
    } catch (e: any) { setError(e.message) } finally { setBusy(false) }
  }

  useEffect(() => { run() }, [])

  const maxLayer = (data?.n_layers ?? 1) - 1
  const maxHead = (data?.n_heads ?? 1) - 1

  return (
    <>
      <PageHeader
        title="Attention Visualization Laboratory"
        description="Real attention probabilities computed by an explicit softmax(QKᵀ / √dₖ) forward pass of the active checkpoint — never simulated."
        badge="Actual model weights"
      />
      {error && <div className="mb-5"><ErrorBox message={error} /></div>}

      <Card className="mb-5">
        <CardHeader title="Input sequence" icon={<Eye className="h-4 w-4" />} />
        <div className="flex flex-wrap items-end gap-3 p-5">
          <div className="min-w-[260px] flex-1">
            <label className="label">Sentence (truncated at 32 tokens for readable maps)</label>
            <input className="input" value={text} onChange={e => setText(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && run(text, layer, head)} />
          </div>
          <button className="btn-primary" onClick={() => run(text, layer, head)} disabled={busy || !text.trim()}>
            Compute attention
          </button>
        </div>
      </Card>

      {data && (
        <>
          <div className="mb-5 grid gap-4 sm:grid-cols-3">
            <Card className="p-4">
              <Slider label="Transformer layer" value={Math.min(layer, maxLayer)} min={0} max={Math.max(0, maxLayer)} step={1}
                onChange={v => { setLayer(v); run(text, v, Math.min(head, maxHead)) }} />
            </Card>
            <Card className="p-4">
              <Slider label="Attention head" value={Math.min(head, maxHead)} min={0} max={Math.max(0, maxHead)} step={1}
                onChange={v => { setHead(v); run(text, Math.min(layer, maxLayer), v) }} />
            </Card>
            <Card className="flex flex-col justify-center p-4">
              <div className="text-[11px] uppercase tracking-wider text-slate-500">Selected</div>
              <div className="mt-1 flex flex-wrap gap-2">
                <Badge tone="indigo">Layer {data.layer} / {data.n_layers}</Badge>
                <Badge tone="cyan">Head {data.head} / {data.n_heads}</Badge>
                <Badge tone="slate">{data.tokens.length} tokens</Badge>
              </div>
            </Card>
          </div>

          <div className="grid gap-5 xl:grid-cols-2">
            <Card>
              <CardHeader title={`Attention · layer ${data.layer}, head ${data.head}`}
                subtitle="Rows = query position, columns = key position" icon={<Activity className="h-4 w-4" />} />
              <div className="p-4">
                <Heatmap matrix={data.attention} tokens={data.tokens}
                  title={`Wᵃᵗᵗₙ[${data.layer}, ${data.head}] — row sums = 1.000`} />
              </div>
            </Card>

            <Card>
              <CardHeader title="Causal masking" subtitle="Upper triangle is −∞ before softmax" />
              <div className="p-4">
                <Heatmap matrix={data.causal_mask} tokens={data.tokens} title="Allowed attention mask (green = attend, red = masked)"
                  mask />
                <div className="mt-4">
                  <div className="label">Head-averaged attention (layer {data.layer})</div>
                  <Heatmap matrix={data.head_mean} tokens={data.tokens} title="Mean over all heads at selected layer" />
                </div>
              </div>
            </Card>
          </div>

          <Card className="mt-5">
            <CardHeader title="Next-token prediction" subtitle="From the final position of the same forward pass" />
            <div className="p-5">
              <div className="flex flex-wrap gap-2">
                {data.next_token_top_k.map((t: any) => (
                  <div key={t.id} className="rounded-xl border border-white/[0.07] bg-surface-2/60 px-3 py-2 text-xs">
                    <span className="font-mono text-slate-100">{JSON.stringify(t.piece)}</span>
                    <span className="ml-2 font-mono text-cyan-300">{(t.prob * 100).toFixed(2)}%</span>
                    <span className="ml-2 text-[10px] text-slate-500">id {t.id}</span>
                  </div>
                ))}
              </div>
              <div className="mt-4"><Notice tone="indigo">{data.source}</Notice></div>
            </div>
          </Card>
        </>
      )}
    </>
  )
}
