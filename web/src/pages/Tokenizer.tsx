import React, { useEffect, useState } from 'react'
import { Braces, Info } from 'lucide-react'
import { post } from '../lib/api'
import { Badge, Card, CardHeader, ErrorBox, Loading, Notice, PageHeader, Stat } from '../components/ui'

const COLORS = [
  'bg-indigo-500/25 border-indigo-400/40 text-indigo-100',
  'bg-cyan-500/20 border-cyan-400/40 text-cyan-100',
  'bg-emerald-500/20 border-emerald-400/40 text-emerald-100',
  'bg-amber-500/20 border-amber-400/40 text-amber-100',
  'bg-fuchsia-500/20 border-fuchsia-400/40 text-fuchsia-100',
  'bg-rose-500/20 border-rose-400/40 text-rose-100',
]

export function Tokenizer() {
  const [text, setText] = useState('Every effort moves you, "I had always thought Jack Gisburn rather a cheap genius."')
  const [data, setData] = useState<any>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [selected, setSelected] = useState<number | null>(null)

  async function run(input = text) {
    setBusy(true); setError(null)
    try { setData(await post('/api/tokenize', { text: input })) }
    catch (e: any) { setError(e.message) }
    finally { setBusy(false) }
  }
  useEffect(() => { run() }, [])

  return (
    <>
      <PageHeader
        title="Tokenization Explorer"
        description="Exact GPT-2 BPE tokenization from the project's tiktoken encoder, with character and UTF-8 byte boundaries, token IDs, and round-trip decoding."
        badge="tiktoken · gpt2 · 50,257 vocab"
      />
      {error && <div className="mb-5"><ErrorBox message={error} /></div>}

      <Card className="mb-5">
        <CardHeader title="Input text" subtitle="Try punctuation, whitespace, Unicode, or special tokens like <|endoftext|>"
          icon={<Braces className="h-4 w-4" />} />
        <div className="space-y-3 p-5">
          <textarea className="input min-h-[96px] resize-y font-mono text-sm"
            value={text} onChange={e => setText(e.target.value)} />
          <button className="btn-primary" onClick={() => run()} disabled={busy || !text}>Tokenize</button>
        </div>
      </Card>

      {busy && !data ? <Loading /> : data && (
        <>
          <div className="mb-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Tokens" value={data.token_count} accent="indigo" />
            <Stat label="Characters" value={data.character_count} accent="cyan" />
            <Stat label="UTF-8 bytes" value={data.byte_count} accent="emerald" />
            <Stat label="Decode round-trip" value={data.decoded === data.text ? 'Exact' : 'Differs'}
              sub={data.decoded === data.text ? 'decode(encode(text)) === text' : 'Special-token or boundary difference'}
              accent={data.decoded === data.text ? 'emerald' : 'amber'} />
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <Card>
              <CardHeader title="Token boundaries" subtitle="Click a token to inspect its ID and offsets"
                action={<Badge tone="indigo">{data.token_count} tokens</Badge>} />
              <div className="flex flex-wrap gap-1.5 p-5 font-mono text-sm leading-8">
                {data.tokens.map((t: any) => (
                  <button key={t.index} onClick={() => setSelected(selected === t.index ? null : t.index)}
                    className={`rounded-md border px-1.5 py-0.5 transition ${COLORS[t.index % COLORS.length]} ${selected === t.index ? 'ring-2 ring-white/60' : 'hover:brightness-125'}`}
                    title={`ID ${t.id} · chars ${t.char_start}–${t.char_end} · bytes ${t.byte_start}–${t.byte_end}`}>
                    {t.piece.replace(/ /g, '␣').replace(/\n/g, '↵')}
                  </button>
                ))}
              </div>
              <div className="border-t border-white/[0.06] px-5 py-3 text-[11px] text-slate-500">
                <span className="text-slate-400">␣</span> = space · <span className="text-slate-400">↵</span> = newline
              </div>
            </Card>

            <Card>
              <CardHeader title="Decoded output" subtitle="tokenizer.decode(token_ids)" />
              <div className="p-5">
                <div className="whitespace-pre-wrap rounded-xl border border-white/[0.06] bg-surface-0/70 p-4 font-mono text-sm text-slate-100">
                  {data.decoded}
                </div>
                <div className="mt-4">
                  <div className="label">Raw token ID sequence</div>
                  <div className="max-h-28 overflow-y-auto rounded-xl bg-surface-2/60 p-3 font-mono text-xs text-cyan-200 break-all">
                    [{data.token_ids.join(', ')}]
                  </div>
                </div>
                {selected !== null && data.tokens[selected] && (
                  <div className="mt-4 rounded-xl border border-indigo-400/30 bg-indigo-500/10 p-3 text-xs">
                    <div className="font-semibold text-indigo-200">Selected token #{selected}</div>
                    <div className="mt-1.5 grid grid-cols-2 gap-1.5 font-mono text-slate-300">
                      <span>ID: {data.tokens[selected].id}</span>
                      <span>Piece: {JSON.stringify(data.tokens[selected].piece)}</span>
                      <span>Char span: {data.tokens[selected].char_start}–{data.tokens[selected].char_end}</span>
                      <span>Byte span: {data.tokens[selected].byte_start}–{data.tokens[selected].byte_end}</span>
                    </div>
                  </div>
                )}
              </div>
            </Card>
          </div>

          <Card className="mt-5">
            <CardHeader title="Token table" subtitle="Individual pieces, IDs, and exact source offsets" />
            <div className="max-h-[420px] overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-surface-2 text-[10px] uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-4 py-2.5">#</th><th className="px-4 py-2.5">Token ID</th>
                    <th className="px-4 py-2.5">Piece</th><th className="px-4 py-2.5">Char span</th>
                    <th className="px-4 py-2.5">Byte span</th>
                  </tr>
                </thead>
                <tbody>
                  {data.tokens.map((t: any) => (
                    <tr key={t.index} onClick={() => setSelected(t.index)}
                      className={`cursor-pointer border-t border-white/[0.04] hover:bg-white/[0.03] ${selected === t.index ? 'bg-indigo-500/10' : ''}`}>
                      <td className="px-4 py-2 font-mono text-slate-500">{t.index}</td>
                      <td className="px-4 py-2 font-mono text-cyan-300">{t.id}</td>
                      <td className="px-4 py-2 font-mono text-slate-100">{JSON.stringify(t.piece)}</td>
                      <td className="px-4 py-2 font-mono text-slate-400">{t.char_start}–{t.char_end}</td>
                      <td className="px-4 py-2 font-mono text-slate-400">{t.byte_start}–{t.byte_end}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <div className="mt-5"><Notice tone="indigo"><Info className="mr-1 inline h-3.5 w-3.5" />
            GPT-2 BPE operates on UTF-8 bytes, so a token can start or end inside a multi-byte Unicode
            character. Byte offsets are exact; character offsets snap to valid string boundaries.
          </Notice></div>
        </>
      )}
    </>
  )
}
