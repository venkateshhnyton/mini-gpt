import React, { useState } from 'react'

function cellColor(v: number, max: number): string {
  const t = max > 0 ? Math.min(1, v / max) : 0
  // Interpolate from #141925 to indigo/cyan glow
  const r = Math.round(20 + t * 79)
  const g = Math.round(25 + t * 168)
  const b = Math.round(37 + t * 218)
  return `rgba(${r}, ${g}, ${b}, ${0.22 + t * 0.78})`
}

export function Heatmap({ matrix, tokens, title, mask = false }: {
  matrix: number[][] | boolean[][]
  tokens: { piece: string; id: number }[]
  title: string
  mask?: boolean
}) {
  const [hover, setHover] = useState<{ i: number; j: number; v: number } | null>(null)
  const rows = matrix.length
  const cols = rows > 0 ? matrix[0].length : 0
  const max = mask ? 1 : Math.max(1e-9, ...matrix.flat().map(v => Number(v)))
  const cell = Math.max(22, Math.min(44, Math.floor(520 / Math.max(cols, 1))))

  return (
    <div>
      <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
        <span>{title}</span>
        {hover && !mask && (
          <span className="mono text-cyan-300">
            {JSON.stringify(tokens[hover.i]?.piece)} → {JSON.stringify(tokens[hover.j]?.piece)}: {hover.v.toFixed(4)}
          </span>
        )}
        {hover && mask && (
          <span className="mono text-emerald-300">
            q{hover.i} → k{hover.j}: {hover.v ? 'attend' : 'masked (−∞)'}
          </span>
        )}
      </div>
      <div className="overflow-auto rounded-xl border border-white/[0.06] bg-surface-0/60 p-3">
        <div className="inline-block">
          <div className="flex" style={{ marginLeft: 76 }}>
            {tokens.slice(0, cols).map((t, j) => (
              <div key={j} style={{ width: cell }}
                className="truncate px-0.5 text-center font-mono text-[9px] text-slate-500" title={t.piece}>
                {t.piece.replace(/ /g, '␣').slice(0, 5)}
              </div>
            ))}
          </div>
          {matrix.map((row, i) => (
            <div key={i} className="flex items-center">
              <div className="w-[76px] shrink-0 truncate pr-2 text-right font-mono text-[10px] text-slate-400"
                title={tokens[i]?.piece}>
                {i} {JSON.stringify(tokens[i]?.piece?.replace(/ /g, '␣')?.slice(0, 8))}
              </div>
              {Array.from({ length: cols }).map((_, j) => {
                const raw = row[j]
                const v = Number(raw)
                const allowed = mask ? Boolean(raw) : v > 0
                return (
                  <div
                    key={j}
                    onMouseEnter={() => setHover({ i, j, v })}
                    onMouseLeave={() => setHover(null)}
                    style={{
                      width: cell, height: cell,
                      backgroundColor: mask
                        ? (allowed ? 'rgba(52, 211, 153, 0.35)' : 'rgba(244, 63, 94, 0.12)')
                        : cellColor(v, max),
                    }}
                    className="shrink-0 border border-surface-0/80 transition-transform hover:scale-110 hover:border-white/70"
                    title={mask ? (allowed ? 'allowed' : 'masked') : v.toFixed(4)}
                  />
                )
              })}
            </div>
          ))}
        </div>
      </div>
      {!mask && (
        <div className="mt-2 flex items-center gap-2 text-[10px] text-slate-500">
          <span>0</span>
          <div className="h-2 w-32 rounded-full" style={{ background: 'linear-gradient(90deg, rgba(20,25,37,0.4), rgba(99,193,255,0.95))' }} />
          <span>{max.toFixed(3)}</span>
        </div>
      )}
    </div>
  )
}
