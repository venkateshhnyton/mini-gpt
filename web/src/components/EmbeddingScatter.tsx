import React, { useState } from 'react'

type Point = { id: number; token: string; x: number; y: number }

export function EmbeddingScatter({ points }: { points: Point[] }) {
  const [hover, setHover] = useState<Point | null>(null)
  const W = 720
  const H = 300
  const pad = 34
  const sx = (x: number) => pad + ((x + 1) / 2) * (W - 2 * pad)
  const sy = (y: number) => H - pad - ((y + 1) / 2) * (H - 2 * pad)

  return (
    <div>
      <div className="mb-2 h-4 text-xs text-cyan-300">
        {hover ? `token ${JSON.stringify(hover.token)} · id ${hover.id} · (${hover.x}, ${hover.y})` : 'Hover a point to inspect its token ID'}
      </div>
      <div className="overflow-x-auto rounded-xl border border-white/[0.06] bg-surface-0/60 p-2">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-[300px] w-full min-w-[560px]">
          <line x1={W / 2} y1={pad} x2={W / 2} y2={H - pad} stroke="#242d42" strokeDasharray="3 3" />
          <line x1={pad} y1={H / 2} x2={W - pad} y2={H / 2} stroke="#242d42" strokeDasharray="3 3" />
          {points.map((p) => (
            <g key={p.id} onMouseEnter={() => setHover(p)} onMouseLeave={() => setHover(null)}>
              <circle cx={sx(p.x)} cy={sy(p.y)} r={hover?.id === p.id ? 8 : 6}
                fill="#818cf8" fillOpacity={0.85} stroke="#c7d2fe" strokeWidth={1} className="cursor-pointer" />
              <text x={sx(p.x) + 9} y={sy(p.y) + 4} fill="#94a3b8" fontSize="10" fontFamily="monospace">
                {JSON.stringify(p.token)}
              </text>
            </g>
          ))}
          <text x={W - pad} y={H - 8} textAnchor="end" fill="#64748b" fontSize="10">PC1</text>
          <text x={pad} y={14} fill="#64748b" fontSize="10">PC2</text>
        </svg>
      </div>
    </div>
  )
}
