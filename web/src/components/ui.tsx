import React from 'react'
import { AlertTriangle, Loader2, RefreshCw } from 'lucide-react'
import { clsx } from 'clsx'

export function Card({ children, className }: { children: React.ReactNode; className?: string }) {
  return <div className={clsx('card', className)}>{children}</div>
}

export function CardHeader({ title, subtitle, icon, action }: {
  title: string; subtitle?: string; icon?: React.ReactNode; action?: React.ReactNode
}) {
  return (
    <div className="card-header">
      <div className="flex items-center gap-2.5 min-w-0">
        {icon && <span className="text-accent-soft">{icon}</span>}
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-slate-100 truncate">{title}</h3>
          {subtitle && <p className="text-xs text-slate-500 truncate">{subtitle}</p>}
        </div>
      </div>
      {action}
    </div>
  )
}

export function PageHeader({ title, description, badge }: {
  title: string; description: string; badge?: string
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <div className="flex items-center gap-3">
          <h1 className="text-2xl font-semibold tracking-tight text-white">{title}</h1>
          {badge && <span className="badge border-indigo-400/30 bg-indigo-500/10 text-indigo-300">{badge}</span>}
        </div>
        <p className="mt-1.5 max-w-3xl text-sm text-slate-400">{description}</p>
      </div>
    </div>
  )
}

export function Stat({ label, value, sub, accent }: {
  label: string; value: React.ReactNode; sub?: string; accent?: 'indigo' | 'cyan' | 'emerald' | 'amber'
}) {
  const color = {
    indigo: 'text-indigo-300', cyan: 'text-cyan-300', emerald: 'text-emerald-300', amber: 'text-amber-300',
  }[accent ?? 'indigo']
  return (
    <Card className="p-4">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-500">{label}</div>
      <div className={clsx('mt-2 text-2xl font-semibold tracking-tight font-mono', color)}>{value}</div>
      {sub && <div className="mt-1 text-xs text-slate-500">{sub}</div>}
    </Card>
  )
}

export function Slider({ label, value, min, max, step, onChange, hint, format }: {
  label: string; value: number; min: number; max: number; step: number
  onChange: (v: number) => void; hint?: string; format?: (v: number) => string
}) {
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between">
        <label className="text-xs font-medium text-slate-300">{label}</label>
        <span className="mono text-accent-soft">{format ? format(value) : value}</span>
      </div>
      <input
        type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-surface-4 accent-indigo-400"
      />
      {hint && <p className="mt-1 text-[11px] text-slate-500">{hint}</p>}
    </div>
  )
}

export function Badge({ children, tone = 'slate' }: {
  children: React.ReactNode; tone?: 'slate' | 'indigo' | 'emerald' | 'amber' | 'rose' | 'cyan'
}) {
  const tones = {
    slate: 'border-white/10 bg-white/[0.04] text-slate-300',
    indigo: 'border-indigo-400/30 bg-indigo-500/10 text-indigo-300',
    emerald: 'border-emerald-400/30 bg-emerald-500/10 text-emerald-300',
    amber: 'border-amber-400/30 bg-amber-500/10 text-amber-300',
    rose: 'border-rose-400/30 bg-rose-500/10 text-rose-300',
    cyan: 'border-cyan-400/30 bg-cyan-500/10 text-cyan-300',
  }
  return <span className={clsx('badge', tones[tone])}>{children}</span>
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2.5 py-12 text-sm text-slate-400">
      <Loader2 className="h-4 w-4 animate-spin text-accent-soft" /> {label}
    </div>
  )
}

export function ErrorBox({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
      <div className="flex items-center gap-2"><AlertTriangle className="h-4 w-4 shrink-0" />{message}</div>
      {onRetry && (
        <button onClick={onRetry} className="btn-ghost !py-1 !text-xs !text-rose-200">
          <RefreshCw className="h-3.5 w-3.5" /> Retry
        </button>
      )}
    </div>
  )
}

export function Empty({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="rounded-xl border border-dashed border-white/10 py-10 text-center">
      <p className="text-sm text-slate-400">{title}</p>
      {hint && <p className="mt-1 text-xs text-slate-600">{hint}</p>}
    </div>
  )
}

export function Notice({ children, tone = 'amber' }: { children: React.ReactNode; tone?: 'amber' | 'indigo' }) {
  return (
    <div className={clsx(
      'rounded-xl border px-4 py-3 text-xs leading-relaxed',
      tone === 'amber'
        ? 'border-amber-400/25 bg-amber-500/[0.07] text-amber-200/90'
        : 'border-indigo-400/25 bg-indigo-500/[0.07] text-indigo-200/90'
    )}>{children}</div>
  )
}
