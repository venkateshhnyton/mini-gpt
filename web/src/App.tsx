import React, { createContext, useCallback, useContext, useEffect, useState } from 'react'
import {
  Activity, BarChart3, BookOpen, Boxes, Cpu, FlaskConical, Gauge,
  LayoutDashboard, Settings as SettingsIcon, Sparkles, Terminal,
  Type, Menu, X, Zap,
} from 'lucide-react'
import { clsx } from 'clsx'
import { get } from './lib/api'
import { Overview } from './pages/Overview'
import { Playground } from './pages/Playground'
import { Tokenizer } from './pages/Tokenizer'
import { Architecture } from './pages/Architecture'
import { AttentionLab } from './pages/AttentionLab'
import { TrainingDashboard } from './pages/TrainingDashboard'
import { Experiments } from './pages/Experiments'
import { Evaluation } from './pages/Evaluation'
import { Settings } from './pages/Settings'
import { Documentation } from './pages/Documentation'
import { Badge, ErrorBox, Loading } from './components/ui'

export type Section =
  | 'overview' | 'playground' | 'tokenizer' | 'architecture' | 'attention'
  | 'training' | 'experiments' | 'evaluation' | 'settings' | 'docs'

const NAV: { id: Section; label: string; icon: React.ReactNode; group: string }[] = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard className="h-4 w-4" />, group: 'Workspace' },
  { id: 'playground', label: 'GPT Playground', icon: <Sparkles className="h-4 w-4" />, group: 'Workspace' },
  { id: 'tokenizer', label: 'Tokenization Explorer', icon: <Type className="h-4 w-4" />, group: 'Model Internals' },
  { id: 'architecture', label: 'Architecture Explorer', icon: <Boxes className="h-4 w-4" />, group: 'Model Internals' },
  { id: 'attention', label: 'Attention Laboratory', icon: <Activity className="h-4 w-4" />, group: 'Model Internals' },
  { id: 'training', label: 'Training Dashboard', icon: <BarChart3 className="h-4 w-4" />, group: 'Engineering' },
  { id: 'experiments', label: 'Experiment Manager', icon: <FlaskConical className="h-4 w-4" />, group: 'Engineering' },
  { id: 'evaluation', label: 'Model Evaluation', icon: <Gauge className="h-4 w-4" />, group: 'Engineering' },
  { id: 'settings', label: 'Settings & Retrieval', icon: <SettingsIcon className="h-4 w-4" />, group: 'System' },
  { id: 'docs', label: 'Documentation', icon: <BookOpen className="h-4 w-4" />, group: 'System' },
]

type AppContextValue = {
  health: any
  hardware: any
  activeModel: any
  refreshModel: () => Promise<void>
  setSection: (s: Section) => void
}

const AppContext = createContext<AppContextValue | null>(null)
export const useApp = () => {
  const ctx = useContext(AppContext)
  if (!ctx) throw new Error('useApp must be used within App')
  return ctx
}

export default function App() {
  const [section, setSection] = useState<Section>('overview')
  const [health, setHealth] = useState<any>(null)
  const [hardware, setHardware] = useState<any>(null)
  const [activeModel, setActiveModel] = useState<any>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [menuOpen, setMenuOpen] = useState(false)

  const load = useCallback(async () => {
    try {
      const [h, hw, m] = await Promise.all([
        get('/api/health'), get('/api/hardware'), get('/api/model/active'),
      ])
      setHealth(h); setHardware(hw); setActiveModel(m); setError(null)
    } catch (e: any) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const navClick = (s: Section) => { setSection(s); setMenuOpen(false) }
  const grouped = ['Workspace', 'Model Internals', 'Engineering', 'System']

  return (
    <AppContext.Provider value={{ health, hardware, activeModel, refreshModel: load, setSection }}>
      <div className="flex min-h-screen">
        {/* Sidebar */}
        <aside className={clsx(
          'fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-white/[0.07] bg-surface-1/95 backdrop-blur-xl transition-transform lg:static lg:translate-x-0',
          menuOpen ? 'translate-x-0' : '-translate-x-full'
        )}>
          <div className="flex h-16 items-center gap-3 border-b border-white/[0.06] px-5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-400 shadow-glow">
              <Terminal className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-white">Mini GPT</div>
              <div className="text-[10px] uppercase tracking-[0.16em] text-slate-500">LLM Engineering Lab</div>
            </div>
            <button className="ml-auto lg:hidden" onClick={() => setMenuOpen(false)}>
              <X className="h-5 w-5 text-slate-400" />
            </button>
          </div>

          <nav className="flex-1 overflow-y-auto px-3 py-4">
            {grouped.map((group) => (
              <div key={group} className="mb-5">
                <div className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-600">
                  {group}
                </div>
                {NAV.filter((n) => n.group === group).map((item) => (
                  <button
                    key={item.id}
                    onClick={() => navClick(item.id)}
                    className={clsx(
                      'mb-0.5 flex w-full items-center gap-2.5 rounded-xl px-3 py-2.5 text-left text-[13px] transition',
                      section === item.id
                        ? 'bg-indigo-500/15 font-medium text-indigo-200 shadow-[inset_2px_0_0_0_#818cf8]'
                        : 'text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
                    )}
                  >
                    {item.icon}
                    <span>{item.label}</span>
                  </button>
                ))}
              </div>
            ))}
          </nav>

          <div className="border-t border-white/[0.06] p-4">
            <div className="rounded-xl border border-white/[0.06] bg-surface-2/70 p-3">
              <div className="flex items-center gap-2 text-[11px] text-slate-400">
                <Cpu className="h-3.5 w-3.5 text-emerald-400" />
                <span>{hardware?.device?.toUpperCase() ?? 'Detecting…'}</span>
                <span className="ml-auto h-1.5 w-1.5 rounded-full bg-emerald-400" />
              </div>
              <div className="mt-1.5 truncate text-xs font-medium text-slate-200">
                {activeModel ? `${(activeModel.parameters / 1e6).toFixed(2)}M params` : 'Loading model…'}
              </div>
              <div className="mt-0.5 truncate text-[10px] text-slate-500">
                {activeModel?.metadata?.trained ? activeModel?.path?.split('/').pop() : 'Random init (untrained)'}
              </div>
            </div>
          </div>
        </aside>

        {/* Main */}
        <div className="flex min-w-0 flex-1 flex-col">
          <header className="sticky top-0 z-30 flex h-16 items-center gap-3 border-b border-white/[0.06] bg-surface-0/80 px-5 backdrop-blur-xl">
            <button className="lg:hidden" onClick={() => setMenuOpen(true)}>
              <Menu className="h-5 w-5 text-slate-300" />
            </button>
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <span>minigpt</span><span>/</span>
              <span className="font-medium text-slate-200">{NAV.find(n => n.id === section)?.label}</span>
            </div>
            <div className="ml-auto flex items-center gap-2">
              <Badge tone="indigo"><Zap className="h-3 w-3" /> From-scratch PyTorch</Badge>
              {hardware && <Badge tone={hardware.device === 'cpu' ? 'amber' : 'emerald'}>
                {hardware.device.toUpperCase()} · {hardware.amp_dtype}
              </Badge>}
              <button onClick={load} className="btn-ghost !px-2 !py-1.5" title="Refresh connection">
                <Activity className="h-4 w-4" />
              </button>
            </div>
          </header>

          <main className="mx-auto w-full max-w-[1440px] flex-1 px-5 py-7 lg:px-8">
            {loading ? <Loading label="Connecting to Mini GPT backend…" /> : error ? (
              <ErrorBox message={`Backend unavailable: ${error}`} onRetry={load} />
            ) : (
              <>
                {section === 'overview' && <Overview />}
                {section === 'playground' && <Playground />}
                {section === 'tokenizer' && <Tokenizer />}
                {section === 'architecture' && <Architecture />}
                {section === 'attention' && <AttentionLab />}
                {section === 'training' && <TrainingDashboard />}
                {section === 'experiments' && <Experiments />}
                {section === 'evaluation' && <Evaluation />}
                {section === 'settings' && <Settings />}
                {section === 'docs' && <Documentation />}
              </>
            )}
          </main>
        </div>
      </div>
    </AppContext.Provider>
  )
}
