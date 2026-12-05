import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'

import { api, type HealthInfo } from '../lib/api'
import { applySettings, useSettings } from '../lib/store'
import { Toggle, cx } from './ui'

const NAV = [
  { to: '/', label: 'Learn', end: true, hint: 'Browse the sign vocabulary' },
  { to: '/practice', label: 'Practice', hint: 'Sign along with a target' },
  { to: '/quiz', label: 'Quiz', hint: 'Test yourself' },
  { to: '/translate', label: 'Translate', hint: 'Front-desk mode' },
  { to: '/record', label: 'Record', hint: 'Collect training clips' },
  { to: '/progress', label: 'Progress', hint: 'Your history' },
  { to: '/about', label: 'About', hint: 'Privacy and limits' },
]

function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <span className="grid h-9 w-9 place-items-center rounded-xl bg-brand-700 text-white shadow-sm">
        <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden>
          <path d="M8 13V5a1.5 1.5 0 1 1 3 0v6" strokeLinecap="round" />
          <path d="M11 11V4.5a1.5 1.5 0 1 1 3 0V11" strokeLinecap="round" />
          <path d="M14 11.5V6.5a1.5 1.5 0 1 1 3 0V14c0 3.3-2.2 6-5.5 6S6 17.5 6 14v-1.5a1.5 1.5 0 1 1 3 0" strokeLinecap="round" />
        </svg>
      </span>
      <span>
        <span className="block text-base font-bold leading-tight">MediSign</span>
        <span className="block text-[11px] leading-tight text-slate-500 dark:text-slate-400">
          ASL at the front desk
        </span>
      </span>
    </div>
  )
}

function BackendBadge({ health, error }: { health: HealthInfo | null; error: string | null }) {
  if (error) {
    return (
      <span className="chip bg-rose-100 text-rose-800 dark:bg-rose-500/15 dark:text-rose-300">
        <span className="h-1.5 w-1.5 rounded-full bg-rose-500" /> Backend offline
      </span>
    )
  }
  if (!health) {
    return (
      <span className="chip bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300">
        <span className="h-1.5 w-1.5 rounded-full bg-slate-400" /> Connecting…
      </span>
    )
  }
  if (!health.model_loaded) {
    return (
      <span className="chip bg-amber-100 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300">
        <span className="h-1.5 w-1.5 rounded-full bg-amber-500" /> No model trained
      </span>
    )
  }
  return (
    <span className="chip bg-emerald-100 text-emerald-800 dark:bg-emerald-500/15 dark:text-emerald-300">
      <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" /> Model ready ({health.backend})
    </span>
  )
}

function SettingsMenu() {
  const [settings, update] = useSettings()
  const [open, setOpen] = useState(false)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <div className="relative">
      <button
        type="button"
        className="btn-ghost px-3"
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={() => setOpen((o) => !o)}
      >
        <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden>
          <circle cx="12" cy="12" r="3" />
          <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.6 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.6a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9c.3.6.9 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
        </svg>
        <span className="hidden sm:inline">Display</span>
      </button>

      {open && (
        <>
          <div className="fixed inset-0 z-10" onClick={() => setOpen(false)} aria-hidden />
          <div
            role="dialog"
            aria-label="Display settings"
            className="card absolute right-0 z-20 mt-2 w-72 animate-rise p-4"
          >
            <p className="label mb-2">Display &amp; accessibility</p>
            <Toggle checked={settings.dark} onChange={(v) => update({ dark: v })} label="Dark mode" />
            <Toggle
              checked={settings.largeText}
              onChange={(v) => update({ largeText: v })}
              label="Large text"
              hint="Increases the base font size"
            />
            <Toggle
              checked={settings.highContrast}
              onChange={(v) => update({ highContrast: v })}
              label="High contrast"
              hint="Stronger borders, plain backgrounds"
            />
            <Toggle
              checked={settings.mirror}
              onChange={(v) => update({ mirror: v })}
              label="Mirror the camera"
              hint="Off if the on-screen hand feels reversed"
            />
            <Toggle
              checked={settings.speech}
              onChange={(v) => update({ speech: v })}
              label="Speak results"
              hint="Reads recognised words aloud"
            />
            <Toggle
              checked={settings.debug}
              onChange={(v) => update({ debug: v })}
              label="Debug overlay"
              hint="Live FPS and raw state"
            />
          </div>
        </>
      )}
    </div>
  )
}

export function Layout() {
  const [settings] = useSettings()
  const [health, setHealth] = useState<HealthInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [menuOpen, setMenuOpen] = useState(false)
  const location = useLocation()

  useEffect(() => applySettings(settings), [settings])
  useEffect(() => setMenuOpen(false), [location.pathname])

  useEffect(() => {
    const poll = () =>
      api
        .health()
        .then((h) => {
          setHealth(h)
          setError(null)
        })
        .catch((e: Error) => setError(e.message))
    poll()
    const id = window.setInterval(poll, 15000)
    return () => window.clearInterval(id)
  }, [])

  const navLink = (item: (typeof NAV)[number]) => (
    <NavLink
      key={item.to}
      to={item.to}
      end={item.end}
      className={({ isActive }) =>
        cx(
          'group flex items-center justify-between rounded-xl px-3 py-2 text-sm font-medium transition-colors',
          isActive
            ? 'bg-brand-700 text-white shadow-sm'
            : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800',
        )
      }
    >
      {item.label}
    </NavLink>
  )

  return (
    <div className="min-h-full">
      <a href="#main" className="skip-link">
        Skip to content
      </a>

      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/85 backdrop-blur dark:border-slate-800 dark:bg-slate-950/85">
        <div className="mx-auto flex max-w-7xl items-center gap-3 px-4 py-3">
          <button
            type="button"
            className="btn-ghost px-2.5 lg:hidden"
            aria-label="Toggle navigation"
            aria-expanded={menuOpen}
            onClick={() => setMenuOpen((o) => !o)}
          >
            <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden>
              <path d="M4 6h16M4 12h16M4 18h16" strokeLinecap="round" />
            </svg>
          </button>
          <Logo />
          <div className="ml-auto flex items-center gap-2">
            <BackendBadge health={health} error={error} />
            <SettingsMenu />
          </div>
        </div>
        {menuOpen && (
          <nav className="grid gap-1 border-t border-slate-200 p-3 lg:hidden dark:border-slate-800">
            {NAV.map(navLink)}
          </nav>
        )}
      </header>

      <div className="mx-auto flex max-w-7xl gap-6 px-4 py-6">
        <nav aria-label="Main" className="hidden w-52 shrink-0 lg:block">
          <div className="sticky top-20 grid gap-1">
            {NAV.map(navLink)}
            <p className="mt-4 rounded-xl bg-slate-100 p-3 text-xs leading-relaxed text-slate-500 dark:bg-slate-900 dark:text-slate-400">
              Video stays in your browser. Only landmark coordinates are sent to the server.
            </p>
          </div>
        </nav>

        <main id="main" className="min-w-0 flex-1 animate-rise">
          <Outlet context={{ health }} />
        </main>
      </div>
    </div>
  )
}
