import { useCallback, useRef, useState } from 'react'

import { CameraStage } from '../components/CameraStage'
import { Banner, Card, ConfidenceBar, PageHeader, cx } from '../components/ui'
import { useRecognizer } from '../hooks/useRecognizer'
import { useSigns } from '../hooks/useSigns'
import { api } from '../lib/api'
import { IDLE_LABEL, N_FEATURES } from '../lib/constants'
import type { LandmarkResult } from '../lib/landmarks'
import { speak, useSettings } from '../lib/store'

const RING_FRAMES = 90 // keep ~3 s of frames for the "wrong prediction" button

export function TranslatePage() {
  const [settings] = useSettings()
  const { signs } = useSigns()
  const ring = useRef<number[][]>([])
  const [correcting, setCorrecting] = useState(false)
  const [saved, setSaved] = useState<string | null>(null)
  const [saveError, setSaveError] = useState<string | null>(null)

  const recogniser = useRecognizer({
    onResult: (p) => {
      if (p.sign && settings.speech) speak(p.sign)
    },
  })

  const { send } = recogniser
  const onFrame = useCallback(
    (r: LandmarkResult) => {
      send(r.frame)
      ring.current.push(Array.from(r.frame, (v) => Math.round(v * 10000) / 10000))
      if (ring.current.length > RING_FRAMES) ring.current.shift()
    },
    [send],
  )

  const submitCorrection = async (label: string) => {
    setSaveError(null)
    const frames = ring.current.slice(-RING_FRAMES)
    if (frames.length < 10 || frames[0].length !== N_FEATURES) {
      setSaveError('Not enough frames captured yet - sign again, then correct it.')
      return
    }
    try {
      const res = await api.feedback({ frames, label, consent: true, note: 'translate-page correction' })
      setSaved(`Saved as "${label}" (${res.saved})`)
      setCorrecting(false)
      window.setTimeout(() => setSaved(null), 4000)
    } catch (e) {
      setSaveError((e as Error).message)
    }
  }

  const state = recogniser.state
  const last = recogniser.last
  const attempt = recogniser.attempt
  const connected = recogniser.status === 'open'

  return (
    <div>
      <PageHeader
        title="Translate"
        subtitle="Front-desk mode. Sign one word at a time; the recognised word appears in large text and is added to the history."
        action={
          <div className="flex gap-2">
            <button type="button" className="btn-ghost" onClick={recogniser.reset}>
              Reset
            </button>
            <button type="button" className="btn-ghost" onClick={recogniser.clearHistory}>
              Clear history
            </button>
          </div>
        }
      />

      {!connected && (
        <div className="mb-4">
          <Banner
            tone={recogniser.status === 'connecting' ? 'info' : 'error'}
            title={
              recogniser.status === 'connecting'
                ? 'Connecting to the recognition service…'
                : 'The recognition service is not reachable'
            }
          >
            Start it with <code className="font-mono">uvicorn backend.app:app --port 8000</code>. The
            page will reconnect on its own.
          </Banner>
        </div>
      )}

      {connected && recogniser.warning && (
        <div className="mb-4">
          <Banner tone="error" title="The recogniser has no trained model">
            The backend is running but cannot translate anything yet. Run{' '}
            <code className="font-mono">scripts/extract_wlasl_landmarks.py</code>, then{' '}
            <code className="font-mono">scripts/train.py</code>, then restart the backend
            (GUIDE.md section 4).
          </Banner>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_380px]">
        <CameraStage
          onFrame={onFrame}
          mirror={settings.mirror}
          debug={settings.debug}
          badge={
            <span
              className={cx(
                'chip',
                state === 'signing'
                  ? 'animate-ring bg-brand-500 text-white'
                  : 'bg-slate-900/80 text-slate-200',
              )}
            >
              {state === 'signing' ? 'Signing…' : 'Waiting for a sign'}
            </span>
          }
          footer={
            settings.debug ? (
              <p className="font-mono text-xs text-slate-500">
                socket: {recogniser.status} · state: {state} · buffered frames: {ring.current.length}
              </p>
            ) : undefined
          }
        />

        <div className="space-y-5">
          <Card className="min-h-[220px]">
            <p className="label">Recognised</p>
            <div className="mt-2 min-h-[72px]">
              {last?.sign ? (
                <p
                  key={`${last.sign}-${last.confidence}`}
                  className="animate-rise text-5xl font-bold capitalize leading-tight tracking-tight text-brand-800 dark:text-brand-300"
                >
                  {last.sign}
                </p>
              ) : (
                <p className="text-2xl font-semibold text-slate-300 dark:text-slate-700">
                  Nothing yet
                </p>
              )}
            </div>

            {!last?.sign && attempt?.top?.[0] && !recogniser.warning && (
              <p className="mt-2 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:bg-amber-500/10 dark:text-amber-200">
                Not sure. Best guess was{' '}
                <strong className="capitalize">{attempt.top[0].sign === IDLE_LABEL ? 'no sign' : attempt.top[0].sign}</strong>{' '}
                at {(attempt.top[0].confidence * 100).toFixed(0)}%. Try again, a little larger and slower.
              </p>
            )}

            {last && (
              <div className="mt-4 space-y-3">
                <ConfidenceBar value={last.confidence} />
                {last.top && last.top.length > 1 && (
                  <div>
                    <p className="label mb-1">Also considered</p>
                    <ul className="space-y-1 text-sm">
                      {last.top.slice(1).map((t) => (
                        <li key={t.sign} className="flex justify-between text-slate-500 dark:text-slate-400">
                          <span className="capitalize">{t.sign}</span>
                          <span className="tabular-nums">{(t.confidence * 100).toFixed(0)}%</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}

            <div className="mt-4 flex flex-wrap gap-2">
              <button
                type="button"
                className="btn-ghost"
                disabled={!last?.sign}
                onClick={() => last?.sign && speak(last.sign)}
              >
                Speak
              </button>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => setCorrecting((c) => !c)}
                aria-expanded={correcting}
              >
                Wrong prediction
              </button>
            </div>

            {correcting && (
              <div className="mt-3 rounded-xl border border-slate-200 p-3 dark:border-slate-700">
                <p className="mb-2 text-sm font-medium">What was the correct sign?</p>
                <div className="flex max-h-44 flex-wrap gap-1.5 overflow-y-auto">
                  {signs.map((s) => (
                    <button
                      key={s.name}
                      type="button"
                      className="rounded-lg bg-slate-100 px-2.5 py-1.5 text-xs font-medium capitalize hover:bg-brand-100 dark:bg-slate-800 dark:hover:bg-brand-500/20"
                      onClick={() => submitCorrection(s.name)}
                    >
                      {s.name}
                    </button>
                  ))}
                </div>
                <p className="mt-2 text-xs text-slate-500">
                  This saves the last ~3 seconds of landmarks with your label, so the model can be
                  retrained on real mistakes. Landmarks only.
                </p>
              </div>
            )}

            {saved && (
              <p className="mt-3 text-sm font-medium text-emerald-600 dark:text-emerald-400">{saved}</p>
            )}
            {saveError && (
              <p className="mt-3 text-sm font-medium text-rose-600 dark:text-rose-400">{saveError}</p>
            )}
          </Card>

          <Card>
            <div className="flex items-center justify-between">
              <p className="label">History</p>
              <span className="text-xs text-slate-400">{recogniser.history.length} words</span>
            </div>
            {recogniser.history.length === 0 ? (
              <p className="mt-3 text-sm text-slate-500 dark:text-slate-400">
                Recognised words appear here, newest first.
              </p>
            ) : (
              <ol className="mt-3 space-y-1.5">
                {[...recogniser.history].reverse().map((h, i) => (
                  <li
                    key={`${h.at}-${i}`}
                    className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 text-sm dark:bg-slate-800/60"
                  >
                    <span className="font-medium capitalize">{h.sign}</span>
                    <span className="tabular-nums text-xs text-slate-400">
                      {(h.confidence * 100).toFixed(0)}% ·{' '}
                      {new Date(h.at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                    </span>
                  </li>
                ))}
              </ol>
            )}
            {recogniser.history.length > 0 && (
              <button
                type="button"
                className="btn-ghost mt-3 w-full"
                onClick={() => speak(recogniser.history.map((h) => h.sign).join('. '))}
              >
                Speak the whole history
              </button>
            )}
          </Card>

          <Card>
            <p className="label">Remember</p>
            <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
              MediSign recognises <strong>isolated signs</strong>, one word at a time. It is a
              communication aid at the desk, not a replacement for a qualified interpreter.
            </p>
          </Card>
        </div>
      </div>
    </div>
  )
}