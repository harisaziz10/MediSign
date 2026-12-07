import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'

import { CameraStage } from '../components/CameraStage'
import { SkeletonPlayer } from '../components/SkeletonPlayer'
import { Banner, Card, ConfidenceBar, PageHeader, cx } from '../components/ui'
import { useSigns } from '../hooks/useSigns'
import { explainError, sleep, useTake } from '../hooks/useTake'
import { api, type Prediction } from '../lib/api'
import { IDLE_LABEL } from '../lib/constants'
import { store, useSettings, useStore } from '../lib/store'

const TAKE_MS = 2200
const COUNTDOWN = 3

type Phase = 'ready' | 'counting' | 'recording' | 'checking' | 'done'

export function PracticePage() {
  const { signs } = useSigns()
  const [settings] = useSettings()
  const { practice } = useStore()
  const [params, setParams] = useSearchParams()

  const target = params.get('sign') ?? signs[0]?.name ?? ''
  const [phase, setPhase] = useState<Phase>('ready')
  const [count, setCount] = useState(COUNTDOWN)
  const [result, setResult] = useState<Prediction | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [showGhost, setShowGhost] = useState(true)

  const take = useTake()

  const attemptsForTarget = practice.filter((p) => p.sign === target)
  const accuracy = attemptsForTarget.length
    ? attemptsForTarget.filter((p) => p.correct).length / attemptsForTarget.length
    : null

  // One straight-line async flow: countdown -> record -> check. Nothing here
  // depends on effect cleanup, so the take always ends.
  const start = async () => {
    if (!target || phase === 'counting' || phase === 'recording' || phase === 'checking') return
    setResult(null)
    setError(null)
    let finished = false
    try {
      setPhase('counting')
      for (let i = COUNTDOWN; i > 0; i--) {
        setCount(i)
        await sleep(800)
        if (!take.isAlive()) return
      }
      setCount(0)
      setPhase('recording')
      const { frames, handFrames } = await take.capture(TAKE_MS)
      if (!take.isAlive()) return

      setPhase('checking')
      if (frames.length < 10) {
        throw new Error('Too few frames captured. Make sure the camera is running and you are in frame.')
      }
      if (handFrames < 5) {
        throw new Error('I could not see your hands. Move them into frame and try again.')
      }
      const prediction = await api.recognizeClip(frames)
      if (!take.isAlive()) return
      setResult(prediction)
      finished = true
      store.addPractice({
        at: Date.now(),
        sign: target,
        predicted: prediction.sign,
        confidence: prediction.confidence,
        correct: prediction.sign === target,
      })
    } catch (e) {
      if (take.isAlive()) setError(explainError(e))
    } finally {
      if (take.isAlive()) setPhase(finished ? 'done' : 'ready')
    }
  }

  const sawNothing = result?.sign === IDLE_LABEL
  const correct = !sawNothing && result?.sign === target
  const unsure = correct && (result?.confidence ?? 0) < 0.6

  return (
    <div>
      <PageHeader
        title="Practice"
        subtitle="Pick a sign, follow the orange ghost skeleton, and sign it to the camera. You get the model's answer and how confident it was."
      />

      {error && (
        <div className="mb-4">
          <Banner tone="error" title="Could not check that attempt">
            {error}
          </Banner>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_380px]">
        <CameraStage
          onFrame={take.onFrame}
          ghostSign={showGhost ? target : null}
          mirror={settings.mirror}
          debug={settings.debug}
          badge={
            phase === 'recording' ? (
              <span className="chip animate-ring bg-rose-500 text-white">Recording…</span>
            ) : phase === 'counting' ? (
              <span className="chip bg-amber-400 text-amber-950">Get ready… {count || 'go'}</span>
            ) : (
              <span className="chip bg-slate-900/80 text-slate-200">Target: {target || '—'}</span>
            )
          }
          footer={
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                className="btn-primary"
                disabled={!target || phase === 'counting' || phase === 'recording' || phase === 'checking'}
                onClick={() => void start()}
              >
                {phase === 'checking' ? 'Checking…' : 'Record attempt'}
              </button>
              <label className="flex items-center gap-2 text-sm font-medium">
                <input
                  type="checkbox"
                  className="h-4 w-4 rounded accent-brand-600"
                  checked={showGhost}
                  onChange={(e) => setShowGhost(e.target.checked)}
                />
                Show ghost skeleton
              </label>
            </div>
          }
        />

        <div className="space-y-5">
          <Card>
            <p className="label mb-2">Choose a sign</p>
            <div className="flex max-h-52 flex-wrap gap-1.5 overflow-y-auto pr-1">
              {signs.map((s) => (
                <button
                  key={s.name}
                  type="button"
                  onClick={() => {
                    setParams({ sign: s.name })
                    setResult(null)
                    setPhase('ready')
                  }}
                  className={cx(
                    'rounded-lg px-2.5 py-1.5 text-xs font-semibold capitalize transition-colors',
                    s.name === target
                      ? 'bg-brand-700 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700',
                  )}
                >
                  {s.name}
                </button>
              ))}
            </div>
          </Card>

          {target && (
            <Card>
              <p className="label">Reference</p>
              <SkeletonPlayer sign={target} className="mt-2 aspect-[4/3] w-full" showControls />
              <p className="mt-3 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
                {signs.find((s) => s.name === target)?.description}
              </p>
            </Card>
          )}

          <Card>
            <p className="label">Result</p>
            {!result && (
              <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">
                Press <strong>Record attempt</strong>, wait for the countdown, and sign once.
              </p>
            )}
            {result && (
              <div className="mt-2 animate-rise space-y-3">
                <div
                  className={cx(
                    'rounded-xl p-4',
                    correct
                      ? 'bg-emerald-50 text-emerald-900 dark:bg-emerald-500/10 dark:text-emerald-200'
                      : 'bg-amber-50 text-amber-900 dark:bg-amber-500/10 dark:text-amber-200',
                  )}
                >
                  <p className="text-lg font-bold">
                    {sawNothing
                      ? 'No sign detected'
                      : correct
                        ? unsure
                          ? 'Probably right'
                          : 'Correct'
                        : `That looked like "${result.sign ?? 'nothing'}"`}
                  </p>
                  <p className="mt-0.5 text-sm">
                    {sawNothing
                      ? 'The model saw hands resting or too little movement. Sign during the whole take, larger and slower.'
                      : correct
                        ? unsure
                          ? `Recognised as "${target}", but the model was not very sure. Try a bigger, cleaner movement.`
                          : `Recognised as "${target}".`
                        : `We were aiming for "${target}". Watch the reference again and try a slower, larger movement.`}
                  </p>
                </div>
                <ConfidenceBar value={result.confidence} />
                {result.top && (
                  <ul className="space-y-1 text-sm">
                    {result.top.map((t) => (
                      <li key={t.sign} className="flex justify-between text-slate-500 dark:text-slate-400">
                        <span className="capitalize">{t.sign}</span>
                        <span className="tabular-nums">{(t.confidence * 100).toFixed(0)}%</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            {accuracy !== null && (
              <p className="mt-4 border-t border-slate-200 pt-3 text-xs text-slate-500 dark:border-slate-800 dark:text-slate-400">
                Your accuracy on “{target}”: {(accuracy * 100).toFixed(0)}% over{' '}
                {attemptsForTarget.length} attempts.
              </p>
            )}
          </Card>
        </div>
      </div>
    </div>
  )
}