import { useCallback, useEffect, useRef, useState } from 'react'

import { CameraStage } from '../components/CameraStage'
import { Banner, Card, PageHeader, cx } from '../components/ui'
import { useSigns } from '../hooks/useSigns'
import { api } from '../lib/api'
import { IDLE_LABEL } from '../lib/constants'
import type { LandmarkResult } from '../lib/landmarks'
import { store, useSettings } from '../lib/store'
import { NO_MODEL_NOTE, judgeTake, modelRemark, type TakeStats, type Verdict } from '../lib/takeCheck'

const TAKE_MS = 2000
const COUNTDOWN = 3
const EMPTY_STATS: TakeStats = { frames: 0, hands: 0, both: 0, pose: 0 }

interface LastTake extends Verdict {
  extra?: string
}

interface Saved {
  clip_id: string
  label: string
  signer_id: string
  recorded_at?: string
}

export function RecordPage() {
  const { signs } = useSigns()
  const [settings, updateSettings] = useSettings()

  const [signerId, setSignerId] = useState(settings.signerId)
  const [consent, setConsent] = useState(false)
  const [label, setLabel] = useState(IDLE_LABEL)
  const [phase, setPhase] = useState<'ready' | 'counting' | 'recording' | 'saving'>('ready')
  const [count, setCount] = useState(COUNTDOWN)
  const [clips, setClips] = useState<Saved[]>([])
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [lastTake, setLastTake] = useState<LastTake | null>(null)
  const [handsVisible, setHandsVisible] = useState(false)
  const [live, setLive] = useState({ elapsed: 0, frames: 0, handPct: 0 })
  const [modelLoaded, setModelLoaded] = useState(false)

  const buffer = useRef<number[][]>([])
  const stats = useRef<TakeStats>({ ...EMPTY_STATS })
  const startedAt = useRef(0)
  const recording = useRef(false)
  // Latest values, read when a take finishes. Using refs means changing the
  // label or signer code mid-take cannot restart or cancel the take's timer.
  const labelRef = useRef(label)
  const signerRef = useRef(signerId)
  labelRef.current = label
  signerRef.current = signerId

  const onFrame = useCallback((r: LandmarkResult) => {
    const hands = r.hasLeft || r.hasRight
    setHandsVisible((prev) => (prev === hands ? prev : hands)) // no re-render unless it changes
    if (!recording.current) return
    buffer.current.push(Array.from(r.frame, (v) => Math.round(v * 10000) / 10000))
    const s = stats.current
    s.frames += 1
    if (hands) s.hands += 1
    if (r.hasLeft && r.hasRight) s.both += 1
    if (r.hasPose) s.pose += 1
  }, [])

  const refresh = useCallback(async (id: string) => {
    if (!id) return
    try {
      const rows = await api.listCollected(id)
      setClips(rows as unknown as Saved[])
    } catch {
      /* backend offline - the list just stays empty */
    }
  }, [])

  useEffect(() => {
    void refresh(signerId)
  }, [signerId, refresh])

  // Does the backend have a trained model? If so we can also check the sign itself.
  useEffect(() => {
    api
      .health()
      .then((h) => setModelLoaded(h.model_loaded))
      .catch(() => setModelLoaded(false))
  }, [])

  const startRecording = useCallback(() => {
    buffer.current = []
    stats.current = { ...EMPTY_STATS }
    startedAt.current = performance.now()
    recording.current = true
    setLive({ elapsed: 0, frames: 0, handPct: 0 })
    setPhase('recording')
  }, [])

  const finishTake = useCallback(async () => {
    if (!recording.current) return // already finished or cancelled
    recording.current = false
    setPhase('saving')

    const frames = buffer.current
    const verdict = judgeTake({ ...stats.current }, labelRef.current, TAKE_MS, IDLE_LABEL)
    const takeLabel = labelRef.current
    const signer = signerRef.current

    try {
      if (verdict.block) {
        setLastTake(verdict)
        return
      }
      await api.collect({ frames, label: takeLabel, signer_id: signer, consent: true })
      await refresh(signer)

      let extra: string | undefined
      if (takeLabel !== IDLE_LABEL) {
        if (modelLoaded) {
          try {
            const p = await api.recognizeClip(frames)
            if (p.sign) extra = modelRemark(takeLabel, p.sign, p.confidence)
          } catch {
            /* the model check is a bonus; the take is already saved */
          }
        } else {
          extra = NO_MODEL_NOTE
        }
      }
      setLastTake({ ...verdict, extra })
    } catch (e) {
      setLastTake({
        block: true,
        tone: 'error',
        title: 'The clip could not be saved',
        lines: [(e as Error).message],
      })
    } finally {
      setPhase('ready')
    }
  }, [refresh, modelLoaded])

  const cancelTake = useCallback(() => {
    recording.current = false
    buffer.current = []
    setPhase('ready')
    setLastTake({
      block: true,
      tone: 'warn',
      title: 'Take cancelled',
      lines: ['Nothing was saved.'],
    })
  }, [])

  // Countdown: 3, 2, 1, then start recording. This effect ONLY counts down.
  useEffect(() => {
    if (phase !== 'counting') return
    if (count <= 0) {
      startRecording()
      return
    }
    const id = window.setTimeout(() => setCount((c) => c - 1), 1000)
    return () => window.clearTimeout(id)
  }, [phase, count, startRecording])

  // Recording: its OWN effect, so the end-of-take timer is not cancelled when
  // the phase changes from 'counting' to 'recording'. (The earlier version
  // started this timer inside the countdown effect; changing the phase then
  // ran that effect's cleanup and cleared the timer, so a take never ended.)
  useEffect(() => {
    if (phase !== 'recording') return
    const end = window.setTimeout(() => void finishTake(), TAKE_MS)
    const tick = window.setInterval(() => {
      const s = stats.current
      setLive({
        elapsed: Math.min(performance.now() - startedAt.current, TAKE_MS),
        frames: s.frames,
        handPct: s.frames ? Math.round((100 * s.hands) / s.frames) : 0,
      })
    }, 100)
    return () => {
      window.clearTimeout(end)
      window.clearInterval(tick)
    }
  }, [phase, finishTake])

  // Leaving the page mid-take must not leave the recorder armed.
  useEffect(
    () => () => {
      recording.current = false
    },
    [],
  )

  const canRecord = Boolean(signerId.trim()) && consent && phase === 'ready'

  const remove = async (clipId: string) => {
    try {
      await api.deleteCollected(clipId)
      await refresh(signerId)
    } catch (e) {
      setError((e as Error).message)
    }
  }

  const labels = [IDLE_LABEL, ...signs.map((s) => s.name)]
  const perLabel = clips.reduce<Record<string, number>>((acc, c) => {
    acc[c.label] = (acc[c.label] ?? 0) + 1
    return acc
  }, {})

  return (
    <div>
      <PageHeader
        title="Record data"
        subtitle="WLASL has no 'no sign' class and its split is not signer-independent, so we record the idle class and an unseen-signer test set ourselves. Landmarks only - no video is captured."
      />

      {error && (
        <div className="mb-4">
          <Banner tone="error" title="Something went wrong" action={<button className="btn-ghost" onClick={() => setError(null)}>Dismiss</button>}>
            {error}
          </Banner>
        </div>
      )}
      {notice && (
        <div className="mb-4">
          <Banner tone="ok" title={notice} />
        </div>
      )}
      {lastTake && phase === 'ready' && (
        <div className="mb-4">
          <Banner
            tone={lastTake.tone === 'error' ? 'error' : lastTake.tone === 'warn' ? 'warn' : 'ok'}
            title={lastTake.title}
            action={
              <button className="btn-ghost" onClick={() => setLastTake(null)}>
                Dismiss
              </button>
            }
          >
            <ul className="list-disc space-y-0.5 pl-5">
              {lastTake.lines.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
            {lastTake.extra && <p className="mt-2 font-medium">{lastTake.extra}</p>}
          </Banner>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_380px]">
        <CameraStage
          onFrame={onFrame}
          mirror={settings.mirror}
          debug={settings.debug}
          badge={
            phase === 'recording' ? (
              <span className="chip animate-ring bg-rose-500 text-white">
                Recording {label} · {live.handPct}% hands
              </span>
            ) : phase === 'counting' ? (
              <span className="chip bg-amber-400 text-amber-950">{count > 0 ? count : 'go'}</span>
            ) : phase === 'saving' ? (
              <span className="chip bg-slate-900/80 text-slate-200">Checking…</span>
            ) : handsVisible ? (
              <span className="chip bg-emerald-600 text-white">Hands in view</span>
            ) : (
              <span className="chip bg-slate-900/80 text-slate-200">No hands in view</span>
            )
          }
          footer={
            <div className="space-y-3">
              {phase === 'recording' && (
                <div>
                  <div
                    className="h-2 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-700"
                    role="progressbar"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={Math.round((100 * live.elapsed) / TAKE_MS)}
                    aria-label="Recording progress"
                  >
                    <div
                      className="h-full rounded-full bg-rose-500"
                      style={{ width: `${Math.round((100 * live.elapsed) / TAKE_MS)}%` }}
                    />
                  </div>
                  <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
                    Sign now: {(live.elapsed / 1000).toFixed(1)} of {TAKE_MS / 1000} s ·{' '}
                    {live.frames} frames
                  </p>
                </div>
              )}
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  className="btn-primary"
                  disabled={!canRecord}
                  onClick={() => {
                    setError(null)
                    setLastTake(null)
                    setCount(COUNTDOWN)
                    setPhase('counting')
                  }}
                >
                  {phase === 'saving'
                    ? 'Checking…'
                    : phase === 'ready'
                      ? `Record a "${label}" clip`
                      : 'Recording…'}
                </button>
                {(phase === 'counting' || phase === 'recording') && (
                  <button type="button" className="btn-ghost" onClick={cancelTake}>
                    Cancel take
                  </button>
                )}
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  {phase === 'counting'
                    ? 'Get your hands in position…'
                    : phase === 'recording'
                      ? 'Do the sign now. The take ends by itself.'
                      : canRecord
                        ? `${TAKE_MS / 1000} second take after a ${COUNTDOWN} second countdown. You will get feedback right after.`
                        : 'Enter a signer code and tick consent first.'}
                </p>
              </div>
            </div>
          }
        />

        <div className="space-y-5">
          <Card>
            <p className="label mb-2">Signer</p>
            <input
              className="input"
              placeholder="anonymous code, e.g. S01"
              value={signerId}
              onChange={(e) => {
                setSignerId(e.target.value)
                updateSettings({ signerId: e.target.value })
              }}
            />
            <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400">
              Use a code, not a name. This is the group key for the signer-independent split, so one
              person must always use the same code.
            </p>

            <label className="mt-4 flex items-start gap-2.5 rounded-xl bg-slate-50 p-3 text-sm dark:bg-slate-800/60">
              <input
                type="checkbox"
                className="mt-0.5 h-4 w-4 rounded accent-brand-600"
                checked={consent}
                onChange={(e) => setConsent(e.target.checked)}
              />
              <span>
                <strong>Consent.</strong> I agree that 75 landmark coordinates per frame, the label
                and this signer code are stored. No video, image, audio or face data is stored, and I
                can delete my clips below at any time.
              </span>
            </label>
          </Card>

          <Card>
            <p className="label mb-2">Label</p>
            <div className="flex max-h-44 flex-wrap gap-1.5 overflow-y-auto pr-1">
              {labels.map((l) => (
                <button
                  key={l}
                  type="button"
                  onClick={() => setLabel(l)}
                  className={cx(
                    'rounded-lg px-2.5 py-1.5 text-xs font-semibold capitalize transition-colors',
                    l === label
                      ? 'bg-brand-700 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700',
                    perLabel[l] ? 'ring-1 ring-brand-300 dark:ring-brand-700' : '',
                  )}
                >
                  {l}
                  {perLabel[l] ? ` (${perLabel[l]})` : ''}
                </button>
              ))}
            </div>
            <p className="mt-2 text-xs text-slate-500 dark:text-slate-400">
              Record plenty of <strong>idle</strong>: hands down, adjusting your hair, talking,
              reaching for a pen. That is what stops the model shouting a word at nothing.
            </p>
          </Card>

          <Card>
            <div className="flex items-center justify-between">
              <p className="label">Your clips</p>
              <span className="text-xs text-slate-400">{clips.length}</span>
            </div>
            {clips.length === 0 ? (
              <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">
                Nothing recorded for this signer code yet.
              </p>
            ) : (
              <ul className="mt-3 max-h-64 space-y-1.5 overflow-y-auto pr-1">
                {clips.map((c) => (
                  <li
                    key={c.clip_id}
                    className="flex items-center justify-between gap-2 rounded-lg bg-slate-50 px-3 py-2 text-sm dark:bg-slate-800/60"
                  >
                    <span className="min-w-0">
                      <span className="block font-medium capitalize">{c.label}</span>
                      <span className="block truncate text-xs text-slate-400">{c.clip_id}</span>
                    </span>
                    <button
                      type="button"
                      className="shrink-0 rounded-lg px-2 py-1 text-xs font-semibold text-rose-600 hover:bg-rose-50 dark:hover:bg-rose-500/10"
                      onClick={() => remove(c.clip_id)}
                    >
                      Delete
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">
              Clips land in <code className="font-mono">data/own/collected/</code>. Re-run the
              extraction script to fold them into <code className="font-mono">metadata.csv</code>.
            </p>
          </Card>

          <button
            type="button"
            className="btn-ghost w-full"
            onClick={() => {
              store.updateSettings({ signerId })
              setNotice('Signer code saved in this browser.')
            }}
          >
            Remember this signer code
          </button>
        </div>
      </div>
    </div>
  )
}
