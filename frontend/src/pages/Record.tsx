import { useCallback, useEffect, useRef, useState } from 'react'

import { CameraStage } from '../components/CameraStage'
import { Banner, Card, PageHeader, cx } from '../components/ui'
import { useSigns } from '../hooks/useSigns'
import { api } from '../lib/api'
import { IDLE_LABEL } from '../lib/constants'
import type { LandmarkResult } from '../lib/landmarks'
import { store, useSettings } from '../lib/store'

const TAKE_MS = 2000
const COUNTDOWN = 3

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

  const buffer = useRef<number[][]>([])
  const recording = useRef(false)

  const onFrame = useCallback((r: LandmarkResult) => {
    if (!recording.current) return
    buffer.current.push(Array.from(r.frame, (v) => Math.round(v * 10000) / 10000))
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

  useEffect(() => {
    if (phase !== 'counting') return
    if (count === 0) {
      buffer.current = []
      recording.current = true
      setPhase('recording')
      const id = window.setTimeout(async () => {
        recording.current = false
        setPhase('saving')
        try {
          if (buffer.current.length < 10) throw new Error('Too few frames captured.')
          await api.collect({ frames: buffer.current, label, signer_id: signerId, consent: true })
          setNotice(`Saved one "${label}" clip.`)
          await refresh(signerId)
        } catch (e) {
          setError((e as Error).message)
        } finally {
          setPhase('ready')
          window.setTimeout(() => setNotice(null), 3000)
        }
      }, TAKE_MS)
      return () => window.clearTimeout(id)
    }
    const id = window.setTimeout(() => setCount((c) => c - 1), 800)
    return () => window.clearTimeout(id)
  }, [phase, count, label, signerId, refresh])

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

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_380px]">
        <CameraStage
          onFrame={onFrame}
          mirror={settings.mirror}
          debug={settings.debug}
          badge={
            phase === 'recording' ? (
              <span className="chip animate-ring bg-rose-500 text-white">Recording {label}</span>
            ) : phase === 'counting' ? (
              <span className="chip bg-amber-400 text-amber-950">{count || 'go'}</span>
            ) : (
              <span className="chip bg-slate-900/80 text-slate-200">Idle</span>
            )
          }
          footer={
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                className="btn-primary"
                disabled={!canRecord}
                onClick={() => {
                  setError(null)
                  setCount(COUNTDOWN)
                  setPhase('counting')
                }}
              >
                {phase === 'saving' ? 'Saving…' : `Record a "${label}" clip`}
              </button>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {canRecord
                  ? '2 second take after a 3 second countdown.'
                  : 'Enter a signer code and tick consent first.'}
              </p>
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
