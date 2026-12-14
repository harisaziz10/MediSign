import { useCallback, useEffect, useMemo, useState } from 'react'

import { CameraStage } from '../components/CameraStage'
import { SkeletonPlayer } from '../components/SkeletonPlayer'
import { Banner, Card, EmptyState, PageHeader, cx } from '../components/ui'
import { useSigns } from '../hooks/useSigns'
import { explainError, sleep, useTake } from '../hooks/useTake'
import { api } from '../lib/api'
import { IDLE_LABEL } from '../lib/constants'
import { store, useSettings, useStore } from '../lib/store'

type Mode = 'watch' | 'sign'

function sample<T>(items: T[], n: number, exclude?: T): T[] {
  const pool = items.filter((i) => i !== exclude)
  const out: T[] = []
  while (out.length < n && pool.length) {
    out.push(pool.splice(Math.floor(Math.random() * pool.length), 1)[0])
  }
  return out
}

export function QuizPage() {
  const { signs } = useSigns()
  const [settings] = useSettings()
  const { quiz } = useStore()

  const [mode, setMode] = useState<Mode>('watch')
  const [question, setQuestion] = useState<string | null>(null)
  const [options, setOptions] = useState<string[]>([])
  const [answer, setAnswer] = useState<string | null>(null)
  const [streak, setStreak] = useState(0)
  const [phase, setPhase] = useState<'ready' | 'counting' | 'recording' | 'checking'>('ready')
  const [count, setCount] = useState(0)
  const [error, setError] = useState<string | null>(null)

  const take = useTake()
  const busy = phase !== 'ready'

  const names = useMemo(() => signs.map((s) => s.name), [signs])

  const nextQuestion = useCallback(() => {
    if (names.length < 4) return
    const target = names[Math.floor(Math.random() * names.length)]
    setQuestion(target)
    setAnswer(null)
    setError(null)
    setOptions([target, ...sample(names, 3, target)].sort(() => Math.random() - 0.5))
  }, [names])

  useEffect(() => {
    if (!question && names.length >= 4) nextQuestion()
  }, [names, question, nextQuestion])

  const record = (correct: boolean, given: string) => {
    if (!question) return
    store.addQuiz({ at: Date.now(), mode, sign: question, answer: given, correct })
    setStreak((s) => (correct ? s + 1 : 0))
  }

  const choose = (option: string) => {
    if (answer || !question) return
    setAnswer(option)
    record(option === question, option)
  }

  const signAttempt = async () => {
    if (!question || busy) return
    setError(null)
    try {
      setPhase('counting')
      for (let i = 2; i > 0; i--) {
        setCount(i)
        await sleep(800)
        if (!take.isAlive()) return
      }
      setPhase('recording')
      const { frames, handFrames } = await take.capture(2200)
      if (!take.isAlive()) return

      setPhase('checking')
      if (frames.length < 10) throw new Error('Not enough frames - is the camera running?')
      if (handFrames < 5) throw new Error('I could not see your hands. Move them into frame and try again.')
      const prediction = await api.recognizeClip(frames)
      if (!take.isAlive()) return
      const given = !prediction.sign || prediction.sign === IDLE_LABEL ? 'none' : prediction.sign
      setAnswer(given)
      record(given === question, given)
    } catch (e) {
      if (take.isAlive()) setError(explainError(e))
    } finally {
      if (take.isAlive()) setPhase('ready')
    }
  }

  const recent = quiz.slice(-40)
  const score = recent.filter((a) => a.correct).length
  const mistakes = recent.filter((a) => !a.correct).slice(-8).reverse()

  if (names.length < 4) {
    return (
      <div>
        <PageHeader title="Quiz" />
        <EmptyState title="Waiting for the vocabulary">
          The quiz needs at least four signs from the backend.
        </EmptyState>
      </div>
    )
  }

  return (
    <div>
      <PageHeader
        title="Quiz"
        subtitle="Two modes: recognise a sign from its animation, or sign a word to the camera."
        action={
          <div className="flex items-center gap-4 rounded-xl bg-white px-4 py-2.5 shadow-card dark:bg-slate-900">
            <div>
              <p className="label">Streak</p>
              <p className="text-xl font-bold tabular-nums">{streak}</p>
            </div>
            <div className="h-8 w-px bg-slate-200 dark:bg-slate-700" />
            <div>
              <p className="label">Last 40</p>
              <p className="text-xl font-bold tabular-nums">
                {score}
                <span className="text-sm font-medium text-slate-400">/{recent.length}</span>
              </p>
            </div>
          </div>
        }
      />

      <div className="mb-5 inline-flex rounded-xl bg-slate-100 p-1 dark:bg-slate-800">
        {(['watch', 'sign'] as Mode[]).map((m) => (
          <button
            key={m}
            type="button"
            onClick={() => {
              setMode(m)
              setQuestion(null)
              setAnswer(null)
            }}
            className={cx(
              'rounded-lg px-4 py-2 text-sm font-semibold transition-colors',
              mode === m ? 'bg-white shadow-sm dark:bg-slate-900' : 'text-slate-500',
            )}
          >
            {m === 'watch' ? 'Watch and choose' : 'See a word and sign it'}
          </button>
        ))}
      </div>

      {error && (
        <div className="mb-4">
          <Banner tone="error" title="Could not score that attempt">
            {error}
          </Banner>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_340px]">
        <Card>
          {mode === 'watch' ? (
            <>
              <p className="label">Which word is this?</p>
              {question && (
                <SkeletonPlayer key={question} sign={question} className="mt-3 aspect-[4/3] w-full" showControls />
              )}
              <div className="mt-4 grid gap-2 sm:grid-cols-2">
                {options.map((o) => {
                  const chosen = answer === o
                  const isRight = answer && o === question
                  return (
                    <button
                      key={o}
                      type="button"
                      disabled={Boolean(answer)}
                      onClick={() => choose(o)}
                      className={cx(
                        'rounded-xl border px-4 py-3 text-left text-sm font-semibold capitalize transition-colors',
                        isRight
                          ? 'border-emerald-400 bg-emerald-50 text-emerald-900 dark:bg-emerald-500/10 dark:text-emerald-200'
                          : chosen
                            ? 'border-rose-400 bg-rose-50 text-rose-900 dark:bg-rose-500/10 dark:text-rose-200'
                            : 'border-slate-200 hover:bg-slate-50 dark:border-slate-700 dark:hover:bg-slate-800',
                      )}
                    >
                      {o}
                    </button>
                  )
                })}
              </div>
            </>
          ) : (
            <>
              <p className="label">Sign this word</p>
              <p className="mt-1 text-4xl font-bold capitalize tracking-tight text-brand-800 dark:text-brand-300">
                {question}
              </p>
              <div className="mt-4">
                <CameraStage
                  onFrame={take.onFrame}
                  mirror={settings.mirror}
                  debug={settings.debug}
                  badge={
                    phase === 'recording' ? (
                      <span className="chip animate-ring bg-rose-500 text-white">Recording…</span>
                    ) : phase === 'counting' ? (
                      <span className="chip bg-amber-400 text-amber-950">Get ready… {count}</span>
                    ) : phase === 'checking' ? (
                      <span className="chip bg-slate-900/80 text-slate-200">Checking…</span>
                    ) : (
                      <span className="chip bg-slate-900/80 text-slate-200">Ready</span>
                    )
                  }
                  footer={
                    <button type="button" className="btn-primary" disabled={busy} onClick={() => void signAttempt()}>
                      {phase === 'checking' ? 'Checking…' : busy ? 'Recording…' : 'Sign it now'}
                    </button>
                  }
                />
              </div>
            </>
          )}

          {answer && (
            <div
              className={cx(
                'mt-4 animate-rise rounded-xl p-4 text-sm',
                answer === question
                  ? 'bg-emerald-50 text-emerald-900 dark:bg-emerald-500/10 dark:text-emerald-200'
                  : 'bg-rose-50 text-rose-900 dark:bg-rose-500/10 dark:text-rose-200',
              )}
            >
              <p className="text-base font-bold">
                {answer === question ? 'Correct' : `Not quite - that was "${question}"`}
              </p>
              {mode === 'sign' && answer !== question && (
                <p className="mt-0.5">
                  {answer === 'none'
                    ? 'The model did not see a clear sign. Sign larger and slower during the whole take.'
                    : `The model read your signing as “${answer}”.`}
                </p>
              )}
              <button type="button" className="btn-primary mt-3" onClick={nextQuestion}>
                Next question
              </button>
            </div>
          )}
        </Card>

        <div className="space-y-5">
          <Card>
            <p className="label">Review your mistakes</p>
            {mistakes.length === 0 ? (
              <p className="mt-2 text-sm text-slate-500 dark:text-slate-400">
                No mistakes recorded yet.
              </p>
            ) : (
              <ul className="mt-3 space-y-2">
                {mistakes.map((m, i) => (
                  <li key={`${m.at}-${i}`} className="rounded-lg bg-slate-50 p-3 text-sm dark:bg-slate-800/60">
                    <p className="font-semibold capitalize">{m.sign}</p>
                    <p className="text-xs text-slate-500 dark:text-slate-400">
                      you answered “{m.answer}” · {m.mode === 'watch' ? 'multiple choice' : 'signed'}
                    </p>
                  </li>
                ))}
              </ul>
            )}
          </Card>

          <Card>
            <p className="label">Tip</p>
            <p className="mt-2 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
              In “sign it” mode the model only has about a dozen training videos per word, so a
              wrong answer is often the model's limit rather than yours. Check the Practice page's
              reference animation if you are unsure.
            </p>
          </Card>
        </div>
      </div>
    </div>
  )
}