import { useMemo } from 'react'
import { Link } from 'react-router-dom'

import { Card, EmptyState, PageHeader, Stat, cx } from '../components/ui'
import { useSigns } from '../hooks/useSigns'
import { store, useStore } from '../lib/store'

export function ProgressPage() {
  const { signs } = useSigns()
  const { learned, quiz, practice } = useStore()

  const quizAcc = quiz.length ? quiz.filter((q) => q.correct).length / quiz.length : null
  const practiceAcc = practice.length
    ? practice.filter((p) => p.correct).length / practice.length
    : null

  const perSign = useMemo(() => {
    return signs
      .map((s) => {
        const p = practice.filter((x) => x.sign === s.name)
        const q = quiz.filter((x) => x.sign === s.name)
        const attempts = p.length + q.length
        const correct = p.filter((x) => x.correct).length + q.filter((x) => x.correct).length
        return {
          name: s.name,
          learned: learned.includes(s.name),
          attempts,
          accuracy: attempts ? correct / attempts : null,
        }
      })
      .sort((a, b) => (a.accuracy ?? 2) - (b.accuracy ?? 2))
  }, [signs, practice, quiz, learned])

  const weakest = perSign.filter((s) => s.accuracy !== null && s.attempts >= 2).slice(0, 5)

  return (
    <div>
      <PageHeader
        title="Your progress"
        subtitle="Stored in this browser only - nothing here is uploaded."
        action={
          <button
            type="button"
            className="btn-ghost"
            onClick={() => {
              if (confirm('Clear all learned marks, quiz history and practice history?')) store.reset()
            }}
          >
            Reset progress
          </button>
        }
      />

      <div className="mb-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Signs learned" value={`${learned.length}/${signs.length || 20}`} />
        <Stat
          label="Quiz accuracy"
          value={quizAcc === null ? '—' : `${(quizAcc * 100).toFixed(0)}%`}
          hint={`${quiz.length} questions`}
        />
        <Stat
          label="Practice accuracy"
          value={practiceAcc === null ? '—' : `${(practiceAcc * 100).toFixed(0)}%`}
          hint={`${practice.length} attempts`}
        />
        <Stat label="Total attempts" value={quiz.length + practice.length} />
      </div>

      {quiz.length + practice.length === 0 && learned.length === 0 ? (
        <EmptyState title="No activity yet">
          Mark signs as learned on the <Link to="/" className="font-semibold underline">Learn</Link>{' '}
          page, then try the Practice and Quiz pages.
        </EmptyState>
      ) : (
        <div className="grid gap-5 lg:grid-cols-2">
          <Card>
            <p className="label mb-3">Per sign</p>
            <ul className="space-y-2">
              {perSign.map((s) => (
                <li key={s.name} className="flex items-center gap-3">
                  <span className="w-28 shrink-0 truncate text-sm font-medium capitalize">{s.name}</span>
                  <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                    <div
                      className={cx(
                        'h-full rounded-full',
                        s.accuracy === null
                          ? 'bg-slate-300 dark:bg-slate-700'
                          : s.accuracy >= 0.7
                            ? 'bg-emerald-500'
                            : s.accuracy >= 0.4
                              ? 'bg-amber-500'
                              : 'bg-rose-500',
                      )}
                      style={{ width: `${(s.accuracy ?? 0) * 100}%` }}
                    />
                  </div>
                  <span className="w-20 shrink-0 text-right text-xs tabular-nums text-slate-500">
                    {s.accuracy === null ? 'no data' : `${(s.accuracy * 100).toFixed(0)}% / ${s.attempts}`}
                  </span>
                  {s.learned && <span className="chip bg-brand-100 text-brand-800 dark:bg-brand-500/15 dark:text-brand-300">✓</span>}
                </li>
              ))}
            </ul>
          </Card>

          <div className="space-y-5">
            <Card>
              <p className="label mb-3">Work on these next</p>
              {weakest.length === 0 ? (
                <p className="text-sm text-slate-500 dark:text-slate-400">
                  Not enough attempts yet to tell.
                </p>
              ) : (
                <ul className="space-y-2">
                  {weakest.map((s) => (
                    <li key={s.name} className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60">
                      <span className="text-sm font-medium capitalize">{s.name}</span>
                      <Link to={`/practice?sign=${encodeURIComponent(s.name)}`} className="btn-ghost px-3 py-1.5 text-xs">
                        Practise
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </Card>

            <Card>
              <p className="label mb-3">Recent activity</p>
              <ul className="max-h-72 space-y-1.5 overflow-y-auto pr-1">
                {[...quiz.map((q) => ({ ...q, kind: 'quiz' as const })), ...practice.map((p) => ({ ...p, kind: 'practice' as const }))]
                  .sort((a, b) => b.at - a.at)
                  .slice(0, 30)
                  .map((item, i) => (
                    <li
                      key={`${item.at}-${i}`}
                      className="flex items-center justify-between rounded-lg bg-slate-50 px-3 py-2 text-sm dark:bg-slate-800/60"
                    >
                      <span className="capitalize">
                        <span className="font-medium">{item.sign}</span>
                        <span className="ml-2 text-xs text-slate-400">{item.kind}</span>
                      </span>
                      <span className={item.correct ? 'text-emerald-600' : 'text-rose-600'}>
                        {item.correct ? 'correct' : 'wrong'}
                      </span>
                    </li>
                  ))}
              </ul>
            </Card>
          </div>
        </div>
      )}
    </div>
  )
}
