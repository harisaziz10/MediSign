import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'

import { SkeletonPlayer } from '../components/SkeletonPlayer'
import { Banner, Card, EmptyState, PageHeader, Spinner, cx } from '../components/ui'
import { useSigns } from '../hooks/useSigns'
import { CATEGORY_ORDER, CATEGORY_STYLE } from '../lib/constants'
import { store, useStore } from '../lib/store'
import type { SignInfo } from '../lib/api'

function SignCard({ sign, learned }: { sign: SignInfo; learned: boolean }) {
  const [open, setOpen] = useState(false)
  return (
    <article className={cx('card flex flex-col overflow-hidden', learned && 'ring-1 ring-brand-500')}>
      <SkeletonPlayer sign={sign.name} className="aspect-[4/3] w-full" showControls={open} />

      <div className="flex flex-1 flex-col gap-3 p-4">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold capitalize leading-tight">{sign.name}</h3>
            <span className={cx('chip mt-1.5', CATEGORY_STYLE[sign.category] ?? CATEGORY_STYLE.Other)}>
              {sign.category}
            </span>
          </div>
          {learned && (
            <span className="chip bg-brand-100 text-brand-800 dark:bg-brand-500/15 dark:text-brand-300">
              learned
            </span>
          )}
        </div>

        <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-400">{sign.description}</p>

        <div className="mt-auto flex flex-wrap items-center gap-2 pt-1">
          <button
            type="button"
            className={learned ? 'btn-ghost' : 'btn-primary'}
            onClick={() => store.toggleLearned(sign.name)}
          >
            {learned ? 'Mark as not learned' : 'Mark as learned'}
          </button>
          <Link to={`/practice?sign=${encodeURIComponent(sign.name)}`} className="btn-ghost">
            Practise
          </Link>
          <button type="button" className="btn-ghost px-3" onClick={() => setOpen((o) => !o)}>
            {open ? 'Hide controls' : 'Step through'}
          </button>
        </div>

        <p className="text-xs text-slate-400 dark:text-slate-500">
          {sign.examples > 0
            ? `${sign.examples} training clips in our dataset`
            : 'No training clips extracted yet'}
          {sign.has_reference ? '' : ' · reference animation is a placeholder'}
        </p>
      </div>
    </article>
  )
}

export function LearnPage() {
  const { signs, loading, error } = useSigns()
  const { learned } = useStore()
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState<string>('All')
  const [onlyUnlearned, setOnlyUnlearned] = useState(false)

  const categories = useMemo(() => {
    const present = new Set(signs.map((s) => s.category))
    return ['All', ...CATEGORY_ORDER.filter((c) => present.has(c))]
  }, [signs])

  const filtered = useMemo(
    () =>
      signs.filter((s) => {
        if (category !== 'All' && s.category !== category) return false
        if (onlyUnlearned && learned.includes(s.name)) return false
        if (query && !s.name.includes(query.toLowerCase())) return false
        return true
      }),
    [signs, category, onlyUnlearned, query, learned],
  )

  const grouped = useMemo(() => {
    const map = new Map<string, SignInfo[]>()
    for (const s of filtered) {
      const list = map.get(s.category) ?? []
      list.push(s)
      map.set(s.category, list)
    }
    return [...map.entries()].sort(
      (a, b) => CATEGORY_ORDER.indexOf(a[0]) - CATEGORY_ORDER.indexOf(b[0]),
    )
  }, [filtered])

  return (
    <div>
      <PageHeader
        title="Learn the signs"
        subtitle="Twenty hospital signs, grouped by what they are for. Each card plays a skeleton of a real reference clip - no video, just the landmarks."
        action={
          <div className="flex items-center gap-3 rounded-xl bg-white px-4 py-2.5 shadow-card dark:bg-slate-900">
            <div className="text-right">
              <p className="label">Learned</p>
              <p className="text-xl font-bold tabular-nums">
                {learned.length}
                <span className="text-sm font-medium text-slate-400">/{signs.length || 20}</span>
              </p>
            </div>
            <div className="h-10 w-10">
              <svg viewBox="0 0 36 36" className="h-10 w-10 -rotate-90">
                <circle cx="18" cy="18" r="15" className="fill-none stroke-slate-200 dark:stroke-slate-800" strokeWidth="5" />
                <circle
                  cx="18"
                  cy="18"
                  r="15"
                  className="fill-none stroke-brand-600 transition-all"
                  strokeWidth="5"
                  strokeLinecap="round"
                  strokeDasharray={`${(learned.length / Math.max(signs.length, 1)) * 94.2} 94.2`}
                />
              </svg>
            </div>
          </div>
        }
      />

      {error && (
        <div className="mb-4">
          <Banner tone="error" title="Could not load the vocabulary">
            {error} Start the backend with <code className="font-mono">uvicorn backend.app:app --port 8000</code>.
          </Banner>
        </div>
      )}

      <Card className="mb-6">
        <div className="flex flex-wrap items-center gap-3">
          <div className="min-w-[200px] flex-1">
            <label className="label" htmlFor="search">
              Search
            </label>
            <input
              id="search"
              className="input mt-1"
              placeholder="e.g. water"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div>
            <p className="label mb-1">Category</p>
            <div className="flex flex-wrap gap-1.5">
              {categories.map((c) => (
                <button
                  key={c}
                  type="button"
                  onClick={() => setCategory(c)}
                  className={cx(
                    'rounded-lg px-3 py-2 text-sm font-medium transition-colors',
                    category === c
                      ? 'bg-brand-700 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700',
                  )}
                >
                  {c}
                </button>
              ))}
            </div>
          </div>
          <label className="flex items-center gap-2 self-end text-sm font-medium">
            <input
              type="checkbox"
              className="h-4 w-4 rounded accent-brand-600"
              checked={onlyUnlearned}
              onChange={(e) => setOnlyUnlearned(e.target.checked)}
            />
            Hide learned
          </label>
        </div>
      </Card>

      {loading && (
        <div className="flex items-center gap-2 text-sm text-slate-500">
          <Spinner /> Loading signs…
        </div>
      )}

      {!loading && filtered.length === 0 && (
        <EmptyState title="Nothing matches that filter">
          Try clearing the search box or choosing “All”.
        </EmptyState>
      )}

      <div className="space-y-8">
        {grouped.map(([cat, items]) => (
          <section key={cat}>
            <h2 className="mb-3 text-sm font-bold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              {cat}
              <span className="ml-2 font-medium normal-case text-slate-400">{items.length} signs</span>
            </h2>
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              {items.map((s) => (
                <SignCard key={s.name} sign={s} learned={learned.includes(s.name)} />
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  )
}
