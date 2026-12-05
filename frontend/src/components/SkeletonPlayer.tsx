/**
 * Plays a reference landmark animation on a canvas.
 *
 * This is how we show a sign without ever redistributing the WLASL video: the
 * backend sends the medoid clip's points and we draw a skeleton from them.
 */

import { useEffect, useRef, useState } from 'react'

import { api, type ReferenceClip } from '../lib/api'
import { clear, drawSkeleton, fitCanvas } from '../lib/skeleton'
import { Spinner, cx } from './ui'

interface Props {
  sign: string
  className?: string
  fps?: number
  loop?: boolean
  playing?: boolean
  showControls?: boolean
  onLoaded?: (clip: ReferenceClip) => void
}

const cache = new Map<string, ReferenceClip>()

export function SkeletonPlayer({
  sign,
  className,
  fps = 18,
  loop = true,
  playing = true,
  showControls = false,
  onLoaded,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [clip, setClip] = useState<ReferenceClip | null>(cache.get(sign) ?? null)
  const [error, setError] = useState<string | null>(null)
  const [frameIndex, setFrameIndex] = useState(0)
  const [isPlaying, setIsPlaying] = useState(playing)

  useEffect(() => setIsPlaying(playing), [playing])

  useEffect(() => {
    let cancelled = false
    const cached = cache.get(sign)
    if (cached) {
      setClip(cached)
      onLoaded?.(cached)
      return
    }
    setClip(null)
    setError(null)
    api
      .reference(sign)
      .then((c) => {
        if (cancelled) return
        cache.set(sign, c)
        setClip(c)
        onLoaded?.(c)
      })
      .catch((e: Error) => !cancelled && setError(e.message))
    return () => {
      cancelled = true
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sign])

  // Advance frames on a timer, not rAF: the reference clip has its own rate.
  useEffect(() => {
    if (!clip || !isPlaying) return
    const id = window.setInterval(() => {
      setFrameIndex((i) => {
        const next = i + 1
        if (next >= clip.n_frames) return loop ? 0 : i
        return next
      })
    }, 1000 / fps)
    return () => window.clearInterval(id)
  }, [clip, isPlaying, fps, loop])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !clip) return
    fitCanvas(canvas)
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    clear(ctx)
    const idx = Math.min(frameIndex, clip.n_frames - 1)
    const pts = clip.frames[idx]
    const flat = new Float32Array(pts.length * 3)
    for (let i = 0; i < pts.length; i++) {
      flat[i * 3] = pts[i][0]
      flat[i * 3 + 1] = pts[i][1]
      flat[i * 3 + 2] = pts[i][2]
    }
    const hands = clip.hands[idx] ?? [1, 1]
    drawSkeleton(ctx, flat, {
      space: 'normalised',
      color: '#0f766e',
      handColor: '#14b8a6',
      lineWidth: 3.5 * (canvas.width / 320),
      pointRadius: 2.2 * (canvas.width / 320),
      hands: [hands[0] > 0.5, hands[1] > 0.5],
      scale: 0.95,
    })
  }, [clip, frameIndex])

  return (
    <div className={cx('relative overflow-hidden rounded-xl bg-slate-100 dark:bg-slate-800/60', className)}>
      <canvas ref={canvasRef} className="h-full w-full" aria-label={`Skeleton animation of the sign ${sign}`} />

      {!clip && !error && (
        <div className="absolute inset-0 grid place-items-center text-slate-400">
          <Spinner />
        </div>
      )}
      {error && (
        <div className="absolute inset-0 grid place-items-center p-3 text-center text-xs text-slate-500">
          {error}
        </div>
      )}
      {clip?.placeholder && (
        <span className="absolute left-2 top-2 chip bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-200">
          placeholder
        </span>
      )}

      {showControls && clip && (
        <div className="absolute inset-x-0 bottom-0 flex items-center gap-2 bg-gradient-to-t from-slate-900/70 to-transparent p-2">
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            className="rounded-lg bg-white/90 px-2.5 py-1 text-xs font-semibold text-slate-800 hover:bg-white"
          >
            {isPlaying ? 'Pause' : 'Play'}
          </button>
          <input
            type="range"
            min={0}
            max={Math.max(0, clip.n_frames - 1)}
            value={Math.min(frameIndex, clip.n_frames - 1)}
            onChange={(e) => {
              setIsPlaying(false)
              setFrameIndex(Number(e.target.value))
            }}
            className="h-1 flex-1 cursor-pointer accent-brand-400"
            aria-label="Scrub the reference animation"
          />
          <span className="tabular-nums text-xs font-medium text-white/90">
            {Math.min(frameIndex + 1, clip.n_frames)}/{clip.n_frames}
          </span>
        </div>
      )}
    </div>
  )
}
