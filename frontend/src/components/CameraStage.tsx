/**
 * The webcam panel: video, live skeleton overlay, optional ghost target, and
 * honest states for "camera denied", "loading models", "no hands detected".
 *
 * The <video> is drawn to the screen but never captured, uploaded or stored.
 */

import { useEffect, useRef, useState, type ReactNode } from 'react'

import { useLandmarkStream } from '../hooks/useLandmarkStream'
import { api, type ReferenceClip } from '../lib/api'
import type { LandmarkResult } from '../lib/landmarks'
import { clear, drawSkeleton, fitCanvas } from '../lib/skeleton'
import { Spinner, cx } from './ui'

interface Props {
  onFrame: (r: LandmarkResult) => void
  ghostSign?: string | null
  mirror?: boolean
  debug?: boolean
  badge?: ReactNode
  footer?: ReactNode
  className?: string
  autoStart?: boolean
}

export function CameraStage({
  onFrame,
  ghostSign = null,
  mirror = true,
  debug = false,
  badge,
  footer,
  className,
  autoStart = true,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const latestRef = useRef<LandmarkResult | null>(null)
  const ghostRef = useRef<ReferenceClip | null>(null)
  const ghostFrame = useRef(0)

  const [ghostLoaded, setGhostLoaded] = useState(false)

  const stream = useLandmarkStream((r) => {
    latestRef.current = r
    onFrame(r)
  }, { autoStart })

  // Load the ghost (target) clip when asked for one.
  useEffect(() => {
    ghostRef.current = null
    setGhostLoaded(false)
    if (!ghostSign) return
    let cancelled = false
    api
      .reference(ghostSign)
      .then((c) => {
        if (cancelled) return
        ghostRef.current = c
        ghostFrame.current = 0
        setGhostLoaded(true)
      })
      .catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [ghostSign])

  // One draw loop for both skeletons, so they never tear apart.
  useEffect(() => {
    let raf = 0
    let tick = 0
    const draw = () => {
      const canvas = canvasRef.current
      const ctx = canvas?.getContext('2d')
      if (canvas && ctx) {
        fitCanvas(canvas)
        clear(ctx)
        const scaleUnit = canvas.width / 480

        const ghost = ghostRef.current
        if (ghost) {
          if (tick % 3 === 0) ghostFrame.current = (ghostFrame.current + 1) % ghost.n_frames
          const pts = ghost.frames[ghostFrame.current]
          const flat = new Float32Array(pts.length * 3)
          for (let i = 0; i < pts.length; i++) {
            flat[i * 3] = pts[i][0]
            flat[i * 3 + 1] = pts[i][1]
            flat[i * 3 + 2] = pts[i][2]
          }
          const hands = ghost.hands[ghostFrame.current] ?? [1, 1]
          drawSkeleton(ctx, flat, {
            space: 'normalised',
            color: '#f59e0b',
            handColor: '#fbbf24',
            lineWidth: 6 * scaleUnit,
            pointRadius: 0,
            alpha: 0.45,
            scale: 1.05,
            mirror,
            hands: [hands[0] > 0.5, hands[1] > 0.5],
          })
        }

        const live = latestRef.current
        if (live) {
          drawSkeleton(ctx, live.points, {
            space: 'image',
            color: '#5eead4',
            handColor: '#2dd4bf',
            lineWidth: 3.5 * scaleUnit,
            pointRadius: 2.4 * scaleUnit,
            mirror,
            hands: [live.hasLeft, live.hasRight],
          })
        }
        tick++
      }
      raf = requestAnimationFrame(draw)
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [mirror])

  const overlay = (() => {
    if (stream.status === 'running') return null
    if (stream.status === 'denied' || stream.status === 'error') {
      return (
        <div className="absolute inset-0 grid place-items-center bg-slate-900/80 p-6 text-center">
          <div className="max-w-sm">
            <p className="text-base font-semibold text-white">Camera unavailable</p>
            <p className="mt-1 text-sm text-slate-300">{stream.error}</p>
            <button type="button" className="btn-primary mt-4" onClick={stream.start}>
              Try again
            </button>
          </div>
        </div>
      )
    }
    if (stream.status === 'idle') {
      return (
        <div className="absolute inset-0 grid place-items-center bg-slate-900/80">
          <button type="button" className="btn-primary" onClick={stream.start}>
            Start camera
          </button>
        </div>
      )
    }
    return (
      <div className="absolute inset-0 grid place-items-center gap-2 bg-slate-900/80 text-slate-200">
        <div className="flex items-center gap-2 text-sm">
          <Spinner />
          {stream.status === 'loading-models' ? 'Loading the landmark models…' : 'Waiting for the camera…'}
        </div>
      </div>
    )
  })()

  return (
    <div className={cx('card overflow-hidden p-0', className)}>
      <div className="relative aspect-[4/3] w-full bg-slate-900">
        <video
          ref={stream.videoRef}
          playsInline
          muted
          className={cx('absolute inset-0 h-full w-full object-cover opacity-90', mirror && 'scale-x-[-1]')}
        />
        <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" />

        <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-2">
          {badge}
          {ghostSign && ghostLoaded && (
            <span className="chip bg-amber-400/90 text-amber-950">Target: {ghostSign}</span>
          )}
        </div>

        {stream.status === 'running' && !stream.hasHands && (
          <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center">
            <span className="chip bg-slate-900/80 text-slate-100">
              No hands detected — move into frame
            </span>
          </div>
        )}

        {debug && stream.status === 'running' && (
          <span className="pointer-events-none absolute right-3 top-3 chip bg-slate-900/80 font-mono text-slate-100">
            {stream.fps} fps
          </span>
        )}

        {overlay}
      </div>
      {footer && <div className="border-t border-slate-200 p-3 dark:border-slate-800">{footer}</div>}
    </div>
  )
}
