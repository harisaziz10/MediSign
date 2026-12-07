/**
 * Record a fixed-length "take" of landmark frames.
 *
 * Why this exists: Practice, Quiz and Record each used a useEffect that set a
 * setTimeout to stop recording. But that same effect also changed `phase`, which
 * is one of its own dependencies, so React ran the cleanup function straight
 * away and cancelled the timer. The take never ended. A promise-based timer
 * has no cleanup to trip over, so `capture()` always resolves.
 */

import { useCallback, useEffect, useRef } from 'react'

import type { LandmarkResult } from '../lib/landmarks'

export interface Take {
  frames: number[][]
  /** How many of those frames actually had at least one hand in view. */
  handFrames: number
}

export const sleep = (ms: number) => new Promise<void>((resolve) => window.setTimeout(resolve, ms))

export function useTake() {
  const buffer = useRef<number[][]>([])
  const handFrames = useRef(0)
  const recording = useRef(false)
  const alive = useRef(true)

  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
      recording.current = false
    }
  }, [])

  /** Pass this to <CameraStage onFrame=...>. */
  const onFrame = useCallback((r: LandmarkResult) => {
    if (!recording.current) return
    buffer.current.push(Array.from(r.frame, (v) => Math.round(v * 10000) / 10000))
    if (r.hasLeft || r.hasRight) handFrames.current++
  }, [])

  /** Record for `ms` milliseconds, then resolve with everything captured. */
  const capture = useCallback((ms: number) => {
    return new Promise<Take>((resolve) => {
      buffer.current = []
      handFrames.current = 0
      recording.current = true
      window.setTimeout(() => {
        recording.current = false
        resolve({ frames: buffer.current, handFrames: handFrames.current })
      }, ms)
    })
  }, [])

  /** False once the page has been left; async flows should stop touching state. */
  const isAlive = useCallback(() => alive.current, [])

  return { onFrame, capture, isAlive }
}

/** Turn a failed API call into something a person can act on. */
export function explainError(e: unknown): string {
  const err = e as { message?: string; status?: number }
  const msg = err?.message ?? 'Something went wrong.'
  if (err?.status === 503 || /no model loaded/i.test(msg)) {
    return (
      'The backend has no trained model yet, so it cannot tell whether a sign is right. ' +
      'Run scripts/extract_wlasl_landmarks.py, then scripts/train.py, then restart the backend ' +
      '(see GUIDE.md section 4).'
    )
  }
  return msg
}
