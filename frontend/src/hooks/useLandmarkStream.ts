/**
 * Webcam + MediaPipe loop in one hook.
 *
 * Owns the camera, the landmark engine and the animation frame loop, and
 * reports clear states so pages can show a real error instead of a blank box.
 * The video element is never read by anything except MediaPipe.
 */

import { useCallback, useEffect, useRef, useState } from 'react'

import { LandmarkEngine, type LandmarkResult } from '../lib/landmarks'

export type StreamStatus =
  | 'idle'
  | 'loading-models'
  | 'requesting-camera'
  | 'running'
  | 'denied'
  | 'error'

export interface UseLandmarkStream {
  videoRef: React.RefObject<HTMLVideoElement>
  status: StreamStatus
  error: string | null
  fps: number
  hasHands: boolean
  start: () => void
  stop: () => void
}

export function useLandmarkStream(
  onFrame: (result: LandmarkResult) => void,
  options: { autoStart?: boolean } = {},
): UseLandmarkStream {
  const { autoStart = true } = options
  const videoRef = useRef<HTMLVideoElement>(null)
  const engineRef = useRef<LandmarkEngine | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const rafRef = useRef<number>(0)
  const onFrameRef = useRef(onFrame)
  const runningRef = useRef(false)

  const [status, setStatus] = useState<StreamStatus>('idle')
  const [error, setError] = useState<string | null>(null)
  const [fps, setFps] = useState(0)
  const [hasHands, setHasHands] = useState(false)

  onFrameRef.current = onFrame

  const stop = useCallback(() => {
    runningRef.current = false
    cancelAnimationFrame(rafRef.current)
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    engineRef.current?.close()
    engineRef.current = null
    setStatus('idle')
    setFps(0)
    setHasHands(false)
  }, [])

  const start = useCallback(async () => {
    if (runningRef.current) return
    runningRef.current = true
    setError(null)

    try {
      setStatus('loading-models')
      const engine = new LandmarkEngine()
      await engine.init()
      engineRef.current = engine
    } catch (e) {
      runningRef.current = false
      setStatus('error')
      setError(
        'Could not load the MediaPipe models. Check your internet connection - they are fetched from a CDN on first run.',
      )
      return
    }

    try {
      setStatus('requesting-camera')
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      })
      streamRef.current = stream
      const video = videoRef.current
      if (!video) throw new Error('no video element')
      video.srcObject = stream
      await video.play()
    } catch (e) {
      runningRef.current = false
      const name = (e as DOMException)?.name
      setStatus(name === 'NotAllowedError' ? 'denied' : 'error')
      setError(
        name === 'NotAllowedError'
          ? 'Camera permission was refused. Allow it in your browser settings and press Start again.'
          : 'No camera was found, or it is being used by another app.',
      )
      return
    }

    setStatus('running')
    let frames = 0
    let last = performance.now()

    const loop = () => {
      if (!runningRef.current) return
      const video = videoRef.current
      const engine = engineRef.current
      if (video && engine && video.readyState >= 2) {
        const result = engine.detect(video, performance.now())
        if (result) {
          setHasHands(result.hasLeft || result.hasRight)
          onFrameRef.current(result)
        }
        frames++
        const now = performance.now()
        if (now - last >= 1000) {
          setFps(Math.round((frames * 1000) / (now - last)))
          frames = 0
          last = now
        }
      }
      rafRef.current = requestAnimationFrame(loop)
    }
    rafRef.current = requestAnimationFrame(loop)
  }, [])

  useEffect(() => {
    if (autoStart) void start()
    return stop
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return { videoRef, status, error, fps, hasHands, start: () => void start(), stop }
}
