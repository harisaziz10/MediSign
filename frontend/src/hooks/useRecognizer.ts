/**
 * WebSocket client for live recognition.
 *
 * Sends one landmark frame at a time (never video), reconnects with a backoff,
 * and holds the last emitted result so the display does not flicker between
 * 'signing' states.
 */

import { useCallback, useEffect, useRef, useState } from 'react'

import { wsUrl, type Prediction } from '../lib/api'
import { toPlain } from '../lib/landmarks'

export type SocketStatus = 'connecting' | 'open' | 'closed' | 'error'

export interface UseRecognizer {
  status: SocketStatus
  state: Prediction['state']
  last: Prediction | null
  /** The most recent finished sign, even when it was too unsure to accept. */
  attempt: Prediction | null
  /** Set when the backend says it cannot recognise anything (e.g. no model). */
  warning: string | null
  history: Array<{ sign: string; confidence: number; at: number }>
  send: (frame: Float32Array) => void
  reset: () => void
  clearHistory: () => void
  configure: (patch: { threshold?: number; k?: number; cooldown?: number }) => void
}

export function useRecognizer(opts: { onResult?: (p: Prediction) => void } = {}): UseRecognizer {
  const socketRef = useRef<WebSocket | null>(null)
  const onResultRef = useRef(opts.onResult)
  onResultRef.current = opts.onResult

  const [status, setStatus] = useState<SocketStatus>('connecting')
  const [state, setState] = useState<Prediction['state']>('idle')
  const [last, setLast] = useState<Prediction | null>(null)
  const [attempt, setAttempt] = useState<Prediction | null>(null)
  const [warning, setWarning] = useState<string | null>(null)
  const [history, setHistory] = useState<Array<{ sign: string; confidence: number; at: number }>>([])

  // Everything about one connection lives inside this effect. The old version kept
  // "closed" in a shared ref, so React StrictMode's mount/unmount/mount left the
  // first socket's late close event free to reconnect and flip the status to
  // "not reachable" while a second socket was working fine.
  useEffect(() => {
    let disposed = false
    let retry = 0
    let timer = 0

    const connect = () => {
      if (disposed) return
      setStatus('connecting')
      let socket: WebSocket
      try {
        socket = new WebSocket(wsUrl())
      } catch {
        setStatus('error')
        return
      }
      socketRef.current = socket
      const current = () => !disposed && socketRef.current === socket

      socket.onopen = () => {
        if (!current()) return
        retry = 0
        setStatus('open')
      }
      socket.onerror = () => {
        if (current()) setStatus('error')
      }
      socket.onclose = () => {
        if (!current()) return
        setStatus('closed')
        const delay = Math.min(8000, 500 * 2 ** retry++)
        timer = window.setTimeout(connect, delay)
      }
      socket.onmessage = (event) => {
        if (!current()) return
        let payload: Prediction
        try {
          payload = JSON.parse(event.data as string) as Prediction
        } catch {
          return
        }
        if (payload.error) return
        setWarning(payload.warning ?? null)
        setState(payload.state ?? 'idle')
        // `frames` is only present when a whole sign has just been classified.
        if (payload.frames !== undefined) setAttempt(payload)
        if (payload.state === 'result' && payload.sign) {
          setLast(payload)
          setHistory((h) => [...h, { sign: payload.sign!, confidence: payload.confidence, at: Date.now() }].slice(-50))
          onResultRef.current?.(payload)
        } else if (payload.sign) {
          setLast(payload)
        }
      }
    }

    connect()
    return () => {
      disposed = true
      window.clearTimeout(timer)
      socketRef.current?.close()
      socketRef.current = null
    }
  }, [])

  const send = useCallback((frame: Float32Array) => {
    const socket = socketRef.current
    if (!socket || socket.readyState !== WebSocket.OPEN) return
    socket.send(JSON.stringify({ type: 'frame', frame: toPlain(frame) }))
  }, [])

  const reset = useCallback(() => {
    const socket = socketRef.current
    if (socket && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'reset' }))
    setState('idle')
    setLast(null)
    setAttempt(null)
  }, [])

  const configure = useCallback((patch: { threshold?: number; k?: number; cooldown?: number }) => {
    const socket = socketRef.current
    if (!socket || socket.readyState !== WebSocket.OPEN) return
    socket.send(JSON.stringify({ type: 'config', ...patch }))
  }, [])

  return {
    status,
    state,
    last,
    attempt,
    warning,
    history,
    send,
    reset,
    clearHistory: () => setHistory([]),
    configure,
  }
}
