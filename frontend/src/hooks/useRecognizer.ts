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
  history: Array<{ sign: string; confidence: number; at: number }>
  send: (frame: Float32Array) => void
  reset: () => void
  clearHistory: () => void
  configure: (patch: { threshold?: number; k?: number; cooldown?: number }) => void
}

export function useRecognizer(opts: { onResult?: (p: Prediction) => void } = {}): UseRecognizer {
  const socketRef = useRef<WebSocket | null>(null)
  const retryRef = useRef(0)
  const closedRef = useRef(false)
  const onResultRef = useRef(opts.onResult)
  onResultRef.current = opts.onResult

  const [status, setStatus] = useState<SocketStatus>('connecting')
  const [state, setState] = useState<Prediction['state']>('idle')
  const [last, setLast] = useState<Prediction | null>(null)
  const [history, setHistory] = useState<Array<{ sign: string; confidence: number; at: number }>>([])

  const connect = useCallback(() => {
    if (closedRef.current) return
    setStatus('connecting')
    let socket: WebSocket
    try {
      socket = new WebSocket(wsUrl())
    } catch {
      setStatus('error')
      return
    }
    socketRef.current = socket

    socket.onopen = () => {
      retryRef.current = 0
      setStatus('open')
    }
    socket.onerror = () => setStatus('error')
    socket.onclose = () => {
      setStatus('closed')
      if (closedRef.current) return
      const delay = Math.min(8000, 500 * 2 ** retryRef.current++)
      setTimeout(connect, delay)
    }
    socket.onmessage = (event) => {
      let payload: Prediction
      try {
        payload = JSON.parse(event.data as string) as Prediction
      } catch {
        return
      }
      if (payload.error) return
      setState(payload.state ?? 'idle')
      if (payload.state === 'result' && payload.sign) {
        setLast(payload)
        setHistory((h) => [...h, { sign: payload.sign!, confidence: payload.confidence, at: Date.now() }].slice(-50))
        onResultRef.current?.(payload)
      } else if (payload.sign) {
        setLast(payload)
      }
    }
  }, [])

  useEffect(() => {
    closedRef.current = false
    connect()
    return () => {
      closedRef.current = true
      socketRef.current?.close()
    }
  }, [connect])

  const send = useCallback((frame: Float32Array) => {
    const socket = socketRef.current
    if (!socket || socket.readyState !== WebSocket.OPEN) return
    socket.send(JSON.stringify({ type: 'frame', frame: toPlain(frame) }))
  }, [])

  const reset = useCallback(() => {
    socketRef.current?.send(JSON.stringify({ type: 'reset' }))
    setState('idle')
    setLast(null)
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
    history,
    send,
    reset,
    clearHistory: () => setHistory([]),
    configure,
  }
}
