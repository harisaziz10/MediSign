import { useEffect, useState } from 'react'

import { api, type SignInfo } from '../lib/api'

/** The vocabulary, fetched once and shared through a tiny module cache. */
let cached: SignInfo[] | null = null

export function useSigns(): { signs: SignInfo[]; loading: boolean; error: string | null } {
  const [signs, setSigns] = useState<SignInfo[]>(cached ?? [])
  const [loading, setLoading] = useState(cached === null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (cached) return
    let cancelled = false
    api
      .signs()
      .then((s) => {
        if (cancelled) return
        cached = s
        setSigns(s)
        setLoading(false)
      })
      .catch((e: Error) => {
        if (cancelled) return
        setError(e.message)
        setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  return { signs, loading, error }
}
