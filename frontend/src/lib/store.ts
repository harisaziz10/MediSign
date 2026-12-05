/**
 * Progress and settings, stored in the browser only.
 *
 * Nothing here is sent anywhere. Clearing site data resets it, which is what
 * the About page tells the user.
 */

import { useCallback, useEffect, useState } from 'react'

const KEY = 'medisign.v1'

export interface QuizAttempt {
  at: number
  mode: 'watch' | 'sign'
  sign: string
  answer: string
  correct: boolean
}

export interface PracticeAttempt {
  at: number
  sign: string
  predicted: string | null
  confidence: number
  correct: boolean
}

export interface Settings {
  dark: boolean
  largeText: boolean
  highContrast: boolean
  speech: boolean
  debug: boolean
  mirror: boolean
  signerId: string
}

export interface StoreState {
  learned: string[]
  quiz: QuizAttempt[]
  practice: PracticeAttempt[]
  settings: Settings
}

export const DEFAULT_STATE: StoreState = {
  learned: [],
  quiz: [],
  practice: [],
  settings: {
    dark: window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false,
    largeText: false,
    highContrast: false,
    speech: false,
    debug: false,
    mirror: true,
    signerId: '',
  },
}

function read(): StoreState {
  try {
    const raw = localStorage.getItem(KEY)
    if (!raw) return DEFAULT_STATE
    const parsed = JSON.parse(raw) as Partial<StoreState>
    return {
      ...DEFAULT_STATE,
      ...parsed,
      settings: { ...DEFAULT_STATE.settings, ...(parsed.settings ?? {}) },
    }
  } catch {
    return DEFAULT_STATE
  }
}

function write(state: StoreState): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(state))
  } catch {
    /* storage full or blocked - progress just will not persist */
  }
}

const listeners = new Set<(s: StoreState) => void>()
let current = read()

function set(updater: (s: StoreState) => StoreState): void {
  current = updater(current)
  write(current)
  listeners.forEach((fn) => fn(current))
}

export const store = {
  get: () => current,
  set,
  subscribe(fn: (s: StoreState) => void): () => void {
    listeners.add(fn)
    return () => listeners.delete(fn)
  },
  toggleLearned(sign: string) {
    set((s) => ({
      ...s,
      learned: s.learned.includes(sign)
        ? s.learned.filter((x) => x !== sign)
        : [...s.learned, sign],
    }))
  },
  addQuiz(a: QuizAttempt) {
    set((s) => ({ ...s, quiz: [...s.quiz, a].slice(-500) }))
  },
  addPractice(a: PracticeAttempt) {
    set((s) => ({ ...s, practice: [...s.practice, a].slice(-500) }))
  },
  updateSettings(patch: Partial<Settings>) {
    set((s) => ({ ...s, settings: { ...s.settings, ...patch } }))
  },
  reset() {
    set(() => ({ ...DEFAULT_STATE, settings: current.settings }))
  },
}

export function useStore(): StoreState {
  const [state, setState] = useState(current)
  useEffect(() => store.subscribe(setState), [])
  return state
}

export function useSettings(): [Settings, (patch: Partial<Settings>) => void] {
  const state = useStore()
  const update = useCallback((patch: Partial<Settings>) => store.updateSettings(patch), [])
  return [state.settings, update]
}

/** Keep the <html> classes in step with the accessibility settings. */
export function applySettings(s: Settings): void {
  const root = document.documentElement
  root.classList.toggle('dark', s.dark)
  root.classList.toggle('text-lg-mode', s.largeText)
  root.classList.toggle('high-contrast', s.highContrast)
}

export function speak(text: string): void {
  if (!('speechSynthesis' in window)) return
  window.speechSynthesis.cancel()
  const utter = new SpeechSynthesisUtterance(text)
  utter.rate = 0.95
  window.speechSynthesis.speak(utter)
}
