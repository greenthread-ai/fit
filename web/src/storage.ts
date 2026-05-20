import { useEffect, useState } from 'react'

const PREFIX = 'fit:'

export function loadJSON<T>(key: string, fallback: T): T {
  try {
    const v = localStorage.getItem(PREFIX + key)
    return v ? (JSON.parse(v) as T) : fallback
  } catch {
    return fallback
  }
}

export function saveJSON(key: string, value: unknown) {
  try {
    localStorage.setItem(PREFIX + key, JSON.stringify(value))
  } catch {
    // ignore quota errors
  }
}

// useStoredState is useState, but persists to localStorage on every change.
export function useStoredState<T>(key: string, initial: T): [T, (v: T | ((prev: T) => T)) => void] {
  const [state, setState] = useState<T>(() => loadJSON<T>(key, initial))
  useEffect(() => {
    saveJSON(key, state)
  }, [key, state])
  return [state, setState]
}
