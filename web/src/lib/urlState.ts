// Shareable URL state. The full UI state (models, inventory, workload,
// constraints) is encoded into the URL hash fragment (#s=…) so links can be
// copied and shared. The hash is never sent to the server (not in access logs),
// and the HF token is deliberately excluded from the shared state.

import type { ShareState } from '@/types'

const HASH_KEY = 's'

// --- Unicode-safe base64url ---

function bytesToBase64Url(bytes: Uint8Array): string {
  let bin = ''
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i])
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
}

function base64UrlToBytes(s: string): Uint8Array {
  const b64 = s.replace(/-/g, '+').replace(/_/g, '/') + '==='.slice((s.length + 3) % 4)
  const bin = atob(b64)
  const out = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i)
  return out
}

export function encodeState(state: ShareState): string {
  const json = JSON.stringify(state)
  return bytesToBase64Url(new TextEncoder().encode(json))
}

export function decodeState(encoded: string): ShareState | null {
  try {
    const json = new TextDecoder().decode(base64UrlToBytes(encoded))
    const obj = JSON.parse(json) as ShareState
    if (!obj || obj.v !== 1 || !Array.isArray(obj.models) || !Array.isArray(obj.nodes)) return null
    return obj
  } catch {
    return null
  }
}

// readShareState parses the current location hash, returning the decoded state
// or null when there is no (valid) shared state.
export function readShareState(): ShareState | null {
  const hash = window.location.hash.replace(/^#/, '')
  if (!hash) return null
  const params = new URLSearchParams(hash)
  const enc = params.get(HASH_KEY)
  return enc ? decodeState(enc) : null
}

// writeShareState replaces the hash without pushing a history entry, so typing
// in the form doesn't spam the back button.
export function writeShareState(state: ShareState): void {
  const enc = encodeState(state)
  const url = `${window.location.pathname}${window.location.search}#${HASH_KEY}=${enc}`
  window.history.replaceState(null, '', url)
}

// shareURL returns the absolute URL embedding the given state.
export function shareURL(state: ShareState): string {
  const enc = encodeState(state)
  return `${window.location.origin}${window.location.pathname}${window.location.search}#${HASH_KEY}=${enc}`
}
