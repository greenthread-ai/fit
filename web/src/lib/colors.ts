// Stable per-model colors shared between the cluster view and the model list.
// Class strings are literal so Tailwind's JIT keeps them in the build.

const PALETTE = [
  'bg-emerald-500',
  'bg-sky-500',
  'bg-violet-500',
  'bg-amber-500',
  'bg-rose-500',
  'bg-cyan-500',
  'bg-fuchsia-500',
  'bg-lime-600',
  'bg-orange-500',
  'bg-indigo-500',
]

export type ColorMap = Record<string, string>

export function buildColorMap(labels: string[]): ColorMap {
  const map: ColorMap = {}
  let i = 0
  for (const l of labels) {
    if (!(l in map)) {
      map[l] = PALETTE[i % PALETTE.length]
      i++
    }
  }
  return map
}
