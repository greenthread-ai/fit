import { Plus, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { cn } from '@/lib/utils'
import type { ModelEntry } from '@/types'

export function newModel(hf_id = ''): ModelEntry {
  return { uid: crypto.randomUUID(), hf_id }
}

interface ModelsEditorProps {
  models: ModelEntry[]
  setModels: (next: ModelEntry[]) => void
  advanced: boolean
}

export function ModelsEditor({ models, setModels, advanced }: ModelsEditorProps) {
  const update = (uid: string, patch: Partial<ModelEntry>) =>
    setModels(models.map((m) => (m.uid === uid ? { ...m, ...patch } : m)))
  const remove = (uid: string) => setModels(models.filter((m) => m.uid !== uid))
  const add = () => setModels([...models, newModel()])

  return (
    <div className="space-y-2.5">
      {models.map((m, i) => (
        <div key={m.uid} className="rounded-md border bg-background p-2.5">
          <div className="flex items-center gap-2">
            <span className="w-4 shrink-0 text-center text-xs tabular-nums text-muted-foreground">
              {i + 1}
            </span>
            <Input
              value={m.hf_id}
              onChange={(e) => update(m.uid, { hf_id: e.target.value })}
              placeholder="org/Model-Name"
              className="h-8 flex-1 font-mono text-xs"
              aria-label={`Model ${i + 1} Hugging Face ID`}
            />
            <Button
              type="button"
              variant="ghost"
              size="icon"
              className="h-7 w-7 shrink-0"
              onClick={() => remove(m.uid)}
              aria-label={`Remove model ${i + 1}`}
              disabled={models.length <= 1}
            >
              <X className="h-3.5 w-3.5" />
            </Button>
          </div>

          {advanced && (
            <div className="mt-2 space-y-2 pl-6 text-xs">
              <div className="flex flex-wrap items-center gap-3">
                <Input
                  value={m.revision ?? ''}
                  onChange={(e) => update(m.uid, { revision: e.target.value || undefined })}
                  placeholder="revision"
                  className="h-7 w-28 font-mono text-[11px]"
                  aria-label="revision"
                />
                <label className="flex items-center gap-1.5 text-muted-foreground">
                  replicas
                  <Input
                    type="number"
                    min={1}
                    value={m.replicas ?? 1}
                    onChange={(e) => update(m.uid, { replicas: Math.max(1, Number(e.target.value) || 1) })}
                    className="h-7 w-14 text-[11px]"
                    aria-label="replicas"
                  />
                </label>
                <label
                  className={cn(
                    'flex cursor-pointer items-center gap-1.5 text-muted-foreground',
                    m.dedicated && 'text-foreground',
                  )}
                >
                  <input
                    type="checkbox"
                    checked={!!m.dedicated}
                    onChange={(e) => update(m.uid, { dedicated: e.target.checked || undefined })}
                    className="h-3.5 w-3.5 accent-foreground"
                  />
                  dedicated GPUs
                </label>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-muted-foreground">
                <span className="text-[10.5px] uppercase tracking-wider">SLO</span>
                <SloInput
                  label="TTFT"
                  unit="ms"
                  value={m.slo?.target_ttft_p95_ms}
                  onChange={(v) => update(m.uid, { slo: cleanSlo({ ...m.slo, target_ttft_p95_ms: v }) })}
                />
                <SloInput
                  label="TPOT"
                  unit="ms"
                  value={m.slo?.target_tpot_p95_ms}
                  onChange={(v) => update(m.uid, { slo: cleanSlo({ ...m.slo, target_tpot_p95_ms: v }) })}
                />
                <SloInput
                  label="decode"
                  unit="tok/s"
                  value={m.slo?.target_decode_tps_per_user}
                  onChange={(v) => update(m.uid, { slo: cleanSlo({ ...m.slo, target_decode_tps_per_user: v }) })}
                />
              </div>
            </div>
          )}
        </div>
      ))}

      <Button type="button" variant="outline" size="sm" className="w-full" onClick={add}>
        <Plus className="h-3.5 w-3.5" />
        Add model
      </Button>
    </div>
  )
}

function SloInput({
  label,
  unit,
  value,
  onChange,
}: {
  label: string
  unit: string
  value?: number
  onChange: (v: number) => void
}) {
  return (
    <label className="flex items-center gap-1">
      <span>{label}</span>
      <Input
        type="number"
        min={0}
        value={value ?? 0}
        onChange={(e) => onChange(Math.max(0, Number(e.target.value) || 0))}
        className="h-7 w-16 text-[11px]"
        aria-label={`${label} target (${unit})`}
      />
      <span className="text-[10px]">{unit}</span>
    </label>
  )
}

// cleanSlo drops a SLO object that has no positive targets so it isn't sent or
// persisted as noise.
function cleanSlo(slo: ModelEntry['slo']): ModelEntry['slo'] {
  if (!slo) return undefined
  const any =
    (slo.target_ttft_p95_ms ?? 0) > 0 ||
    (slo.target_tpot_p95_ms ?? 0) > 0 ||
    (slo.target_decode_tps_per_user ?? 0) > 0
  return any ? slo : undefined
}
