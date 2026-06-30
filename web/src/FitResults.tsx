import { ChevronDown } from 'lucide-react'
import { ClusterMap } from '@/components/cluster-view'
import { CodeBlock } from '@/components/code-block'
import { MemoryBar } from '@/components/memory-bar'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { buildColorMap } from '@/lib/colors'
import { cn } from '@/lib/utils'
import { verdictMeta, type VerdictTone } from '@/lib/verdict'
import type { Configuration, FitModelResult, FitResponse } from '@/types'

interface FitResultsProps {
  loading: boolean
  error: string | null
  resp: FitResponse | null
  advanced: boolean
}

export function FitResults({ loading, error, resp, advanced }: FitResultsProps) {
  if (error) {
    return (
      <Card className="border-destructive/40">
        <CardHeader className="pb-2">
          <CardTitle className="text-sm text-destructive">Error</CardTitle>
        </CardHeader>
        <CardContent className="text-sm text-muted-foreground">{error}</CardContent>
      </Card>
    )
  }
  if (loading && !resp) {
    return (
      <div className="space-y-3">
        <Skeleton className="h-7 w-40" />
        <Skeleton className="h-32 w-full" />
        <Skeleton className="h-24 w-full" />
      </div>
    )
  }
  if (!resp) {
    return (
      <div className="flex h-full min-h-[40vh] items-center justify-center text-center">
        <div className="max-w-sm space-y-1">
          <p className="text-sm font-medium">Add models and GPUs to see how they fit.</p>
          <p className="text-xs text-muted-foreground">
            Fitment and placement update live as you edit.
          </p>
        </div>
      </div>
    )
  }

  const meta = verdictMeta(resp.verdict)
  const colors = buildColorMap(resp.models.map((m) => m.label))
  const fittedCount = resp.models.filter((m) => m.fitted).length

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <Badge variant={toneToBadgeVariant(meta.tone)}>{meta.label}</Badge>
        <span className="text-xs text-muted-foreground">
          {fittedCount}/{resp.models.length} models placed
          {resp.diagnostics?.elapsed_ms != null && ` · ${resp.diagnostics.elapsed_ms} ms`}
        </span>
      </div>

      {resp.warnings?.map((w, i) => (
        <p key={i} className="rounded-md border border-warn/30 bg-warn-soft/40 px-3 py-2 text-xs text-warn">
          {w}
        </p>
      ))}

      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-sm">Cluster placement</CardTitle>
        </CardHeader>
        <CardContent>
          <ClusterMap cluster={resp.cluster} colors={colors} />
        </CardContent>
      </Card>

      <div className="space-y-3">
        {resp.models.map((m) => (
          <ModelCard key={`${m.label}-${m.hf_id}`} m={m} color={colors[m.label]} advanced={advanced} />
        ))}
      </div>
    </div>
  )
}

function ModelCard({ m, color, advanced }: { m: FitModelResult; color: string; advanced: boolean }) {
  const cfg = m.chosen
  return (
    <Card className={cn(!m.fitted && 'border-destructive/40')}>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className={cn('h-3 w-3 shrink-0 rounded-sm', color)} aria-hidden />
          <div className="min-w-0">
            <div className="truncate text-sm font-medium">{m.label}</div>
            {m.label !== m.hf_id && (
              <div className="truncate font-mono text-[11px] text-muted-foreground">{m.hf_id}</div>
            )}
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {m.fitted && cfg && !cfg.meets_slo && <Badge variant="warn">SLO missed</Badge>}
          {m.fitted ? <Badge variant="success">placed</Badge> : <Badge variant="destructive">no fit</Badge>}
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        {!m.fitted && <p className="text-xs text-destructive">{m.reason}</p>}

        {cfg && (
          <>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
              <Stat label="quant" value={`${cfg.engine_config.quantization} · kv=${cfg.engine_config.kv_cache_dtype}`} />
              <Stat label="topology" value={topoStr(cfg)} />
              <Stat label="GPUs" value={`${m.gpu_ids?.length ?? cfg.placement.gpu_ids.length}`} />
              <Stat label="per-GPU" value={`${cfg.memory_per_gpu_gb.total_used.toFixed(1)} GB`} />
              {m.dedicated && <span className="text-muted-foreground">dedicated</span>}
              {(m.replicas ?? 1) > 1 && <span className="text-muted-foreground">×{m.replicas} replicas</span>}
            </div>
            {m.gpu_ids && m.gpu_ids.length > 0 && (
              <div className="font-mono text-[10.5px] text-muted-foreground">{m.gpu_ids.join('  ')}</div>
            )}

            {advanced && <AdvancedDetail cfg={cfg} altCount={m.alternatives?.length ?? 0} />}
          </>
        )}
      </CardContent>
    </Card>
  )
}

function AdvancedDetail({ cfg, altCount }: { cfg: Configuration; altCount: number }) {
  const m = cfg.memory_per_gpu_gb
  const p = cfg.performance_estimate
  return (
    <details className="group rounded-md border bg-muted/20 p-2.5 text-xs">
      <summary className="flex cursor-pointer items-center gap-1 font-medium text-muted-foreground hover:text-foreground">
        <ChevronDown className="h-3.5 w-3.5 transition-transform group-open:rotate-180" />
        Performance, memory & command
        {altCount > 0 && <span className="ml-1 font-normal">· {altCount} alternative config(s)</span>}
      </summary>
      <div className="mt-3 space-y-3">
        <div className="flex flex-wrap gap-x-4 gap-y-1">
          <Stat label="TTFT p95" value={`${p.ttft_ms_p95.toFixed(0)} ms`} />
          <Stat label="TPOT p95" value={`${p.tpot_ms_p95.toFixed(0)} ms`} />
          <Stat label="decode/user" value={`${p.decode_tokens_per_sec_per_user.toFixed(0)} tok/s`} />
          <Stat label="aggregate" value={`${p.decode_tokens_per_sec_aggregate.toFixed(0)} tok/s`} />
          <Stat label="bottleneck" value={`${p.bottleneck} (${p.confidence})`} />
        </div>
        <MemoryBar
          capacity={m.total_capacity || m.total_used}
          segments={[
            { key: 'weights', label: 'weights', gb: m.weights, className: 'bg-foreground' },
            { key: 'kv', label: 'KV cache', gb: m.kv_cache_reserved, className: 'bg-warn' },
            { key: 'activations', label: 'activations', gb: m.activations_peak, className: 'bg-destructive/80' },
            { key: 'overhead', label: 'overhead', gb: m.framework_overhead, className: 'bg-muted-foreground/50' },
            { key: 'headroom', label: 'headroom', gb: m.headroom, className: 'bg-muted' },
          ]}
        />
        <CodeBlock code={cfg.vllm_command} label="vLLM command" />
      </div>
    </details>
  )
}

function topoStr(cfg: Configuration) {
  const p = cfg.placement
  const parts = [`TP=${p.tensor_parallel}`]
  if (p.pipeline_parallel > 1) parts.push(`PP=${p.pipeline_parallel}`)
  if (p.expert_parallel > 1) parts.push(`EP=${p.expert_parallel}`)
  if (p.data_parallel > 1) parts.push(`DP=${p.data_parallel}`)
  return parts.join(' ')
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <span className="inline-flex items-baseline gap-1">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-medium tabular-nums">{value}</span>
    </span>
  )
}

function toneToBadgeVariant(tone: VerdictTone) {
  switch (tone) {
    case 'success':
      return 'success' as const
    case 'destructive':
      return 'destructive' as const
    case 'warn':
      return 'warn' as const
    default:
      return 'secondary' as const
  }
}
