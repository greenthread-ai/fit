import type { ReactNode } from 'react'
import { AlertTriangle, Sparkles } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import { CodeBlock } from '@/components/code-block'
import { MemoryBar } from '@/components/memory-bar'
import { verdictMeta, type VerdictTone } from '@/lib/verdict'
import { cn } from '@/lib/utils'
import type {
  Configuration,
  PipelineProfile,
  PlanResponse,
  StageProfile,
} from './types'

interface Props {
  loading: boolean
  error: string | null
  resp: PlanResponse | null
}

export function Results({ loading, error, resp }: Props) {
  if (error) {
    return (
      <Card className="border-destructive/30 bg-destructive/5">
        <CardHeader className="flex flex-row items-center gap-3 space-y-0">
          <AlertTriangle className="h-5 w-5 text-destructive" />
          <div>
            <CardTitle className="text-base text-destructive">Planning failed</CardTitle>
            <CardDescription>The planner could not produce a result for this request.</CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          <pre className="overflow-auto rounded-md border bg-background p-3 font-mono text-xs">
            {error}
          </pre>
        </CardContent>
      </Card>
    )
  }

  if (!resp && loading) {
    return <ResultsSkeleton />
  }

  if (!resp) {
    return (
      <div className="flex h-full min-h-[420px] items-center justify-center">
        <div className="max-w-sm text-center">
          <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-full border bg-card text-muted-foreground">
            <Sparkles className="h-5 w-5" />
          </div>
          <h2 className="text-sm font-medium">Ready when you are</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Edit the model, workload, or inventory to see ranked deployment configurations.
          </p>
        </div>
      </div>
    )
  }

  const verdict = resp.verdict ?? 'unknown'
  const meta = verdictMeta(verdict)
  const configs = resp.configurations ?? []
  const rejected = resp.rejected_configurations ?? []

  return (
    <div className="space-y-5">
      <Card>
        <CardContent className="flex items-start justify-between gap-6 pt-5">
          <div className="space-y-1.5">
            <Badge variant={toneToBadgeVariant(meta.tone)}>{meta.label}</Badge>
            {meta.description && (
              <p className="text-sm text-muted-foreground">{meta.description}</p>
            )}
            {resp.model_profile && (
              <p className="text-xs text-muted-foreground">
                {resp.model_profile.architecture} · {resp.model_profile.family} ·{' '}
                {fmtParams(resp.model_profile.params_total)} params
              </p>
            )}
            {resp.error && (
              <p className="font-mono text-xs text-destructive">
                {resp.error.code}: {resp.error.message}
              </p>
            )}
          </div>
          {resp.diagnostics && (
            <div className="shrink-0 text-right font-mono text-[10.5px] text-muted-foreground">
              <div>{resp.diagnostics.elapsed_ms} ms</div>
              <div>
                {resp.diagnostics.search_space_meets_slo}/{resp.diagnostics.search_space_fit_memory}/
                {resp.diagnostics.search_space_total}{' '}
                <span className="opacity-60">slo/fit/total</span>
              </div>
              <div className="opacity-60">v{resp.diagnostics.estimator_version}</div>
            </div>
          )}
        </CardContent>
        {resp.warnings && resp.warnings.length > 0 && (
          <CardContent className="border-t border-warn/30 bg-warn-soft pt-3 text-warn">
            <div className="space-y-1 text-xs">
              {resp.warnings.map((w, i) => (
                <div key={i} className="flex items-start gap-1.5">
                  <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          </CardContent>
        )}
      </Card>

      {resp.model_profile?.pipeline && (
        <PipelineCard pipeline={resp.model_profile.pipeline} />
      )}

      <Tabs defaultValue="configurations">
        <TabsList>
          <TabsTrigger value="configurations">
            Configurations
            {configs.length > 0 && (
              <span className="ml-1.5 rounded bg-background/60 px-1.5 text-[10px] tabular-nums">
                {configs.length}
              </span>
            )}
          </TabsTrigger>
          <TabsTrigger value="rejected">
            Rejected
            {rejected.length > 0 && (
              <span className="ml-1.5 rounded bg-background/60 px-1.5 text-[10px] tabular-nums">
                {rejected.length}
              </span>
            )}
          </TabsTrigger>
          <TabsTrigger value="raw">Raw response</TabsTrigger>
        </TabsList>

        <TabsContent value="configurations" className="space-y-3">
          {configs.length === 0 ? (
            <EmptyTabState message="No viable configurations for these constraints." />
          ) : (
            configs.map((c) => <ConfigCard key={c.rank} cfg={c} />)
          )}
        </TabsContent>

        <TabsContent value="rejected" className="space-y-1.5">
          {rejected.length === 0 ? (
            <EmptyTabState message="No rejected configurations." />
          ) : (
            rejected.map((r, i) => (
              <div
                key={i}
                className="flex items-start gap-3 rounded-md border bg-card px-3 py-2 font-mono text-[11.5px]"
              >
                <span className="shrink-0 font-semibold text-warn">{r.reason_code}</span>
                <span className="text-foreground">{r.summary}</span>
                <span className="text-muted-foreground">— {r.reason}</span>
              </div>
            ))
          )}
        </TabsContent>

        <TabsContent value="raw">
          <CodeBlock code={JSON.stringify(resp, null, 2)} label="Raw response" />
        </TabsContent>
      </Tabs>
    </div>
  )
}

function ConfigCard({ cfg }: { cfg: Configuration }) {
  const m = cfg.memory_per_gpu_gb
  const isBest = cfg.rank === 1

  return (
    <Card className={cn(isBest && 'ring-2 ring-foreground/15')}>
      <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-3">
        <div className="flex items-baseline gap-2">
          <span className="text-base font-semibold tabular-nums">#{cfg.rank}</span>
          <span className="text-sm text-muted-foreground">
            {cfg.placement.gpu_ids.length}× {cfg.placement.nodes.join(', ')}
          </span>
        </div>
        <Badge variant="outline" className="font-mono">
          score {cfg.score.toFixed(2)}
        </Badge>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid grid-cols-2 gap-x-6 gap-y-1.5 text-sm">
          <KV
            label="topology"
            hint="Tensor / Pipeline / Expert / Data parallel degrees"
            value={
              <>
                TP={cfg.placement.tensor_parallel} PP={cfg.placement.pipeline_parallel} EP=
                {cfg.placement.expert_parallel} DP={cfg.placement.data_parallel}
              </>
            }
          />
          <KV
            label="quant"
            value={`${cfg.engine_config.quantization} · kv=${cfg.engine_config.kv_cache_dtype}`}
          />
          <KV
            label="TTFT p95"
            hint="Time To First Token, 95th percentile"
            value={`${cfg.performance_estimate.ttft_ms_p95.toFixed(0)} ms`}
          />
          <KV
            label="TPOT p95"
            hint="Time Per Output Token, 95th percentile"
            value={`${cfg.performance_estimate.tpot_ms_p95.toFixed(0)} ms`}
          />
          <KV
            label="decode/user"
            value={`${cfg.performance_estimate.decode_tokens_per_sec_per_user.toFixed(0)} tok/s`}
          />
          <KV
            label="aggregate"
            value={`${cfg.performance_estimate.decode_tokens_per_sec_aggregate.toFixed(0)} tok/s`}
          />
          <KV
            label="bottleneck"
            value={`${cfg.performance_estimate.bottleneck} (${cfg.performance_estimate.confidence})`}
          />
          <KV
            label="utilization"
            value={`${m.utilization_pct.toFixed(1)}% of ${m.total_capacity.toFixed(0)} GB`}
          />
        </div>

        <MemoryBar
          capacity={m.total_capacity}
          segments={[
            { key: 'weights', label: 'weights', gb: m.weights, className: 'bg-foreground' },
            ...(m.vision_weights
              ? [
                  {
                    key: 'vision',
                    label: 'vision',
                    gb: m.vision_weights,
                    className: 'bg-foreground/60',
                  },
                ]
              : []),
            { key: 'kv', label: 'KV cache', gb: m.kv_cache_reserved, className: 'bg-warn' },
            { key: 'activations', label: 'activations', gb: m.activations_peak, className: 'bg-destructive/80' },
            { key: 'overhead', label: 'overhead', gb: m.framework_overhead, className: 'bg-muted-foreground/50' },
            { key: 'headroom', label: 'headroom', gb: m.headroom, className: 'bg-muted' },
          ]}
        />

        <CodeBlock code={cfg.vllm_command} label="vLLM command" />
      </CardContent>
    </Card>
  )
}

function KV({
  label,
  hint,
  value,
}: {
  label: string
  hint?: string
  value: ReactNode
}) {
  return (
    <div className="flex items-baseline justify-between gap-3 min-w-0">
      {hint ? (
        <Tooltip>
          <TooltipTrigger asChild>
            <span className="cursor-help border-b border-dotted border-muted-foreground/40 text-xs text-muted-foreground">
              {label}
            </span>
          </TooltipTrigger>
          <TooltipContent>{hint}</TooltipContent>
        </Tooltip>
      ) : (
        <span className="text-xs text-muted-foreground">{label}</span>
      )}
      <span className="overflow-hidden text-ellipsis whitespace-nowrap font-mono text-xs">
        {value}
      </span>
    </div>
  )
}

function PipelineCard({ pipeline }: { pipeline: PipelineProfile }) {
  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between">
          <div>
            <CardTitle className="text-sm">
              {pipeline.framework} pipeline
            </CardTitle>
            <CardDescription>
              {pipeline.stages.length} stages ·{' '}
              {fmtParams(pipeline.total_pipeline_params)} total params
            </CardDescription>
          </div>
          <Badge variant="outline" className="font-mono">
            primary: stage #{pipeline.primary_stage_id}
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-1.5">
        {pipeline.note && (
          <p className="mb-2 text-xs text-muted-foreground">{pipeline.note}</p>
        )}
        {pipeline.stages.map((s) => (
          <StageRow
            key={s.id}
            stage={s}
            primary={s.id === pipeline.primary_stage_id}
          />
        ))}
      </CardContent>
    </Card>
  )
}

function StageRow({ stage, primary }: { stage: StageProfile; primary: boolean }) {
  const gb = (stage.bytes_bf16 / (1 << 30)).toFixed(2)
  return (
    <div
      className={cn(
        'grid grid-cols-[24px_80px_1fr_auto] items-center gap-2 rounded-md border px-2.5 py-1.5 text-xs',
        primary ? 'border-foreground/30 bg-accent/40' : 'border-transparent bg-muted/40',
      )}
    >
      <span className="font-mono text-muted-foreground">#{stage.id}</span>
      <strong className="font-medium">{stage.role}</strong>
      <span className="overflow-hidden text-ellipsis whitespace-nowrap font-mono text-muted-foreground">
        {stage.family} · {fmtParams(stage.params)}
        {stage.params_active_per_token
          ? ` (${fmtParams(stage.params_active_per_token)} active/tok)`
          : ''}
        {stage.num_layers ? ` · ${stage.num_layers}L · h=${stage.hidden_size}` : ''}
        {stage.modalities?.length ? ` · ${stage.modalities.join('+')}` : ''}
        {stage.final_output ? ` → ${stage.final_output}` : ''}
      </span>
      <span className="font-mono tabular-nums">{gb} GB</span>
    </div>
  )
}

function ResultsSkeleton() {
  return (
    <div className="space-y-5">
      <Skeleton className="h-24 w-full" />
      <Skeleton className="h-9 w-72" />
      <Skeleton className="h-72 w-full" />
      <Skeleton className="h-72 w-full" />
    </div>
  )
}

function EmptyTabState({ message }: { message: string }) {
  return (
    <div className="rounded-md border border-dashed bg-muted/30 py-6 text-center text-xs text-muted-foreground">
      {message}
    </div>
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

function fmtParams(n: number) {
  if (n >= 1e12) return (n / 1e12).toFixed(1) + 'T'
  if (n >= 1e9) return (n / 1e9).toFixed(1) + 'B'
  if (n >= 1e6) return (n / 1e6).toFixed(0) + 'M'
  return n.toString()
}
