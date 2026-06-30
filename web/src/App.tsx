import { useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'
import { Eye, EyeOff, RotateCcw, Settings2, Share2 } from 'lucide-react'
import { fetchGPUs, postFit } from './api'
import { loadJSON, saveJSON } from './storage'
import { InventoryEditor } from './InventoryEditor'
import { FitResults } from './FitResults'
import { ModelsEditor, newModel } from '@/components/models-editor'
import { AppShell } from '@/components/app-shell'
import { Field } from '@/components/field'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Separator } from '@/components/ui/separator'
import { cn } from '@/lib/utils'
import { readShareState, shareURL, writeShareState } from '@/lib/urlState'
import type {
  Constraints,
  FitRequest,
  FitResponse,
  ModelEntry,
  Node,
  Quant,
  ShareState,
  SkuRow,
  Workload,
} from './types'

const DEFAULT_NODES: Node[] = [
  {
    name: 'node-01',
    interconnect: 'nvlink',
    intra_node_bandwidth_gbps: 900,
    inter_node_bandwidth_gbps: 25,
    gpus: Array.from({ length: 4 }).map((_, i) => ({
      id: `node-01-gpu-${i}`,
      model: 'H100-SXM5',
      memory_total_gb: 80,
      memory_free_gb: 80,
      in_use: false,
    })),
  },
]

const DEFAULT_WORKLOAD: Workload = {
  max_concurrent_requests: 32,
  max_context_length: 8192,
  avg_input_tokens: 1000,
  avg_output_tokens: 500,
  slo: { target_ttft_p95_ms: 0, target_tpot_p95_ms: 0, target_decode_tps_per_user: 0 },
}

const DEFAULT_CONSTRAINTS: Constraints = {
  allowed_quantizations: ['bf16', 'fp8', 'awq', 'gptq'],
  allowed_kv_cache_dtypes: ['auto', 'fp8'],
  max_tensor_parallel: 8,
  max_pipeline_parallel: 1,
  max_data_parallel: 1,
  allow_cross_node_parallelism: false,
  allow_kv_head_replication: false,
  min_gpu_memory_utilization: 0.85,
  max_gpu_memory_utilization: 0.92,
  framework_overhead_gb: 2.0,
  max_results: 10,
}

const DEFAULT_MODELS: ModelEntry[] = [
  newModel('Qwen/Qwen3-8B'),
  newModel('deepseek-ai/DeepSeek-V3.2-Exp'),
]

const ALL_QUANTS: Quant[] = ['bf16', 'fp16', 'fp8', 'int8', 'awq', 'gptq', 'compressed-tensors']
const ALL_KVDT = ['auto', 'fp8', 'int8']

export default function App() {
  // Seed once: a shared URL (#s=…) wins over localStorage which wins over defaults.
  const seed = useMemo(() => readShareState(), [])

  const [models, setModels] = useState<ModelEntry[]>(
    () => seed?.models ?? loadJSON('models', DEFAULT_MODELS),
  )
  const [workload, setWorkload] = useState<Workload>(
    () => seed?.workload ?? loadJSON('workload', DEFAULT_WORKLOAD),
  )
  const [constraints, setConstraints] = useState<Constraints>(
    () => seed?.constraints ?? loadJSON('constraints', DEFAULT_CONSTRAINTS),
  )
  const [nodes, setNodes] = useState<Node[]>(() => seed?.nodes ?? loadJSON('nodes', DEFAULT_NODES))
  const [advanced, setAdvanced] = useState<boolean>(() => seed?.advanced ?? loadJSON('advanced', false))

  // Token is intentionally NOT persisted or shared. Server reads HF_TOKEN env as fallback.
  const [hfToken, setHfToken] = useState('')
  const [showToken, setShowToken] = useState(false)

  const [skus, setSkus] = useState<SkuRow[]>([])
  const [resp, setResp] = useState<FitResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const shareState: ShareState = useMemo(
    () => ({ v: 1, models, workload, constraints, nodes, advanced }),
    [models, workload, constraints, nodes, advanced],
  )

  // Persist to localStorage + mirror into the URL hash on every change.
  useEffect(() => {
    saveJSON('models', models)
    saveJSON('workload', workload)
    saveJSON('constraints', constraints)
    saveJSON('nodes', nodes)
    saveJSON('advanced', advanced)
    writeShareState(shareState)
  }, [shareState, models, workload, constraints, nodes, advanced])

  useEffect(() => {
    localStorage.removeItem('fit:hf_token')
    fetchGPUs()
      .then(setSkus)
      .catch((e) => setError(`gpu catalog: ${e?.message ?? e}`))
  }, [])

  const request = useMemo<FitRequest>(
    () => ({
      models: models
        .filter((m) => m.hf_id.trim())
        .map((m) => ({
          hf_id: m.hf_id.trim(),
          ...(m.revision ? { revision: m.revision } : {}),
          ...(hfToken ? { hf_token: hfToken } : {}),
          ...(m.dedicated ? { dedicated: true } : {}),
          ...(m.replicas && m.replicas > 1 ? { replicas: m.replicas } : {}),
        })),
      workload,
      constraints,
      inventory: { nodes },
    }),
    [models, hfToken, workload, constraints, nodes],
  )

  const abortRef = useRef<AbortController | null>(null)
  useEffect(() => {
    if (request.models.length === 0) {
      setResp(null)
      return
    }
    if (nodes.every((n) => n.gpus.length === 0)) return
    if (workload.max_concurrent_requests <= 0 || workload.max_context_length <= 0) return
    const t = setTimeout(() => {
      abortRef.current?.abort()
      const ac = new AbortController()
      abortRef.current = ac
      setLoading(true)
      setError(null)
      postFit(request, ac.signal)
        .then(setResp)
        .catch((e: unknown) => {
          if (e instanceof DOMException && e.name === 'AbortError') return
          setError(e instanceof Error ? e.message : String(e))
        })
        .finally(() => setLoading(false))
    }, 350)
    return () => clearTimeout(t)
  }, [request, nodes, workload.max_concurrent_requests, workload.max_context_length])

  const toggleQuant = (q: Quant) =>
    setConstraints((prev) => {
      const have = prev.allowed_quantizations ?? []
      return { ...prev, allowed_quantizations: have.includes(q) ? have.filter((x) => x !== q) : [...have, q] }
    })
  const toggleKV = (k: string) =>
    setConstraints((prev) => {
      const have = prev.allowed_kv_cache_dtypes ?? []
      return { ...prev, allowed_kv_cache_dtypes: have.includes(k) ? have.filter((x) => x !== k) : [...have, k] }
    })

  const onShare = async () => {
    const url = shareURL(shareState)
    try {
      await navigator.clipboard.writeText(url)
      toast.success('Share link copied', { description: 'GPUs, models and settings are encoded in the URL.' })
    } catch {
      window.prompt('Copy this share link:', url)
    }
  }

  return (
    <AppShell
      title="Fit"
      lede="multi-model GPU placement planner"
      actions={
        <div className="flex items-center gap-2">
          {loading && (
            <span className="mr-1 hidden h-2 w-2 animate-pulse rounded-full bg-foreground/40 md:inline-block" />
          )}
          <Button
            variant={advanced ? 'secondary' : 'ghost'}
            size="sm"
            onClick={() => setAdvanced((a) => !a)}
            aria-pressed={advanced}
          >
            <Settings2 className="h-3.5 w-3.5" />
            Advanced
          </Button>
          <Button variant="default" size="sm" onClick={onShare}>
            <Share2 className="h-3.5 w-3.5" />
            Share
          </Button>
        </div>
      }
    >
      <aside className="w-[440px] shrink-0 overflow-y-auto border-r bg-card/40 p-5">
        <div className="space-y-5">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">Models</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <ModelsEditor models={models} setModels={setModels} advanced={advanced} />
              <Field
                label="HF token"
                htmlFor="hf-token"
                hint="Required only for gated models. Never persisted or shared; falls back to the server's HF_TOKEN env."
              >
                <div className="relative">
                  <Input
                    id="hf-token"
                    type={showToken ? 'text' : 'password'}
                    value={hfToken}
                    onChange={(e) => setHfToken(e.target.value)}
                    placeholder="hf_…"
                    className="pr-10"
                    autoComplete="off"
                  />
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    onClick={() => setShowToken((s) => !s)}
                    aria-label={showToken ? 'Hide token' : 'Show token'}
                    className="absolute right-1 top-1/2 h-7 w-7 -translate-y-1/2"
                  >
                    {showToken ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                  </Button>
                </div>
              </Field>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">Workload</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <Field label="Max concurrent" htmlFor="wl-conc" hint="Maximum in-flight requests per model.">
                  <Input
                    id="wl-conc"
                    type="number"
                    value={workload.max_concurrent_requests}
                    onChange={(e) => setWorkload({ ...workload, max_concurrent_requests: Number(e.target.value) })}
                  />
                </Field>
                <Field label="Max context" htmlFor="wl-ctx" hint="Maximum context length (tokens) the engine must support.">
                  <Input
                    id="wl-ctx"
                    type="number"
                    value={workload.max_context_length}
                    onChange={(e) => setWorkload({ ...workload, max_context_length: Number(e.target.value) })}
                  />
                </Field>
                {advanced && (
                  <>
                    <Field label="Avg input tokens" htmlFor="wl-in" hint="Typical prompt length; sizes KV cache reservations.">
                      <Input
                        id="wl-in"
                        type="number"
                        value={workload.avg_input_tokens ?? 0}
                        onChange={(e) => setWorkload({ ...workload, avg_input_tokens: Number(e.target.value) })}
                      />
                    </Field>
                    <Field label="Avg output tokens" htmlFor="wl-out" hint="Typical generation length; sizes KV cache + throughput.">
                      <Input
                        id="wl-out"
                        type="number"
                        value={workload.avg_output_tokens ?? 0}
                        onChange={(e) => setWorkload({ ...workload, avg_output_tokens: Number(e.target.value) })}
                      />
                    </Field>
                  </>
                )}
              </div>

              {advanced && (
                <>
                  <Separator />
                  <div>
                    <p className="mb-2 text-[10.5px] font-semibold uppercase tracking-wider text-muted-foreground">
                      SLOs <span className="font-normal normal-case tracking-normal">(0 = unconstrained · advisory in fit)</span>
                    </p>
                    <div className="grid grid-cols-2 gap-3">
                      <Field label="TTFT p95 (ms)" htmlFor="slo-ttft" hint="Time To First Token, 95th percentile.">
                        <Input
                          id="slo-ttft"
                          type="number"
                          value={workload.slo.target_ttft_p95_ms ?? 0}
                          onChange={(e) =>
                            setWorkload({ ...workload, slo: { ...workload.slo, target_ttft_p95_ms: Number(e.target.value) } })
                          }
                        />
                      </Field>
                      <Field label="TPOT p95 (ms)" htmlFor="slo-tpot" hint="Time Per Output Token, 95th percentile.">
                        <Input
                          id="slo-tpot"
                          type="number"
                          value={workload.slo.target_tpot_p95_ms ?? 0}
                          onChange={(e) =>
                            setWorkload({ ...workload, slo: { ...workload.slo, target_tpot_p95_ms: Number(e.target.value) } })
                          }
                        />
                      </Field>
                      <Field label="Decode tok/s per user" htmlFor="slo-decode" hint="Sustained per-user output throughput." className="col-span-2">
                        <Input
                          id="slo-decode"
                          type="number"
                          value={workload.slo.target_decode_tps_per_user ?? 0}
                          onChange={(e) =>
                            setWorkload({ ...workload, slo: { ...workload.slo, target_decode_tps_per_user: Number(e.target.value) } })
                          }
                        />
                      </Field>
                    </div>
                  </div>
                </>
              )}
            </CardContent>
          </Card>

          {advanced && (
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-sm">Constraints</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <Field label="Allowed quantizations" hint="Only configurations using one of these weight quantizations are considered.">
                  <div className="flex flex-wrap gap-1.5">
                    {ALL_QUANTS.map((q) => (
                      <Chip key={q} on={!!constraints.allowed_quantizations?.includes(q)} onClick={() => toggleQuant(q)}>
                        {q}
                      </Chip>
                    ))}
                  </div>
                </Field>
                <Field label="KV cache dtype" hint="Allowed key/value cache dtypes. fp8 halves cache footprint.">
                  <div className="flex flex-wrap gap-1.5">
                    {ALL_KVDT.map((q) => (
                      <Chip key={q} on={!!constraints.allowed_kv_cache_dtypes?.includes(q)} onClick={() => toggleKV(q)}>
                        {q}
                      </Chip>
                    ))}
                  </div>
                </Field>
                <div className="grid grid-cols-3 gap-3">
                  <Field label="Max TP" htmlFor="c-tp" hint="Tensor Parallel: shard each layer across this many GPUs.">
                    <Input id="c-tp" type="number" value={constraints.max_tensor_parallel ?? 1}
                      onChange={(e) => setConstraints({ ...constraints, max_tensor_parallel: Number(e.target.value) })} />
                  </Field>
                  <Field label="Max PP" htmlFor="c-pp" hint="Pipeline Parallel: sequential stages across GPUs.">
                    <Input id="c-pp" type="number" value={constraints.max_pipeline_parallel ?? 1}
                      onChange={(e) => setConstraints({ ...constraints, max_pipeline_parallel: Number(e.target.value) })} />
                  </Field>
                  <Field label="Max DP" htmlFor="c-dp" hint="Data Parallel: independent replicas for throughput.">
                    <Input id="c-dp" type="number" value={constraints.max_data_parallel ?? 1}
                      onChange={(e) => setConstraints({ ...constraints, max_data_parallel: Number(e.target.value) })} />
                  </Field>
                </div>
                <Field label="GPU memory utilization (max)" htmlFor="c-mem" hint="Upper bound on per-GPU memory the engine may use. The fit packer treats this × free memory as each GPU's budget.">
                  <Input id="c-mem" type="number" step="0.01" min="0" max="1"
                    value={constraints.max_gpu_memory_utilization ?? 0.92}
                    onChange={(e) => setConstraints({ ...constraints, max_gpu_memory_utilization: Number(e.target.value) })} />
                </Field>
                <label className="flex items-center gap-2 text-sm">
                  <input type="checkbox" checked={!!constraints.allow_cross_node_parallelism}
                    onChange={(e) => setConstraints({ ...constraints, allow_cross_node_parallelism: e.target.checked })}
                    className="h-4 w-4 accent-foreground" />
                  <span className="text-muted-foreground">Allow cross-node parallelism</span>
                </label>
              </CardContent>
            </Card>
          )}

          <Card>
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-3">
              <CardTitle className="text-sm">Inventory</CardTitle>
              <Button variant="ghost" size="sm" onClick={() => { if (confirm('Reset inventory to defaults?')) setNodes(DEFAULT_NODES) }}>
                <RotateCcw className="h-3 w-3" />
                Reset
              </Button>
            </CardHeader>
            <CardContent>
              <InventoryEditor nodes={nodes} setNodes={setNodes} skus={skus} />
            </CardContent>
          </Card>

          {advanced && (
            <details className="text-xs">
              <summary className="cursor-pointer text-muted-foreground hover:text-foreground">Request preview</summary>
              <pre className="mt-2 max-h-72 overflow-auto rounded-md border bg-muted/40 p-3 font-mono text-[11px]">
                {JSON.stringify(request, null, 2)}
              </pre>
            </details>
          )}

          <p className="text-[11px] text-muted-foreground">
            Proxied via <Label className="font-mono">/api</Label>
          </p>
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto p-5 lg:p-8">
        <FitResults loading={loading} error={error} resp={resp} advanced={advanced} />
      </main>
    </AppShell>
  )
}

function Chip({ on, onClick, children }: { on: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        'rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors',
        on
          ? 'border-foreground bg-foreground text-background'
          : 'border-border bg-background text-muted-foreground hover:border-foreground/40 hover:text-foreground',
      )}
    >
      {children}
    </button>
  )
}
