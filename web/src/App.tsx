import { useEffect, useMemo, useRef, useState } from 'react'
import { Eye, EyeOff, RotateCcw } from 'lucide-react'
import { fetchGPUs, postPlan } from './api'
import { useStoredState } from './storage'
import { InventoryEditor } from './InventoryEditor'
import { Results } from './Results'
import { AppShell } from '@/components/app-shell'
import { Field } from '@/components/field'
import { Button } from '@/components/ui/button'
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Separator } from '@/components/ui/separator'
import { cn } from '@/lib/utils'
import type {
  Constraints,
  Node,
  PlanRequest,
  PlanResponse,
  Quant,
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
  slo: { target_ttft_p95_ms: 1000, target_tpot_p95_ms: 60, target_decode_tps_per_user: 30 },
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

const ALL_QUANTS: Quant[] = ['bf16', 'fp16', 'fp8', 'int8', 'awq', 'gptq', 'compressed-tensors']
const ALL_KVDT = ['auto', 'fp8', 'int8']

export default function App() {
  const [hfID, setHfID] = useStoredState('hf_id', 'meta-llama/Llama-3.3-70B-Instruct')
  const [revision, setRevision] = useStoredState('revision', '')
  // Token is intentionally NOT persisted. Server reads HF_TOKEN env as fallback.
  const [hfToken, setHfToken] = useState('')
  const [showToken, setShowToken] = useState(false)

  const [workload, setWorkload] = useStoredState<Workload>('workload', DEFAULT_WORKLOAD)
  const [constraints, setConstraints] = useStoredState<Constraints>('constraints', DEFAULT_CONSTRAINTS)
  const [nodes, setNodes] = useStoredState<Node[]>('nodes', DEFAULT_NODES)

  const [skus, setSkus] = useState<SkuRow[]>([])
  const [resp, setResp] = useState<PlanResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // One-time scrub of any token persisted by an earlier build of this SPA.
  useEffect(() => {
    try {
      localStorage.removeItem('vllm-planner:hf_token')
      localStorage.removeItem('fit:hf_token')
    } catch {
      // ignore
    }
  }, [])

  useEffect(() => {
    fetchGPUs()
      .then(setSkus)
      .catch((e) => setError(`gpu catalog: ${e?.message ?? e}`))
  }, [])

  const request = useMemo<PlanRequest>(
    () => ({
      model: { hf_id: hfID, ...(revision ? { revision } : {}), ...(hfToken ? { hf_token: hfToken } : {}) },
      workload,
      constraints,
      inventory: { nodes },
    }),
    [hfID, revision, hfToken, workload, constraints, nodes],
  )

  const abortRef = useRef<AbortController | null>(null)
  useEffect(() => {
    // Skip auto-fetch when the request would obviously be invalid; the server
    // would 400 and we'd flash an error on every keystroke.
    if (!hfID) return
    if (nodes.every((n) => n.gpus.length === 0)) return
    if (workload.max_concurrent_requests <= 0 || workload.max_context_length <= 0) return
    const t = setTimeout(() => {
      abortRef.current?.abort()
      const ac = new AbortController()
      abortRef.current = ac
      setLoading(true)
      setError(null)
      postPlan(request, ac.signal)
        .then((r) => setResp(r))
        .catch((e: unknown) => {
          if (e instanceof DOMException && e.name === 'AbortError') return
          setError(e instanceof Error ? e.message : String(e))
        })
        .finally(() => setLoading(false))
    }, 350)
    return () => clearTimeout(t)
  }, [request, hfID, nodes, workload.max_concurrent_requests, workload.max_context_length])

  const toggleQuant = (q: Quant) => {
    setConstraints((prev) => {
      const have = prev.allowed_quantizations ?? []
      const next = have.includes(q) ? have.filter((x) => x !== q) : [...have, q]
      return { ...prev, allowed_quantizations: next }
    })
  }

  const toggleKV = (k: string) => {
    setConstraints((prev) => {
      const have = prev.allowed_kv_cache_dtypes ?? []
      const next = have.includes(k) ? have.filter((x) => x !== k) : [...have, k]
      return { ...prev, allowed_kv_cache_dtypes: next }
    })
  }

  const statusText = loading
    ? 'Planning…'
    : 'Auto-replans on edit'

  return (
    <AppShell
      title="Fit"
      lede="vLLM deployment planner"
      actions={
        <span className="hidden text-xs text-muted-foreground md:inline">
          {loading && (
            <span className="mr-2 inline-block h-2 w-2 animate-pulse rounded-full bg-foreground/40" />
          )}
          {statusText}
        </span>
      }
    >
      <aside className="w-[440px] shrink-0 overflow-y-auto border-r bg-card/40 p-5">
        <div className="space-y-5">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">Model</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <Field label="Hugging Face model ID" htmlFor="hf-id" hint="Repository on huggingface.co, e.g. meta-llama/Llama-3.3-70B-Instruct.">
                <Input
                  id="hf-id"
                  value={hfID}
                  onChange={(e) => setHfID(e.target.value)}
                  placeholder="meta-llama/Llama-3.3-70B-Instruct"
                />
              </Field>
              <Field label="Revision" htmlFor="hf-revision" hint="Git commit, tag, or branch. Defaults to main.">
                <Input
                  id="hf-revision"
                  value={revision}
                  onChange={(e) => setRevision(e.target.value)}
                  placeholder="main"
                />
              </Field>
              <Field
                label="HF token"
                htmlFor="hf-token"
                hint="Required only for gated models. Never persisted to localStorage; falls back to the server's HF_TOKEN env."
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
                <Field label="Max concurrent" htmlFor="wl-conc" hint="Maximum in-flight requests the server should sustain.">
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
                <Field label="Avg input tokens" htmlFor="wl-in" hint="Typical prompt length used to size KV cache reservations.">
                  <Input
                    id="wl-in"
                    type="number"
                    value={workload.avg_input_tokens ?? 0}
                    onChange={(e) => setWorkload({ ...workload, avg_input_tokens: Number(e.target.value) })}
                  />
                </Field>
                <Field label="Avg output tokens" htmlFor="wl-out" hint="Typical generation length used to size KV cache and throughput.">
                  <Input
                    id="wl-out"
                    type="number"
                    value={workload.avg_output_tokens ?? 0}
                    onChange={(e) => setWorkload({ ...workload, avg_output_tokens: Number(e.target.value) })}
                  />
                </Field>
              </div>

              <Separator />

              <div>
                <p className="mb-2 text-[10.5px] font-semibold uppercase tracking-wider text-muted-foreground">
                  SLOs <span className="font-normal normal-case tracking-normal">(0 = unconstrained)</span>
                </p>
                <div className="grid grid-cols-2 gap-3">
                  <Field label="TTFT p95 (ms)" htmlFor="slo-ttft" hint="Time To First Token, 95th percentile. Time from request arrival to first response token.">
                    <Input
                      id="slo-ttft"
                      type="number"
                      value={workload.slo.target_ttft_p95_ms ?? 0}
                      onChange={(e) =>
                        setWorkload({
                          ...workload,
                          slo: { ...workload.slo, target_ttft_p95_ms: Number(e.target.value) },
                        })
                      }
                    />
                  </Field>
                  <Field label="TPOT p95 (ms)" htmlFor="slo-tpot" hint="Time Per Output Token, 95th percentile. Inter-token latency during decode.">
                    <Input
                      id="slo-tpot"
                      type="number"
                      value={workload.slo.target_tpot_p95_ms ?? 0}
                      onChange={(e) =>
                        setWorkload({
                          ...workload,
                          slo: { ...workload.slo, target_tpot_p95_ms: Number(e.target.value) },
                        })
                      }
                    />
                  </Field>
                  <Field label="Decode tok/s per user" htmlFor="slo-decode" hint="Sustained output throughput requirement per concurrent user." className="col-span-2">
                    <Input
                      id="slo-decode"
                      type="number"
                      value={workload.slo.target_decode_tps_per_user ?? 0}
                      onChange={(e) =>
                        setWorkload({
                          ...workload,
                          slo: { ...workload.slo, target_decode_tps_per_user: Number(e.target.value) },
                        })
                      }
                    />
                  </Field>
                </div>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm">Constraints</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <Field label="Allowed quantizations" hint="Engine will only consider configurations that use one of these weight quantizations.">
                <div className="flex flex-wrap gap-1.5">
                  {ALL_QUANTS.map((q) => {
                    const on = constraints.allowed_quantizations?.includes(q)
                    return (
                      <button
                        key={q}
                        type="button"
                        onClick={() => toggleQuant(q)}
                        className={cn(
                          'rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors',
                          on
                            ? 'border-foreground bg-foreground text-background'
                            : 'border-border bg-background text-muted-foreground hover:border-foreground/40 hover:text-foreground',
                        )}
                      >
                        {q}
                      </button>
                    )
                  })}
                </div>
              </Field>

              <Field label="KV cache dtype" hint="Allowed key/value cache dtypes. fp8 halves cache footprint at minor accuracy cost.">
                <div className="flex flex-wrap gap-1.5">
                  {ALL_KVDT.map((q) => {
                    const on = constraints.allowed_kv_cache_dtypes?.includes(q)
                    return (
                      <button
                        key={q}
                        type="button"
                        onClick={() => toggleKV(q)}
                        className={cn(
                          'rounded-full border px-2.5 py-0.5 text-xs font-medium transition-colors',
                          on
                            ? 'border-foreground bg-foreground text-background'
                            : 'border-border bg-background text-muted-foreground hover:border-foreground/40 hover:text-foreground',
                        )}
                      >
                        {q}
                      </button>
                    )
                  })}
                </div>
              </Field>

              <div className="grid grid-cols-3 gap-3">
                <Field label="Max TP" htmlFor="c-tp" hint="Tensor Parallel: shard each layer's tensors across this many GPUs.">
                  <Input
                    id="c-tp"
                    type="number"
                    value={constraints.max_tensor_parallel ?? 1}
                    onChange={(e) => setConstraints({ ...constraints, max_tensor_parallel: Number(e.target.value) })}
                  />
                </Field>
                <Field label="Max PP" htmlFor="c-pp" hint="Pipeline Parallel: split the model into sequential stages across GPUs.">
                  <Input
                    id="c-pp"
                    type="number"
                    value={constraints.max_pipeline_parallel ?? 1}
                    onChange={(e) => setConstraints({ ...constraints, max_pipeline_parallel: Number(e.target.value) })}
                  />
                </Field>
                <Field label="Max DP" htmlFor="c-dp" hint="Data Parallel: run independent replicas of the model for throughput.">
                  <Input
                    id="c-dp"
                    type="number"
                    value={constraints.max_data_parallel ?? 1}
                    onChange={(e) => setConstraints({ ...constraints, max_data_parallel: Number(e.target.value) })}
                  />
                </Field>
              </div>

              <Field label="GPU memory utilization (max)" htmlFor="c-mem" hint="Upper bound on the fraction of each GPU's memory the engine may use. Lower values leave more headroom for KV cache growth.">
                <Input
                  id="c-mem"
                  type="number"
                  step="0.01"
                  min="0"
                  max="1"
                  value={constraints.max_gpu_memory_utilization ?? 0.92}
                  onChange={(e) =>
                    setConstraints({ ...constraints, max_gpu_memory_utilization: Number(e.target.value) })
                  }
                />
              </Field>

              <div className="space-y-2">
                <label className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={!!constraints.allow_cross_node_parallelism}
                    onChange={(e) =>
                      setConstraints({ ...constraints, allow_cross_node_parallelism: e.target.checked })
                    }
                    className="h-4 w-4 accent-foreground"
                  />
                  <span className="text-muted-foreground">Allow cross-node parallelism</span>
                </label>
                <label className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={!!constraints.allow_kv_head_replication}
                    onChange={(e) =>
                      setConstraints({ ...constraints, allow_kv_head_replication: e.target.checked })
                    }
                    className="h-4 w-4 accent-foreground"
                  />
                  <span className="text-muted-foreground">Allow KV head replication</span>
                </label>
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-3">
              <CardTitle className="text-sm">Inventory</CardTitle>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => {
                  if (confirm('Reset inventory to defaults?')) setNodes(DEFAULT_NODES)
                }}
              >
                <RotateCcw className="h-3 w-3" />
                Reset
              </Button>
            </CardHeader>
            <CardContent>
              <InventoryEditor nodes={nodes} setNodes={setNodes} skus={skus} />
            </CardContent>
          </Card>

          <details className="text-xs">
            <summary className="cursor-pointer text-muted-foreground hover:text-foreground">
              Request preview
            </summary>
            <pre className="mt-2 max-h-72 overflow-auto rounded-md border bg-muted/40 p-3 font-mono text-[11px]">
              {JSON.stringify(request, null, 2)}
            </pre>
          </details>

          <p className="text-[11px] text-muted-foreground">
            Proxied via <Label className="font-mono">/api</Label>
          </p>
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto p-5 lg:p-8">
        <Results loading={loading} error={error} resp={resp} />
      </main>
    </AppShell>
  )
}
