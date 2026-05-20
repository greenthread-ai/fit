import { useEffect, useMemo, useRef, useState } from 'react'
import { fetchGPUs, postPlan } from './api'
import { useStoredState } from './storage'
import { InventoryEditor } from './InventoryEditor'
import { Results } from './Results'
import type { Constraints, Node, PlanRequest, PlanResponse, Quant, SkuRow, Workload } from './types'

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

  return (
    <div className="app">
      <div className="left">
        <h1>fit</h1>

        <h2>model</h2>
        <div className="row">
          <label>hf id</label>
          <input value={hfID} onChange={(e) => setHfID(e.target.value)} placeholder="meta-llama/Llama-3.3-70B-Instruct" />
        </div>
        <div className="row">
          <label>revision</label>
          <input value={revision} onChange={(e) => setRevision(e.target.value)} placeholder="main" />
        </div>
        <div className="row">
          <label>hf token</label>
          <input
            type={showToken ? 'text' : 'password'}
            value={hfToken}
            onChange={(e) => setHfToken(e.target.value)}
            placeholder="hf_…"
          />
          <button onClick={() => setShowToken((s) => !s)} title="show/hide" style={{ flex: '0 0 auto', fontSize: 11 }}>
            {showToken ? 'hide' : 'show'}
          </button>
        </div>

        <h2>workload</h2>
        <div className="row">
          <label>max concurrent</label>
          <input type="number" value={workload.max_concurrent_requests} onChange={(e) => setWorkload({ ...workload, max_concurrent_requests: Number(e.target.value) })} />
        </div>
        <div className="row">
          <label>max context</label>
          <input type="number" value={workload.max_context_length} onChange={(e) => setWorkload({ ...workload, max_context_length: Number(e.target.value) })} />
        </div>
        <div className="row">
          <label>avg input tok</label>
          <input type="number" value={workload.avg_input_tokens ?? 0} onChange={(e) => setWorkload({ ...workload, avg_input_tokens: Number(e.target.value) })} />
        </div>
        <div className="row">
          <label>avg output tok</label>
          <input type="number" value={workload.avg_output_tokens ?? 0} onChange={(e) => setWorkload({ ...workload, avg_output_tokens: Number(e.target.value) })} />
        </div>

        <h2>SLOs (0 = unconstrained)</h2>
        <div className="row">
          <label>ttft p95 (ms)</label>
          <input type="number" value={workload.slo.target_ttft_p95_ms ?? 0} onChange={(e) => setWorkload({ ...workload, slo: { ...workload.slo, target_ttft_p95_ms: Number(e.target.value) } })} />
        </div>
        <div className="row">
          <label>tpot p95 (ms)</label>
          <input type="number" value={workload.slo.target_tpot_p95_ms ?? 0} onChange={(e) => setWorkload({ ...workload, slo: { ...workload.slo, target_tpot_p95_ms: Number(e.target.value) } })} />
        </div>
        <div className="row">
          <label>decode tps/user</label>
          <input type="number" value={workload.slo.target_decode_tps_per_user ?? 0} onChange={(e) => setWorkload({ ...workload, slo: { ...workload.slo, target_decode_tps_per_user: Number(e.target.value) } })} />
        </div>

        <h2>constraints</h2>
        <div className="row">
          <label>quantizations</label>
          <div className="chip-group">
            {ALL_QUANTS.map((q) => {
              const on = constraints.allowed_quantizations?.includes(q)
              return (
                <button key={q} onClick={() => toggleQuant(q)} className={on ? 'primary' : ''}>
                  {q}
                </button>
              )
            })}
          </div>
        </div>
        <div className="row">
          <label>kv dtype</label>
          <div className="chip-group">
            {ALL_KVDT.map((q) => {
              const on = constraints.allowed_kv_cache_dtypes?.includes(q)
              return (
                <button key={q} onClick={() => toggleKV(q)} className={on ? 'primary' : ''}>
                  {q}
                </button>
              )
            })}
          </div>
        </div>
        <div className="row">
          <label>max TP</label>
          <input type="number" value={constraints.max_tensor_parallel ?? 1} onChange={(e) => setConstraints({ ...constraints, max_tensor_parallel: Number(e.target.value) })} />
        </div>
        <div className="row">
          <label>max PP</label>
          <input type="number" value={constraints.max_pipeline_parallel ?? 1} onChange={(e) => setConstraints({ ...constraints, max_pipeline_parallel: Number(e.target.value) })} />
        </div>
        <div className="row">
          <label>max DP</label>
          <input type="number" value={constraints.max_data_parallel ?? 1} onChange={(e) => setConstraints({ ...constraints, max_data_parallel: Number(e.target.value) })} />
        </div>
        <div className="row">
          <label>gpu mem util</label>
          <input type="number" step="0.01" min="0" max="1" value={constraints.max_gpu_memory_utilization ?? 0.92} onChange={(e) => setConstraints({ ...constraints, max_gpu_memory_utilization: Number(e.target.value) })} />
        </div>
        <div className="row">
          <label>cross-node parallel</label>
          <input
            type="checkbox"
            checked={!!constraints.allow_cross_node_parallelism}
            onChange={(e) => setConstraints({ ...constraints, allow_cross_node_parallelism: e.target.checked })}
          />
        </div>
        <div className="row">
          <label>kv head replication</label>
          <input
            type="checkbox"
            checked={!!constraints.allow_kv_head_replication}
            onChange={(e) => setConstraints({ ...constraints, allow_kv_head_replication: e.target.checked })}
          />
        </div>

        <h2>
          inventory
          <button
            onClick={() => {
              if (confirm('Reset inventory to defaults?')) setNodes(DEFAULT_NODES)
            }}
            style={{ fontSize: 11 }}
          >
            reset
          </button>
        </h2>
        <InventoryEditor nodes={nodes} setNodes={setNodes} skus={skus} />
      </div>

      <div className="right">
        <div className="toolbar">
          <div className="muted" style={{ fontSize: 12 }}>
            {loading ? (
              <>
                <span className="spinner" />
                planning…
              </>
            ) : (
              <span>
                auto-replans on edit · proxied via <span className="mono">/api</span>
              </span>
            )}
          </div>
          <details style={{ margin: 0 }}>
            <summary>request</summary>
            <pre style={{ maxWidth: 560 }}>{JSON.stringify(request, null, 2)}</pre>
          </details>
        </div>
        <Results loading={loading} error={error} resp={resp} />
      </div>
    </div>
  )
}
