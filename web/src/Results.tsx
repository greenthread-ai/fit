import type { Configuration, PipelineProfile, PlanResponse, StageProfile } from './types'

interface Props {
  loading: boolean
  error: string | null
  resp: PlanResponse | null
}

export function Results({ loading, error, resp }: Props) {
  if (error) {
    return (
      <div className="summary-card">
        <div className="verdict infeasible_oom">error</div>
        <pre className="cmd">{error}</pre>
      </div>
    )
  }
  if (!resp && loading) {
    return (
      <div className="muted">
        <span className="spinner" /> planning...
      </div>
    )
  }
  if (!resp) {
    return <div className="muted">Edit the form to get a plan.</div>
  }

  const verdict = resp.verdict ?? 'unknown'
  const verdictClass = `verdict ${verdict}`

  return (
    <>
      <div className="summary-card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <div className={verdictClass}>{verdict.replace(/_/g, ' ')}</div>
            {resp.model_profile && (
              <div className="muted" style={{ fontSize: 12, marginTop: 6 }}>
                {resp.model_profile.architecture} · {resp.model_profile.family} · {fmtParams(resp.model_profile.params_total)} params
              </div>
            )}
          </div>
          {resp.diagnostics && (
            <div className="muted mono" style={{ fontSize: 11, textAlign: 'right' }}>
              {resp.diagnostics.elapsed_ms} ms
              <br />
              {resp.diagnostics.search_space_meets_slo}/{resp.diagnostics.search_space_fit_memory}/{resp.diagnostics.search_space_total} (slo/fit/total)
              <br />
              v{resp.diagnostics.estimator_version}
            </div>
          )}
        </div>
        {resp.error && (
          <pre className="cmd" style={{ marginTop: 8 }}>
            {resp.error.code}: {resp.error.message}
          </pre>
        )}
        {resp.warnings && resp.warnings.length > 0 && (
          <div style={{ marginTop: 8, color: 'var(--warn)', fontSize: 12 }}>
            {resp.warnings.map((w, i) => (
              <div key={i}>⚠ {w}</div>
            ))}
          </div>
        )}
      </div>

      {resp.model_profile?.pipeline && (
        <PipelineCard pipeline={resp.model_profile.pipeline} />
      )}

      {resp.configurations && resp.configurations.length > 0 && (
        <>
          <h2>configurations ({resp.configurations.length})</h2>
          {resp.configurations.map((c) => (
            <ConfigCard key={c.rank} cfg={c} />
          ))}
        </>
      )}

      {resp.rejected_configurations && resp.rejected_configurations.length > 0 && (
        <details>
          <summary>{resp.rejected_configurations.length} rejected</summary>
          <div style={{ marginTop: 8 }}>
            {resp.rejected_configurations.slice(0, 30).map((r, i) => (
              <div className="rejected" key={i}>
                <span className="code">{r.reason_code}</span>
                <span>{r.summary} — {r.reason}</span>
              </div>
            ))}
          </div>
        </details>
      )}

      <details>
        <summary>raw response</summary>
        <pre>{JSON.stringify(resp, null, 2)}</pre>
      </details>
    </>
  )
}

function ConfigCard({ cfg }: { cfg: Configuration }) {
  const m = cfg.memory_per_gpu_gb
  const cap = m.total_capacity || 1
  const w = (n: number) => `${(Math.max(0, n) / cap) * 100}%`

  return (
    <div className={`cfg-card ${cfg.rank === 1 ? 'best' : ''}`}>
      <div className="cfg-head">
        <span className="rank">#{cfg.rank} · {cfg.placement.gpu_ids.length}× {gpuShort(cfg.placement)}</span>
        <span className="score">score {cfg.score.toFixed(2)}</span>
      </div>

      <div className="cfg-grid">
        <div><span className="k">topology</span> <span className="v">TP={cfg.placement.tensor_parallel} PP={cfg.placement.pipeline_parallel} EP={cfg.placement.expert_parallel} DP={cfg.placement.data_parallel}</span></div>
        <div><span className="k">quant</span> <span className="v">{cfg.engine_config.quantization} · kv={cfg.engine_config.kv_cache_dtype}</span></div>
        <div><span className="k">tpot p95</span> <span className="v">{cfg.performance_estimate.tpot_ms_p95.toFixed(0)} ms</span></div>
        <div><span className="k">ttft p95</span> <span className="v">{cfg.performance_estimate.ttft_ms_p95.toFixed(0)} ms</span></div>
        <div><span className="k">decode/user</span> <span className="v">{cfg.performance_estimate.decode_tokens_per_sec_per_user.toFixed(0)} tok/s</span></div>
        <div><span className="k">aggregate</span> <span className="v">{cfg.performance_estimate.decode_tokens_per_sec_aggregate.toFixed(0)} tok/s</span></div>
        <div><span className="k">bottleneck</span> <span className="v">{cfg.performance_estimate.bottleneck} ({cfg.performance_estimate.confidence})</span></div>
        <div><span className="k">utilization</span> <span className="v">{m.utilization_pct.toFixed(1)}% of {m.total_capacity.toFixed(0)} GB</span></div>
      </div>

      <div className="bar" title={`${m.total_used.toFixed(1)} of ${m.total_capacity.toFixed(0)} GB`}>
        <div className="b-w" style={{ width: w(m.weights) }} />
        {m.vision_weights ? <div className="b-w" style={{ width: w(m.vision_weights), opacity: 0.6 }} /> : null}
        <div className="b-k" style={{ width: w(m.kv_cache_reserved) }} />
        <div className="b-a" style={{ width: w(m.activations_peak) }} />
        <div className="b-o" style={{ width: w(m.framework_overhead) }} />
        <div className="b-h" style={{ width: w(m.headroom) }} />
      </div>
      <div className="legend">
        <span><i className="swatch" style={{ background: '#6b8eff' }} />weights {m.weights.toFixed(1)}GB</span>
        <span><i className="swatch" style={{ background: '#f5c451' }} />kv {m.kv_cache_reserved.toFixed(1)}GB</span>
        <span><i className="swatch" style={{ background: '#ff6b6b' }} />act {m.activations_peak.toFixed(1)}GB</span>
        <span><i className="swatch" style={{ background: '#888' }} />ovh {m.framework_overhead.toFixed(1)}GB</span>
        <span><i className="swatch" style={{ background: '#1c2231' }} />free {m.headroom.toFixed(1)}GB</span>
      </div>

      <div className="cmd" title="click to copy" onClick={() => navigator.clipboard?.writeText(cfg.vllm_command)}>
        {cfg.vllm_command}
      </div>
    </div>
  )
}

function PipelineCard({ pipeline }: { pipeline: PipelineProfile }) {
  return (
    <div className="summary-card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <div>
          <strong>{pipeline.framework}</strong> pipeline · {pipeline.stages.length} stages · {fmtParams(pipeline.total_pipeline_params)} total params
        </div>
        <span className="muted" style={{ fontSize: 11 }}>primary: stage #{pipeline.primary_stage_id}</span>
      </div>
      {pipeline.note && <div className="muted" style={{ fontSize: 11, marginBottom: 8 }}>{pipeline.note}</div>}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        {pipeline.stages.map((s) => <StageRow key={s.id} stage={s} primary={s.id === pipeline.primary_stage_id} />)}
      </div>
    </div>
  )
}

function StageRow({ stage, primary }: { stage: StageProfile; primary: boolean }) {
  const gb = (stage.bytes_bf16 / (1 << 30)).toFixed(2)
  return (
    <div style={{
      display: 'grid',
      gridTemplateColumns: '24px 80px 1fr auto',
      gap: 8,
      alignItems: 'center',
      padding: '6px 8px',
      borderRadius: 6,
      background: primary ? 'var(--accent-soft)' : 'var(--panel-2)',
      border: primary ? '1px solid var(--accent)' : '1px solid var(--border)',
      fontSize: 12,
    }}>
      <span className="mono muted">#{stage.id}</span>
      <strong>{stage.role}</strong>
      <span className="muted" style={{ fontFamily: 'var(--mono)' }}>
        {stage.family} · {fmtParams(stage.params)}
        {stage.params_active_per_token ? ` (${fmtParams(stage.params_active_per_token)} active/tok)` : ''}
        {stage.num_layers ? ` · ${stage.num_layers}L · h=${stage.hidden_size}` : ''}
        {stage.modalities?.length ? ` · ${stage.modalities.join('+')}` : ''}
        {stage.final_output ? ` → ${stage.final_output}` : ''}
      </span>
      <span className="mono">{gb} GB</span>
    </div>
  )
}

function fmtParams(n: number) {
  if (n >= 1e12) return (n / 1e12).toFixed(1) + 'T'
  if (n >= 1e9) return (n / 1e9).toFixed(1) + 'B'
  if (n >= 1e6) return (n / 1e6).toFixed(0) + 'M'
  return n.toString()
}

function gpuShort(p: Configuration['placement']) {
  // gpu_ids may all be the same SKU but it's not encoded in the placement; show the count and first node.
  return p.nodes.join(', ')
}
