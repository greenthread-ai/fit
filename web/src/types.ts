// Wire types mirror internal/api/{request,response}.go.

export type Quant =
  | 'bf16'
  | 'fp16'
  | 'fp8'
  | 'int8'
  | 'awq'
  | 'gptq'
  | 'compressed-tensors'

export type Interconnect =
  | 'nvlink'
  | 'nvswitch'
  | 'pcie'
  | 'infiniband'
  | 'ethernet'

export interface GPU {
  id: string
  model: string
  memory_total_gb: number
  memory_free_gb: number
  in_use?: boolean
}

export interface Node {
  name: string
  interconnect?: Interconnect
  intra_node_bandwidth_gbps?: number
  inter_node_bandwidth_gbps?: number
  gpus: GPU[]
}

export interface Workload {
  max_concurrent_requests: number
  max_context_length: number
  avg_input_tokens?: number
  avg_output_tokens?: number
  slo: {
    target_ttft_p95_ms?: number
    target_tpot_p95_ms?: number
    target_decode_tps_per_user?: number
  }
}

export interface Constraints {
  allowed_quantizations?: Quant[]
  allowed_kv_cache_dtypes?: string[]
  max_tensor_parallel?: number
  max_pipeline_parallel?: number
  max_data_parallel?: number
  allow_cross_node_parallelism?: boolean
  allow_kv_head_replication?: boolean
  min_gpu_memory_utilization?: number
  max_gpu_memory_utilization?: number
  framework_overhead_gb?: number
  max_results?: number
}

export interface PlanRequest {
  model: { hf_id: string; revision?: string; hf_token?: string }
  workload: Workload
  constraints: Constraints
  inventory: { nodes: Node[] }
}

export interface PlanResponse {
  response_id?: string
  model_profile?: ModelProfile
  verdict: string
  configurations?: Configuration[]
  rejected_configurations?: RejectedConfig[]
  warnings?: string[]
  diagnostics?: Diagnostics
  error?: { code: string; message: string }
}

export interface ModelProfile {
  hf_id: string
  commit_sha: string
  architecture: string
  family: string
  params_total: number
  params_active_per_token: number
  num_layers: number
  hidden_size: number
  num_attention_heads: number
  num_kv_heads: number
  head_dim: number
  vocab_size: number
  torch_dtype: string
  attention_type: string
  moe?: { num_experts: number; num_experts_per_tok: number } | null
  multimodal?: unknown
  supported_quantizations_inferred: string[]
  pipeline?: PipelineProfile | null
}

export interface PipelineProfile {
  framework: string
  primary_stage_id: number
  total_pipeline_params: number
  note?: string
  stages: StageProfile[]
}

export interface StageProfile {
  id: number
  role: string
  family: string
  execution: string
  modalities?: string[]
  params: number
  params_active_per_token?: number
  num_layers?: number
  hidden_size?: number
  bytes_bf16: number
  final_output?: string
}

export interface Configuration {
  rank: number
  score: number
  meets_slo: boolean
  placement: {
    nodes: string[]
    gpu_ids: string[]
    tensor_parallel: number
    pipeline_parallel: number
    expert_parallel: number
    data_parallel: number
  }
  engine_config: {
    quantization: string
    kv_cache_dtype: string
    max_model_len: number
    max_num_seqs: number
    max_num_batched_tokens: number
    enable_chunked_prefill: boolean
    gpu_memory_utilization: number
    enforce_eager: boolean
    enable_prefix_caching: boolean
  }
  memory_per_gpu_gb: {
    weights: number
    vision_weights?: number
    audio_weights?: number
    kv_cache_reserved: number
    activations_peak: number
    framework_overhead: number
    total_used: number
    total_capacity: number
    headroom: number
    utilization_pct: number
  }
  performance_estimate: {
    ttft_ms_p50: number
    ttft_ms_p95: number
    tpot_ms_p50: number
    tpot_ms_p95: number
    decode_tokens_per_sec_per_user: number
    decode_tokens_per_sec_aggregate: number
    max_concurrent_users_at_avg_context: number
    max_concurrent_users_at_full_context: number
    bottleneck: string
    confidence: string
  }
  vllm_command: string
}

export interface RejectedConfig {
  summary: string
  reason_code: string
  reason: string
}

export interface Diagnostics {
  search_space_total: number
  search_space_valid_topology: number
  search_space_fit_memory: number
  search_space_meets_slo: number
  estimator_version: string
  calibration_data_source: string
  elapsed_ms: number
}

export interface SkuRow {
  id: string
  vendor: string
  memory_gb: number
}
