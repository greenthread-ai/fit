package api

// PlanResponse is the body for POST /v1/plan responses.
type PlanResponse struct {
	ResponseID             string                 `json:"response_id,omitempty"`
	ModelProfile           *ModelProfile          `json:"model_profile,omitempty"`
	Verdict                string                 `json:"verdict"`
	Configurations         []Configuration        `json:"configurations,omitempty"`
	RejectedConfigurations []RejectedConfig       `json:"rejected_configurations,omitempty"`
	Warnings               []string               `json:"warnings,omitempty"`
	Diagnostics            *Diagnostics           `json:"diagnostics,omitempty"`
	Error                  *Error                 `json:"error,omitempty"`
}

type Error struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// FitResponse is the body for POST /v1/fit — multiple models packed onto one
// shared GPU inventory with spatial co-tenancy.
type FitResponse struct {
	Verdict     string           `json:"verdict"`
	Models      []FitModelResult `json:"models"`
	Cluster     ClusterView      `json:"cluster"`
	Warnings    []string         `json:"warnings,omitempty"`
	Diagnostics *Diagnostics     `json:"diagnostics,omitempty"`
	Error       *Error           `json:"error,omitempty"`
}

// Fit verdicts.
const (
	VerdictAllFit      = "all_fit"     // every model placed
	VerdictPartialFit  = "partial_fit" // some models placed
	VerdictNoneFit     = "none_fit"    // no model placed
	VerdictFitNoModels = "no_models"   // request had no models
)

// FitModelResult is the per-model outcome within a fit plan.
type FitModelResult struct {
	Label        string         `json:"label"`
	HFID         string         `json:"hf_id"`
	Fitted       bool           `json:"fitted"`
	Reason       string         `json:"reason,omitempty"` // why it did not fit
	Dedicated    bool           `json:"dedicated,omitempty"`
	Replicas     int            `json:"replicas,omitempty"`
	ModelProfile *ModelProfile  `json:"model_profile,omitempty"`
	// Chosen is the placed configuration (quant, topology, per-GPU memory,
	// performance, vLLM command). It is the smallest-footprint memory-feasible
	// config; SLO is advisory, not a filter.
	Chosen       *Configuration  `json:"chosen,omitempty"`
	Alternatives []Configuration `json:"alternatives,omitempty"` // other feasible configs (advanced)
	GPUIDs       []string        `json:"gpu_ids,omitempty"`      // assigned GPU ids (all replicas)
}

// ClusterView is the cluster-wide placement picture: which models occupy each
// GPU and how full each GPU is.
type ClusterView struct {
	GPUs       []GPUOccupancy `json:"gpus"`
	TotalGPUs  int            `json:"total_gpus"`
	UsedGPUs   int            `json:"used_gpus"` // GPUs hosting ≥1 model
	TotalMemGB float64        `json:"total_mem_gb"`
	UsedMemGB  float64        `json:"used_mem_gb"`
	FreeMemGB  float64        `json:"free_mem_gb"`
}

// GPUOccupancy describes one GPU's tenants and remaining capacity.
type GPUOccupancy struct {
	ID         string      `json:"id"`
	Node       string      `json:"node"`
	SKU        string      `json:"sku"`
	CapacityGB float64     `json:"capacity_gb"`        // memory_free_gb the user reported
	UsableGB   float64     `json:"usable_gb"`          // capacity × gpu_memory_utilization
	Tenants    []GPUTenant `json:"tenants,omitempty"`
	UsedGB     float64     `json:"used_gb"`
	FreeGB     float64     `json:"free_gb"`            // usable − used
	Dedicated  bool        `json:"dedicated,omitempty"` // locked to a single model
}

// GPUTenant is one model's footprint on a shared GPU.
type GPUTenant struct {
	Label  string  `json:"label"`
	HFID   string  `json:"hf_id"`
	UsedGB float64 `json:"used_gb"` // this model's per-GPU memory footprint
}

const (
	VerdictFeasible          = "feasible"
	VerdictInfeasibleOOM     = "infeasible_oom"
	VerdictInfeasibleSLO     = "infeasible_slo"
	VerdictInfeasibleTopology = "infeasible_topology"
	VerdictModelUnsupported  = "model_unsupported"
	VerdictModelUnreachable  = "model_unreachable"
)

// Reason codes for rejected configurations.
const (
	ReasonOOMWeights              = "OOM_WEIGHTS"
	ReasonOOMKVCache              = "OOM_KV_CACHE"
	ReasonOOMActivations          = "OOM_ACTIVATIONS"
	ReasonInvalidTopology         = "INVALID_TOPOLOGY"
	ReasonInterconnectTooSlow     = "INTERCONNECT_TOO_SLOW"
	ReasonSLOMissTTFT             = "SLO_MISS_TTFT"
	ReasonSLOMissTPOT             = "SLO_MISS_TPOT"
	ReasonSLOMissThroughput       = "SLO_MISS_THROUGHPUT"
	ReasonQuantizationUnsupported = "QUANTIZATION_UNSUPPORTED"
	ReasonMixedGPUGroup           = "MIXED_GPU_GROUP"
	ReasonCrossNodeTPDisabled     = "CROSS_NODE_TP_DISABLED"
	ReasonGPUInUse                = "GPU_IN_USE"
)

// PipelineProfile describes the multi-stage topology of an "omni" model
// served by vllm-omni. The planner sizes only the primary (LLM) stage; the
// remaining stages must be deployed as separate processes.
type PipelineProfile struct {
	Framework      string         `json:"framework"`
	PrimaryStageID int            `json:"primary_stage_id"`
	Stages         []StageProfile `json:"stages"`
	TotalParams    int64          `json:"total_pipeline_params"`
	Note           string         `json:"note,omitempty"`
}

// StageProfile is a per-stage summary in a pipeline (thinker / talker /
// code2wav, etc).
type StageProfile struct {
	ID                   int      `json:"id"`
	Role                 string   `json:"role"`
	Family               string   `json:"family"`
	Execution            string   `json:"execution"`
	Modalities           []string `json:"modalities,omitempty"`
	Params               int64    `json:"params"`
	ParamsActivePerToken int64    `json:"params_active_per_token,omitempty"`
	NumLayers            int      `json:"num_layers,omitempty"`
	HiddenSize           int      `json:"hidden_size,omitempty"`
	BytesBF16            int64    `json:"bytes_bf16"`
	FinalOutput          string   `json:"final_output,omitempty"`
}

type ModelProfile struct {
	HFID                            string             `json:"hf_id"`
	CommitSHA                       string             `json:"commit_sha"`
	Architecture                    string             `json:"architecture"`
	Family                          string             `json:"family"`
	ParamsTotal                     int64              `json:"params_total"`
	ParamsActivePerToken            int64              `json:"params_active_per_token"`
	NumLayers                       int                `json:"num_layers"`
	HiddenSize                      int                `json:"hidden_size"`
	NumAttentionHeads               int                `json:"num_attention_heads"`
	NumKVHeads                      int                `json:"num_kv_heads"`
	HeadDim                         int                `json:"head_dim"`
	IntermediateSize                int                `json:"intermediate_size,omitempty"`
	VocabSize                       int                `json:"vocab_size"`
	MaxPositionEmbeddings           int                `json:"max_position_embeddings,omitempty"`
	TorchDtype                      string             `json:"torch_dtype"`
	NativeQuantization              *NativeQuantConfig `json:"native_quantization"`
	SlidingWindow                   *int               `json:"sliding_window"`
	AttentionType                   string             `json:"attention_type"`
	MoE                             *MoEProfile        `json:"moe"`
	MLA                             *MLAProfile        `json:"mla,omitempty"`
	Hybrid                          *HybridProfile     `json:"hybrid,omitempty"`
	Multimodal                      *MultimodalProfile `json:"multimodal"`
	SupportedQuantizationsInferred  []string           `json:"supported_quantizations_inferred"`
	Pipeline                        *PipelineProfile   `json:"pipeline,omitempty"`
	// Pooling marks an embedding/reranker model served prefill-only (no
	// autoregressive decode). KV is sized to input length, not max_model_len,
	// and decode/TPOT SLOs do not apply.
	Pooling                         bool               `json:"pooling,omitempty"`
}

// MLAProfile carries Multi-head Latent Attention geometry so the estimator can
// size the compressed KV cache per SPEC §4.3 (num_layers × (kv_lora_rank +
// qk_rope_head_dim) × dtype) instead of the per-head GQA formula.
//
// DeepSeek V4 omits kv_lora_rank and exposes only head_dim as the latent dim;
// the handler stores that value in KVLoraRank so the same formula applies.
type MLAProfile struct {
	KVLoraRank    int `json:"kv_lora_rank"`
	QKRopeHeadDim int `json:"qk_rope_head_dim"`
	QKNopeHeadDim int `json:"qk_nope_head_dim,omitempty"`
	VHeadDim      int `json:"v_head_dim,omitempty"`
	// DSA — DeepSeek Sparse Attention. When IndexTopK > 0 the model attends to
	// at most IndexTopK tokens (O(n·topk) long-context attention) and carries a
	// small FP8 indexer cache (IndexNHeads × IndexHeadDim per layer).
	IndexNHeads  int `json:"index_n_heads,omitempty"`
	IndexHeadDim int `json:"index_head_dim,omitempty"`
	IndexTopK    int `json:"index_topk,omitempty"`
}

// HybridProfile describes a model that mixes growing-KV softmax-attention
// layers with fixed-state layers (linear/lightning attention or Mamba/SSM).
// Only FullAttnLayers contribute a KV cache that grows with sequence length;
// the remaining layers each hold StateBytesPerLayer of fixed recurrent state
// per request, independent of context length.
type HybridProfile struct {
	Kind              string `json:"kind"` // "linear" | "ssm"
	FullAttnLayers    int    `json:"full_attn_layers"`
	FixedStateLayers  int    `json:"fixed_state_layers"`
	StateBytesPerLayer int64 `json:"state_bytes_per_layer"`
}

type NativeQuantConfig struct {
	Method    string `json:"method"`
	Bits      int    `json:"bits,omitempty"`
	GroupSize int    `json:"group_size,omitempty"`
}

type MoEProfile struct {
	NumExperts                  int   `json:"num_experts"`
	NumExpertsPerTok            int   `json:"num_experts_per_tok"`
	MoEIntermediateSize         int   `json:"moe_intermediate_size"`
	SharedExpertIntermediateSize int  `json:"shared_expert_intermediate_size,omitempty"`
	FirstKDenseReplace          int   `json:"first_k_dense_replace,omitempty"`
	ExpertParamsPerLayer        int64 `json:"expert_params_per_layer"`
}

type MultimodalProfile struct {
	Modalities []string        `json:"modalities"`
	Vision     *VisionProfile  `json:"vision"`
	Audio      *AudioProfile   `json:"audio"`
}

type VisionProfile struct {
	Params                     int64 `json:"params"`
	HiddenSize                 int   `json:"hidden_size"`
	NumLayers                  int   `json:"num_layers"`
	ImageSize                  int   `json:"image_size"`
	PatchSize                  int   `json:"patch_size"`
	DefaultTokensPerImage      int   `json:"default_tokens_per_image"`
	SupportsDynamicResolution  bool  `json:"supports_dynamic_resolution"`
}

type AudioProfile struct {
	Params              int64 `json:"params"`
	HiddenSize          int   `json:"hidden_size"`
	NumLayers           int   `json:"num_layers"`
	TokensPerSecond     int   `json:"tokens_per_second"`
}

type Configuration struct {
	Rank                int                 `json:"rank"`
	Score               float64             `json:"score"`
	MeetsSLO            bool                `json:"meets_slo"`
	Placement           Placement           `json:"placement"`
	EngineConfig        EngineConfig        `json:"engine_config"`
	MemoryPerGPU        MemoryBreakdown     `json:"memory_per_gpu_gb"`
	PerformanceEstimate PerfEstimate        `json:"performance_estimate"`
	VLLMCommand         string              `json:"vllm_command"`
}

type Placement struct {
	Nodes            []string `json:"nodes"`
	GPUIDs           []string `json:"gpu_ids"`
	TensorParallel   int      `json:"tensor_parallel"`
	PipelineParallel int      `json:"pipeline_parallel"`
	ExpertParallel   int      `json:"expert_parallel"`
	DataParallel     int      `json:"data_parallel"`
}

type EngineConfig struct {
	Quantization         string  `json:"quantization"`
	KVCacheDtype         string  `json:"kv_cache_dtype"`
	MaxModelLen          int     `json:"max_model_len"`
	MaxNumSeqs           int     `json:"max_num_seqs"`
	MaxNumBatchedTokens  int     `json:"max_num_batched_tokens"`
	EnableChunkedPrefill bool    `json:"enable_chunked_prefill"`
	GPUMemoryUtilization float64 `json:"gpu_memory_utilization"`
	EnforceEager         bool    `json:"enforce_eager"`
	EnablePrefixCaching  bool    `json:"enable_prefix_caching"`
}

type MemoryBreakdown struct {
	Weights           float64 `json:"weights"`
	VisionWeights     float64 `json:"vision_weights,omitempty"`
	AudioWeights      float64 `json:"audio_weights,omitempty"`
	KVCacheReserved   float64 `json:"kv_cache_reserved"`
	ActivationsPeak   float64 `json:"activations_peak"`
	FrameworkOverhead float64 `json:"framework_overhead"`
	TotalUsed         float64 `json:"total_used"`
	TotalCapacity     float64 `json:"total_capacity"`
	Headroom          float64 `json:"headroom"`
	UtilizationPct    float64 `json:"utilization_pct"`
}

type PerfEstimate struct {
	TTFTMsP50                       float64 `json:"ttft_ms_p50"`
	TTFTMsP95                       float64 `json:"ttft_ms_p95"`
	TPOTMsP50                       float64 `json:"tpot_ms_p50"`
	TPOTMsP95                       float64 `json:"tpot_ms_p95"`
	DecodeTokensPerSecPerUser       float64 `json:"decode_tokens_per_sec_per_user"`
	DecodeTokensPerSecAggregate     float64 `json:"decode_tokens_per_sec_aggregate"`
	MaxConcurrentUsersAtAvgContext  int     `json:"max_concurrent_users_at_avg_context"`
	MaxConcurrentUsersAtFullContext int     `json:"max_concurrent_users_at_full_context"`
	Bottleneck                      string  `json:"bottleneck"`
	Confidence                      string  `json:"confidence"`
}

type RejectedConfig struct {
	Summary    string `json:"summary"`
	ReasonCode string `json:"reason_code"`
	Reason     string `json:"reason"`
}

type Diagnostics struct {
	SearchSpaceTotal         int    `json:"search_space_total"`
	SearchSpaceValidTopology int    `json:"search_space_valid_topology"`
	SearchSpaceFitMemory     int    `json:"search_space_fit_memory"`
	SearchSpaceMeetsSLO      int    `json:"search_space_meets_slo"`
	EstimatorVersion         string `json:"estimator_version"`
	CalibrationDataSource    string `json:"calibration_data_source"`
	ElapsedMs                int64  `json:"elapsed_ms"`
}
