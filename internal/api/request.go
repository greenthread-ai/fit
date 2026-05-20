package api

// PlanRequest is the body for POST /v1/plan.
type PlanRequest struct {
	Model       Model       `json:"model"`
	Workload    Workload    `json:"workload"`
	Constraints Constraints `json:"constraints"`
	Inventory   Inventory   `json:"inventory"`
}

type Model struct {
	HFID     string `json:"hf_id"`
	Revision string `json:"revision,omitempty"`
	HFToken  string `json:"hf_token,omitempty"`
}

type Workload struct {
	MaxConcurrentRequests int                `json:"max_concurrent_requests"`
	MaxContextLength      int                `json:"max_context_length"`
	AvgInputTokens        int                `json:"avg_input_tokens,omitempty"`
	AvgOutputTokens       int                `json:"avg_output_tokens,omitempty"`
	Multimodal            *MultimodalWL      `json:"multimodal,omitempty"`
	SLO                   SLO                `json:"slo"`
}

type MultimodalWL struct {
	AvgImagesPerRequest         float64 `json:"avg_images_per_request,omitempty"`
	AvgImageTokensPerImage      int     `json:"avg_image_tokens_per_image,omitempty"`
	MaxImagesPerRequest         int     `json:"max_images_per_request,omitempty"`
	AvgAudioSecondsPerRequest   float64 `json:"avg_audio_seconds_per_request,omitempty"`
	MaxAudioSecondsPerRequest   float64 `json:"max_audio_seconds_per_request,omitempty"`
}

type SLO struct {
	TargetTTFTP95Ms        int `json:"target_ttft_p95_ms,omitempty"`
	TargetTPOTP95Ms        int `json:"target_tpot_p95_ms,omitempty"`
	TargetDecodeTPSPerUser int `json:"target_decode_tps_per_user,omitempty"`
}

type Constraints struct {
	AllowedQuantizations       []string        `json:"allowed_quantizations,omitempty"`
	AllowedKVCacheDtypes       []string        `json:"allowed_kv_cache_dtypes,omitempty"`
	MaxTensorParallel          int             `json:"max_tensor_parallel,omitempty"`
	MaxPipelineParallel        int             `json:"max_pipeline_parallel,omitempty"`
	MaxExpertParallel          int             `json:"max_expert_parallel,omitempty"`
	MaxDataParallel            int             `json:"max_data_parallel,omitempty"`
	AllowCrossNodeParallelism  bool            `json:"allow_cross_node_parallelism,omitempty"`
	AllowKVHeadReplication     bool            `json:"allow_kv_head_replication,omitempty"`
	AllowBusyGPUs              bool            `json:"allow_busy_gpus,omitempty"`
	MinGPUMemoryUtilization    float64         `json:"min_gpu_memory_utilization,omitempty"`
	MaxGPUMemoryUtilization    float64         `json:"max_gpu_memory_utilization,omitempty"`
	FrameworkOverheadGB        float64         `json:"framework_overhead_gb,omitempty"`
	MaxResults                 int             `json:"max_results,omitempty"`
	RankingWeights             *RankingWeights `json:"ranking_weights,omitempty"`
}

type RankingWeights struct {
	FewestGPUs        float64 `json:"fewest_gpus"`
	HighestThroughput float64 `json:"highest_throughput"`
	MostHeadroom      float64 `json:"most_headroom"`
	LowestLatency     float64 `json:"lowest_latency"`
}

type Inventory struct {
	Nodes []Node `json:"nodes"`
}

type Node struct {
	Name                   string  `json:"name"`
	Interconnect           string  `json:"interconnect,omitempty"`
	IntraNodeBandwidthGbps float64 `json:"intra_node_bandwidth_gbps,omitempty"`
	InterNodeBandwidthGbps float64 `json:"inter_node_bandwidth_gbps,omitempty"`
	GPUs                   []GPU   `json:"gpus"`
}

type GPU struct {
	ID            string  `json:"id"`
	Model         string  `json:"model"`
	MemoryTotalGB float64 `json:"memory_total_gb"`
	MemoryFreeGB  float64 `json:"memory_free_gb"`
	BandwidthGbps float64 `json:"bandwidth_gbps,omitempty"`
	FP16TFLOPS    float64 `json:"fp16_tflops,omitempty"`
	BF16TFLOPS    float64 `json:"bf16_tflops,omitempty"`
	FP8TFLOPS     float64 `json:"fp8_tflops,omitempty"`
	INT8TOPS      float64 `json:"int8_tops,omitempty"`
	InUse         bool    `json:"in_use,omitempty"`
}
