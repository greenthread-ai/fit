package hf

import "encoding/json"

// HFConfig is a permissive subset of HuggingFace's config.json. Fields that
// vary by architecture are kept loose (any number / json.Number) and decoded
// later by the family handlers.
type HFConfig struct {
	Architectures              []string         `json:"architectures"`
	ModelType                  string           `json:"model_type"`
	HiddenSize                 int              `json:"hidden_size"`
	IntermediateSize           int              `json:"intermediate_size"`
	NumHiddenLayers            int              `json:"num_hidden_layers"`
	NumAttentionHeads          int              `json:"num_attention_heads"`
	NumKeyValueHeads           int              `json:"num_key_value_heads"`
	HeadDim                    int              `json:"head_dim"`
	VocabSize                  int              `json:"vocab_size"`
	MaxPositionEmbeddings      int              `json:"max_position_embeddings"`
	TorchDtype                 string           `json:"torch_dtype"`
	TieWordEmbeddings          *bool            `json:"tie_word_embeddings,omitempty"`
	SlidingWindow              *int             `json:"sliding_window,omitempty"`
	UseSlidingWindow           *bool            `json:"use_sliding_window,omitempty"`

	// MoE
	NumLocalExperts            int              `json:"num_local_experts,omitempty"`
	NumExperts                 int              `json:"num_experts,omitempty"`
	NumExpertsPerTok           int              `json:"num_experts_per_tok,omitempty"`
	MoEIntermediateSize        int              `json:"moe_intermediate_size,omitempty"`
	SharedExpertIntermediateSize int            `json:"shared_expert_intermediate_size,omitempty"`
	FirstKDenseReplace         int              `json:"first_k_dense_replace,omitempty"`
	NumSharedExperts           int              `json:"num_shared_experts,omitempty"`

	// MLA
	KVLoraRank                 int              `json:"kv_lora_rank,omitempty"`
	QLoraRank                  int              `json:"q_lora_rank,omitempty"`
	QKRopeHeadDim              int              `json:"qk_rope_head_dim,omitempty"`
	QKNopeHeadDim              int              `json:"qk_nope_head_dim,omitempty"`
	VHeadDim                   int              `json:"v_head_dim,omitempty"`

	// Quantization
	QuantizationConfig         *QuantizationCfg `json:"quantization_config,omitempty"`

	// Multimodal subconfigs (all loose-typed; family handlers map them).
	VisionConfig  json.RawMessage `json:"vision_config,omitempty"`
	TextConfig    json.RawMessage `json:"text_config,omitempty"`
	AudioConfig   json.RawMessage `json:"audio_config,omitempty"`
	// ThinkerConfig is the Qwen-Omni-style wrapper that nests text_config,
	// vision_config, and audio_config one level deeper. When present it is
	// the canonical inference target (vLLM dispatches the *Thinker* class).
	ThinkerConfig json.RawMessage `json:"thinker_config,omitempty"`
	// TalkerConfig and Code2WavConfig are the additional stages of a
	// vllm-omni disaggregated pipeline (text → speech tokens → waveform).
	// They are not needed for text-only generation but must be planned
	// separately for end-to-end audio output.
	TalkerConfig   json.RawMessage `json:"talker_config,omitempty"`
	Code2WavConfig json.RawMessage `json:"code2wav_config,omitempty"`
}

// QuantizationCfg captures the common shape of HF quantization_config.
type QuantizationCfg struct {
	QuantMethod string `json:"quant_method"`
	Bits        int    `json:"bits,omitempty"`
	GroupSize   int    `json:"group_size,omitempty"`
	WeightDtype string `json:"weight_dtype,omitempty"`
}

// VisionSubConfig is the lossy decode used by multimodal handlers.
type VisionSubConfig struct {
	HiddenSize       int `json:"hidden_size"`
	NumHiddenLayers  int `json:"num_hidden_layers"`
	NumAttentionHeads int `json:"num_attention_heads"`
	IntermediateSize int `json:"intermediate_size"`
	ImageSize        int `json:"image_size"`
	PatchSize        int `json:"patch_size"`
}

// AudioSubConfig is the lossy decode used by audio handlers.
type AudioSubConfig struct {
	HiddenSize       int `json:"d_model"`
	HiddenSize2      int `json:"hidden_size"`
	EncoderLayers    int `json:"encoder_layers"`
	NumHiddenLayers  int `json:"num_hidden_layers"`
	EncoderFFNDim    int `json:"encoder_ffn_dim"`
	IntermediateSize int `json:"intermediate_size"`
	NumMelBins       int `json:"num_mel_bins"`
}
