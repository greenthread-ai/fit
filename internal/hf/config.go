package hf

import (
	"encoding/json"
	"slices"
	"strings"
)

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

	// MoE. Naming is fragmented across vendors: Mixtral/Qwen use
	// num_local_experts/num_experts, DeepSeek/GLM/MiniMax use n_routed_experts
	// + n_shared_experts. RoutedExperts()/SharedExperts() normalize them.
	NumLocalExperts            int              `json:"num_local_experts,omitempty"`
	NumExperts                 int              `json:"num_experts,omitempty"`
	NRoutedExperts             int              `json:"n_routed_experts,omitempty"`
	NumExpertsPerTok           int              `json:"num_experts_per_tok,omitempty"`
	MoEIntermediateSize        int              `json:"moe_intermediate_size,omitempty"`
	SharedExpertIntermediateSize int            `json:"shared_expert_intermediate_size,omitempty"`
	FirstKDenseReplace         int              `json:"first_k_dense_replace,omitempty"`
	NumSharedExperts           int              `json:"num_shared_experts,omitempty"`
	NSharedExperts             int              `json:"n_shared_experts,omitempty"`

	// MLA (DeepSeek V2/V3/V3.2, Kimi K2, GLM-5.2). DeepSeek V4 drops
	// kv_lora_rank and exposes only head_dim as the latent dim — handled in
	// the MLA family handler.
	KVLoraRank                 int              `json:"kv_lora_rank,omitempty"`
	QLoraRank                  int              `json:"q_lora_rank,omitempty"`
	QKRopeHeadDim              int              `json:"qk_rope_head_dim,omitempty"`
	QKNopeHeadDim              int              `json:"qk_nope_head_dim,omitempty"`
	VHeadDim                   int              `json:"v_head_dim,omitempty"`

	// DSA — DeepSeek Sparse Attention (V3.2-Exp, V4) and GLM-5.2 (glm_moe_dsa):
	// a lightning indexer scores all preceding tokens, then top-k selection
	// caps attention to index_topk tokens. Adds a small FP8 indexer KV term
	// and turns long-context attention compute from O(n^2) into O(n*topk).
	IndexNHeads                int              `json:"index_n_heads,omitempty"`
	IndexHeadDim               int              `json:"index_head_dim,omitempty"`
	IndexTopK                  int              `json:"index_topk,omitempty"`

	// Hybrid linear attention. MiniMax (Text-01/M1) uses attn_type_list (0 =
	// lightning/linear, 1 = full softmax). Qwen3-Next/Qwen3.5 use layer_types
	// and/or full_attention_interval plus linear_* head dims. Linear layers
	// hold a fixed-size recurrent state instead of a growing KV cache.
	AttnTypeList               []int            `json:"attn_type_list,omitempty"`
	LayerTypes                 []string         `json:"layer_types,omitempty"`
	FullAttentionInterval      int              `json:"full_attention_interval,omitempty"`
	LinearNumKeyHeads          int              `json:"linear_num_key_heads,omitempty"`
	LinearNumValueHeads        int              `json:"linear_num_value_heads,omitempty"`
	LinearKeyHeadDim           int              `json:"linear_key_head_dim,omitempty"`
	LinearValueHeadDim         int              `json:"linear_value_head_dim,omitempty"`
	LinearConvKernelDim        int              `json:"linear_conv_kernel_dim,omitempty"`

	// SSM / Mamba state dims (Jamba, Bamba, NemotronH, Mamba2). Each SSM layer
	// holds a fixed-size conv+state per request, not a growing KV cache.
	MambaDState                int              `json:"mamba_d_state,omitempty"`
	SSMStateSize               int              `json:"ssm_state_size,omitempty"`
	MambaExpand                int              `json:"mamba_expand,omitempty"`
	MambaDConv                 int              `json:"mamba_d_conv,omitempty"`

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

// RoutedExperts returns the number of routed experts, normalizing across the
// num_local_experts / num_experts / n_routed_experts naming variants. Returns
// 0 for dense models.
func (c *HFConfig) RoutedExperts() int {
	switch {
	case c.NumLocalExperts > 0:
		return c.NumLocalExperts
	case c.NRoutedExperts > 0:
		return c.NRoutedExperts
	default:
		return c.NumExperts
	}
}

// SharedExpertParams returns (count, intermediate_size) of the shared expert(s).
// DeepSeek/GLM express this as n_shared_experts with the expert sized at
// moe_intermediate_size; Qwen-MoE uses shared_expert_intermediate_size directly.
func (c *HFConfig) SharedExpertParams() (count, intermediate int) {
	if c.SharedExpertIntermediateSize > 0 {
		return 1, c.SharedExpertIntermediateSize
	}
	n := c.NSharedExperts
	if n == 0 {
		n = c.NumSharedExperts
	}
	if n > 0 && c.MoEIntermediateSize > 0 {
		return n, n * c.MoEIntermediateSize
	}
	return 0, 0
}

// IsMoE reports whether the config describes a sparse mixture-of-experts model.
func (c *HFConfig) IsMoE() bool { return c.RoutedExperts() > 0 }

// HasMLA reports whether the config uses Multi-head Latent Attention. Covers
// the classic DeepSeek V2/V3 form (kv_lora_rank) and the V4/GLM-5.2 forms that
// expose the nope/rope head-dim split without kv_lora_rank.
func (c *HFConfig) HasMLA() bool {
	if c.KVLoraRank > 0 {
		return true
	}
	// V4 (deepseek_v4) and GLM-5.2 (glm_moe_dsa) split qk into nope+rope but
	// may omit kv_lora_rank; the rope channel is the reliable MLA signal.
	if c.QKRopeHeadDim > 0 && c.QKNopeHeadDim > 0 {
		return true
	}
	switch c.ModelType {
	case "deepseek_v4", "glm_moe_dsa":
		return true
	}
	return false
}

// HasDSA reports whether DeepSeek Sparse Attention (lightning indexer + top-k)
// is configured.
func (c *HFConfig) HasDSA() bool { return c.IndexTopK > 0 || c.IndexNHeads > 0 }

// linearLayerMarkers are layer_types substrings that denote a fixed-state
// linear/recurrent attention layer (as opposed to growing-KV softmax).
var linearLayerMarkers = []string{"linear", "mamba", "gated_delta", "deltanet", "lightning", "recurrent"}

// HasLinearAttention reports whether the model mixes fixed-state linear
// attention layers with full-attention layers (MiniMax Text-01/M1,
// Qwen3-Next, Qwen3.5). A model whose layers are all full attention
// (e.g. MiniMax-M2, whose attn_type_list is all 1s) returns false.
func (c *HFConfig) HasLinearAttention() bool {
	if slices.Contains(c.AttnTypeList, 0) {
		return true
	}
	for _, lt := range c.LayerTypes {
		l := lt
		for _, m := range linearLayerMarkers {
			if containsFold(l, m) {
				return true
			}
		}
	}
	return c.LinearKeyHeadDim > 0 || c.LinearNumKeyHeads > 0
}

// FullAttentionLayers returns the number of layers that hold a growing KV
// cache. For hybrid models this is the count of softmax-attention layers; for
// everything else it is num_hidden_layers.
func (c *HFConfig) FullAttentionLayers() int {
	if len(c.AttnTypeList) > 0 {
		n := 0
		for _, t := range c.AttnTypeList {
			if t == 1 {
				n++
			}
		}
		return n
	}
	if len(c.LayerTypes) > 0 {
		n := 0
		for _, lt := range c.LayerTypes {
			if containsFold(lt, "full") || containsFold(lt, "sliding") {
				n++
			}
		}
		if n > 0 {
			return n
		}
	}
	if c.FullAttentionInterval > 1 && c.NumHiddenLayers > 0 {
		return c.NumHiddenLayers / c.FullAttentionInterval
	}
	return c.NumHiddenLayers
}

// HasSSM reports whether the config carries Mamba/SSM state dims.
func (c *HFConfig) HasSSM() bool {
	return c.MambaDState > 0 || c.SSMStateSize > 0
}

func containsFold(s, sub string) bool {
	return strings.Contains(strings.ToLower(s), sub)
}

// NestedTextConfig decodes the nested text_config / thinker_config block that
// multimodal wrappers (Qwen3.5, Qwen-Omni) use to carry the decoder config one
// level down. Returns nil when there is no nested decoder config. Used by the
// family classifier so attention-shape signals (MLA, linear) are seen even
// when they live under text_config.
func (c *HFConfig) NestedTextConfig() *HFConfig {
	raw := c.TextConfig
	if len(raw) == 0 {
		raw = c.ThinkerConfig
	}
	if len(raw) == 0 {
		return nil
	}
	var nested HFConfig
	if err := json.Unmarshal(raw, &nested); err != nil {
		return nil
	}
	if nested.HiddenSize == 0 && nested.NumHiddenLayers == 0 {
		return nil
	}
	return &nested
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
