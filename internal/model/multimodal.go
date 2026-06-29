package model

import (
	"encoding/json"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// unwrapInferenceConfig returns the HFConfig view that the inference engine
// actually serves. For Qwen-Omni-class models this descends into
// thinker_config, where the real text/vision/audio sub-configs live. For
// all other models it returns the original config unchanged.
func unwrapInferenceConfig(cfg *hf.HFConfig) *hf.HFConfig {
	if cfg == nil || len(cfg.ThinkerConfig) == 0 {
		return cfg
	}
	var inner hf.HFConfig
	if err := json.Unmarshal(cfg.ThinkerConfig, &inner); err != nil {
		return cfg
	}
	if len(inner.Architectures) == 0 {
		inner.Architectures = cfg.Architectures
	}
	return &inner
}

// textBackboneMeta extracts a text-only HF metadata view from a multimodal
// config. After unwrapping any thinker_config layer, if the result has a
// nested text_config we descend further.
func textBackboneMeta(meta *hf.ModelMetadata) *hf.ModelMetadata {
	if meta == nil || meta.Config == nil {
		return meta
	}
	cfg := unwrapInferenceConfig(meta.Config)
	if len(cfg.TextConfig) > 0 {
		var inner hf.HFConfig
		if err := json.Unmarshal(cfg.TextConfig, &inner); err == nil {
			if len(inner.Architectures) == 0 {
				inner.Architectures = cfg.Architectures
			}
			cfg = &inner
		}
	}
	clone := *meta
	clone.Config = cfg
	return &clone
}

// looksMoE reports whether an HF config has the shape of an MoE LLM (any of
// num_local_experts / num_experts / n_routed_experts set). Used by multimodal
// and pipeline handlers to delegate text-backbone parsing to MoE vs. Dense.
func looksMoE(cfg *hf.HFConfig) bool {
	if cfg == nil {
		return false
	}
	return cfg.IsMoE()
}

// parseTextBackbone runs the right text-only handler for a multimodal model's
// language backbone. It uses the same attention-shape classifier as top-level
// routing, so an MLA, hybrid-linear, or SSM backbone (e.g. Qwen3.5's gated
// DeltaNet, or a DeepSeek-VL MLA backbone) gets the correct KV geometry rather
// than being sized as dense GQA. Falls back to Dense.
func parseTextBackbone(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	textMeta := textBackboneMeta(meta)
	if h, ok := classifyTextAttention(textMeta.Config); ok {
		return h.ParseProfile(textMeta)
	}
	return (&Dense{}).ParseProfile(textMeta)
}

// multimodalSubconfigs returns the vision and audio sub-configs from the
// inference-target config (after unwrapping thinker_config when present).
func multimodalSubconfigs(cfg *hf.HFConfig) *hf.HFConfig {
	return unwrapInferenceConfig(cfg)
}
