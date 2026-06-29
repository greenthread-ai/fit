package model

import "github.com/greenthread-ai/fit/internal/hf"

// HandlerFor resolves a model to a family handler, preferring config *shape*
// over the arch-name allowlist. This is what makes new / renamed architectures
// route correctly without a generator refresh:
//
//   - GLM-5.2 (GlmMoeDsaForCausalLM) sits in the MoE allowlist but is MLA+DSA.
//   - MiniMax-M1 (MiniMaxM1ForCausalLM) sits in the Dense allowlist but is
//     hybrid lightning attention; MiniMax-M2 stays MoE (all-full attention).
//   - Qwen3-Embedding reports Qwen3ForCausalLM but must run pooling.
//
// Resolution order:
//  1. Pooling signal (sentence-transformers markers) → Embedding.
//  2. For text models (not multimodal/audio), override from attention shape:
//     MLA → MLAMoE, linear-hybrid → HybridLinear, SSM-hybrid → HybridSSM,
//     experts → MoE.
//  3. Otherwise the allowlist handler.
//  4. As a last resort for an unknown arch, classify from config shape.
//
// The second return reports how the family was resolved (for diagnostics):
// "pooling", "config_shape", "allowlist", or "config_fallback".
func (r *Registry) HandlerFor(meta *hf.ModelMetadata) (FamilyHandler, string, bool) {
	cfg := meta.Config
	if cfg == nil {
		return nil, "", false
	}
	arch := firstArch(cfg)
	base, baseOK := r.byArch[arch]

	// 1. Pooling/embedding overrides everything — these checkpoints reuse a
	// generative arch string but are served prefill-only.
	if meta.IsPooling {
		return &Embedding{}, "pooling", true
	}

	// Multimodal / audio / encoder-decoder models keep their allowlist handler;
	// the text-attention overrides below would mis-shape them.
	if baseOK && isMultimodalFamily(base.Family()) {
		return base, "allowlist", true
	}

	// 2. Text-model attention-shape override. Consult nested text_config too,
	// since multimodal-wrapped decoders carry the signal one level down.
	if h, ok := classifyTextAttention(cfg); ok {
		return h, "config_shape", true
	}

	// 3. Allowlist handler (covers dense/MoE/multimodal that need no override).
	if baseOK {
		return base, "allowlist", true
	}

	// 4. Unknown arch: best-effort classify from config shape so we still
	// return a usable family instead of model_unsupported.
	if cfg.NumHiddenLayers > 0 && cfg.HiddenSize > 0 {
		if cfg.IsMoE() {
			return &MoE{}, "config_fallback", true
		}
		return &Dense{}, "config_fallback", true
	}
	return nil, "", false
}

// classifyTextAttention picks a text-LLM family from attention geometry,
// checking the top-level config and any nested text_config. Returns false when
// no special attention shape is present (caller falls back to allowlist).
func classifyTextAttention(cfg *hf.HFConfig) (FamilyHandler, bool) {
	for _, c := range []*hf.HFConfig{cfg, cfg.NestedTextConfig()} {
		if c == nil {
			continue
		}
		switch {
		case c.HasMLA():
			return &MLAMoE{}, true
		case c.HasLinearAttention():
			return &HybridLinear{}, true
		case c.HasSSM():
			return &HybridSSM{}, true
		}
	}
	// MoE not caught by the allowlist (e.g. MiniMax-M2 in the Dense list).
	if cfg.IsMoE() {
		return &MoE{}, true
	}
	return nil, false
}

// isMultimodalFamily reports whether a family is image/audio/omni, which must
// not be re-routed to a text-only handler.
func isMultimodalFamily(family string) bool {
	switch family {
	case FamilyMultimodalVisionLLM, FamilyMultimodalAudioLLM,
		FamilyMultimodalOmniLLM, FamilyAudioEncDec:
		return true
	}
	return false
}
