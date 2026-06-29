package model

import (
	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// HybridSSM handles hybrid attention/SSM models (Jamba, Bamba, NemotronH,
// Granite-MoE-Hybrid, Zamba2, Qwen3-Next-on-Mamba). Mamba/SSM layers hold a
// fixed-size conv+state per request rather than a growing KV cache; only the
// interleaved full-attention layers grow with sequence length (SPEC §4.3).
//
// When the config exposes layer_types we count the attention layers exactly;
// otherwise we fall back to treating all layers as full attention (the old
// behaviour) so we never under-reserve.
type HybridSSM struct{}

func (h *HybridSSM) Family() string { return FamilyHybridSSMLLM }

func (h *HybridSSM) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	prof, err := baseLLMProfile(meta)
	if err != nil {
		return nil, err
	}
	cfg := meta.Config
	prof.Family = FamilyHybridSSMLLM

	// Only switch to the hybrid KV path when we can actually identify the
	// SSM/attention split or have SSM state dims; otherwise leave the dense
	// full-attention sizing in place as a conservative upper bound.
	if cfg.HasSSM() || len(cfg.LayerTypes) > 0 || cfg.FullAttentionInterval > 1 {
		prof.AttentionType = AttnLinear
		prof.Hybrid = buildHybridProfile(cfg, "ssm", BytesPerParam(prof.TorchDtype))
	}
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyHybridSSMLLM, prof.NativeQuantization)
	return prof, nil
}
