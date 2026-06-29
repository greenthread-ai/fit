package model

import (
	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// HybridLinear handles models that interleave fixed-state linear/lightning
// attention layers with full softmax-attention layers:
//
//   - MiniMax-Text-01 / MiniMax-M1 (attn_type_list, 7 linear : 1 full)
//   - Qwen3-Next, Qwen3.5 (layer_types / full_attention_interval, gated DeltaNet)
//
// Only the full-attention layers hold a KV cache that grows with sequence
// length; the linear layers each carry a fixed recurrent state per request.
// Treating these as dense GQA overestimates KV cache by the linear:full ratio
// (≈8× for MiniMax). The base param accounting reuses the dense or MoE handler.
type HybridLinear struct{}

func (h *HybridLinear) Family() string { return FamilyHybridLinearLLM }

func (h *HybridLinear) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	prof, err := baseLLMProfile(meta)
	if err != nil {
		return nil, err
	}
	prof.Family = FamilyHybridLinearLLM
	prof.AttentionType = AttnLinear
	prof.Hybrid = buildHybridProfile(meta.Config, "linear", BytesPerParam(prof.TorchDtype))
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyHybridLinearLLM, prof.NativeQuantization)
	return prof, nil
}
