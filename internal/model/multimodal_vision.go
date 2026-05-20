package model

import (
	"encoding/json"
	"strings"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// MultimodalVision handles vision+LLM models. The text backbone may be
// dense or MoE — parseTextBackbone picks the right inner handler.
type MultimodalVision struct{}

func (m *MultimodalVision) Family() string { return FamilyMultimodalVisionLLM }

func (m *MultimodalVision) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	prof, err := parseTextBackbone(meta)
	if err != nil {
		return nil, err
	}
	prof.Family = FamilyMultimodalVisionLLM

	cfg := multimodalSubconfigs(meta.Config)
	vis := parseVisionSubconfig(cfg)
	mods := []string{"text"}
	if vis != nil {
		mods = append(mods, "vision")
	}
	prof.Multimodal = &api.MultimodalProfile{Modalities: mods, Vision: vis}
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyMultimodalVisionLLM, prof.NativeQuantization)
	return prof, nil
}

// parseVisionSubconfig pulls out the vision tower spec. Returns nil if the
// vision_config block is absent or malformed.
func parseVisionSubconfig(cfg *hf.HFConfig) *api.VisionProfile {
	if len(cfg.VisionConfig) == 0 {
		return nil
	}
	var v hf.VisionSubConfig
	if err := json.Unmarshal(cfg.VisionConfig, &v); err != nil {
		return nil
	}
	if v.HiddenSize == 0 {
		return nil
	}
	if v.NumAttentionHeads == 0 {
		v.NumAttentionHeads = v.HiddenSize / 64
	}
	if v.IntermediateSize == 0 {
		v.IntermediateSize = 4 * v.HiddenSize
	}
	if v.PatchSize == 0 {
		v.PatchSize = 14
	}
	if v.ImageSize == 0 {
		v.ImageSize = 336
	}
	patches := (v.ImageSize / v.PatchSize) * (v.ImageSize / v.PatchSize)

	// Per-layer params: 4 * h^2 (QKV + out) + 2 * h * mlp.
	h := int64(v.HiddenSize)
	im := int64(v.IntermediateSize)
	perLayer := 4*h*h + 2*h*im
	patchEmbed := int64(v.PatchSize*v.PatchSize*3) * h
	posEmbed := int64(patches+1) * h
	total := int64(v.NumHiddenLayers)*perLayer + patchEmbed + posEmbed

	dynamic := false
	if len(cfg.Architectures) > 0 {
		a := strings.ToLower(cfg.Architectures[0])
		if strings.Contains(a, "qwen2vl") || strings.Contains(a, "qwen2_5_vl") ||
			strings.Contains(a, "qwen3vl") || strings.Contains(a, "qwen3omni") ||
			strings.Contains(a, "pixtral") || strings.Contains(a, "internvl") ||
			strings.Contains(a, "llavanext") {
			dynamic = true
		}
	}

	return &api.VisionProfile{
		Params:                    total,
		HiddenSize:                v.HiddenSize,
		NumLayers:                 v.NumHiddenLayers,
		ImageSize:                 v.ImageSize,
		PatchSize:                 v.PatchSize,
		DefaultTokensPerImage:     patches,
		SupportsDynamicResolution: dynamic,
	}
}
