package model

import (
	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// HybridSSM is a fallback profile builder for hybrid attention/SSM models
// (Jamba-class). The SSM state contribution to KV is folded into the
// estimator via a fixed multiplier; v1 doesn't try to read per-layer SSM
// dims since the configs vary widely.
type HybridSSM struct{}

func (h *HybridSSM) Family() string { return FamilyHybridSSMLLM }

func (h *HybridSSM) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	d := &Dense{}
	prof, err := d.ParseProfile(meta)
	if err != nil {
		return nil, err
	}
	prof.Family = FamilyHybridSSMLLM
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyHybridSSMLLM, prof.NativeQuantization)
	return prof, nil
}
