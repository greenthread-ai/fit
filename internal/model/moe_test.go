package model

import (
	"testing"

	"github.com/greenthread-ai/fit/internal/hf"
)

func TestMoEParseProfile_Mixtral8x7B(t *testing.T) {
	cfg := &hf.HFConfig{
		Architectures:         []string{"MixtralForCausalLM"},
		HiddenSize:            4096,
		IntermediateSize:      14336,
		NumHiddenLayers:       32,
		NumAttentionHeads:     32,
		NumKeyValueHeads:      8,
		HeadDim:               128,
		VocabSize:             32000,
		MaxPositionEmbeddings: 32768,
		TorchDtype:            "bfloat16",
		NumLocalExperts:       8,
		NumExpertsPerTok:      2,
		MoEIntermediateSize:   14336,
	}
	meta := &hf.ModelMetadata{HFID: "mistralai/Mixtral-8x7B", Config: cfg}
	m := &MoE{}
	prof, err := m.ParseProfile(meta)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if prof.MoE == nil {
		t.Fatal("expected MoE profile")
	}
	if prof.MoE.NumExperts != 8 || prof.MoE.NumExpertsPerTok != 2 {
		t.Fatalf("wrong moe shape: %+v", prof.MoE)
	}
	// Mixtral 8x7B total ~46.7B; active per token ~12.9B. Allow a wide band.
	if prof.ParamsTotal < 35_000_000_000 || prof.ParamsTotal > 60_000_000_000 {
		t.Fatalf("expected ~46.7B total, got %d", prof.ParamsTotal)
	}
	if prof.ParamsActivePerToken < 8_000_000_000 || prof.ParamsActivePerToken > 18_000_000_000 {
		t.Fatalf("expected ~13B active, got %d", prof.ParamsActivePerToken)
	}
}
