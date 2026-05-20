package model

import (
	"testing"

	"github.com/greenthread-ai/fit/internal/hf"
)

func TestDenseParseProfile_Llama3_70B(t *testing.T) {
	cfg := &hf.HFConfig{
		Architectures:         []string{"LlamaForCausalLM"},
		HiddenSize:            8192,
		IntermediateSize:      28672,
		NumHiddenLayers:       80,
		NumAttentionHeads:     64,
		NumKeyValueHeads:      8,
		HeadDim:               128,
		VocabSize:             128256,
		MaxPositionEmbeddings: 131072,
		TorchDtype:            "bfloat16",
	}
	meta := &hf.ModelMetadata{HFID: "meta-llama/Llama-3.3-70B-Instruct", Config: cfg, WeightsBytesTotal: 141 * 1024 * 1024 * 1024}
	d := &Dense{}
	prof, err := d.ParseProfile(meta)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if prof.Family != FamilyDenseLLM {
		t.Fatalf("expected dense_llm family, got %s", prof.Family)
	}
	if prof.AttentionType != AttnGQA {
		t.Fatalf("expected gqa attention, got %s", prof.AttentionType)
	}
	if prof.NumKVHeads != 8 {
		t.Fatalf("expected 8 KV heads, got %d", prof.NumKVHeads)
	}
	// Params derived from safetensors total: 141GB / 2 bytes = 70.5B params, ~70B nominal.
	if prof.ParamsTotal < 60_000_000_000 || prof.ParamsTotal > 80_000_000_000 {
		t.Fatalf("expected ~70B params, got %d", prof.ParamsTotal)
	}
}

func TestDenseParseProfile_AnalyticalParams(t *testing.T) {
	// Without WeightsBytesTotal, must fall back to analytical.
	cfg := &hf.HFConfig{
		Architectures:    []string{"LlamaForCausalLM"},
		HiddenSize:       4096,
		IntermediateSize: 14336,
		NumHiddenLayers:  32,
		NumAttentionHeads: 32,
		NumKeyValueHeads: 8,
		HeadDim:          128,
		VocabSize:        128256,
		TorchDtype:       "bfloat16",
	}
	meta := &hf.ModelMetadata{HFID: "x/y", Config: cfg}
	d := &Dense{}
	prof, err := d.ParseProfile(meta)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	// Llama-3 8B is ~8.03B; analytical with untied head will overshoot — accept 6–12B.
	if prof.ParamsTotal < 6_000_000_000 || prof.ParamsTotal > 12_000_000_000 {
		t.Fatalf("expected ~8B params, got %d", prof.ParamsTotal)
	}
}

func TestRegistryLookup(t *testing.T) {
	r := NewRegistry()
	cases := map[string]string{
		"LlamaForCausalLM":                      FamilyDenseLLM,
		"MixtralForCausalLM":                    FamilyMoELLM,
		"Qwen3MoeForCausalLM":                   FamilyMoELLM,
		"DeepseekV3ForCausalLM":                 FamilyMLAMoELLM,
		"DeepseekV32ForCausalLM":                FamilyMLAMoELLM,
		"JambaForCausalLM":                      FamilyHybridSSMLLM,
		"FalconH1ForCausalLM":                   FamilyHybridSSMLLM,
		"WhisperForConditionalGeneration":       FamilyAudioEncDec,
		"Qwen2AudioForConditionalGeneration":    FamilyMultimodalAudioLLM,
		"VoxtralForConditionalGeneration":       FamilyMultimodalAudioLLM,
		"Qwen3OmniMoeForConditionalGeneration":  FamilyMultimodalOmniLLM,
		"Qwen2_5OmniForConditionalGeneration":   FamilyMultimodalOmniLLM,
		"Qwen2_5_VLForConditionalGeneration":    FamilyMultimodalVisionLLM,
		"Qwen3VLMoeForConditionalGeneration":    FamilyMultimodalVisionLLM,
	}
	for arch, want := range cases {
		h, ok := r.Lookup(arch)
		if !ok {
			t.Errorf("arch %s missing from registry", arch)
			continue
		}
		if h.Family() != want {
			t.Errorf("arch %s: want family %s, got %s", arch, want, h.Family())
		}
	}
	if _, ok := r.Lookup("BogusForCausalLM"); ok {
		t.Fatal("did not expect bogus arch in registry")
	}
}

func TestBytesPerParam(t *testing.T) {
	cases := map[string]float64{
		"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0,
		"awq": 0.5, "gptq": 0.5, "compressed-tensors": 0.5,
	}
	for q, want := range cases {
		if got := BytesPerParam(q); got != want {
			t.Errorf("%s: want %v got %v", q, want, got)
		}
	}
}
