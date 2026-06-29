package model

import (
	"testing"

	"github.com/greenthread-ai/fit/internal/hf"
)

// deepseekV32Config is the canonical MLA + MoE + DSA reference (DeepSeek-V3.2).
func deepseekV32Config() *hf.HFConfig {
	return &hf.HFConfig{
		Architectures:         []string{"DeepseekV32ForCausalLM"},
		ModelType:             "deepseek_v32",
		HiddenSize:            7168,
		NumHiddenLayers:       61,
		NumAttentionHeads:     128,
		NumKeyValueHeads:      128,
		KVLoraRank:            512,
		QLoraRank:             1536,
		QKRopeHeadDim:         64,
		QKNopeHeadDim:         128,
		VHeadDim:              128,
		NRoutedExperts:        256,
		NumExpertsPerTok:      8,
		MoEIntermediateSize:   2048,
		NSharedExperts:        1,
		FirstKDenseReplace:    3,
		IndexNHeads:           64,
		IndexHeadDim:          128,
		IndexTopK:             2048,
		IntermediateSize:      18432,
		VocabSize:             129280,
		MaxPositionEmbeddings: 163840,
		TorchDtype:            "bfloat16",
	}
}

func TestMLA_DeepSeekV32_GeometryPlumbed(t *testing.T) {
	meta := &hf.ModelMetadata{HFID: "deepseek-ai/DeepSeek-V3.2-Exp", Config: deepseekV32Config()}
	prof, err := (&MLAMoE{}).ParseProfile(meta)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if prof.AttentionType != AttnMLA {
		t.Fatalf("want mla, got %s", prof.AttentionType)
	}
	if prof.MLA == nil {
		t.Fatal("MLA profile not populated")
	}
	if prof.MLA.KVLoraRank != 512 || prof.MLA.QKRopeHeadDim != 64 {
		t.Fatalf("wrong MLA geometry: %+v", prof.MLA)
	}
	if prof.MLA.IndexTopK != 2048 || prof.MLA.IndexHeadDim != 128 {
		t.Fatalf("DSA fields missing: %+v", prof.MLA)
	}
	if prof.MoE == nil || prof.MoE.NumExperts != 256 {
		t.Fatalf("expected 256 routed experts, got %+v", prof.MoE)
	}
}

// DeepSeek V4 drops kv_lora_rank — must NOT crash and must use head_dim latent.
func TestMLA_DeepSeekV4_NoKVLoraRank(t *testing.T) {
	cfg := &hf.HFConfig{
		Architectures:         []string{"DeepseekV4ForCausalLM"},
		ModelType:             "deepseek_v4",
		HiddenSize:            4096,
		NumHiddenLayers:       43,
		NumAttentionHeads:     64,
		NumKeyValueHeads:      1,
		QLoraRank:             1024,
		QKRopeHeadDim:         64,
		HeadDim:               512, // latent dim, no kv_lora_rank present
		NRoutedExperts:        256,
		NumExpertsPerTok:      6,
		MoEIntermediateSize:   2048,
		NSharedExperts:        1,
		IndexNHeads:           64,
		IndexHeadDim:          128,
		IndexTopK:             512,
		VocabSize:             129280,
		MaxPositionEmbeddings: 1048576,
		TorchDtype:            "bfloat16",
	}
	meta := &hf.ModelMetadata{HFID: "deepseek-ai/DeepSeek-V4-Flash", Config: cfg}
	prof, err := (&MLAMoE{}).ParseProfile(meta)
	if err != nil {
		t.Fatalf("V4 must parse without kv_lora_rank, got: %v", err)
	}
	if prof.MLA.KVLoraRank != 512 { // mapped from head_dim
		t.Fatalf("V4 latent should map from head_dim=512, got %d", prof.MLA.KVLoraRank)
	}
}

// GLM-5.2 sits in the MoE allowlist but is MLA+DSA — config shape must override.
func TestHandlerFor_GLM52_OverridesToMLA(t *testing.T) {
	cfg := &hf.HFConfig{
		Architectures:       []string{"GlmMoeDsaForCausalLM"},
		ModelType:           "glm_moe_dsa",
		HiddenSize:          6144,
		NumHiddenLayers:     78,
		NumAttentionHeads:   64,
		NumKeyValueHeads:    64,
		QKNopeHeadDim:       192,
		QKRopeHeadDim:       64,
		VHeadDim:            256,
		HeadDim:             192,
		NRoutedExperts:      256,
		NumExpertsPerTok:    8,
		MoEIntermediateSize: 2048,
		NSharedExperts:      1,
		FirstKDenseReplace:  3,
		VocabSize:           154880,
		TorchDtype:          "bfloat16",
	}
	meta := &hf.ModelMetadata{HFID: "zai-org/GLM-5.2", Config: cfg}
	h, how, ok := NewRegistry().HandlerFor(meta)
	if !ok || h.Family() != FamilyMLAMoELLM {
		t.Fatalf("GLM-5.2 should route to MLA-MoE, got %v (%s)", famOrNil(h), how)
	}
	if how != "config_shape" {
		t.Fatalf("expected config_shape override, got %s", how)
	}
}

// MiniMax-M1: hybrid lightning attention (attn_type_list 7 linear : 1 full).
func TestHandlerFor_MiniMaxM1_HybridLinear(t *testing.T) {
	attn := make([]int, 80)
	for i := range attn {
		if (i+1)%8 == 0 { // indices 7,15,...,79 are full attention
			attn[i] = 1
		}
	}
	cfg := &hf.HFConfig{
		Architectures:       []string{"MiniMaxM1ForCausalLM"},
		ModelType:           "minimax_m1",
		HiddenSize:          6144,
		NumHiddenLayers:     80,
		NumAttentionHeads:   64,
		NumKeyValueHeads:    8,
		HeadDim:             128,
		NumLocalExperts:     32,
		NumExpertsPerTok:    2,
		MoEIntermediateSize: 4096,
		AttnTypeList:        attn,
		VocabSize:           200000,
		TorchDtype:          "bfloat16",
	}
	meta := &hf.ModelMetadata{HFID: "MiniMaxAI/MiniMax-M1-80k", Config: cfg}
	h, how, ok := NewRegistry().HandlerFor(meta)
	if !ok || h.Family() != FamilyHybridLinearLLM {
		t.Fatalf("MiniMax-M1 should be hybrid_linear, got %v (%s)", famOrNil(h), how)
	}
	prof, err := h.ParseProfile(meta)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if prof.Hybrid == nil || prof.Hybrid.FullAttnLayers != 10 {
		t.Fatalf("expected 10 full-attn layers, got %+v", prof.Hybrid)
	}
	if prof.Hybrid.FixedStateLayers != 70 {
		t.Fatalf("expected 70 linear layers, got %d", prof.Hybrid.FixedStateLayers)
	}
}

// MiniMax-M2: all-full attention MoE in the Dense allowlist — must become MoE,
// NOT hybrid_linear and NOT dense.
func TestHandlerFor_MiniMaxM2_IsMoE(t *testing.T) {
	attn := make([]int, 62)
	for i := range attn {
		attn[i] = 1 // every layer full attention
	}
	cfg := &hf.HFConfig{
		Architectures:       []string{"MiniMaxM2ForCausalLM"},
		ModelType:           "minimax_m2",
		HiddenSize:          3072,
		NumHiddenLayers:     62,
		NumAttentionHeads:   48,
		NumKeyValueHeads:    8,
		HeadDim:             128,
		NumLocalExperts:     256,
		NumExpertsPerTok:    8,
		MoEIntermediateSize: 1536,
		AttnTypeList:        attn,
		VocabSize:           200000,
		TorchDtype:          "bfloat16",
	}
	meta := &hf.ModelMetadata{HFID: "MiniMaxAI/MiniMax-M2", Config: cfg}
	h, _, ok := NewRegistry().HandlerFor(meta)
	if !ok || h.Family() != FamilyMoELLM {
		t.Fatalf("MiniMax-M2 should be moe_llm, got %v", famOrNil(h))
	}
}

// Qwen3-Embedding reports Qwen3ForCausalLM but is served pooling.
func TestHandlerFor_Qwen3Embedding_Pooling(t *testing.T) {
	cfg := &hf.HFConfig{
		Architectures:     []string{"Qwen3ForCausalLM"},
		ModelType:         "qwen3",
		HiddenSize:        4096,
		NumHiddenLayers:   36,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  8,
		HeadDim:           128,
		IntermediateSize:  12288,
		VocabSize:         151665,
		TorchDtype:        "bfloat16",
	}
	meta := &hf.ModelMetadata{HFID: "Qwen/Qwen3-Embedding-8B", Config: cfg, IsPooling: true}
	h, how, ok := NewRegistry().HandlerFor(meta)
	if !ok || h.Family() != FamilyEmbeddingLLM {
		t.Fatalf("expected embedding family, got %v (%s)", famOrNil(h), how)
	}
	prof, err := h.ParseProfile(meta)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if !prof.Pooling {
		t.Fatal("embedding profile should set Pooling=true")
	}
}

// Kimi K2 reports DeepseekV3ForCausalLM — should route to MLA-MoE via allowlist.
func TestHandlerFor_KimiK2_MLA(t *testing.T) {
	cfg := &hf.HFConfig{
		Architectures:       []string{"DeepseekV3ForCausalLM"},
		ModelType:           "kimi_k2",
		HiddenSize:          7168,
		NumHiddenLayers:     61,
		NumAttentionHeads:   64,
		NumKeyValueHeads:    64,
		KVLoraRank:          512,
		QKRopeHeadDim:       64,
		QKNopeHeadDim:       128,
		VHeadDim:            128,
		NRoutedExperts:      384,
		NumExpertsPerTok:    8,
		MoEIntermediateSize: 2048,
		NSharedExperts:      1,
		FirstKDenseReplace:  1,
		VocabSize:           163840,
		TorchDtype:          "bfloat16",
	}
	meta := &hf.ModelMetadata{HFID: "moonshotai/Kimi-K2-Thinking", Config: cfg}
	h, _, ok := NewRegistry().HandlerFor(meta)
	if !ok || h.Family() != FamilyMLAMoELLM {
		t.Fatalf("Kimi K2 should be mla_moe_llm, got %v", famOrNil(h))
	}
}

// MiniMax-M3 (sparse vision-language MoE) routes to the vision handler with a
// MoE text backbone, and the tower is sized.
func TestHandlerFor_MiniMaxM3_VisionMoE(t *testing.T) {
	visionCfg := `{"hidden_size":1664,"num_hidden_layers":24,"num_attention_heads":16,"intermediate_size":6656,"image_size":448,"patch_size":14}`
	cfg := &hf.HFConfig{
		Architectures:       []string{"MiniMaxM3SparseForConditionalGeneration"},
		ModelType:           "minimax_m3_vl",
		HiddenSize:          6144,
		NumHiddenLayers:     60,
		NumAttentionHeads:   64,
		NumKeyValueHeads:    4,
		HeadDim:             128,
		NumLocalExperts:     128,
		NumExpertsPerTok:    4,
		MoEIntermediateSize: 2048,
		VocabSize:           200000,
		TorchDtype:          "bfloat16",
		VisionConfig:        []byte(visionCfg),
	}
	meta := &hf.ModelMetadata{HFID: "MiniMaxAI/MiniMax-M3", Config: cfg}
	h, how, ok := NewRegistry().HandlerFor(meta)
	if !ok || h.Family() != FamilyMultimodalVisionLLM {
		t.Fatalf("MiniMax-M3 should route to vision, got %v (%s)", famOrNil(h), how)
	}
	prof, err := h.ParseProfile(meta)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if prof.MoE == nil || prof.MoE.NumExperts != 128 {
		t.Fatalf("expected MoE text backbone (128 experts), got %+v", prof.MoE)
	}
	if prof.Multimodal == nil || prof.Multimodal.Vision == nil {
		t.Fatal("expected vision tower to be sized")
	}
}

// A multimodal model whose decoder lives under text_config and uses gated
// DeltaNet (linear) must size KV from the full-attention layers only.
func TestParseTextBackbone_NestedHybridLinear(t *testing.T) {
	text := `{"hidden_size":4096,"num_hidden_layers":32,"num_attention_heads":16,
		"num_key_value_heads":4,"head_dim":256,"intermediate_size":12288,
		"vocab_size":248320,"torch_dtype":"bfloat16","full_attention_interval":4,
		"linear_num_key_heads":16,"linear_num_value_heads":32,
		"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4}`
	cfg := &hf.HFConfig{
		Architectures: []string{"Qwen3_5ForConditionalGeneration"},
		ModelType:     "qwen3_5",
		TextConfig:    []byte(text),
		VisionConfig:  []byte(`{"hidden_size":1280,"num_hidden_layers":32,"patch_size":14,"image_size":448}`),
	}
	meta := &hf.ModelMetadata{HFID: "Qwen/Qwen3.5-9B", Config: cfg}
	prof, err := parseTextBackbone(meta)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if prof.AttentionType != AttnLinear {
		t.Fatalf("nested hybrid backbone should be linear, got %s", prof.AttentionType)
	}
	// 32 layers, full_attention_interval=4 → 8 full-attention layers.
	if prof.Hybrid == nil || prof.Hybrid.FullAttnLayers != 8 {
		t.Fatalf("expected 8 full-attn layers, got %+v", prof.Hybrid)
	}
}

func famOrNil(h FamilyHandler) string {
	if h == nil {
		return "<nil>"
	}
	return h.Family()
}
