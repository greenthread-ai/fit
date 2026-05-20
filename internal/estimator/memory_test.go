package estimator

import (
	"testing"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/model"
)

func llama70BProfile() *api.ModelProfile {
	return &api.ModelProfile{
		HFID:                 "meta-llama/Llama-3.3-70B-Instruct",
		Family:               model.FamilyDenseLLM,
		ParamsTotal:          70_000_000_000,
		ParamsActivePerToken: 70_000_000_000,
		NumLayers:            80,
		HiddenSize:           8192,
		NumAttentionHeads:    64,
		NumKVHeads:           8,
		HeadDim:              128,
		VocabSize:            128256,
		TorchDtype:           "bfloat16",
		AttentionType:        model.AttnGQA,
		MaxPositionEmbeddings: 131072,
	}
}

func TestEstimateMemory_LlamaBF16TP1(t *testing.T) {
	c := Default()
	br := c.EstimateMemory(MemoryInputs{
		Profile: llama70BProfile(),
		Engine: api.EngineConfig{
			Quantization:        "bf16",
			KVCacheDtype:        "auto",
			MaxModelLen:         8192,
			MaxNumSeqs:          32,
			MaxNumBatchedTokens: 2048,
			GPUMemoryUtilization: 0.92,
		},
		Topo: Topology{TP: 1, PP: 1, EP: 1, DP: 1},
	})
	// Llama-3.3-70B in bf16 weighs ~140 GB. With TP=1, weights ~140 GB.
	if br.Weights < 130 || br.Weights > 145 {
		t.Errorf("weights bf16 TP=1: expected ~140GB got %.1f", br.Weights)
	}
}

func TestEstimateMemory_LlamaFP8TP2(t *testing.T) {
	c := Default()
	br := c.EstimateMemory(MemoryInputs{
		Profile: llama70BProfile(),
		Engine: api.EngineConfig{
			Quantization:        "fp8",
			KVCacheDtype:        "fp8",
			MaxModelLen:         8192,
			MaxNumSeqs:          32,
			MaxNumBatchedTokens: 2048,
			GPUMemoryUtilization: 0.92,
		},
		Topo: Topology{TP: 2, PP: 1, EP: 1, DP: 1},
	})
	// FP8 weights: ~70 GB total / TP=2 ≈ 35 GB per GPU.
	if br.Weights < 30 || br.Weights > 42 {
		t.Errorf("weights fp8 TP=2: expected ~35GB got %.1f", br.Weights)
	}
	if br.KVCacheReserved <= 0 {
		t.Error("expected positive KV reservation")
	}
}

func TestKVPerToken_GQAvsMHA(t *testing.T) {
	gqa := llama70BProfile()
	mha := llama70BProfile()
	mha.NumKVHeads = mha.NumAttentionHeads
	mha.AttentionType = model.AttnMHA
	if KVPerTokenBytes(mha, "auto") <= KVPerTokenBytes(gqa, "auto") {
		t.Fatalf("MHA KV/tok should exceed GQA KV/tok")
	}
}

func TestKVDtypeFP8HalvesKV(t *testing.T) {
	p := llama70BProfile()
	auto := KVPerTokenBytes(p, "auto")
	fp8 := KVPerTokenBytes(p, "fp8")
	if auto/fp8 < 1.9 || auto/fp8 > 2.1 {
		t.Fatalf("expected fp8 to halve kv (ratio ~2.0), got %.2f", auto/fp8)
	}
}

func TestEstimateMemory_SlidingWindowCapsKV(t *testing.T) {
	c := Default()
	p := llama70BProfile()
	sw := 4096
	p.SlidingWindow = &sw
	br := c.EstimateMemory(MemoryInputs{
		Profile: p,
		Engine: api.EngineConfig{
			Quantization: "bf16", KVCacheDtype: "auto",
			MaxModelLen: 16384, MaxNumSeqs: 16, MaxNumBatchedTokens: 2048,
			GPUMemoryUtilization: 0.9,
		},
		Topo: Topology{TP: 1, PP: 1, EP: 1, DP: 1},
	})
	noSW := llama70BProfile()
	brNoSW := c.EstimateMemory(MemoryInputs{
		Profile: noSW,
		Engine: api.EngineConfig{
			Quantization: "bf16", KVCacheDtype: "auto",
			MaxModelLen: 16384, MaxNumSeqs: 16, MaxNumBatchedTokens: 2048,
			GPUMemoryUtilization: 0.9,
		},
		Topo: Topology{TP: 1, PP: 1, EP: 1, DP: 1},
	})
	if br.KVCacheReserved >= brNoSW.KVCacheReserved {
		t.Fatalf("sliding window should cap KV; got %.1f vs %.1f", br.KVCacheReserved, brNoSW.KVCacheReserved)
	}
}
