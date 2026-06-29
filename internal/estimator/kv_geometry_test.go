package estimator

import (
	"testing"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/model"
)

// MLA KV must follow SPEC §4.3: num_layers × (kv_lora_rank + qk_rope_head_dim)
// × dtype, plus a small FP8 indexer term — NOT the old head_dim+64 hack.
func TestKVPerToken_MLA_UsesLatentGeometry(t *testing.T) {
	p := &api.ModelProfile{
		NumLayers:     61,
		HeadDim:       56, // hidden/heads; the hack would have used this
		TorchDtype:    "bfloat16",
		AttentionType: model.AttnMLA,
		MLA: &api.MLAProfile{
			KVLoraRank:    512,
			QKRopeHeadDim: 64,
			IndexHeadDim:  128,
			IndexTopK:     2048,
		},
	}
	got := KVPerTokenBytes(p, "auto")
	// latent: 61 × (512+64) × 2 = 70272 ; indexer: 61 × 128 × 1 = 7808
	want := float64(61*(512+64)*2 + 61*128)
	if got != want {
		t.Fatalf("MLA kv/token = %.0f, want %.0f", got, want)
	}

	// Sanity: the old hack (head_dim+64) would be ~6× smaller.
	hack := float64(61 * (56 + 64) * 2)
	if got <= hack {
		t.Fatalf("expected corrected MLA KV (%.0f) to exceed the old hack (%.0f)", got, hack)
	}
}

// Hybrid linear attention: only full-attention layers contribute growing KV.
func TestKVPerToken_HybridLinear_OnlyFullLayers(t *testing.T) {
	p := &api.ModelProfile{
		NumLayers:     80,
		NumKVHeads:    8,
		HeadDim:       128,
		TorchDtype:    "bfloat16",
		AttentionType: model.AttnLinear,
		Hybrid: &api.HybridProfile{
			Kind:           "linear",
			FullAttnLayers: 10,
		},
	}
	got := KVPerTokenBytes(p, "auto")
	want := float64(2 * 10 * 8 * 128 * 2) // 10 full layers, not 80
	if got != want {
		t.Fatalf("hybrid kv/token = %.0f, want %.0f", got, want)
	}

	// A dense 80-layer GQA model would be 8× larger — the bug we fixed.
	dense := float64(2 * 80 * 8 * 128 * 2)
	if dense/got != 8 {
		t.Fatalf("expected 8× reduction vs dense, got %.1f×", dense/got)
	}
}

// Pooling models reserve KV for input length only, with no decode growth.
func TestKVCache_Pooling_PrefillOnly(t *testing.T) {
	c := Default()
	p := &api.ModelProfile{
		Family:        model.FamilyEmbeddingLLM,
		NumLayers:     36,
		NumKVHeads:    8,
		HeadDim:       128,
		HiddenSize:    4096,
		TorchDtype:    "bfloat16",
		AttentionType: model.AttnGQA,
		Pooling:       true,
	}
	in := MemoryInputs{
		Profile:  p,
		Engine:   api.EngineConfig{KVCacheDtype: "auto", MaxModelLen: 32768, MaxNumSeqs: 16},
		Topo:     Topology{TP: 1, PP: 1},
		Workload: api.Workload{AvgInputTokens: 512},
	}
	kv := c.kvCacheBytes(in)
	// Should be sized to 512 input tokens, not the 32768 max_model_len.
	perTok := KVPerTokenBytes(p, "auto")
	want := perTok * 512 * 16
	if kv != want {
		t.Fatalf("pooling kv = %.0f, want %.0f (input-bounded)", kv, want)
	}
}
