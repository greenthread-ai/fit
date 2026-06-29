// Package model contains per-family handlers that turn raw HF metadata into
// a typed api.ModelProfile. The Registry routes architecture strings to the
// right handler.
//
// The architecture allowlists in vllm_archs.go are generated from vLLM's
// model_executor/models/registry.py — refresh with:
//
//	go generate ./internal/model/...
package model

//go:generate go run ../../cmd/gen-vllm-archs

import (
	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// Family enumerates the architecture families recognized by the planner.
const (
	FamilyDenseLLM            = "dense_llm"
	FamilyMoELLM              = "moe_llm"
	FamilyMLAMoELLM           = "mla_moe_llm"
	FamilyHybridSSMLLM        = "hybrid_ssm_llm"
	FamilyHybridLinearLLM     = "hybrid_linear_llm"
	FamilyEmbeddingLLM        = "embedding_llm"
	FamilyMultimodalVisionLLM = "multimodal_vision_llm"
	FamilyMultimodalAudioLLM  = "multimodal_audio_llm"
	FamilyMultimodalOmniLLM   = "multimodal_omni_llm"
	FamilyAudioEncDec         = "audio_encoder_decoder"
)

// AttentionType strings used in the response.
const (
	AttnMHA    = "mha"
	AttnGQA    = "gqa"
	AttnMQA    = "mqa"
	AttnMLA    = "mla"
	AttnLinear = "linear" // hybrid linear/lightning attention (fixed-state layers)
)

// FamilyHandler builds a profile for a given architecture family from raw
// HF metadata. Memory and throughput math live in the estimator package and
// consume the resulting api.ModelProfile, so the handler is purely about
// shaping config into a profile.
type FamilyHandler interface {
	Family() string
	ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error)
}

// Registry maps HF architecture strings to family handlers.
type Registry struct {
	byArch map[string]FamilyHandler
}

// NewRegistry returns the default registry populated with all built-in
// family handlers and the architecture lists generated from vLLM's
// upstream registry.
func NewRegistry() *Registry {
	r := &Registry{byArch: make(map[string]FamilyHandler)}
	r.register(&Dense{}, ArchDense...)
	r.register(&MoE{}, ArchMoE...)
	r.register(&MLAMoE{}, ArchMLAMoE...)
	r.register(&HybridSSM{}, ArchHybridSSM...)
	r.register(&MultimodalVision{}, ArchMultimodalVision...)
	r.register(&MultimodalAudio{}, ArchMultimodalAudio...)
	r.register(&MultimodalOmni{}, ArchMultimodalOmni...)
	r.register(&AudioEncDec{}, ArchAudioEncDec...)

	// Manual overrides: any arch where the name-based heuristic in the
	// generator misclassifies, or that postdates the last snapshot. Keep this
	// list small and well-commented. Config-shape routing (detect.go) handles
	// most cases; these are for arches the shape classifier can't reach
	// (e.g. multimodal, which the text overrides deliberately skip).
	//
	//   MiniMax-M3 (minimax_m3_vl) is a sparse vision-language MoE. Route it to
	//   the vision handler so the tower is sized; the MoE text backbone and its
	//   (sparse-read, still growing) KV come from parseTextBackbone.
	r.byArch["MiniMaxM3SparseForConditionalGeneration"] = &MultimodalVision{}
	r.byArch["MiniMaxM3ForConditionalGeneration"] = &MultimodalVision{}
	return r
}

func (r *Registry) register(h FamilyHandler, archs ...string) {
	for _, a := range archs {
		r.byArch[a] = h
	}
}

// Lookup resolves an HF architecture string to a handler.
func (r *Registry) Lookup(arch string) (FamilyHandler, bool) {
	h, ok := r.byArch[arch]
	return h, ok
}
