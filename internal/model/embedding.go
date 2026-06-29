package model

import (
	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// Embedding handles checkpoints served in pooling mode (Qwen3-Embedding,
// rerankers, sentence-transformers). These run a single prefill forward and
// emit a pooled hidden vector — there is no autoregressive decode loop, so:
//
//   - KV cache is transient and bounded by *input* length (handled in the
//     estimator via Profile.Pooling), not max_model_len × output.
//   - decode-throughput / TPOT SLOs do not apply.
//
// Most embedding repos report a generative architectures[0] (Qwen3-Embedding
// is "Qwen3ForCausalLM"), so this family is selected from the pooling signal
// (sentence-transformers repo markers) rather than the arch string.
type Embedding struct{}

func (e *Embedding) Family() string { return FamilyEmbeddingLLM }

func (e *Embedding) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	prof, err := baseLLMProfile(meta)
	if err != nil {
		return nil, err
	}
	prof.Family = FamilyEmbeddingLLM
	prof.Pooling = true
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyEmbeddingLLM, prof.NativeQuantization)
	return prof, nil
}
