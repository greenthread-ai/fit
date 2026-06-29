package model

import (
	"errors"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// MoE handles sparse mixture-of-experts decoder LLMs (Mixtral, Qwen-MoE, DBRX, GPT-OSS, ...).
type MoE struct{}

func (m *MoE) Family() string { return FamilyMoELLM }

// ParseProfile builds a profile for the MoE family. Active params are
// computed as (non-expert + top-k expert + shared expert) so the throughput
// estimator can use them directly.
func (m *MoE) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	if meta == nil || meta.Config == nil {
		return nil, errors.New("moe: nil config")
	}
	cfg := meta.Config

	if cfg.NumHiddenLayers == 0 || cfg.HiddenSize == 0 || cfg.NumAttentionHeads == 0 {
		return nil, errors.New("moe: required config fields missing")
	}

	numKV := cfg.NumKeyValueHeads
	if numKV == 0 {
		numKV = cfg.NumAttentionHeads
	}
	headDim := cfg.HeadDim
	if headDim == 0 {
		headDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}

	// Normalize expert counts across vendor naming (num_local_experts /
	// num_experts / n_routed_experts). RoutedExperts() returns 0 only for a
	// dense model misrouted here; guard to keep router/active math sane.
	numExperts := cfg.RoutedExperts()
	if numExperts == 0 {
		numExperts = 1
	}
	topK := cfg.NumExpertsPerTok
	if topK == 0 {
		topK = 2
	}
	if topK > numExperts {
		topK = numExperts
	}
	moeIM := cfg.MoEIntermediateSize
	if moeIM == 0 {
		moeIM = cfg.IntermediateSize
	}

	// Shared expert(s): DeepSeek/GLM express n_shared_experts × moe_intermediate;
	// Qwen-MoE uses shared_expert_intermediate_size. Normalized to a single
	// total intermediate width.
	_, sharedIM := cfg.SharedExpertParams()

	denseLayers := cfg.FirstKDenseReplace
	moeLayers := cfg.NumHiddenLayers - denseLayers

	// Per-MoE-layer expert params: SwiGLU gate+up+down across all experts.
	expertParamsPerLayer := int64(numExperts) * 3 * int64(cfg.HiddenSize) * int64(moeIM)
	sharedExpertParamsPerLayer := int64(0)
	if sharedIM > 0 {
		sharedExpertParamsPerLayer = 3 * int64(cfg.HiddenSize) * int64(sharedIM)
	}
	routerParamsPerLayer := int64(cfg.HiddenSize) * int64(numExperts)

	// Attention block (shared with dense math).
	kvProj := int64(numKV) * int64(headDim)
	qProj := int64(cfg.NumAttentionHeads) * int64(headDim)
	attnPerLayer := int64(cfg.HiddenSize)*qProj + 2*int64(cfg.HiddenSize)*kvProj + qProj*int64(cfg.HiddenSize)

	// Dense (pre-MoE) layers carry a normal SwiGLU MLP at intermediate_size.
	denseMLPPerLayer := 3 * int64(cfg.HiddenSize) * int64(cfg.IntermediateSize)

	embeddings := 2 * int64(cfg.VocabSize) * int64(cfg.HiddenSize)

	totalAnalytical := embeddings +
		int64(denseLayers)*(attnPerLayer+denseMLPPerLayer) +
		int64(moeLayers)*(attnPerLayer+expertParamsPerLayer+sharedExpertParamsPerLayer+routerParamsPerLayer)

	totalParams := paramsFromIndex(meta)
	if totalParams == 0 {
		totalParams = totalAnalytical
	}

	// Active params per token: attention always active, top-k experts + shared expert.
	activePerLayer := attnPerLayer +
		int64(topK)*3*int64(cfg.HiddenSize)*int64(moeIM) +
		sharedExpertParamsPerLayer +
		routerParamsPerLayer
	activePerToken := embeddings +
		int64(denseLayers)*(attnPerLayer+denseMLPPerLayer) +
		int64(moeLayers)*activePerLayer

	native := ParseNativeQuant(cfg)
	intermediate := cfg.IntermediateSize
	if intermediate == 0 {
		intermediate = moeIM
	}

	prof := &api.ModelProfile{
		HFID:                           meta.HFID,
		CommitSHA:                      meta.CommitSHA,
		Architecture:                   firstArch(cfg),
		Family:                         FamilyMoELLM,
		ParamsTotal:                    totalParams,
		ParamsActivePerToken:           activePerToken,
		NumLayers:                      cfg.NumHiddenLayers,
		HiddenSize:                     cfg.HiddenSize,
		NumAttentionHeads:              cfg.NumAttentionHeads,
		NumKVHeads:                     numKV,
		HeadDim:                        headDim,
		IntermediateSize:               intermediate,
		VocabSize:                      cfg.VocabSize,
		MaxPositionEmbeddings:          cfg.MaxPositionEmbeddings,
		TorchDtype:                     NativeDtype(cfg),
		NativeQuantization:             native,
		AttentionType:                  AttnGQA,
		MoE: &api.MoEProfile{
			NumExperts:                   numExperts,
			NumExpertsPerTok:             topK,
			MoEIntermediateSize:          moeIM,
			SharedExpertIntermediateSize: sharedIM,
			FirstKDenseReplace:           denseLayers,
			ExpertParamsPerLayer:         expertParamsPerLayer,
		},
		SupportedQuantizationsInferred: SupportedQuantizations(FamilyMoELLM, native),
	}
	return prof, nil
}
