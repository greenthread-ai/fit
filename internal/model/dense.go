package model

import (
	"errors"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// Dense handles vanilla GQA/MHA decoder-only LLMs.
type Dense struct{}

func (d *Dense) Family() string { return FamilyDenseLLM }

// ParseProfile turns an HF config into an api.ModelProfile for the dense family.
//
// Param accounting prefers safetensors total_size when available (it's the
// authoritative byte count) and otherwise falls back to an analytical sum
// of layer terms.
func (d *Dense) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	if meta == nil || meta.Config == nil {
		return nil, errors.New("dense: nil config")
	}
	cfg := meta.Config

	if cfg.NumHiddenLayers == 0 || cfg.HiddenSize == 0 || cfg.NumAttentionHeads == 0 {
		return nil, errors.New("dense: required config fields missing")
	}

	numKV := cfg.NumKeyValueHeads
	if numKV == 0 {
		numKV = cfg.NumAttentionHeads
	}
	headDim := cfg.HeadDim
	if headDim == 0 {
		headDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	intermediate := cfg.IntermediateSize
	if intermediate == 0 {
		intermediate = 4 * cfg.HiddenSize
	}
	maxPos := cfg.MaxPositionEmbeddings
	if maxPos == 0 {
		maxPos = 4096
	}

	params := paramsFromIndex(meta)
	if params == 0 {
		params = analyticalDenseParams(cfg, intermediate, numKV, headDim)
	}

	attnType := AttnGQA
	if numKV == 1 {
		attnType = AttnMQA
	} else if numKV == cfg.NumAttentionHeads {
		attnType = AttnMHA
	}

	native := ParseNativeQuant(cfg)
	prof := &api.ModelProfile{
		HFID:                           meta.HFID,
		CommitSHA:                      meta.CommitSHA,
		Architecture:                   firstArch(cfg),
		Family:                         FamilyDenseLLM,
		ParamsTotal:                    params,
		ParamsActivePerToken:           params,
		NumLayers:                      cfg.NumHiddenLayers,
		HiddenSize:                     cfg.HiddenSize,
		NumAttentionHeads:              cfg.NumAttentionHeads,
		NumKVHeads:                     numKV,
		HeadDim:                        headDim,
		IntermediateSize:               intermediate,
		VocabSize:                      cfg.VocabSize,
		MaxPositionEmbeddings:          maxPos,
		TorchDtype:                     NativeDtype(cfg),
		NativeQuantization:             native,
		AttentionType:                  attnType,
		SlidingWindow:                  cfg.SlidingWindow,
		SupportedQuantizationsInferred: SupportedQuantizations(FamilyDenseLLM, native),
	}
	return prof, nil
}

// paramsFromIndex derives total parameter count from safetensors byte count
// and the model's native dtype. Returns 0 if data isn't available.
func paramsFromIndex(meta *hf.ModelMetadata) int64 {
	if meta == nil || meta.WeightsBytesTotal == 0 {
		return 0
	}
	bpp := BytesPerParam(NativeDtype(meta.Config))
	if bpp == 0 {
		bpp = 2.0
	}
	return int64(float64(meta.WeightsBytesTotal) / bpp)
}

func analyticalDenseParams(cfg *hf.HFConfig, intermediate, numKV, headDim int) int64 {
	h := int64(cfg.HiddenSize)
	l := int64(cfg.NumHiddenLayers)
	kvProj := int64(numKV) * int64(headDim)
	qProj := int64(cfg.NumAttentionHeads) * int64(headDim)
	im := int64(intermediate)
	v := int64(cfg.VocabSize)

	perLayer := h*qProj + 2*h*kvProj + qProj*h + // attention QKV + out
		3*h*im + // SwiGLU MLP (gate, up, down)
		2*h // two layernorms
	return perLayer*l + 2*v*h // embeddings + lm_head (assume untied for upper bound)
}

func firstArch(cfg *hf.HFConfig) string {
	if cfg == nil || len(cfg.Architectures) == 0 {
		return ""
	}
	return cfg.Architectures[0]
}
