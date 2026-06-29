package model

import (
	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// baseLLMProfile builds the dense-or-MoE base profile a hybrid model is built
// on top of. Hybrid models (MiniMax, Qwen3-Next/3.5, Jamba) may be either
// dense or sparse; the hybrid handler overlays attention geometry afterwards.
func baseLLMProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	if meta.Config.IsMoE() {
		return (&MoE{}).ParseProfile(meta)
	}
	return (&Dense{}).ParseProfile(meta)
}

// buildHybridProfile computes the full-attention vs fixed-state layer split and
// the per-request fixed-state size for a hybrid model. kind is "linear" or
// "ssm". dtypeBytes is the activation/state element size.
func buildHybridProfile(cfg *hf.HFConfig, kind string, dtypeBytes float64) *api.HybridProfile {
	full := min(max(cfg.FullAttentionLayers(), 0), cfg.NumHiddenLayers)
	fixed := cfg.NumHiddenLayers - full

	var stateBytes int64
	switch kind {
	case "ssm":
		stateBytes = ssmStateBytesPerLayer(cfg, dtypeBytes)
	default:
		stateBytes = linearStateBytesPerLayer(cfg, dtypeBytes)
	}

	return &api.HybridProfile{
		Kind:               kind,
		FullAttnLayers:     full,
		FixedStateLayers:   fixed,
		StateBytesPerLayer: stateBytes,
	}
}

// linearStateBytesPerLayer sizes the fixed recurrent state of one linear /
// lightning-attention layer, per request and independent of context length.
//
//   - Gated DeltaNet (Qwen3-Next/3.5): a value_heads × (key_dim × value_dim)
//     recurrent matrix plus a short causal conv buffer.
//   - Lightning attention (MiniMax): a per-head head_dim × head_dim KV state.
func linearStateBytesPerLayer(cfg *hf.HFConfig, dtypeBytes float64) int64 {
	if cfg.LinearKeyHeadDim > 0 {
		vHeads := cfg.LinearNumValueHeads
		if vHeads == 0 {
			vHeads = cfg.NumAttentionHeads
		}
		vDim := cfg.LinearValueHeadDim
		if vDim == 0 {
			vDim = cfg.LinearKeyHeadDim
		}
		state := int64(vHeads) * int64(cfg.LinearKeyHeadDim) * int64(vDim)
		conv := int64(0)
		if cfg.LinearConvKernelDim > 0 {
			kHeads := cfg.LinearNumKeyHeads
			if kHeads == 0 {
				kHeads = cfg.NumAttentionHeads
			}
			conv = int64(kHeads) * int64(cfg.LinearKeyHeadDim) * int64(cfg.LinearConvKernelDim)
		}
		return int64(float64(state+conv) * dtypeBytes)
	}
	// Lightning attention: KV state is head_dim × head_dim per attention head.
	headDim := cfg.HeadDim
	if headDim == 0 && cfg.NumAttentionHeads > 0 {
		headDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	return int64(float64(cfg.NumAttentionHeads) * float64(headDim) * float64(headDim) * dtypeBytes)
}

// ssmStateBytesPerLayer sizes the fixed conv+SSM state of one Mamba/SSM layer
// per request (SPEC §4.3). d_inner ≈ expand × hidden; the state is
// d_inner × d_state and the conv buffer is d_inner × d_conv.
func ssmStateBytesPerLayer(cfg *hf.HFConfig, dtypeBytes float64) int64 {
	expand := cfg.MambaExpand
	if expand == 0 {
		expand = 2
	}
	dInner := expand * cfg.HiddenSize
	dState := cfg.MambaDState
	if dState == 0 {
		dState = cfg.SSMStateSize
	}
	if dState == 0 {
		dState = 128
	}
	dConv := cfg.MambaDConv
	if dConv == 0 {
		dConv = 4
	}
	state := int64(dInner) * int64(dState)
	conv := int64(dInner) * int64(dConv)
	return int64(float64(state+conv) * dtypeBytes)
}
