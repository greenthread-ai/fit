package model

import (
	"errors"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// MLAMoE handles DeepSeek-style models: Multi-head Latent Attention + MoE.
// Also covers Kimi K2 (reports DeepseekV3ForCausalLM) and GLM-5.2
// (GlmMoeDsaForCausalLM / glm_moe_dsa).
//
// Two things differ from regular MoE:
//   - KV cache geometry is per-layer (kv_lora_rank + qk_rope_head_dim) rather
//     than per-head GQA. The estimator reads MLAProfile to size it (SPEC §4.3).
//   - num_kv_heads does not control TP-shard divisibility for KV (the latent
//     KV is replicated across TP ranks). Profile sets attention_type=mla.
//
// DeepSeek V4 (deepseek_v4) drops kv_lora_rank/qk_nope_head_dim/v_head_dim and
// exposes only head_dim as the compressed latent dim, plus DeepSeek Sparse
// Attention (index_* fields). We map head_dim into KVLoraRank so the same KV
// formula applies and never error on the missing classic fields.
type MLAMoE struct{}

func (m *MLAMoE) Family() string { return FamilyMLAMoELLM }

func (m *MLAMoE) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	moe := &MoE{}
	prof, err := moe.ParseProfile(meta)
	if err != nil {
		return nil, err
	}
	cfg := meta.Config

	mla, err := buildMLAProfile(cfg)
	if err != nil {
		return nil, err
	}

	prof.Family = FamilyMLAMoELLM
	prof.AttentionType = AttnMLA
	prof.MLA = mla
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyMLAMoELLM, prof.NativeQuantization)
	return prof, nil
}

// buildMLAProfile derives the compressed-KV geometry from config, tolerating
// the V4/GLM-5.2 variants that omit kv_lora_rank.
func buildMLAProfile(cfg *hf.HFConfig) (*api.MLAProfile, error) {
	// Latent (compressed KV) rank: classic DeepSeek exposes kv_lora_rank
	// (512); V4 exposes head_dim (512) as the latent. Fall back to the
	// nope+v head dims if neither is present.
	latent := cfg.KVLoraRank
	if latent == 0 {
		latent = cfg.HeadDim
	}
	if latent == 0 {
		latent = cfg.QKNopeHeadDim + cfg.VHeadDim
	}

	rope := cfg.QKRopeHeadDim
	if rope == 0 {
		rope = 64 // DeepSeek/Kimi/GLM-5.2 all use a 64-dim rope channel.
	}

	if latent == 0 {
		return nil, errors.New("mla: cannot determine latent KV dim (kv_lora_rank/head_dim/v_head_dim all absent)")
	}

	return &api.MLAProfile{
		KVLoraRank:    latent,
		QKRopeHeadDim: rope,
		QKNopeHeadDim: cfg.QKNopeHeadDim,
		VHeadDim:      cfg.VHeadDim,
		IndexNHeads:   cfg.IndexNHeads,
		IndexHeadDim:  cfg.IndexHeadDim,
		IndexTopK:     cfg.IndexTopK,
	}, nil
}
