package model

import (
	"errors"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// MLAMoE handles DeepSeek-style models: Multi-head Latent Attention + MoE.
//
// Two things are different from regular MoE:
//   - KV cache geometry is per-layer (kv_lora_rank + qk_rope_head_dim) rather
//     than per-head. The estimator handles that.
//   - num_kv_heads is reported but does not control TP-shard divisibility for
//     KV (KV is replicated). Profile sets attention_type=mla so the solver
//     handles it correctly.
type MLAMoE struct{}

func (m *MLAMoE) Family() string { return FamilyMLAMoELLM }

func (m *MLAMoE) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	moe := &MoE{}
	prof, err := moe.ParseProfile(meta)
	if err != nil {
		return nil, err
	}
	cfg := meta.Config
	if cfg.KVLoraRank == 0 || cfg.QKRopeHeadDim == 0 {
		return nil, errors.New("mla: kv_lora_rank or qk_rope_head_dim missing")
	}
	prof.Family = FamilyMLAMoELLM
	prof.AttentionType = AttnMLA
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyMLAMoELLM, prof.NativeQuantization)
	return prof, nil
}
