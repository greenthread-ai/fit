package estimator

import (
	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/model"
)

// gibByte is 1 GiB in bytes; we keep memory math in bytes internally and
// convert at the boundary so float drift doesn't accumulate.
const gibByte = 1024 * 1024 * 1024

// MemoryInputs bundles everything the memory estimator needs about a single
// configuration under evaluation. All fields are required.
type MemoryInputs struct {
	Profile     *api.ModelProfile
	Engine      api.EngineConfig
	Topo        Topology
	Workload    api.Workload
	Constraints api.Constraints
}

// Estimate returns a per-GPU memory breakdown in GB for the given config.
func (c *Constants) EstimateMemory(in MemoryInputs) api.MemoryBreakdown {
	weights := c.weightsBytes(in)
	visionWeights := c.visionWeightsBytes(in)
	audioWeights := c.audioWeightsBytes(in)
	kv := c.kvCacheBytes(in)
	acts := c.activationsBytes(in)
	overhead := c.frameworkOverheadBytes(in)

	used := weights + visionWeights + audioWeights + kv + acts + overhead

	br := api.MemoryBreakdown{
		Weights:           bytesToGB(weights),
		KVCacheReserved:   bytesToGB(kv),
		ActivationsPeak:   bytesToGB(acts),
		FrameworkOverhead: bytesToGB(overhead),
		TotalUsed:         bytesToGB(used),
	}
	if visionWeights > 0 {
		br.VisionWeights = bytesToGB(visionWeights)
	}
	if audioWeights > 0 {
		br.AudioWeights = bytesToGB(audioWeights)
	}
	return br
}

// weightsBytes splits between quantized linear params (the bulk) and a
// small unquantized embedding/lm_head term, then divides by TP * PP.
//
// For MoE with EP, expert params are divided by EP separately from the
// non-expert (attention + embeddings + router + shared expert) params.
func (c *Constants) weightsBytes(in MemoryInputs) float64 {
	p := in.Profile
	q := in.Engine.Quantization
	bpp := model.BytesPerParam(q)
	nativeBPP := model.BytesPerParam(p.TorchDtype)
	tp := float64(in.Topo.TP)
	pp := float64(in.Topo.PP)

	// Non-quantized portion: embeddings + lm_head + (small) layernorms.
	embeddingParams := int64(p.VocabSize) * int64(p.HiddenSize) * 2
	unquantizedBytes := float64(embeddingParams) * nativeBPP

	// Quantized linear params: total - embeddings, with a small correction
	// for sub-byte schemes (scales/zero-points overhead).
	linearParams := float64(p.ParamsTotal - embeddingParams)
	if linearParams < 0 {
		linearParams = float64(p.ParamsTotal)
	}
	quantBytes := linearParams * bpp
	if model.IsFourBit(q) {
		quantBytes *= 1.10 // ~10% scales/zero-points overhead per §4.2
	} else if bpp == 1.0 && q != "" {
		quantBytes *= 1.05
	}

	totalWeights := unquantizedBytes + quantBytes

	// MoE expert sharding: experts ride EP, the rest rides TP.
	if p.MoE != nil && in.Topo.EP > 1 {
		expertBytesPerLayer := float64(p.MoE.ExpertParamsPerLayer) * bpp
		moeLayers := float64(p.NumLayers - p.MoE.FirstKDenseReplace)
		expertBytes := expertBytesPerLayer * moeLayers
		nonExpert := totalWeights - expertBytes
		if nonExpert < 0 {
			nonExpert = totalWeights * 0.5 // safety
		}
		tpw := float64(in.Topo.TPWithinExpert)
		if tpw == 0 {
			tpw = 1
		}
		return nonExpert/(tp*pp) + expertBytes/(float64(in.Topo.EP)*tpw*pp)
	}

	return totalWeights / (tp * pp)
}

// visionWeightsBytes returns per-GPU bytes for the vision tower. Towers are
// not TP-sharded by default in vLLM, so they replicate across ranks.
func (c *Constants) visionWeightsBytes(in MemoryInputs) float64 {
	if in.Profile.Multimodal == nil || in.Profile.Multimodal.Vision == nil {
		return 0
	}
	bpp := model.BytesPerParam(in.Profile.TorchDtype)
	return float64(in.Profile.Multimodal.Vision.Params) * bpp
}

func (c *Constants) audioWeightsBytes(in MemoryInputs) float64 {
	if in.Profile.Multimodal == nil || in.Profile.Multimodal.Audio == nil {
		return 0
	}
	bpp := model.BytesPerParam(in.Profile.TorchDtype)
	return float64(in.Profile.Multimodal.Audio.Params) * bpp
}

// KVPerTokenBytes is the per-token (growing) KV cache size, independent of TP.
// Exposed for tests.
//
// For hybrid linear/SSM models only the full-attention layers grow with
// sequence length; the fixed recurrent state is a per-request term added in
// kvCacheBytes, not here.
func KVPerTokenBytes(p *api.ModelProfile, kvDtype string) float64 {
	dtypeBytes := kvDtypeBytes(kvDtype, p.TorchDtype)
	switch p.AttentionType {
	case model.AttnMLA:
		// MLA: one compressed latent per layer, NOT per head (SPEC §4.3):
		//   num_layers × (kv_lora_rank + qk_rope_head_dim) × kv_dtype_bytes
		// DeepSeek-V3: (512 + 64). Fully replicated across TP ranks.
		latent := float64(p.HeadDim + 64) // fallback if MLA geometry missing
		if p.MLA != nil {
			latent = float64(p.MLA.KVLoraRank + p.MLA.QKRopeHeadDim)
		}
		kv := float64(p.NumLayers) * latent * dtypeBytes
		// DSA lightning-indexer cache: the indexer caches a single key per
		// token (MQA-style, index_head_dim wide) in FP8 (1 byte) regardless of
		// kv_dtype. The index_n_heads are query heads — not cached. This is a
		// modest add-on to the compressed MLA latent.
		if p.MLA != nil && p.MLA.IndexHeadDim > 0 && p.MLA.IndexTopK > 0 {
			kv += float64(p.NumLayers) * float64(p.MLA.IndexHeadDim) * 1.0
		}
		return kv
	case model.AttnLinear:
		// Hybrid linear attention: only the full-attention layers hold a
		// growing KV cache; linear layers contribute fixed state (per request).
		fullLayers := p.NumLayers
		if p.Hybrid != nil && p.Hybrid.FullAttnLayers > 0 {
			fullLayers = p.Hybrid.FullAttnLayers
		}
		return 2 * float64(fullLayers) * float64(p.NumKVHeads) * float64(p.HeadDim) * dtypeBytes
	default:
		return 2 * float64(p.NumLayers) * float64(p.NumKVHeads) * float64(p.HeadDim) * dtypeBytes
	}
}

// kvCacheBytes returns the per-GPU worst-case KV reservation in bytes.
//
// Reservation = kv_per_token_per_gpu * effective_seq_len * max_num_seqs,
// where effective_seq_len is capped by sliding window when present.
func (c *Constants) kvCacheBytes(in MemoryInputs) float64 {
	p := in.Profile
	kvPerTok := KVPerTokenBytes(p, in.Engine.KVCacheDtype)

	tp := float64(in.Topo.TP)
	if p.AttentionType != model.AttnMLA && tp > 0 && p.NumKVHeads > 0 {
		if int(tp) <= p.NumKVHeads {
			kvPerTok /= tp
		} else if in.Constraints.AllowKVHeadReplication {
			// Replicate KV across the (TP / num_kv_heads) extra ranks. Per-rank cost matches
			// the num_kv_heads-sharded case.
			kvPerTok /= float64(p.NumKVHeads)
		}
	}

	effLen := in.Engine.MaxModelLen
	if p.SlidingWindow != nil && *p.SlidingWindow > 0 && *p.SlidingWindow < effLen {
		effLen = *p.SlidingWindow
	}
	// Pooling/embedding models run prefill only: no decode-phase KV growth.
	// The transient prefill KV is bounded by input length, not max_model_len.
	if p.Pooling {
		inTok := in.Workload.AvgInputTokens
		if inTok == 0 || inTok > effLen {
			inTok = effLen
		}
		return kvPerTok * float64(inTok) * float64(in.Engine.MaxNumSeqs)
	}

	tot := kvPerTok * float64(effLen) * float64(in.Engine.MaxNumSeqs)

	// Hybrid linear/SSM models: each fixed-state layer holds a constant
	// recurrent+conv state per concurrent request, independent of context
	// length (SPEC §4.3). Add it to the KV budget.
	if p.Hybrid != nil && p.Hybrid.FixedStateLayers > 0 {
		tot += float64(p.Hybrid.StateBytesPerLayer) * float64(p.Hybrid.FixedStateLayers) * float64(in.Engine.MaxNumSeqs)
	}

	// Multimodal token budget: image/audio tokens consume KV like text.
	if in.Workload.Multimodal != nil && p.Multimodal != nil {
		mm := in.Workload.Multimodal
		// Vision: max_images * tokens_per_image * max_concurrent.
		if p.Multimodal.Vision != nil {
			tpi := mm.AvgImageTokensPerImage
			if tpi == 0 {
				tpi = p.Multimodal.Vision.DefaultTokensPerImage
			}
			extra := float64(mm.MaxImagesPerRequest) * float64(tpi)
			tot += kvPerTok * extra * float64(in.Engine.MaxNumSeqs)
		}
		// Audio: tokens_per_second * max_audio_seconds * max_concurrent.
		if p.Multimodal.Audio != nil && mm.MaxAudioSecondsPerRequest > 0 {
			tps := p.Multimodal.Audio.TokensPerSecond
			if tps == 0 {
				tps = 50
			}
			extra := mm.MaxAudioSecondsPerRequest * float64(tps)
			tot += kvPerTok * extra * float64(in.Engine.MaxNumSeqs)
		}
	}

	return tot
}

// activationsBytes is the analytical proxy for vLLM's profile_run peak.
//
// Per §4.4: A_family * max_num_batched_tokens * hidden_size * dtype_bytes / TP,
// plus a CUDA-graph overhead floor when graphs are captured.
func (c *Constants) activationsBytes(in MemoryInputs) float64 {
	p := in.Profile
	a := c.AFamilyFor(p.Family)
	bpp := model.BytesPerParam(p.TorchDtype)
	tp := float64(in.Topo.TP)
	if tp == 0 {
		tp = 1
	}
	base := a * float64(in.Engine.MaxNumBatchedTokens) * float64(p.HiddenSize) * bpp / tp

	// Vision tower activations during image encoding (peak, not sustained).
	if p.Multimodal != nil && p.Multimodal.Vision != nil && in.Workload.Multimodal != nil {
		v := p.Multimodal.Vision
		mm := in.Workload.Multimodal
		patches := float64(0)
		if v.PatchSize > 0 {
			patches = float64((v.ImageSize / v.PatchSize) * (v.ImageSize / v.PatchSize))
		}
		aVis := c.AVisionFamily["default"]
		if aVis == 0 {
			aVis = 16
		}
		base += float64(mm.MaxImagesPerRequest) * patches * float64(v.HiddenSize) * aVis * bpp
	}
	if p.Multimodal != nil && p.Multimodal.Audio != nil && in.Workload.Multimodal != nil {
		au := p.Multimodal.Audio
		mm := in.Workload.Multimodal
		tps := au.TokensPerSecond
		if tps == 0 {
			tps = 50
		}
		aAud := c.AAudioFamily["default"]
		if aAud == 0 {
			aAud = 14
		}
		base += mm.MaxAudioSecondsPerRequest * float64(tps) * float64(au.HiddenSize) * aAud * bpp
	}

	if !in.Engine.EnforceEager {
		base += c.CudaGraphOverheadPerTPRank * gibByte
	}
	return base
}

// frameworkOverheadBytes returns the per-GPU floor + NCCL scaling.
func (c *Constants) frameworkOverheadBytes(in MemoryInputs) float64 {
	floor := c.FrameworkOverheadFloor
	if in.Constraints.FrameworkOverheadGB > 0 {
		floor = in.Constraints.FrameworkOverheadGB
	}
	tot := floor * gibByte
	tot += c.NCCLBufferPerTPRank * float64(in.Topo.TP) * gibByte
	return tot
}

// kvDtypeBytes resolves the kv_cache_dtype string to bytes/element.
func kvDtypeBytes(kvDtype, modelDtype string) float64 {
	switch kvDtype {
	case "fp8", "fp8_e4m3", "fp8_e5m2":
		return 1.0
	case "int8":
		return 1.0
	case "auto", "":
		return model.BytesPerParam(modelDtype)
	default:
		return model.BytesPerParam(kvDtype)
	}
}

// bytesToGB converts bytes to GiB.
func bytesToGB(b float64) float64 { return b / gibByte }

// FillTotals stamps the derived totals (TotalCapacity, Headroom, Utilization)
// into a breakdown given the per-GPU available memory in GB.
func FillTotals(br *api.MemoryBreakdown, capacityGB, utilization float64) {
	br.TotalCapacity = capacityGB
	available := capacityGB * utilization
	br.Headroom = available - br.TotalUsed
	if capacityGB > 0 {
		br.UtilizationPct = (br.TotalUsed / capacityGB) * 100
	}
}
