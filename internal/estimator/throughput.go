package estimator

import (
	"math"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/model"
)

// PerfInputs is the throughput-estimator input bundle.
type PerfInputs struct {
	Profile     *api.ModelProfile
	Engine      api.EngineConfig
	Topo        Topology
	Workload    api.Workload
	Constraints api.Constraints
	GPUModel    string  // canonical SKU id
	GPUBandwidthGbps float64
	GPUFLOPSPerSec   float64 // chosen by quant (fp8 vs bf16 etc), already in FLOPS not TFLOPS
}

// EstimatePerformance computes TTFT/TPOT/throughput estimates per §5.
func (c *Constants) EstimatePerformance(in PerfInputs, mem api.MemoryBreakdown) api.PerfEstimate {
	p := in.Profile
	bpp := model.BytesPerParam(in.Engine.Quantization)

	bwEff := c.BandwidthEfficiencyFor(in.GPUModel)
	flopsEff := c.FlopsEfficiencyFor(in.GPUModel, in.Engine.Quantization)
	bwBytesPerSec := in.GPUBandwidthGbps * 1e9 * bwEff

	// Decode bandwidth: weights (per GPU) + KV active for current batch.
	weightsBytesPerGPU := mem.Weights * gibByte
	if p.MoE != nil {
		// Only top-k active experts contribute.
		activeFrac := float64(p.MoE.NumExpertsPerTok) / float64(p.MoE.NumExperts)
		expertsBytes := float64(p.MoE.ExpertParamsPerLayer) * float64(p.NumLayers-p.MoE.FirstKDenseReplace) * bpp
		expertsBytesPerGPU := expertsBytes
		if in.Topo.EP > 1 {
			expertsBytesPerGPU = expertsBytes / float64(in.Topo.EP)
		} else if in.Topo.TP > 1 {
			expertsBytesPerGPU = expertsBytes / float64(in.Topo.TP)
		}
		nonExpertBytes := weightsBytesPerGPU - expertsBytesPerGPU
		if nonExpertBytes < 0 {
			nonExpertBytes = weightsBytesPerGPU * 0.3
		}
		weightsBytesPerGPU = nonExpertBytes + expertsBytesPerGPU*activeFrac
	}

	avgCtx := in.Workload.AvgInputTokens + in.Workload.AvgOutputTokens/2
	if avgCtx == 0 {
		avgCtx = in.Engine.MaxModelLen / 2
	}
	batch := in.Workload.MaxConcurrentRequests
	if batch < 1 {
		batch = 1
	}
	kvPerTok := KVPerTokenBytes(p, in.Engine.KVCacheDtype)
	if p.AttentionType != model.AttnMLA && in.Topo.TP > 1 {
		if in.Topo.TP <= p.NumKVHeads {
			kvPerTok /= float64(in.Topo.TP)
		}
	}
	kvActiveBytes := float64(batch) * float64(avgCtx) * kvPerTok

	bytesPerStep := weightsBytesPerGPU + kvActiveBytes
	tpotSecMemoryBound := bytesPerStep / bwBytesPerSec

	// Compute-bound check: 2 * params_active per token.
	flopsPerToken := 2.0 * float64(p.ParamsActivePerToken)
	gpusInReplica := float64(in.Topo.GPUsPerReplica())
	if gpusInReplica == 0 {
		gpusInReplica = 1
	}
	computePerStepFLOPS := flopsPerToken * float64(batch)
	tpotSecComputeBound := computePerStepFLOPS / (in.GPUFLOPSPerSec * flopsEff * gpusInReplica)

	tpotSec := math.Max(tpotSecMemoryBound, tpotSecComputeBound)
	bottleneck := "memory_bandwidth"
	if tpotSecComputeBound > tpotSecMemoryBound {
		bottleneck = "compute"
	}

	tpotMsP50 := tpotSec * 1000
	tpotMsP95 := tpotMsP50 * 1.6 // p95 inflation heuristic

	decodeTPSPerUser := 0.0
	if tpotSec > 0 {
		decodeTPSPerUser = 1.0 / tpotSec
	}
	aggregateTPS := float64(batch) * decodeTPSPerUser

	// Prefill / TTFT.
	inputTok := in.Workload.AvgInputTokens
	if inputTok == 0 {
		inputTok = in.Engine.MaxModelLen / 2
	}
	prefillFLOPS := 2.0 * float64(inputTok) * float64(p.ParamsActivePerToken)
	prefillFLOPS += attentionPrefillFLOPS(p, inputTok)
	prefillSec := prefillFLOPS / (in.GPUFLOPSPerSec * flopsEff * gpusInReplica)
	ttftP50 := prefillSec * 1000
	// TTFT p95 is a small inflation over p50 for prefill variance. We do
	// not model queue wait in v1 — the planner sizes max_num_seqs to absorb
	// max_concurrent_requests without queueing, and we don't know the
	// arrival distribution that would produce queue overflow.
	ttftP95 := ttftP50 * 1.5

	// Concurrent users supported by KV budget at avg / full context.
	availKVBytes := mem.KVCacheReserved * gibByte
	maxAvg := 0
	maxFull := 0
	if kvPerTok > 0 {
		if avgCtx > 0 {
			maxAvg = int(availKVBytes / (kvPerTok * float64(avgCtx)))
		}
		maxFull = int(availKVBytes / (kvPerTok * float64(in.Engine.MaxModelLen)))
	}

	conf := "low"
	if c.CalibrationDataSource != "uncalibrated-defaults" {
		conf = "medium"
	}

	// Pooling/embedding models: single prefill forward, no decode loop. Report
	// throughput as input tokens/sec and zero out decode/TPOT (TTFT == the full
	// embedding latency).
	if p.Pooling {
		embedTPS := 0.0
		if prefillSec > 0 {
			embedTPS = float64(batch) * float64(inputTok) / prefillSec
		}
		return api.PerfEstimate{
			TTFTMsP50:                       round1(ttftP50),
			TTFTMsP95:                       round1(ttftP95),
			DecodeTokensPerSecAggregate:     round1(embedTPS),
			MaxConcurrentUsersAtAvgContext:  maxAvg,
			MaxConcurrentUsersAtFullContext: maxFull,
			Bottleneck:                      "prefill_compute",
			Confidence:                      conf,
		}
	}

	return api.PerfEstimate{
		TTFTMsP50:                       round1(ttftP50),
		TTFTMsP95:                       round1(ttftP95),
		TPOTMsP50:                       round1(tpotMsP50),
		TPOTMsP95:                       round1(tpotMsP95),
		DecodeTokensPerSecPerUser:       round1(decodeTPSPerUser),
		DecodeTokensPerSecAggregate:     round1(aggregateTPS),
		MaxConcurrentUsersAtAvgContext:  maxAvg,
		MaxConcurrentUsersAtFullContext: maxFull,
		Bottleneck:                      bottleneck,
		Confidence:                      conf,
	}
}

// attentionPrefillFLOPS returns the self-attention FLOPs of a prefill over
// inputTok tokens. Dense attention is O(n^2); two architecture features shrink
// it:
//   - Hybrid linear models only pay the quadratic cost on full-attention layers.
//   - DSA (DeepSeek Sparse Attention) caps each query to index_topk attended
//     tokens, turning O(n^2) into O(n·topk) once n exceeds topk.
func attentionPrefillFLOPS(p *api.ModelProfile, inputTok int) float64 {
	attnLayers := p.NumLayers
	if p.AttentionType == model.AttnLinear && p.Hybrid != nil && p.Hybrid.FullAttnLayers > 0 {
		attnLayers = p.Hybrid.FullAttnLayers
	}
	span := float64(inputTok)
	if p.MLA != nil && p.MLA.IndexTopK > 0 && float64(p.MLA.IndexTopK) < span {
		span = float64(p.MLA.IndexTopK)
	}
	return 4.0 * float64(inputTok) * span * float64(p.HiddenSize) * float64(attnLayers)
}

func round1(v float64) float64 { return math.Round(v*10) / 10 }
