package solver

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/estimator"
	"github.com/greenthread-ai/fit/internal/gpu"
	"github.com/greenthread-ai/fit/internal/hf"
	"github.com/greenthread-ai/fit/internal/model"
)

// Solver wires the estimator + topology/placement enumeration into a
// ranked list of configurations.
type Solver struct {
	HF        *hf.Client
	Catalog   *gpu.Catalog
	Constants *estimator.Constants
	Registry  *model.Registry
}

// New returns a Solver wired with default registry/catalog/constants.
func New(client *hf.Client, catalog *gpu.Catalog, constants *estimator.Constants) *Solver {
	return &Solver{
		HF:        client,
		Catalog:   catalog,
		Constants: constants,
		Registry:  model.NewRegistry(),
	}
}

// Plan executes the full pipeline for a request and returns a response.
func (s *Solver) Plan(ctx context.Context, req api.PlanRequest) api.PlanResponse {
	start := time.Now()
	resp := api.PlanResponse{
		Diagnostics: &api.Diagnostics{
			EstimatorVersion:      s.Constants.Version,
			CalibrationDataSource: s.Constants.CalibrationDataSource,
		},
	}
	req.ApplyDefaults()

	// 1. Resolve GPU inventory.
	resolved, gpuWarnings := s.Catalog.Resolve(req.Inventory)
	resp.Warnings = append(resp.Warnings, gpuWarnings...)

	// 2. Fetch model metadata.
	meta, err := s.HF.Fetch(ctx, req.Model.HFID, req.Model.Revision, req.Model.HFToken)
	if err != nil {
		resp.Verdict = api.VerdictModelUnreachable
		resp.Error = &api.Error{
			Code:    "HF_FETCH_FAILED",
			Message: err.Error(),
		}
		resp.Diagnostics.ElapsedMs = time.Since(start).Milliseconds()
		return resp
	}
	if hf.IsGated(err) {
		resp.Verdict = api.VerdictModelUnreachable
		return resp
	}

	// 3. Identify family + parse profile. HandlerFor prefers config *shape*
	// over the arch-name allowlist so MLA/DSA/linear-hybrid/pooling models
	// route correctly even when the arch string is new or misclassified.
	arch := ""
	if len(meta.Config.Architectures) > 0 {
		arch = meta.Config.Architectures[0]
	}
	handler, _, ok := s.Registry.HandlerFor(meta)
	if !ok {
		resp.Verdict = api.VerdictModelUnsupported
		resp.Error = &api.Error{
			Code:    "ARCH_NOT_SUPPORTED",
			Message: fmt.Sprintf("architecture %q not in vLLM allowlist", arch),
		}
		resp.Diagnostics.ElapsedMs = time.Since(start).Milliseconds()
		return resp
	}
	prof, err := handler.ParseProfile(meta)
	if err != nil {
		resp.Verdict = api.VerdictModelUnsupported
		resp.Error = &api.Error{Code: "PROFILE_PARSE_FAILED", Message: err.Error()}
		resp.Diagnostics.ElapsedMs = time.Since(start).Milliseconds()
		return resp
	}
	resp.ModelProfile = prof

	// Surface a warning whenever a multi-stage pipeline was detected so the
	// caller knows this plan only sizes the primary stage.
	if prof.Pipeline != nil && len(prof.Pipeline.Stages) > 1 {
		extra := prof.Pipeline.Stages[1:]
		var totalExtraGB float64
		for _, s := range extra {
			totalExtraGB += float64(s.BytesBF16) / (1 << 30)
		}
		resp.Warnings = append(resp.Warnings,
			fmt.Sprintf("%s pipeline: planner sized stage 0 (thinker) only; "+
				"deploy %d additional stage(s) totalling ~%.1f GB (bf16) via vllm-omni for end-to-end %s output.",
				prof.Pipeline.Framework, len(extra), totalExtraGB,
				lastStageOutput(prof.Pipeline.Stages)))
	}

	// 4. Filter user-allowed quantizations against what the model supports.
	allowedQuants := intersectQuants(req.Constraints.AllowedQuantizations, prof.SupportedQuantizationsInferred)
	if len(allowedQuants) == 0 {
		// Pre-quantized models pin a single quant; let it through.
		allowedQuants = prof.SupportedQuantizationsInferred
	}

	totalGPUs := 0
	for _, g := range resolved {
		if !g.UnknownSKU {
			totalGPUs++
		}
	}

	// 5. Search.
	var (
		accepted   []api.Configuration
		rejected   []api.RejectedConfig
		topoCount  int
		fitCount   int
		sloCount   int
		totalEvals int
	)

	topologies := EnumerateTopologies(prof, req.Constraints, totalGPUs)
	if len(topologies) == 0 {
		resp.Verdict = api.VerdictInfeasibleTopology
		resp.Diagnostics.SearchSpaceTotal = 0
		resp.Diagnostics.ElapsedMs = time.Since(start).Milliseconds()
		return resp
	}

	for _, q := range allowedQuants {
		for _, kvDt := range req.Constraints.AllowedKVCacheDtypes {
			for _, topo := range topologies {
				topoCount++
				placements, plRej := EnumeratePlacements(resolved, req.Inventory.Nodes, topo, req.Constraints)
				for _, r := range plRej {
					rejected = append(rejected, api.RejectedConfig{
						Summary:    summarizeTopo(topo, q, kvDt),
						ReasonCode: r.Code,
						Reason:     r.Msg,
					})
				}

				for _, pl := range placements {
					totalEvals++
					engine := buildEngineConfig(prof, q, kvDt, req)
					mem := s.Constants.EstimateMemory(estimator.MemoryInputs{
						Profile:     prof,
						Engine:      engine,
						Topo:        topo,
						Workload:    req.Workload,
						Constraints: req.Constraints,
					})
					capacityGB := pl.MinFreeMemoryGB
					estimator.FillTotals(&mem, capacityGB, engine.GPUMemoryUtilization)

					if r := evaluateMemory(mem, capacityGB, engine.GPUMemoryUtilization); r != "" {
						rejected = append(rejected, api.RejectedConfig{
							Summary:    summarizePlacement(pl, topo, q, kvDt),
							ReasonCode: r,
							Reason:     reasonText(r, mem, capacityGB),
						})
						continue
					}
					fitCount++

					perf := s.Constants.EstimatePerformance(estimator.PerfInputs{
						Profile:          prof,
						Engine:           engine,
						Topo:             topo,
						Workload:         req.Workload,
						Constraints:      req.Constraints,
						GPUModel:         pl.GPUs[0].Model,
						GPUBandwidthGbps: pl.GPUs[0].BandwidthGbps,
						GPUFLOPSPerSec:   gpuFLOPSForQuant(pl.GPUs[0], q),
					}, mem)

					meets, code, why := evaluateSLO(perf, req.Workload)
					if !meets {
						rejected = append(rejected, api.RejectedConfig{
							Summary:    summarizePlacement(pl, topo, q, kvDt),
							ReasonCode: code,
							Reason:     why,
						})
						continue
					}
					sloCount++

					cfg := api.Configuration{
						MeetsSLO: true,
						Placement: api.Placement{
							Nodes:            pl.NodesUsed,
							GPUIDs:           collectGPUIDs(pl),
							TensorParallel:   topo.TP,
							PipelineParallel: topo.PP,
							ExpertParallel:   topo.EP,
							DataParallel:     topo.DP,
						},
						EngineConfig:        engine,
						MemoryPerGPU:        mem,
						PerformanceEstimate: perf,
						VLLMCommand:         buildVLLMCommand(prof, engine, topo),
					}
					accepted = append(accepted, cfg)
				}
			}
		}
	}

	resp.Diagnostics.SearchSpaceTotal = topoCount
	resp.Diagnostics.SearchSpaceValidTopology = totalEvals
	resp.Diagnostics.SearchSpaceFitMemory = fitCount
	resp.Diagnostics.SearchSpaceMeetsSLO = sloCount

	if len(accepted) > 0 {
		w := *req.Constraints.RankingWeights
		resp.Configurations = SortAndRankConfigurations(accepted, w, req.Constraints.MaxResults)
		resp.Verdict = api.VerdictFeasible
	} else {
		resp.Verdict = pickInfeasibleVerdict(rejected)
	}
	resp.RejectedConfigurations = capRejections(rejected, 50)
	resp.Diagnostics.ElapsedMs = time.Since(start).Milliseconds()
	return resp
}

// buildEngineConfig assembles a vLLM engine config from request + topology.
func buildEngineConfig(p *api.ModelProfile, q, kvDt string, req api.PlanRequest) api.EngineConfig {
	maxLen := req.Workload.MaxContextLength
	if p.MaxPositionEmbeddings > 0 && maxLen > p.MaxPositionEmbeddings {
		maxLen = p.MaxPositionEmbeddings
	}
	maxBatched := 2048
	if maxLen < maxBatched {
		maxBatched = maxLen
	}
	return api.EngineConfig{
		Quantization:         q,
		KVCacheDtype:         kvDt,
		MaxModelLen:          maxLen,
		MaxNumSeqs:           req.Workload.MaxConcurrentRequests,
		MaxNumBatchedTokens:  maxBatched,
		EnableChunkedPrefill: true,
		GPUMemoryUtilization: req.Constraints.MaxGPUMemoryUtilization,
		EnforceEager:         false,
		EnablePrefixCaching:  true,
	}
}

// evaluateMemory returns a reason code if the breakdown overflows; "" if OK.
func evaluateMemory(b api.MemoryBreakdown, capacityGB, util float64) string {
	if b.Weights > capacityGB*util {
		return api.ReasonOOMWeights
	}
	if b.TotalUsed > capacityGB*util {
		// Decide whether KV or activations is the dominant bucket.
		if b.KVCacheReserved > b.ActivationsPeak {
			return api.ReasonOOMKVCache
		}
		return api.ReasonOOMActivations
	}
	return ""
}

func reasonText(code string, b api.MemoryBreakdown, cap float64) string {
	switch code {
	case api.ReasonOOMWeights:
		return fmt.Sprintf("Weight memory %.1f GB exceeds GPU capacity %.1f GB", b.Weights, cap)
	case api.ReasonOOMKVCache:
		return fmt.Sprintf("KV cache reservation %.1f GB does not fit alongside weights %.1f GB in %.1f GB", b.KVCacheReserved, b.Weights, cap)
	case api.ReasonOOMActivations:
		return fmt.Sprintf("Activation peak %.1f GB exceeds remaining headroom in %.1f GB", b.ActivationsPeak, cap)
	}
	return code
}

func evaluateSLO(p api.PerfEstimate, wl api.Workload) (bool, string, string) {
	if wl.SLO.TargetTTFTP95Ms > 0 && p.TTFTMsP95 > float64(wl.SLO.TargetTTFTP95Ms) {
		return false, api.ReasonSLOMissTTFT,
			fmt.Sprintf("Estimated TTFT p95 (%.0f ms) exceeds target (%d ms)", p.TTFTMsP95, wl.SLO.TargetTTFTP95Ms)
	}
	if wl.SLO.TargetTPOTP95Ms > 0 && p.TPOTMsP95 > float64(wl.SLO.TargetTPOTP95Ms) {
		return false, api.ReasonSLOMissTPOT,
			fmt.Sprintf("Estimated TPOT p95 (%.0f ms) exceeds target (%d ms)", p.TPOTMsP95, wl.SLO.TargetTPOTP95Ms)
	}
	if wl.SLO.TargetDecodeTPSPerUser > 0 && p.DecodeTokensPerSecPerUser < float64(wl.SLO.TargetDecodeTPSPerUser) {
		return false, api.ReasonSLOMissThroughput,
			fmt.Sprintf("Per-user decode %.0f tok/s below target %d tok/s", p.DecodeTokensPerSecPerUser, wl.SLO.TargetDecodeTPSPerUser)
	}
	if wl.MaxConcurrentRequests > 0 && p.MaxConcurrentUsersAtAvgContext < wl.MaxConcurrentRequests {
		return false, api.ReasonOOMKVCache,
			fmt.Sprintf("KV budget supports %d concurrent users at avg context; workload requires %d",
				p.MaxConcurrentUsersAtAvgContext, wl.MaxConcurrentRequests)
	}
	return true, "", ""
}

func collectGPUIDs(pl Placement) []string {
	out := make([]string, len(pl.GPUs))
	for i, g := range pl.GPUs {
		out[i] = g.ID
	}
	return out
}

func summarizeTopo(t estimator.Topology, q, kvDt string) string {
	return fmt.Sprintf("TP=%d PP=%d EP=%d DP=%d, %s, kv=%s", t.TP, t.PP, t.EP, t.DP, q, kvDt)
}

func summarizePlacement(pl Placement, t estimator.Topology, q, kvDt string) string {
	return fmt.Sprintf("%dx %s, %s, TP=%d PP=%d EP=%d DP=%d, kv=%s",
		len(pl.GPUs), pl.HomogeneousSKU, q, t.TP, t.PP, t.EP, t.DP, kvDt)
}

func buildVLLMCommand(p *api.ModelProfile, ec api.EngineConfig, t estimator.Topology) string {
	var b strings.Builder
	fmt.Fprintf(&b, "vllm serve %s", p.HFID)
	if t.TP > 1 {
		fmt.Fprintf(&b, " --tensor-parallel-size %d", t.TP)
	}
	if t.PP > 1 {
		fmt.Fprintf(&b, " --pipeline-parallel-size %d", t.PP)
	}
	if t.DP > 1 {
		fmt.Fprintf(&b, " --data-parallel-size %d", t.DP)
	}
	if t.EP > 1 {
		fmt.Fprintf(&b, " --enable-expert-parallel")
	}
	if ec.Quantization != "" && ec.Quantization != "bf16" && ec.Quantization != "fp16" {
		fmt.Fprintf(&b, " --quantization %s", ec.Quantization)
	}
	if ec.KVCacheDtype != "" && ec.KVCacheDtype != "auto" {
		fmt.Fprintf(&b, " --kv-cache-dtype %s", ec.KVCacheDtype)
	}
	fmt.Fprintf(&b, " --max-model-len %d", ec.MaxModelLen)
	fmt.Fprintf(&b, " --max-num-seqs %d", ec.MaxNumSeqs)
	fmt.Fprintf(&b, " --max-num-batched-tokens %d", ec.MaxNumBatchedTokens)
	if ec.EnableChunkedPrefill {
		fmt.Fprintf(&b, " --enable-chunked-prefill")
	}
	fmt.Fprintf(&b, " --gpu-memory-utilization %.2f", ec.GPUMemoryUtilization)
	return b.String()
}

func intersectQuants(allowed, supported []string) []string {
	if len(allowed) == 0 {
		return supported
	}
	supSet := map[string]bool{}
	for _, s := range supported {
		supSet[strings.ToLower(s)] = true
	}
	var out []string
	for _, a := range allowed {
		if supSet[strings.ToLower(a)] {
			out = append(out, a)
		}
	}
	return out
}

func gpuFLOPSForQuant(g gpu.ResolvedGPU, quant string) float64 {
	switch strings.ToLower(quant) {
	case "fp8", "fp8_e4m3", "fp8_e5m2":
		if g.FP8TFLOPS > 0 {
			return g.FP8TFLOPS * 1e12
		}
	case "int8":
		if g.INT8TOPS > 0 {
			return g.INT8TOPS * 1e12
		}
	}
	if g.BF16TFLOPS > 0 {
		return g.BF16TFLOPS * 1e12
	}
	if g.FP16TFLOPS > 0 {
		return g.FP16TFLOPS * 1e12
	}
	return 1
}

// pickInfeasibleVerdict selects the most informative verdict from rejection codes.
func pickInfeasibleVerdict(rej []api.RejectedConfig) string {
	hasOOM := false
	hasSLO := false
	hasTopo := false
	for _, r := range rej {
		switch r.ReasonCode {
		case api.ReasonOOMWeights, api.ReasonOOMKVCache, api.ReasonOOMActivations:
			hasOOM = true
		case api.ReasonSLOMissTTFT, api.ReasonSLOMissTPOT, api.ReasonSLOMissThroughput:
			hasSLO = true
		case api.ReasonInvalidTopology, api.ReasonCrossNodeTPDisabled, api.ReasonInterconnectTooSlow:
			hasTopo = true
		}
	}
	if hasSLO && !hasOOM {
		return api.VerdictInfeasibleSLO
	}
	if hasOOM {
		return api.VerdictInfeasibleOOM
	}
	if hasTopo {
		return api.VerdictInfeasibleTopology
	}
	return api.VerdictInfeasibleOOM
}

// lastStageOutput returns the final_output type of the terminal pipeline
// stage ("audio", "text", "image"), defaulting to "audio" since omni
// pipelines without a final_output annotation are typically TTS.
func lastStageOutput(stages []api.StageProfile) string {
	for i := len(stages) - 1; i >= 0; i-- {
		if stages[i].FinalOutput != "" {
			return stages[i].FinalOutput
		}
	}
	return "audio"
}

func capRejections(in []api.RejectedConfig, max int) []api.RejectedConfig {
	if len(in) <= max {
		return in
	}
	return in[:max]
}
