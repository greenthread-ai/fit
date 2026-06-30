package solver

import (
	"context"
	"sort"
	"time"

	"github.com/greenthread-ai/fit/internal/api"
)

// Fit plans several models onto one shared GPU inventory with spatial
// co-tenancy: multiple models may occupy the same GPU when their per-GPU
// memory footprints fit together. Fitment and placement come first — SLO and
// throughput are computed for display but never exclude a placement here.
//
// Algorithm:
//  1. For each model, run the single-model planner (with SLO targets dropped,
//     ranked fewest-GPUs-first) and pick the smallest-footprint memory-feasible
//     configuration.
//  2. Best-fit-decreasing bin-pack: place larger footprints first, packing each
//     model's replicas onto same-SKU GPUs that still have room (best-fit, to
//     consolidate co-tenants). Dedicated models take empty GPUs and lock them.
func (s *Solver) Fit(ctx context.Context, req api.FitRequest) api.FitResponse {
	start := time.Now()
	resp := api.FitResponse{
		Diagnostics: &api.Diagnostics{
			EstimatorVersion:      s.Constants.Version,
			CalibrationDataSource: s.Constants.CalibrationDataSource,
		},
	}
	req.ApplyDefaults()

	if len(req.Models) == 0 {
		resp.Verdict = api.VerdictFitNoModels
		return resp
	}

	resolved, gpuWarnings := s.Catalog.Resolve(req.Inventory)
	resp.Warnings = append(resp.Warnings, gpuWarnings...)
	led := newLedger(resolved, req.Constraints.MaxGPUMemoryUtilization)

	// 1. Per-model config search.
	plans := make([]*modelPlan, len(req.Models))
	for i, m := range req.Models {
		plans[i] = s.searchModel(ctx, req, m)
	}

	// 2. Best-fit decreasing: pack the heaviest total footprint first.
	order := make([]*modelPlan, len(plans))
	copy(order, plans)
	sort.SliceStable(order, func(i, j int) bool {
		return order[i].totalFootprint() > order[j].totalFootprint()
	})
	for _, p := range order {
		if p.cfg == nil {
			continue // config search already failed; leave reason as-is
		}
		ids, ok := led.placeReplicas(p)
		if !ok {
			p.reason = "no GPUs with enough free memory after co-tenant packing"
			continue
		}
		p.assigned = ids
	}

	// 3. Assemble response in original model order.
	allFit, anyFit := true, false
	for _, p := range plans {
		r := api.FitModelResult{
			Label:        p.model.Label,
			HFID:         p.model.HFID,
			Dedicated:    p.model.Dedicated,
			Replicas:     p.model.Replicas,
			ModelProfile: p.prof,
		}
		if len(p.assigned) > 0 {
			anyFit = true
			r.Fitted = true
			r.Chosen = p.cfg
			r.GPUIDs = p.assigned
			r.Alternatives = trimAlternatives(p.alts, p.cfg)
		} else {
			allFit = false
			r.Reason = p.reason
		}
		resp.Models = append(resp.Models, r)
	}

	resp.Cluster = led.view()
	switch {
	case allFit:
		resp.Verdict = api.VerdictAllFit
	case anyFit:
		resp.Verdict = api.VerdictPartialFit
	default:
		resp.Verdict = api.VerdictNoneFit
	}
	resp.Diagnostics.ElapsedMs = time.Since(start).Milliseconds()
	return resp
}

// modelPlan is the working state for one model during a fit.
type modelPlan struct {
	model    api.FitModel
	prof     *api.ModelProfile
	cfg      *api.Configuration // chosen footprint
	alts     []api.Configuration
	sku      string
	gpuCount int     // GPUs per replica
	perGPU   float64 // per-GPU memory footprint (GB)
	assigned []string
	reason   string
}

func (p *modelPlan) totalFootprint() float64 {
	return p.perGPU * float64(p.gpuCount) * float64(maxInt(p.model.Replicas, 1))
}

// searchModel runs the single-model planner for one model and picks the
// smallest-footprint memory-feasible configuration. SLO targets are dropped so
// memory fit is the only gate (fitment-first); ranking favors fewest GPUs.
func (s *Solver) searchModel(ctx context.Context, req api.FitRequest, m api.FitModel) *modelPlan {
	p := &modelPlan{model: m}

	wl := req.Workload
	if m.Workload != nil {
		wl = *m.Workload
	}
	slo := wl.SLO      // per-model targets, kept for an advisory meets-SLO signal
	wl.SLO = api.SLO{} // fitment-first: don't let SLO reject a placement
	cons := req.Constraints
	if m.Constraints != nil {
		cons = *m.Constraints
	}
	cons.RankingWeights = &api.RankingWeights{FewestGPUs: 0.7, MostHeadroom: 0.3}

	pr := api.PlanRequest{
		Model:       api.Model{HFID: m.HFID, Revision: m.Revision, HFToken: m.HFToken},
		Workload:    wl,
		Constraints: cons,
		Inventory:   req.Inventory,
	}
	res := s.Plan(ctx, pr)
	p.prof = res.ModelProfile
	if res.Error != nil {
		p.reason = res.Error.Code + ": " + res.Error.Message
		return p
	}
	if len(res.Configurations) == 0 {
		p.reason = fitInfeasibleReason(res.Verdict)
		return p
	}

	best := pickFitmentBest(res.Configurations)
	// SLO is advisory in fit: the config is placed regardless, but flag whether
	// it meets the model's targets so the UI can surface a miss.
	best.MeetsSLO = sloMet(slo, best.PerformanceEstimate)
	p.cfg = best
	p.alts = res.Configurations
	p.perGPU = best.MemoryPerGPU.TotalUsed
	p.gpuCount = len(best.Placement.GPUIDs)
	if p.gpuCount == 0 {
		p.gpuCount = best.Placement.TensorParallel * maxInt(best.Placement.PipelineParallel, 1)
	}
	p.sku = skuOfPlacement(req.Inventory, best.Placement.GPUIDs)
	return p
}

// pickFitmentBest re-ranks configs fitment-first: fewest GPUs, then smallest
// per-GPU footprint, then most headroom.
func pickFitmentBest(cfgs []api.Configuration) *api.Configuration {
	best := &cfgs[0]
	for i := 1; i < len(cfgs); i++ {
		c := &cfgs[i]
		bn, cn := len(best.Placement.GPUIDs), len(c.Placement.GPUIDs)
		switch {
		case cn != bn:
			if cn < bn {
				best = c
			}
		case c.MemoryPerGPU.TotalUsed != best.MemoryPerGPU.TotalUsed:
			if c.MemoryPerGPU.TotalUsed < best.MemoryPerGPU.TotalUsed {
				best = c
			}
		case c.MemoryPerGPU.Headroom > best.MemoryPerGPU.Headroom:
			best = c
		}
	}
	return best
}

// trimAlternatives returns the feasible configs excluding the chosen one (so
// the UI can offer alternates under "advanced").
func trimAlternatives(all []api.Configuration, chosen *api.Configuration) []api.Configuration {
	if chosen == nil {
		return nil
	}
	out := make([]api.Configuration, 0, len(all))
	for i := range all {
		if &all[i] == chosen {
			continue
		}
		out = append(out, all[i])
	}
	if len(out) == 0 {
		return nil
	}
	return out
}

func skuOfPlacement(inv api.Inventory, gpuIDs []string) string {
	if len(gpuIDs) == 0 {
		return ""
	}
	want := gpuIDs[0]
	for _, n := range inv.Nodes {
		for _, g := range n.GPUs {
			if g.ID == want {
				return g.Model
			}
		}
	}
	return ""
}

func fitInfeasibleReason(verdict string) string {
	switch verdict {
	case api.VerdictInfeasibleOOM:
		return "does not fit on any GPU group in the inventory"
	case api.VerdictInfeasibleTopology:
		return "no valid parallelism topology for the inventory"
	case api.VerdictModelUnsupported:
		return "model architecture not supported"
	case api.VerdictModelUnreachable:
		return "model could not be fetched from HuggingFace"
	default:
		return "no feasible configuration found"
	}
}

// sloMet reports whether a performance estimate meets the (advisory) SLO
// targets. Zero targets are unconstrained. Mirrors the single-model SLO gate
// minus the concurrency check (the fit packer owns concurrency).
func sloMet(slo api.SLO, p api.PerfEstimate) bool {
	if slo.TargetTTFTP95Ms > 0 && p.TTFTMsP95 > float64(slo.TargetTTFTP95Ms) {
		return false
	}
	if slo.TargetTPOTP95Ms > 0 && p.TPOTMsP95 > float64(slo.TargetTPOTP95Ms) {
		return false
	}
	if slo.TargetDecodeTPSPerUser > 0 && p.DecodeTokensPerSecPerUser < float64(slo.TargetDecodeTPSPerUser) {
		return false
	}
	return true
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
