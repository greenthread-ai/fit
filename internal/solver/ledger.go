package solver

import (
	"sort"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/gpu"
)

// ledger tracks per-GPU remaining usable memory as models are packed onto the
// shared inventory. It is the spatial co-tenancy bin-packer's state.
type ledger struct {
	gpus  []*gpuSlot
	order []string // gpu ids in inventory order, for stable views
}

type gpuSlot struct {
	id        string
	node      string
	sku       string
	capacity  float64 // memory_free_gb the user reported
	usable    float64 // capacity × util
	used      float64
	dedicated bool // locked to a single model
	usable0   bool // had a usable budget at all (known SKU, util applied)
	tenants   []api.GPUTenant
}

func (g *gpuSlot) remaining() float64 { return g.usable - g.used }

// newLedger builds the per-GPU budget. Usable = reported free memory × the
// GPU-memory-utilization ceiling; unknown-SKU GPUs get a zero budget so nothing
// packs onto them.
func newLedger(resolved []gpu.ResolvedGPU, util float64) *ledger {
	if util <= 0 || util > 1 {
		util = 0.95
	}
	l := &ledger{}
	for _, r := range resolved {
		capGB := r.MemoryFreeGB
		usable := 0.0
		if !r.UnknownSKU {
			usable = capGB * util
		}
		l.gpus = append(l.gpus, &gpuSlot{
			id:       r.ID,
			node:     r.NodeName,
			sku:      r.Model,
			capacity: capGB,
			usable:   usable,
			usable0:  usable > 0,
		})
		l.order = append(l.order, r.ID)
	}
	return l
}

// placeReplicas places all replicas of a model. Each replica is gpuCount
// same-SKU GPUs; returns the flat list of assigned GPU ids, or false if any
// replica cannot be placed (all-or-nothing per model).
func (l *ledger) placeReplicas(p *modelPlan) ([]string, bool) {
	replicas := p.model.Replicas
	if replicas < 1 {
		replicas = 1
	}
	var all []string
	// Snapshot for rollback if a later replica fails.
	type undo struct {
		slot *gpuSlot
		ti   int // tenant index added
	}
	var undos []undo
	rollback := func() {
		for i := len(undos) - 1; i >= 0; i-- {
			s := undos[i].slot
			s.used -= s.tenants[undos[i].ti].UsedGB
			s.tenants = s.tenants[:undos[i].ti]
			if s.dedicated && len(s.tenants) == 0 {
				s.dedicated = false
			}
		}
	}

	for rep := 0; rep < replicas; rep++ {
		slots := l.findGroup(p.sku, p.gpuCount, p.perGPU, p.model.Dedicated)
		if slots == nil {
			rollback()
			return nil, false
		}
		for _, s := range slots {
			s.used += p.perGPU
			s.tenants = append(s.tenants, api.GPUTenant{Label: p.model.Label, HFID: p.model.HFID, UsedGB: p.perGPU})
			if p.model.Dedicated {
				s.dedicated = true
			}
			undos = append(undos, undo{slot: s, ti: len(s.tenants) - 1})
			all = append(all, s.id)
		}
	}
	return all, true
}

// findGroup picks gpuCount same-SKU GPUs (preferring same node, best-fit to
// consolidate co-tenants) that can each hold perGPU more bytes. Dedicated
// placements require empty, non-dedicated GPUs.
func (l *ledger) findGroup(sku string, gpuCount int, perGPU float64, dedicated bool) []*gpuSlot {
	if gpuCount <= 0 {
		return nil
	}
	// Eligible candidates.
	var cand []*gpuSlot
	for _, g := range l.gpus {
		if g.sku != sku || !g.usable0 {
			continue
		}
		if g.dedicated {
			continue
		}
		if dedicated && len(g.tenants) > 0 {
			continue // dedicated model needs an empty GPU
		}
		if g.remaining()+1e-9 < perGPU {
			continue
		}
		cand = append(cand, g)
	}
	if len(cand) < gpuCount {
		return nil
	}

	// Group by node; prefer a node that can satisfy the whole group (keeps TP
	// on one node). Within a node, best-fit: least remaining first, so models
	// consolidate onto already-loaded GPUs rather than spreading.
	byNode := map[string][]*gpuSlot{}
	var nodeOrder []string
	for _, g := range cand {
		if _, ok := byNode[g.node]; !ok {
			nodeOrder = append(nodeOrder, g.node)
		}
		byNode[g.node] = append(byNode[g.node], g)
	}
	sort.Strings(nodeOrder)
	for _, n := range nodeOrder {
		gs := byNode[n]
		if len(gs) < gpuCount {
			continue
		}
		sort.SliceStable(gs, func(i, j int) bool { return gs[i].remaining() < gs[j].remaining() })
		return gs[:gpuCount]
	}

	// No single node holds the whole group — fall back to cross-node best-fit.
	sort.SliceStable(cand, func(i, j int) bool { return cand[i].remaining() < cand[j].remaining() })
	return cand[:gpuCount]
}

// view renders the cluster-wide occupancy picture.
func (l *ledger) view() api.ClusterView {
	cv := api.ClusterView{TotalGPUs: len(l.gpus)}
	byID := map[string]*gpuSlot{}
	for _, g := range l.gpus {
		byID[g.id] = g
	}
	for _, id := range l.order {
		g := byID[id]
		occ := api.GPUOccupancy{
			ID:         g.id,
			Node:       g.node,
			SKU:        g.sku,
			CapacityGB: round1(g.capacity),
			UsableGB:   round1(g.usable),
			UsedGB:     round1(g.used),
			FreeGB:     round1(g.remaining()),
			Tenants:    g.tenants,
			Dedicated:  g.dedicated,
		}
		cv.GPUs = append(cv.GPUs, occ)
		cv.TotalMemGB += g.capacity
		cv.UsedMemGB += g.used
		if len(g.tenants) > 0 {
			cv.UsedGPUs++
		}
	}
	cv.TotalMemGB = round1(cv.TotalMemGB)
	cv.UsedMemGB = round1(cv.UsedMemGB)
	cv.FreeMemGB = round1(cv.TotalMemGB - cv.UsedMemGB)
	return cv
}

func round1(v float64) float64 { return float64(int(v*10+0.5)) / 10 }
