package solver

import (
	"math"
	"sort"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/estimator"
	"github.com/greenthread-ai/fit/internal/gpu"
)

// Placement is a concrete assignment of a topology to specific GPUs.
type Placement struct {
	GPUs            []gpu.ResolvedGPU
	NodesUsed       []string
	HomogeneousSKU  string
	MinFreeMemoryGB float64
	MeanFreeMemoryGB float64
	CrossesNodes    bool
}

// EnumeratePlacements returns the set of placements (sorted by "most
// efficient first") that fit a given topology onto the inventory.
//
// Rules:
//   - All GPUs in a placement share the same SKU (model id) and have free
//     memory within 1 GB of each other (homogeneous TP groups).
//   - Cross-node TP requires AllowCrossNodeParallelism.
//   - GPUs flagged in_use are excluded unless AllowBusyGPUs.
//
// To keep enumeration cheap, we group GPUs by (node, sku, mem-bucket) and
// pick contiguous slices. We don't enumerate every Cn,k subset — that's
// excessive for v1.
func EnumeratePlacements(
	all []gpu.ResolvedGPU,
	nodes []api.Node,
	topo estimator.Topology,
	cons api.Constraints,
) ([]Placement, []RejectionReason) {
	need := topo.TotalGPUs()
	var placements []Placement
	var rejections []RejectionReason

	if need <= 0 {
		return nil, nil
	}

	pool := filterPool(all, cons)
	if len(pool) == 0 {
		rejections = append(rejections, RejectionReason{
			Code: api.ReasonGPUInUse,
			Msg:  "no eligible GPUs (all in_use or unknown SKU)",
		})
		return nil, rejections
	}

	// Group by SKU first, then by node within SKU.
	bySKU := map[string][]gpu.ResolvedGPU{}
	for _, g := range pool {
		bySKU[g.Model] = append(bySKU[g.Model], g)
	}

	for sku, gs := range bySKU {
		// Sort by node, then by free memory (descending).
		sort.SliceStable(gs, func(i, j int) bool {
			if gs[i].NodeName != gs[j].NodeName {
				return gs[i].NodeName < gs[j].NodeName
			}
			return gs[i].MemoryFreeGB > gs[j].MemoryFreeGB
		})
		if len(gs) < need {
			continue
		}

		// Try same-node placements first.
		nodeGroups := groupByNode(gs)
		for _, ng := range nodeGroups {
			if len(ng) < need {
				continue
			}
			pick := ng[:need]
			if !memHomogeneous(pick) {
				rejections = append(rejections, RejectionReason{
					Code: api.ReasonMixedGPUGroup,
					Msg:  "TP group spans GPUs with mismatched free memory: " + sku,
				})
				continue
			}
			pl := buildPlacement(pick, sku)
			placements = append(placements, pl)
		}

		// Cross-node placements (only if PP > 1 OR allow_cross_node_parallelism).
		if cons.AllowCrossNodeParallelism || topo.PP > 1 || topo.DP > 1 {
			pick := gs[:need]
			if !memHomogeneous(pick) {
				rejections = append(rejections, RejectionReason{
					Code: api.ReasonMixedGPUGroup,
					Msg:  "Cross-node group spans mismatched free memory for SKU: " + sku,
				})
				continue
			}
			pl := buildPlacement(pick, sku)
			pl.CrossesNodes = countNodes(pick) > 1
			if pl.CrossesNodes && topo.TP > 1 && !cons.AllowCrossNodeParallelism &&
				!nodeInterconnectGood(pl.NodesUsed, nodes) {
				rejections = append(rejections, RejectionReason{
					Code: api.ReasonCrossNodeTPDisabled,
					Msg:  "TP would span nodes without high-bandwidth interconnect",
				})
				continue
			}
			placements = append(placements, pl)
		}
	}

	// Deduplicate placements by their gpu-id signature.
	seen := map[string]bool{}
	dedup := placements[:0]
	for _, p := range placements {
		sig := placementSig(p)
		if seen[sig] {
			continue
		}
		seen[sig] = true
		dedup = append(dedup, p)
	}
	return dedup, rejections
}

func filterPool(in []gpu.ResolvedGPU, cons api.Constraints) []gpu.ResolvedGPU {
	out := in[:0:0]
	for _, g := range in {
		if g.UnknownSKU {
			continue
		}
		if g.InUse && !cons.AllowBusyGPUs {
			continue
		}
		out = append(out, g)
	}
	return out
}

func groupByNode(gs []gpu.ResolvedGPU) [][]gpu.ResolvedGPU {
	if len(gs) == 0 {
		return nil
	}
	var out [][]gpu.ResolvedGPU
	cur := []gpu.ResolvedGPU{gs[0]}
	for i := 1; i < len(gs); i++ {
		if gs[i].NodeName == cur[0].NodeName {
			cur = append(cur, gs[i])
		} else {
			out = append(out, cur)
			cur = []gpu.ResolvedGPU{gs[i]}
		}
	}
	out = append(out, cur)
	return out
}

func memHomogeneous(gs []gpu.ResolvedGPU) bool {
	if len(gs) == 0 {
		return true
	}
	first := gs[0].MemoryFreeGB
	for _, g := range gs[1:] {
		if math.Abs(g.MemoryFreeGB-first) > 1.0 {
			return false
		}
	}
	return true
}

func buildPlacement(gs []gpu.ResolvedGPU, sku string) Placement {
	nodes := map[string]bool{}
	minFree := gs[0].MemoryFreeGB
	sum := 0.0
	for _, g := range gs {
		nodes[g.NodeName] = true
		if g.MemoryFreeGB < minFree {
			minFree = g.MemoryFreeGB
		}
		sum += g.MemoryFreeGB
	}
	nodeNames := make([]string, 0, len(nodes))
	for n := range nodes {
		nodeNames = append(nodeNames, n)
	}
	sort.Strings(nodeNames)
	return Placement{
		GPUs:             gs,
		NodesUsed:        nodeNames,
		HomogeneousSKU:   sku,
		MinFreeMemoryGB:  minFree,
		MeanFreeMemoryGB: sum / float64(len(gs)),
		CrossesNodes:     len(nodes) > 1,
	}
}

func countNodes(gs []gpu.ResolvedGPU) int {
	s := map[string]bool{}
	for _, g := range gs {
		s[g.NodeName] = true
	}
	return len(s)
}

func placementSig(p Placement) string {
	ids := make([]string, len(p.GPUs))
	for i, g := range p.GPUs {
		ids[i] = g.ID
	}
	sort.Strings(ids)
	out := ""
	for _, id := range ids {
		out += id + "|"
	}
	return out
}

func nodeInterconnectGood(used []string, nodes []api.Node) bool {
	good := map[string]bool{
		"infiniband": true, "nvlink": true, "nvswitch": true,
	}
	for _, name := range used {
		ok := false
		for _, n := range nodes {
			if n.Name == name && good[n.Interconnect] {
				ok = true
				break
			}
		}
		if !ok {
			return false
		}
	}
	return true
}

// RejectionReason captures a (code, message) pair built up during placement
// enumeration so rejected configs can carry useful detail.
type RejectionReason struct {
	Code string
	Msg  string
}
