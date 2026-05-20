package solver

import (
	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/estimator"
	"github.com/greenthread-ai/fit/internal/model"
)

// EnumerateTopologies returns the topology candidates that satisfy basic
// architectural divisibility rules for the given profile/constraints.
//
// Memory and SLO checks happen later; this stage only prunes things that
// can never run.
func EnumerateTopologies(p *api.ModelProfile, cons api.Constraints, totalGPUs int) []estimator.Topology {
	var out []estimator.Topology

	maxTP := minInt(cons.MaxTensorParallel, totalGPUs)
	maxPP := minInt(cons.MaxPipelineParallel, totalGPUs)
	maxEP := cons.MaxExpertParallel
	maxDP := cons.MaxDataParallel

	for tp := 1; tp <= maxTP; tp++ {
		if !validTP(p, tp, cons) {
			continue
		}
		for pp := 1; pp <= maxPP; pp++ {
			if p.NumLayers%pp != 0 {
				continue
			}
			gpusPer := tp * pp

			// Dense / non-MoE: no EP loop.
			if p.MoE == nil {
				for dp := 1; dp <= maxDP; dp++ {
					if gpusPer*dp > totalGPUs {
						break
					}
					out = append(out, estimator.Topology{TP: tp, PP: pp, EP: 1, DP: dp, TPWithinExpert: 1})
				}
				continue
			}

			// MoE: also enumerate EP modes (ep=1 + ep=N + ep=N/k).
			for ep := 1; ep <= maxEP; ep++ {
				if p.MoE.NumExperts%ep != 0 {
					continue
				}
				for dp := 1; dp <= maxDP; dp++ {
					gpus := tp * pp * dp
					if ep > 1 {
						// EP shares ranks with TP within an expert. Total GPUs per replica
						// equals (TP * PP * EP / TP_within_expert). For v1, we use TP_within_expert=1.
						gpus = tp * pp * ep * dp
					}
					if gpus > totalGPUs {
						break
					}
					out = append(out, estimator.Topology{
						TP:             tp,
						PP:             pp,
						EP:             ep,
						DP:             dp,
						TPWithinExpert: 1,
					})
				}
			}
		}
	}

	// Special-case DeepSeek/MLA: prefer (TP=1, EP=N) — already covered above.
	return out
}

// validTP enforces TP divisibility against attention heads and KV heads.
func validTP(p *api.ModelProfile, tp int, cons api.Constraints) bool {
	if p.NumAttentionHeads%tp != 0 {
		return false
	}
	if p.AttentionType == model.AttnMLA {
		// MLA: KV is replicated across TP. No KV-head divisibility needed; we still
		// honor user-supplied max but discourage TP>1 elsewhere via ranking.
		return true
	}
	if p.NumKVHeads > 0 {
		if tp <= p.NumKVHeads {
			if p.NumKVHeads%tp != 0 {
				return false
			}
		} else if !cons.AllowKVHeadReplication {
			return false
		} else if tp%p.NumKVHeads != 0 {
			return false
		}
	}
	return true
}

func minInt(a, b int) int {
	if a < b && a > 0 {
		return a
	}
	if b > 0 {
		return b
	}
	return a
}
