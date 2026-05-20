package solver

import (
	"sort"

	"github.com/greenthread-ai/fit/internal/api"
)

// scoreConfig ranks a single accepted configuration.
//
// Per §6.5: weighted sum of (fewest GPUs, highest aggregate throughput,
// most headroom, lowest latency).
func scoreConfig(c api.Configuration, w api.RankingWeights, maxAggTPS float64) float64 {
	gpus := len(c.Placement.GPUIDs)
	if gpus == 0 {
		gpus = 1
	}
	throughputTerm := 0.0
	if maxAggTPS > 0 {
		throughputTerm = c.PerformanceEstimate.DecodeTokensPerSecAggregate / maxAggTPS
	}
	headroomTerm := 0.0
	if c.MemoryPerGPU.TotalCapacity > 0 {
		headroomTerm = c.MemoryPerGPU.Headroom / c.MemoryPerGPU.TotalCapacity
	}
	latencyTerm := 0.0
	// Normalize against TPOT p95 vs slo, when slo is meaningful.
	// Without an SLO target available here, fall back to 1/(tpot+1).
	tpot := c.PerformanceEstimate.TPOTMsP95
	if tpot > 0 {
		latencyTerm = 50.0 / (tpot + 50.0)
	}
	return w.FewestGPUs*(1.0/float64(gpus)) +
		w.HighestThroughput*throughputTerm +
		w.MostHeadroom*headroomTerm +
		w.LowestLatency*latencyTerm
}

// SortAndRankConfigurations scores, sorts, caps, and stamps rank+score onto
// the configuration list.
func SortAndRankConfigurations(configs []api.Configuration, w api.RankingWeights, maxResults int) []api.Configuration {
	maxAggTPS := 0.0
	for _, c := range configs {
		if c.PerformanceEstimate.DecodeTokensPerSecAggregate > maxAggTPS {
			maxAggTPS = c.PerformanceEstimate.DecodeTokensPerSecAggregate
		}
	}
	for i := range configs {
		configs[i].Score = round2(scoreConfig(configs[i], w, maxAggTPS))
	}
	sort.SliceStable(configs, func(i, j int) bool {
		return configs[i].Score > configs[j].Score
	})
	if maxResults > 0 && len(configs) > maxResults {
		configs = configs[:maxResults]
	}
	for i := range configs {
		configs[i].Rank = i + 1
	}
	return configs
}

func round2(v float64) float64 {
	return float64(int(v*100+0.5)) / 100
}
