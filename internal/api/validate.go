package api

import (
	"errors"
	"fmt"
	"strings"
)

// Validate checks that required fields are present and sane.
// Returns the first error encountered.
func (r *PlanRequest) Validate() error {
	if strings.TrimSpace(r.Model.HFID) == "" {
		return errors.New("model.hf_id is required")
	}
	if r.Workload.MaxConcurrentRequests <= 0 {
		return errors.New("workload.max_concurrent_requests must be > 0")
	}
	if r.Workload.MaxContextLength <= 0 {
		return errors.New("workload.max_context_length must be > 0")
	}
	if len(r.Inventory.Nodes) == 0 {
		return errors.New("inventory.nodes must be non-empty")
	}
	for ni, n := range r.Inventory.Nodes {
		if len(n.GPUs) == 0 {
			return fmt.Errorf("inventory.nodes[%d].gpus must be non-empty", ni)
		}
		for gi, g := range n.GPUs {
			if strings.TrimSpace(g.ID) == "" {
				return fmt.Errorf("inventory.nodes[%d].gpus[%d].id is required", ni, gi)
			}
			if strings.TrimSpace(g.Model) == "" {
				return fmt.Errorf("inventory.nodes[%d].gpus[%d].model is required", ni, gi)
			}
			if g.MemoryTotalGB <= 0 {
				return fmt.Errorf("inventory.nodes[%d].gpus[%d].memory_total_gb must be > 0", ni, gi)
			}
			if g.MemoryFreeGB <= 0 {
				return fmt.Errorf("inventory.nodes[%d].gpus[%d].memory_free_gb must be > 0", ni, gi)
			}
		}
	}
	return nil
}

// ApplyDefaults fills in unspecified fields with sensible defaults per spec.
func (r *PlanRequest) ApplyDefaults() {
	if r.Workload.AvgInputTokens == 0 || r.Workload.AvgOutputTokens == 0 {
		half := r.Workload.MaxContextLength / 2
		if r.Workload.AvgInputTokens == 0 {
			r.Workload.AvgInputTokens = half
		}
		if r.Workload.AvgOutputTokens == 0 {
			r.Workload.AvgOutputTokens = half
		}
	}
	c := &r.Constraints
	if len(c.AllowedQuantizations) == 0 {
		c.AllowedQuantizations = []string{"bf16", "fp8", "awq", "gptq"}
	}
	if len(c.AllowedKVCacheDtypes) == 0 {
		c.AllowedKVCacheDtypes = []string{"auto", "fp8"}
	}
	if c.MaxTensorParallel == 0 {
		c.MaxTensorParallel = 8
	}
	if c.MaxPipelineParallel == 0 {
		c.MaxPipelineParallel = 1
	}
	if c.MaxExpertParallel == 0 {
		c.MaxExpertParallel = 8
	}
	if c.MaxDataParallel == 0 {
		c.MaxDataParallel = 1
	}
	if c.MinGPUMemoryUtilization == 0 {
		c.MinGPUMemoryUtilization = 0.85
	}
	if c.MaxGPUMemoryUtilization == 0 {
		c.MaxGPUMemoryUtilization = 0.95
	}
	if c.FrameworkOverheadGB == 0 {
		c.FrameworkOverheadGB = 2.0
	}
	if c.MaxResults == 0 {
		c.MaxResults = 10
	}
	if c.RankingWeights == nil {
		c.RankingWeights = &RankingWeights{
			FewestGPUs:        0.3,
			HighestThroughput: 0.4,
			MostHeadroom:      0.2,
			LowestLatency:     0.1,
		}
	}
}
