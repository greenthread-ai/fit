// Package planner is the public Go SDK for embedding the vLLM planner
// in another Go program without going over HTTP.
package planner

import (
	"context"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/estimator"
	"github.com/greenthread-ai/fit/internal/gpu"
	"github.com/greenthread-ai/fit/internal/hf"
	"github.com/greenthread-ai/fit/internal/solver"
)

// Re-export the request/response wire types so SDK consumers don't import
// internal/.
type (
	Request  = api.PlanRequest
	Response = api.PlanResponse
)

// Planner is an in-process planner.
type Planner struct {
	solver *solver.Solver
}

// Options bundles the dependencies a Planner needs.
type Options struct {
	HFAPIBase    string
	HFToken      string
	ConstantsPath string
	CacheEntries int
}

// New constructs a Planner with sensible defaults.
func New(opts Options) (*Planner, error) {
	consts, err := estimator.LoadFromFile(opts.ConstantsPath)
	if err != nil {
		return nil, err
	}
	cacheSize := opts.CacheEntries
	if cacheSize == 0 {
		cacheSize = 10000
	}
	cache := hf.NewMemoryCache(cacheSize)
	hfClient := hf.New(opts.HFAPIBase, opts.HFToken, cache)
	catalog := gpu.New()
	return &Planner{solver: solver.New(hfClient, catalog, consts)}, nil
}

// Plan runs the planner end-to-end.
func (p *Planner) Plan(ctx context.Context, req Request) Response {
	return p.solver.Plan(ctx, req)
}
