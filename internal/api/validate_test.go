package api

import (
	"testing"
)

func TestValidate(t *testing.T) {
	cases := []struct {
		name    string
		req     PlanRequest
		wantErr bool
	}{
		{
			name: "happy path",
			req: PlanRequest{
				Model:    Model{HFID: "meta-llama/Llama-3.3-70B-Instruct"},
				Workload: Workload{MaxConcurrentRequests: 32, MaxContextLength: 8192},
				Inventory: Inventory{Nodes: []Node{{
					Name: "n1",
					GPUs: []GPU{{ID: "g1", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80}},
				}}},
			},
			wantErr: false,
		},
		{name: "missing hf_id", wantErr: true, req: PlanRequest{Workload: Workload{MaxConcurrentRequests: 1, MaxContextLength: 1024}, Inventory: Inventory{Nodes: []Node{{GPUs: []GPU{{ID: "g", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80}}}}}}},
		{name: "no gpus", wantErr: true, req: PlanRequest{Model: Model{HFID: "x/y"}, Workload: Workload{MaxConcurrentRequests: 1, MaxContextLength: 1024}, Inventory: Inventory{Nodes: []Node{{Name: "n"}}}}},
		{name: "no nodes", wantErr: true, req: PlanRequest{Model: Model{HFID: "x/y"}, Workload: Workload{MaxConcurrentRequests: 1, MaxContextLength: 1024}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.req.Validate()
			if tc.wantErr && err == nil {
				t.Fatalf("expected error, got nil")
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestApplyDefaults(t *testing.T) {
	r := PlanRequest{
		Model:    Model{HFID: "x/y"},
		Workload: Workload{MaxConcurrentRequests: 32, MaxContextLength: 4096},
	}
	r.ApplyDefaults()
	if r.Workload.AvgInputTokens != 2048 || r.Workload.AvgOutputTokens != 2048 {
		t.Fatalf("expected 50/50 split of context, got input=%d output=%d", r.Workload.AvgInputTokens, r.Workload.AvgOutputTokens)
	}
	if len(r.Constraints.AllowedQuantizations) == 0 {
		t.Fatal("expected default quantizations")
	}
	if r.Constraints.RankingWeights == nil {
		t.Fatal("expected default ranking weights")
	}
}
