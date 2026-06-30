package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/estimator"
	"github.com/greenthread-ai/fit/internal/gpu"
	"github.com/greenthread-ai/fit/internal/hf"
	"github.com/greenthread-ai/fit/internal/solver"
)

// fakeHub serves a config.json + safetensors index per repo id. cfgByRepo maps
// a substring of the repo path to (configJSON, totalSizeBytes).
func fakeHub(t *testing.T, cfgByRepo map[string]struct {
	cfg  string
	size string
}) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"sha":"sha","gated":false,"private":false,"siblings":[]}`))
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		for key, v := range cfgByRepo {
			if strings.Contains(r.URL.Path, key) {
				switch {
				case strings.HasSuffix(r.URL.Path, "/config.json"):
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(v.cfg))
					return
				case strings.HasSuffix(r.URL.Path, "/model.safetensors.index.json"):
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`{"metadata":{"total_size":` + v.size + `},"weight_map":{}}`))
					return
				}
			}
		}
		http.NotFound(w, r)
	})
	return httptest.NewServer(mux)
}

func TestPostFit_SpatialCoTenancy(t *testing.T) {
	small7B := `{"architectures":["Qwen3ForCausalLM"],"hidden_size":4096,"intermediate_size":12288,
		"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
		"vocab_size":151936,"max_position_embeddings":32768,"torch_dtype":"bfloat16"}`
	small3B := `{"architectures":["LlamaForCausalLM"],"hidden_size":2048,"intermediate_size":8192,
		"num_hidden_layers":36,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
		"vocab_size":151936,"max_position_embeddings":32768,"torch_dtype":"bfloat16"}`
	hub := fakeHub(t, map[string]struct{ cfg, size string }{
		"model-a": {small7B, "15000000000"},
		"model-b": {small3B, "6000000000"},
	})
	defer hub.Close()

	consts := estimator.Default()
	client := hf.New(hub.URL, "", hf.NewMemoryCache(100))
	cat := gpu.New()
	sv := solver.New(client, cat, consts)
	h := &Handler{Solver: sv, Catalog: cat, HF: client, Const: consts}
	ts := httptest.NewServer(NewRouter(h, RequestID))
	defer ts.Close()

	// One H100 — both small models must share it (spatial co-tenancy).
	body := api.FitRequest{
		Models: []api.FitModel{
			{HFID: "org/model-a", Label: "A"},
			{HFID: "org/model-b", Label: "B"},
		},
		Workload: api.Workload{MaxConcurrentRequests: 8, MaxContextLength: 4096},
		Inventory: api.Inventory{Nodes: []api.Node{{
			Name: "n1", Interconnect: "nvlink",
			GPUs: []api.GPU{{ID: "g0", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80}},
		}}},
	}
	buf, _ := json.Marshal(body)
	resp, err := http.Post(ts.URL+"/v1/fit", "application/json", bytes.NewReader(buf))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
	var out api.FitResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if out.Verdict != api.VerdictAllFit {
		t.Fatalf("verdict=%s models=%+v", out.Verdict, out.Models)
	}
	if len(out.Cluster.GPUs) != 1 {
		t.Fatalf("expected 1 GPU in cluster view, got %d", len(out.Cluster.GPUs))
	}
	g := out.Cluster.GPUs[0]
	if len(g.Tenants) != 2 {
		t.Fatalf("expected 2 co-tenants on g0, got %d (%+v)", len(g.Tenants), g.Tenants)
	}
	if g.UsedGB <= 0 || g.FreeGB <= 0 || g.UsedGB > g.UsableGB {
		t.Fatalf("bad occupancy math: used=%.1f free=%.1f usable=%.1f", g.UsedGB, g.FreeGB, g.UsableGB)
	}
	for _, m := range out.Models {
		if !m.Fitted || m.Chosen == nil {
			t.Fatalf("model %s did not fit: %s", m.Label, m.Reason)
		}
	}
}

func TestPostFit_DedicatedAndOverflow(t *testing.T) {
	big := `{"architectures":["LlamaForCausalLM"],"hidden_size":8192,"intermediate_size":28672,
		"num_hidden_layers":80,"num_attention_heads":64,"num_key_value_heads":8,"head_dim":128,
		"vocab_size":128256,"max_position_embeddings":131072,"torch_dtype":"bfloat16"}`
	hub := fakeHub(t, map[string]struct{ cfg, size string }{
		"big": {big, "141000000000"}, // ~131 GiB weights → needs multi-GPU
	})
	defer hub.Close()

	consts := estimator.Default()
	client := hf.New(hub.URL, "", hf.NewMemoryCache(100))
	cat := gpu.New()
	sv := solver.New(client, cat, consts)
	h := &Handler{Solver: sv, Catalog: cat, HF: client, Const: consts}
	ts := httptest.NewServer(NewRouter(h, RequestID))
	defer ts.Close()

	body := api.FitRequest{
		Models: []api.FitModel{
			{HFID: "org/big", Label: "big-fp8", Constraints: &api.Constraints{AllowedQuantizations: []string{"fp8"}}},
		},
		Workload: api.Workload{MaxConcurrentRequests: 16, MaxContextLength: 8192},
		Inventory: api.Inventory{Nodes: []api.Node{{
			Name: "n1", Interconnect: "nvlink",
			GPUs: []api.GPU{
				{ID: "g0", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
				{ID: "g1", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
			},
		}}},
	}
	buf, _ := json.Marshal(body)
	resp, err := http.Post(ts.URL+"/v1/fit", "application/json", bytes.NewReader(buf))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	var out api.FitResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode: %v", err)
	}
	// 131 GiB fp8 ≈ 70 GiB weights → fits across 2×H100 with TP=2.
	if out.Verdict != api.VerdictAllFit {
		t.Fatalf("expected all_fit across 2 GPUs, got %s: %+v", out.Verdict, out.Models)
	}
	if got := len(out.Models[0].GPUIDs); got != 2 {
		t.Fatalf("expected big model spread across 2 GPUs, got %d", got)
	}
}
