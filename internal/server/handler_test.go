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

func TestPostPlan_LlamaSmoke(t *testing.T) {
	cfgJSON := `{
	  "architectures": ["LlamaForCausalLM"],
	  "hidden_size": 8192,
	  "intermediate_size": 28672,
	  "num_hidden_layers": 80,
	  "num_attention_heads": 64,
	  "num_key_value_heads": 8,
	  "head_dim": 128,
	  "vocab_size": 128256,
	  "max_position_embeddings": 131072,
	  "torch_dtype": "bfloat16"
	}`
	mux := http.NewServeMux()
	mux.HandleFunc("/api/models/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"sha":"abc123","gated":false,"private":false}`))
	})
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/config.json"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(cfgJSON))
		case strings.HasSuffix(r.URL.Path, "/model.safetensors.index.json"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"metadata":{"total_size":141000000000},"weight_map":{}}`))
		default:
			http.NotFound(w, r)
		}
	})
	hub := httptest.NewServer(mux)
	defer hub.Close()

	consts := estimator.Default()
	cache := hf.NewMemoryCache(100)
	client := hf.New(hub.URL, "", cache)
	cat := gpu.New()
	sv := solver.New(client, cat, consts)
	h := &Handler{Solver: sv, Catalog: cat, HF: client, Const: consts}
	ts := httptest.NewServer(NewRouter(h, RequestID))
	defer ts.Close()

	body := api.PlanRequest{
		Model:    api.Model{HFID: "meta-llama/Llama-3.3-70B-Instruct"},
		Workload: api.Workload{MaxConcurrentRequests: 32, MaxContextLength: 8192},
		Constraints: api.Constraints{
			AllowedQuantizations: []string{"bf16", "fp8"},
			AllowedKVCacheDtypes: []string{"auto", "fp8"},
			MaxTensorParallel:    8,
			MaxPipelineParallel:  1,
			MaxDataParallel:      1,
			MaxGPUMemoryUtilization: 0.92,
		},
		Inventory: api.Inventory{Nodes: []api.Node{{
			Name: "n1", Interconnect: "nvlink",
			GPUs: []api.GPU{
				{ID: "g0", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
				{ID: "g1", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
				{ID: "g2", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
				{ID: "g3", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
				{ID: "g4", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
				{ID: "g5", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
				{ID: "g6", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
				{ID: "g7", Model: "H100-SXM5", MemoryTotalGB: 80, MemoryFreeGB: 80},
			},
		}}},
	}
	buf, _ := json.Marshal(body)
	resp, err := http.Post(ts.URL+"/v1/plan", "application/json", bytes.NewReader(buf))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
	var out api.PlanResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if out.Verdict != api.VerdictFeasible {
		t.Fatalf("verdict=%s err=%v rejected=%d", out.Verdict, out.Error, len(out.RejectedConfigurations))
	}
	if len(out.Configurations) == 0 {
		t.Fatal("expected at least one configuration")
	}
	c := out.Configurations[0]
	if c.Placement.TensorParallel < 1 {
		t.Fatalf("invalid TP in best config: %+v", c.Placement)
	}
	if c.MemoryPerGPU.Weights <= 0 {
		t.Fatal("expected positive weights memory")
	}
	if !strings.Contains(c.VLLMCommand, "vllm serve") {
		t.Fatalf("expected vllm command, got: %s", c.VLLMCommand)
	}
}

func TestPostPlan_BadJSON(t *testing.T) {
	consts := estimator.Default()
	client := hf.New("http://127.0.0.1:0", "", hf.NewMemoryCache(1))
	cat := gpu.New()
	sv := solver.New(client, cat, consts)
	h := &Handler{Solver: sv, Catalog: cat, HF: client, Const: consts}
	ts := httptest.NewServer(NewRouter(h, RequestID))
	defer ts.Close()
	resp, err := http.Post(ts.URL+"/v1/plan", "application/json", strings.NewReader("not json"))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 400 {
		t.Fatalf("expected 400, got %d", resp.StatusCode)
	}
}

func TestGetGPUs(t *testing.T) {
	consts := estimator.Default()
	cat := gpu.New()
	client := hf.New("http://127.0.0.1:0", "", hf.NewMemoryCache(1))
	sv := solver.New(client, cat, consts)
	h := &Handler{Solver: sv, Catalog: cat, HF: client, Const: consts}
	ts := httptest.NewServer(NewRouter(h, RequestID))
	defer ts.Close()
	resp, err := http.Get(ts.URL + "/v1/gpus")
	if err != nil {
		t.Fatalf("get: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("status %d", resp.StatusCode)
	}
	var body struct {
		GPUs []gpu.SKU `json:"gpus"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(body.GPUs) < 10 {
		t.Fatalf("expected catalog with >=10 SKUs, got %d", len(body.GPUs))
	}
}
