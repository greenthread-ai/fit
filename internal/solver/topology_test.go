package solver

import (
	"testing"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/model"
)

func TestEnumerateTopologies_DenseGQAShapes(t *testing.T) {
	p := &api.ModelProfile{
		Family:            model.FamilyDenseLLM,
		NumLayers:         80,
		NumAttentionHeads: 64,
		NumKVHeads:        8,
		AttentionType:     model.AttnGQA,
	}
	cons := api.Constraints{MaxTensorParallel: 8, MaxPipelineParallel: 1, MaxExpertParallel: 1, MaxDataParallel: 1}
	tops := EnumerateTopologies(p, cons, 8)
	// Valid TPs satisfying both head and KV-head divisibility on 8 GPUs: 1, 2, 4, 8.
	tpSet := map[int]bool{}
	for _, t := range tops {
		tpSet[t.TP] = true
	}
	for _, want := range []int{1, 2, 4, 8} {
		if !tpSet[want] {
			t.Fatalf("expected TP=%d in topologies, got %v", want, tpSet)
		}
	}
	if tpSet[3] {
		t.Fatal("TP=3 violates kv head divisibility; should be excluded")
	}
}

func TestEnumerateTopologies_PipelineDivisibility(t *testing.T) {
	p := &api.ModelProfile{
		Family:            model.FamilyDenseLLM,
		NumLayers:         33, // not divisible by 2
		NumAttentionHeads: 32,
		NumKVHeads:        8,
		AttentionType:     model.AttnGQA,
	}
	cons := api.Constraints{MaxTensorParallel: 1, MaxPipelineParallel: 4, MaxExpertParallel: 1, MaxDataParallel: 1}
	tops := EnumerateTopologies(p, cons, 4)
	for _, t2 := range tops {
		if t2.PP > 1 && 33%t2.PP != 0 {
			t.Fatalf("PP=%d not allowed for 33 layers, got topo %+v", t2.PP, t2)
		}
	}
}

func TestEnumerateTopologies_MoEExpertDivisibility(t *testing.T) {
	p := &api.ModelProfile{
		Family:            model.FamilyMoELLM,
		NumLayers:         32,
		NumAttentionHeads: 32,
		NumKVHeads:        8,
		AttentionType:     model.AttnGQA,
		MoE:               &api.MoEProfile{NumExperts: 8, NumExpertsPerTok: 2, ExpertParamsPerLayer: 1_000_000},
	}
	cons := api.Constraints{MaxTensorParallel: 4, MaxPipelineParallel: 1, MaxExpertParallel: 8, MaxDataParallel: 2}
	tops := EnumerateTopologies(p, cons, 8)
	for _, t2 := range tops {
		if t2.EP > 1 && 8%t2.EP != 0 {
			t.Fatalf("EP=%d does not divide 8 experts: %+v", t2.EP, t2)
		}
	}
}
