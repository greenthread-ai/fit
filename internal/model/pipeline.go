package model

import (
	"encoding/json"
	"fmt"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// buildOmniPipeline detects vllm-omni multi-stage pipelines (Qwen2.5-Omni,
// Qwen3-Omni, etc.) and returns a PipelineProfile describing every stage.
//
// Returns nil for non-pipeline configs.
//
// References:
//   - https://github.com/vllm-project/vllm-omni
//   - vllm_omni/model_executor/models/qwen3_omni/pipeline.py
//   - vllm_omni/model_executor/models/qwen2_5_omni/pipeline.py
func buildOmniPipeline(meta *hf.ModelMetadata) *api.PipelineProfile {
	if meta == nil || meta.Config == nil {
		return nil
	}
	cfg := meta.Config

	hasThinker := len(cfg.ThinkerConfig) > 0
	hasTalker := len(cfg.TalkerConfig) > 0
	hasCode2Wav := len(cfg.Code2WavConfig) > 0

	// Pipeline only matters when there are at least two stages. A pure
	// thinker_config (no talker) is just a multimodal-input model, not an
	// audio-output pipeline.
	if !hasThinker && !hasTalker && !hasCode2Wav {
		return nil
	}
	if !hasTalker && !hasCode2Wav {
		return nil
	}

	stages := make([]api.StageProfile, 0, 3)

	if hasThinker {
		stages = append(stages, parseThinkerStage(meta))
	}
	if hasTalker {
		stages = append(stages, parseTalkerStage(cfg.TalkerConfig))
	}
	if hasCode2Wav {
		stages = append(stages, parseCode2WavStage(cfg.Code2WavConfig))
	}

	var total int64
	for _, s := range stages {
		total += s.Params
	}

	pp := &api.PipelineProfile{
		Framework:      "vllm-omni",
		PrimaryStageID: 0,
		Stages:         stages,
		TotalParams:    total,
		Note: "Multi-stage omni pipeline. The planner sizes only the primary stage (thinker). " +
			"For end-to-end audio output, deploy talker and code2wav as separate processes via vllm-omni " +
			"(https://github.com/vllm-project/vllm-omni).",
	}
	return pp
}

// parseThinkerStage uses the existing text-backbone parser on the unwrapped
// thinker config and adds vision/audio modalities when present.
func parseThinkerStage(meta *hf.ModelMetadata) api.StageProfile {
	textMeta := textBackboneMeta(meta)
	tProf, _ := parseTextBackbone(meta) // best-effort; nil-safe below

	mods := []string{"text"}
	mmCfg := unwrapInferenceConfig(meta.Config)
	if len(mmCfg.VisionConfig) > 0 {
		mods = append(mods, "vision")
	}
	if len(mmCfg.AudioConfig) > 0 {
		mods = append(mods, "audio")
	}

	if tProf == nil {
		return api.StageProfile{
			ID:          0,
			Role:        "thinker",
			Family:      FamilyMultimodalOmniLLM,
			Execution:   "ar_llm",
			Modalities:  mods,
			FinalOutput: "text",
		}
	}
	return api.StageProfile{
		ID:                   0,
		Role:                 "thinker",
		Family:               tProf.Family,
		Execution:            "ar_llm",
		Modalities:           mods,
		Params:               tProf.ParamsTotal,
		ParamsActivePerToken: tProf.ParamsActivePerToken,
		NumLayers:            tProf.NumLayers,
		HiddenSize:           textMeta.Config.HiddenSize,
		BytesBF16:            tProf.ParamsTotal * 2,
		FinalOutput:          "text",
	}
}

// parseTalkerStage parses a talker config — typically a small MoE LLM that
// takes thinker latents and emits speech-codec tokens.
func parseTalkerStage(raw json.RawMessage) api.StageProfile {
	stage := api.StageProfile{
		ID:        1,
		Role:      "talker",
		Execution: "ar_llm",
	}
	cfg, ok := decodeStageTextConfig(raw)
	if !ok {
		return stage
	}
	prof, family := profileForStageConfig(cfg, "talker")
	if prof == nil {
		stage.Family = FamilyDenseLLM
		return stage
	}
	stage.Family = family
	stage.Params = prof.ParamsTotal
	stage.ParamsActivePerToken = prof.ParamsActivePerToken
	stage.NumLayers = prof.NumLayers
	stage.HiddenSize = cfg.HiddenSize
	stage.BytesBF16 = prof.ParamsTotal * 2
	return stage
}

// parseCode2WavStage parses the codec/decoder stage. Typically a small dense
// transformer (~100–200M params) that converts RVQ codes to waveform.
func parseCode2WavStage(raw json.RawMessage) api.StageProfile {
	stage := api.StageProfile{
		ID:          2,
		Role:        "code2wav",
		Execution:   "generation",
		FinalOutput: "audio",
	}
	var cfg hf.HFConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return stage
	}
	if cfg.HiddenSize == 0 {
		return stage
	}
	prof, family := profileForStageConfig(&cfg, "code2wav")
	if prof == nil {
		stage.Family = FamilyDenseLLM
		return stage
	}
	stage.Family = family
	stage.Params = prof.ParamsTotal
	stage.NumLayers = prof.NumLayers
	stage.HiddenSize = cfg.HiddenSize
	stage.BytesBF16 = prof.ParamsTotal * 2
	return stage
}

// decodeStageTextConfig pulls the inner text_config out of a stage config
// (talker_config nests it for both Qwen2.5-Omni and Qwen3-Omni).
func decodeStageTextConfig(raw json.RawMessage) (*hf.HFConfig, bool) {
	var wrapper hf.HFConfig
	if err := json.Unmarshal(raw, &wrapper); err != nil {
		return nil, false
	}
	if wrapper.NumHiddenLayers > 0 && wrapper.HiddenSize > 0 {
		return &wrapper, true
	}
	if len(wrapper.TextConfig) == 0 {
		return nil, false
	}
	var inner hf.HFConfig
	if err := json.Unmarshal(wrapper.TextConfig, &inner); err != nil {
		return nil, false
	}
	if inner.NumHiddenLayers == 0 || inner.HiddenSize == 0 {
		return nil, false
	}
	return &inner, true
}

// profileForStageConfig builds a minimal text profile (Dense or MoE) for a
// stage's config, without contaminating it with the parent multimodal model.
func profileForStageConfig(cfg *hf.HFConfig, label string) (*api.ModelProfile, string) {
	stub := &hf.ModelMetadata{HFID: fmt.Sprintf("stage:%s", label), Config: cfg}
	if looksMoE(cfg) {
		p, err := (&MoE{}).ParseProfile(stub)
		if err != nil {
			return nil, ""
		}
		return p, FamilyMoELLM
	}
	p, err := (&Dense{}).ParseProfile(stub)
	if err != nil {
		return nil, ""
	}
	return p, FamilyDenseLLM
}
