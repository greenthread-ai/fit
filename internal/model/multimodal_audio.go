package model

import (
	"encoding/json"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// MultimodalAudio handles audio+LLM models (Qwen-Audio, Granite-Speech,
// Voxtral, Ultravox, ...). Text backbone may be dense or MoE.
type MultimodalAudio struct{}

func (m *MultimodalAudio) Family() string { return FamilyMultimodalAudioLLM }

func (m *MultimodalAudio) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	prof, err := parseTextBackbone(meta)
	if err != nil {
		return nil, err
	}
	prof.Family = FamilyMultimodalAudioLLM

	cfg := multimodalSubconfigs(meta.Config)
	audio := parseAudioSubconfig(cfg)
	mods := []string{"text"}
	if audio != nil {
		mods = append(mods, "audio")
	}
	prof.Multimodal = &api.MultimodalProfile{Modalities: mods, Audio: audio}
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyMultimodalAudioLLM, prof.NativeQuantization)
	return prof, nil
}

// MultimodalOmni handles unified text+vision+audio models such as
// Qwen3OmniMoe and Qwen2.5-Omni. The text backbone is typically MoE.
type MultimodalOmni struct{}

func (m *MultimodalOmni) Family() string { return FamilyMultimodalOmniLLM }

func (m *MultimodalOmni) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	prof, err := parseTextBackbone(meta)
	if err != nil {
		return nil, err
	}
	prof.Family = FamilyMultimodalOmniLLM

	cfg := multimodalSubconfigs(meta.Config)
	vis := parseVisionSubconfig(cfg)
	audio := parseAudioSubconfig(cfg)

	mods := []string{"text"}
	if vis != nil {
		mods = append(mods, "vision")
	}
	if audio != nil {
		mods = append(mods, "audio")
	}
	prof.Multimodal = &api.MultimodalProfile{
		Modalities: mods,
		Vision:     vis,
		Audio:      audio,
	}
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyMultimodalOmniLLM, prof.NativeQuantization)
	prof.Pipeline = buildOmniPipeline(meta)
	return prof, nil
}

// AudioEncDec is a standalone Whisper-style encoder/decoder.
type AudioEncDec struct{}

func (a *AudioEncDec) Family() string { return FamilyAudioEncDec }

func (a *AudioEncDec) ParseProfile(meta *hf.ModelMetadata) (*api.ModelProfile, error) {
	d := &Dense{}
	prof, err := d.ParseProfile(meta)
	if err != nil {
		return nil, err
	}
	prof.Family = FamilyAudioEncDec
	audio := parseAudioSubconfig(meta.Config)
	if audio != nil {
		prof.Multimodal = &api.MultimodalProfile{Modalities: []string{"audio"}, Audio: audio}
	}
	prof.SupportedQuantizationsInferred = SupportedQuantizations(FamilyAudioEncDec, prof.NativeQuantization)
	return prof, nil
}

// parseAudioSubconfig accepts both the wrapper form (audio_config block)
// and Whisper's flat form (encoder_layers, d_model at top level).
func parseAudioSubconfig(cfg *hf.HFConfig) *api.AudioProfile {
	var a hf.AudioSubConfig
	if len(cfg.AudioConfig) > 0 {
		_ = json.Unmarshal(cfg.AudioConfig, &a)
	}
	// Top-level fallback (Whisper).
	if a.HiddenSize == 0 && a.HiddenSize2 == 0 {
		if cfg.HiddenSize > 0 && cfg.NumHiddenLayers > 0 {
			a.HiddenSize2 = cfg.HiddenSize
			a.NumHiddenLayers = cfg.NumHiddenLayers
			a.IntermediateSize = cfg.IntermediateSize
		}
	}
	h := a.HiddenSize
	if h == 0 {
		h = a.HiddenSize2
	}
	if h == 0 {
		return nil
	}
	layers := a.EncoderLayers
	if layers == 0 {
		layers = a.NumHiddenLayers
	}
	ffn := a.EncoderFFNDim
	if ffn == 0 {
		ffn = a.IntermediateSize
	}
	if ffn == 0 {
		ffn = 4 * h
	}

	hh := int64(h)
	perLayer := 4*hh*hh + 2*hh*int64(ffn)
	convAndPos := int64(2*1500*h) + int64(80*h*3) // rough position/conv-stem term

	return &api.AudioProfile{
		Params:          int64(layers)*perLayer + convAndPos,
		HiddenSize:      h,
		NumLayers:       layers,
		TokensPerSecond: 50,
	}
}
