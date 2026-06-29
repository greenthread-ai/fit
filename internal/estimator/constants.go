package estimator

import (
	"encoding/json"
	"errors"
	"os"
)

// Constants holds calibrated values used by the memory and throughput
// estimators. Defaults match those listed in §9.1 of the spec.
type Constants struct {
	Version               string             `json:"version"`
	CalibrationDataSource string             `json:"calibration_data_source"`
	AFamily               map[string]float64 `json:"a_family"`
	AVisionFamily         map[string]float64 `json:"a_vision_family"`
	AAudioFamily          map[string]float64 `json:"a_audio_family"`
	BandwidthEfficiency   map[string]float64 `json:"bandwidth_efficiency"`
	FlopsEfficiency       map[string]float64 `json:"flops_efficiency"`
	FrameworkOverheadFloor float64           `json:"framework_overhead_floor"`
	CudaGraphOverheadPerTPRank float64       `json:"cuda_graph_overhead_per_tp_rank"`
	NCCLBufferPerTPRank   float64            `json:"nccl_buffer_per_tp_rank"`
}

// Default returns the built-in default constants.
func Default() *Constants {
	return &Constants{
		Version:               "0.1.0",
		CalibrationDataSource: "uncalibrated-defaults",
		AFamily: map[string]float64{
			"dense_llm":             18,
			"moe_llm":               22,
			"mla_moe_llm":           24,
			"hybrid_ssm_llm":        20,
			"hybrid_linear_llm":     20,
			"embedding_llm":         14,
			"multimodal_vision_llm": 18,
			"multimodal_audio_llm":  18,
			"audio_encoder_decoder": 16,
		},
		AVisionFamily: map[string]float64{
			"default": 16,
		},
		AAudioFamily: map[string]float64{
			"default": 14,
		},
		BandwidthEfficiency: map[string]float64{
			// Hopper / Blackwell datacenter — HBM3/3e, very high effective BW.
			"H100":  0.70,
			"H200":  0.70,
			"B100":  0.70,
			"B200":  0.70,
			"GB200": 0.70,
			"GH200": 0.70,
			// Ampere datacenter — HBM2/2e.
			"A100": 0.60,
			"A30":  0.60,
			// Volta — HBM2.
			"V100": 0.55,
			// Ada datacenter — GDDR6.
			"L40S": 0.50,
			"L40":  0.50,
			"L4":   0.50,
			// Ampere cloud / workstation — GDDR6.
			"A40":      0.50,
			"A10":      0.50,
			"A10G":     0.50,
			"A16":      0.45,
			"A2":       0.45,
			"A6000":    0.50,
			"RTX-A":    0.50,
			"RTX-PRO":  0.55,
			"RTX-6000": 0.55,
			"RTX-5000": 0.55,
			"RTX-4500": 0.50,
			"RTX-4000": 0.50,
			"RTX-2000": 0.45,
			// Consumer GeForce.
			"RTX-3090": 0.50,
			"RTX-4090": 0.55,
			"RTX-5080": 0.55,
			"RTX-5090": 0.55,
			"RTX":      0.50,
			// Older Turing.
			"T4": 0.45,
			// AMD CDNA.
			"MI300X":  0.65,
			"MI325X":  0.65,
			"MI355X":  0.65,
			"default": 0.55,
		},
		FlopsEfficiency: map[string]float64{
			"H100_bf16": 0.50, "H100_fp16": 0.50, "H100_fp8": 0.60, "H100_int8": 0.60,
			"H200_bf16": 0.50, "H200_fp16": 0.50, "H200_fp8": 0.60, "H200_int8": 0.60,
			"A100_bf16": 0.40, "A100_fp16": 0.40,
			"A40_bf16": 0.35, "A40_fp16": 0.35,
			"A30_bf16": 0.45, "A30_fp16": 0.45,
			"A10_bf16": 0.30, "A10_fp16": 0.30,
			"A10G_bf16": 0.30, "A10G_fp16": 0.30,
			"V100_fp16": 0.40,
			"T4_fp16":   0.30, "T4_int8": 0.35,
			"L40S_bf16": 0.30, "L40S_fp8": 0.40,
			"L40_bf16":  0.25, "L40_fp8":  0.35,
			"L4_bf16":   0.25, "L4_fp8":   0.35,
			"B100_bf16": 0.55, "B100_fp8": 0.65,
			"B200_bf16": 0.55, "B200_fp8": 0.65,
			"RTX-PRO_bf16": 0.45, "RTX-PRO_fp8": 0.55,
			"RTX-6000_bf16": 0.40, "RTX-6000_fp8": 0.50,
			"RTX-4090_bf16": 0.40, "RTX-4090_fp8": 0.50,
			"RTX-5090_bf16": 0.40, "RTX-5090_fp8": 0.50,
			"RTX-3090_bf16": 0.30, "RTX-3090_fp16": 0.30,
			"MI300X_bf16": 0.45, "MI300X_fp8":  0.55,
			"default":     0.35,
		},
		FrameworkOverheadFloor:     1.8,
		CudaGraphOverheadPerTPRank: 0.6,
		NCCLBufferPerTPRank:        0.15,
	}
}

// LoadFromFile reads a constants.json into a Constants. Returns Default()
// if path is empty or the file does not exist.
func LoadFromFile(path string) (*Constants, error) {
	if path == "" {
		return Default(), nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return Default(), nil
		}
		return nil, err
	}
	c := Default()
	if err := json.Unmarshal(data, c); err != nil {
		return nil, err
	}
	return c, nil
}
