package model

import (
	"strings"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/hf"
)

// BytesPerParam returns the per-parameter byte cost for the given
// quantization name (case-insensitive). Unknown names default to bf16 (2.0).
//
// AWQ/GPTQ are reported as the dominant linear-layer weight cost; the
// estimator separately accounts for unquantized embeddings/lm_head per §4.2.
func BytesPerParam(quant string) float64 {
	switch strings.ToLower(quant) {
	case "fp32":
		return 4.0
	case "bf16", "fp16", "float16", "bfloat16":
		return 2.0
	case "fp8", "fp8_e4m3", "fp8_e5m2", "int8":
		return 1.0
	case "awq", "gptq", "gptq-4bit", "awq-4bit", "compressed-tensors":
		return 0.5
	case "awq-8bit", "gptq-8bit":
		return 1.0
	case "int4", "int3":
		return 0.5
	default:
		return 2.0
	}
}

// IsFourBit reports whether the quant is a ~0.5 byte/param scheme. Used to
// apply the +10% scales/zero-points correction described in §4.2.
func IsFourBit(quant string) bool {
	return BytesPerParam(quant) <= 0.5
}

// NativeDtype returns the on-disk dtype name implied by config.torch_dtype,
// or bf16 as fallback.
func NativeDtype(cfg *hf.HFConfig) string {
	if cfg == nil || cfg.TorchDtype == "" {
		return "bf16"
	}
	return cfg.TorchDtype
}

// ParseNativeQuant builds the api.NativeQuantConfig view of cfg.QuantizationConfig.
func ParseNativeQuant(cfg *hf.HFConfig) *api.NativeQuantConfig {
	if cfg == nil || cfg.QuantizationConfig == nil {
		return nil
	}
	q := cfg.QuantizationConfig
	return &api.NativeQuantConfig{
		Method:    strings.ToLower(q.QuantMethod),
		Bits:      q.Bits,
		GroupSize: q.GroupSize,
	}
}

// SupportedQuantizations returns the set of quantization names a given
// architecture/native config can plausibly run as in vLLM. Pre-quantized
// models are pinned to their native scheme.
func SupportedQuantizations(family string, native *api.NativeQuantConfig) []string {
	if native != nil && native.Method != "" {
		return []string{native.Method}
	}
	base := []string{"bf16", "fp8", "awq", "gptq", "int8"}
	switch family {
	case FamilyMLAMoELLM:
		// MLA models in vLLM today commonly ship native fp8; AWQ/GPTQ paths are rare.
		return []string{"bf16", "fp8"}
	case FamilyHybridSSMLLM, FamilyHybridLinearLLM:
		return []string{"bf16", "fp8"}
	case FamilyEmbeddingLLM:
		// Embedding models are small and almost always served at native precision.
		return []string{"bf16", "fp8"}
	}
	return base
}
