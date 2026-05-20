package estimator

import "strings"

// BandwidthEfficiencyFor returns the calibrated HBM bandwidth efficiency
// factor for a GPU model name. Picks the *longest* matching prefix so that
// e.g. "RTX-5090" hits the "RTX-5090" entry rather than the more general
// "RTX" entry (Go map iteration is non-deterministic).
func (c *Constants) BandwidthEfficiencyFor(gpuModel string) float64 {
	upper := strings.ToUpper(gpuModel)
	best := -1
	bestVal := 0.0
	for prefix, eff := range c.BandwidthEfficiency {
		if prefix == "default" {
			continue
		}
		p := strings.ToUpper(prefix)
		if strings.HasPrefix(upper, p) && len(p) > best {
			best = len(p)
			bestVal = eff
		}
	}
	if best > 0 {
		return bestVal
	}
	if e, ok := c.BandwidthEfficiency["default"]; ok {
		return e
	}
	return 0.55
}

// FlopsEfficiencyFor returns the calibrated FLOPS efficiency for a
// (gpuModel, quant) pair. Picks the longest matching prefix.
func (c *Constants) FlopsEfficiencyFor(gpuModel, quant string) float64 {
	q := normalizeQuant(quant)
	upper := strings.ToUpper(gpuModel)
	best := -1
	bestVal := 0.0
	for prefix, eff := range c.FlopsEfficiency {
		if prefix == "default" {
			continue
		}
		base, qsuf, ok := strings.Cut(prefix, "_")
		if !ok {
			continue
		}
		if !strings.EqualFold(qsuf, q) {
			continue
		}
		b := strings.ToUpper(base)
		if strings.HasPrefix(upper, b) && len(b) > best {
			best = len(b)
			bestVal = eff
		}
	}
	if best > 0 {
		return bestVal
	}
	if e, ok := c.FlopsEfficiency["default"]; ok {
		return e
	}
	return 0.35
}

// AFamilyFor returns the activation multiplier for a model family.
func (c *Constants) AFamilyFor(family string) float64 {
	if v, ok := c.AFamily[family]; ok {
		return v
	}
	return 18
}

// normalizeQuant maps user-visible quant names to the FLOPS efficiency table keys.
func normalizeQuant(q string) string {
	switch strings.ToLower(q) {
	case "bf16", "bfloat16":
		return "bf16"
	case "fp16", "float16":
		return "fp16"
	case "fp8", "fp8_e4m3", "fp8_e5m2":
		return "fp8"
	case "int8":
		return "int8"
	case "awq", "gptq", "compressed-tensors":
		// Quantized linear kernels tend to use fp16 compute paths in vLLM.
		return "fp16"
	default:
		return "bf16"
	}
}
