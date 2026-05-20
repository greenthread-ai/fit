package gpu

import "github.com/greenthread-ai/fit/internal/api"

// ResolvedGPU is an api.GPU with any missing spec fields filled in from
// the catalog. UnknownSKU is true when the model isn't in the catalog and
// caller didn't supply enough numeric data to plan with it.
type ResolvedGPU struct {
	api.GPU
	UnknownSKU bool
	NodeName   string
}

// Resolve walks an inventory and returns one ResolvedGPU per gpu, plus a
// list of warnings for any GPUs we had to drop.
func (c *Catalog) Resolve(inv api.Inventory) ([]ResolvedGPU, []string) {
	var out []ResolvedGPU
	var warnings []string
	for _, n := range inv.Nodes {
		for _, g := range n.GPUs {
			r := ResolvedGPU{GPU: g, NodeName: n.Name}
			sku, ok := c.Lookup(g.Model)
			if ok {
				if r.BandwidthGbps == 0 {
					r.BandwidthGbps = sku.BandwidthGbps
				}
				if r.FP16TFLOPS == 0 {
					r.FP16TFLOPS = sku.FP16TFLOPS
				}
				if r.BF16TFLOPS == 0 {
					r.BF16TFLOPS = sku.BF16TFLOPS
				}
				if r.FP8TFLOPS == 0 {
					r.FP8TFLOPS = sku.FP8TFLOPS
				}
				if r.INT8TOPS == 0 {
					r.INT8TOPS = sku.INT8TOPS
				}
			} else if r.BandwidthGbps == 0 || r.FP16TFLOPS == 0 {
				r.UnknownSKU = true
				warnings = append(warnings,
					"GPU "+g.ID+" has unknown SKU '"+g.Model+"'; excluded from planning.")
			}
			out = append(out, r)
		}
	}
	return out, warnings
}
