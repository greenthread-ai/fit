package gpu

import "strings"

// SKU is the canonical spec for a GPU model in the built-in catalog.
type SKU struct {
	ID                  string  `json:"id"`
	Vendor              string  `json:"vendor"`
	MemoryGB            float64 `json:"memory_gb"`
	MemoryType          string  `json:"memory_type"`
	BandwidthGbps       float64 `json:"bandwidth_gbps"`
	FP16TFLOPS          float64 `json:"fp16_tflops"`
	BF16TFLOPS          float64 `json:"bf16_tflops"`
	FP8TFLOPS           float64 `json:"fp8_tflops"`
	INT8TOPS            float64 `json:"int8_tops"`
	FP32TFLOPS          float64 `json:"fp32_tflops"`
	InterconnectNative  string  `json:"interconnect_native"`
	NVLinkBandwidthGbps float64 `json:"nvlink_bandwidth_gbps"`
}

// Catalog provides lookup over the built-in SKU set.
type Catalog struct {
	byID map[string]SKU
	all  []SKU
}

// New returns a Catalog populated with the built-in SKU list.
func New() *Catalog {
	c := &Catalog{byID: make(map[string]SKU)}
	for _, s := range defaultSKUs {
		c.byID[strings.ToLower(s.ID)] = s
		c.all = append(c.all, s)
	}
	return c
}

// Lookup returns the SKU matching id (case-insensitive).
func (c *Catalog) Lookup(id string) (SKU, bool) {
	s, ok := c.byID[strings.ToLower(id)]
	return s, ok
}

// All returns the full SKU list.
func (c *Catalog) All() []SKU { return append([]SKU(nil), c.all...) }
