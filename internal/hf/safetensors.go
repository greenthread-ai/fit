package hf

import "encoding/json"

// SafetensorsIndex is the parsed model.safetensors.index.json. Only the
// authoritative total_size is required; weight_map is kept for richer
// param accounting if a family handler needs it.
type SafetensorsIndex struct {
	Metadata  IndexMetadata     `json:"metadata"`
	WeightMap map[string]string `json:"weight_map,omitempty"`
}

type IndexMetadata struct {
	TotalSize json.Number `json:"total_size"`
}

// TotalBytes returns metadata.total_size as int64. Returns 0 if absent.
func (s *SafetensorsIndex) TotalBytes() int64 {
	if s == nil {
		return 0
	}
	if v, err := s.Metadata.TotalSize.Int64(); err == nil {
		return v
	}
	return 0
}
