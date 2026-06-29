package hf

import (
	"container/list"
	"sync"
)

// Cache holds parsed model metadata keyed by repo_id@commit_sha.
//
// Implementation is an in-memory LRU bounded by entry count. Entries are
// immutable (HF revisions are content-addressed), so they never expire.
// Backend is an interface to allow a Redis-backed swap later.
type Cache interface {
	Get(key string) (*ModelMetadata, bool)
	Put(key string, m *ModelMetadata)
}

// ModelMetadata is the cached, parsed result of all HF fetches for a repo.
type ModelMetadata struct {
	HFID              string
	CommitSHA         string
	Config            *HFConfig
	SfIndex           *SafetensorsIndex
	WeightsBytesTotal int64
	// Gated is the HF "gated" flag. The Hub returns this as either a bool
	// (false) or a string ("auto" / "manual"); we keep it as a string so
	// both forms round-trip cleanly. Empty string == not gated.
	Gated   string
	Private bool
	// IsPooling is set when the repo carries sentence-transformers markers
	// (modules.json / 1_Pooling/) or a pooling-mode signal, indicating the
	// checkpoint is served as an embedding model rather than a generator.
	// Many embedding repos (Qwen3-Embedding) report a generative
	// architectures[0] (Qwen3ForCausalLM), so this is the reliable signal.
	IsPooling bool
}

// MemoryCache is an in-memory LRU implementation of Cache.
type MemoryCache struct {
	mu       sync.Mutex
	maxItems int
	ll       *list.List
	items    map[string]*list.Element
}

type lruEntry struct {
	key string
	val *ModelMetadata
}

// NewMemoryCache returns a Cache bounded by maxItems entries.
func NewMemoryCache(maxItems int) *MemoryCache {
	if maxItems <= 0 {
		maxItems = 10000
	}
	return &MemoryCache{
		maxItems: maxItems,
		ll:       list.New(),
		items:    make(map[string]*list.Element),
	}
}

// Get returns the cached metadata for key, if present.
func (c *MemoryCache) Get(key string) (*ModelMetadata, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		c.ll.MoveToFront(el)
		return el.Value.(*lruEntry).val, true
	}
	return nil, false
}

// Put inserts metadata into the cache, evicting the LRU entry if needed.
func (c *MemoryCache) Put(key string, m *ModelMetadata) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.items[key]; ok {
		c.ll.MoveToFront(el)
		el.Value.(*lruEntry).val = m
		return
	}
	el := c.ll.PushFront(&lruEntry{key: key, val: m})
	c.items[key] = el
	if c.ll.Len() > c.maxItems {
		oldest := c.ll.Back()
		if oldest != nil {
			c.ll.Remove(oldest)
			delete(c.items, oldest.Value.(*lruEntry).key)
		}
	}
}
