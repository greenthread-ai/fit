package hf

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"golang.org/x/sync/errgroup"
)

// Client fetches model metadata from the HuggingFace Hub.
type Client struct {
	BaseURL    string
	HTTP       *http.Client
	DefaultTok string
	Cache      Cache
}

// New constructs a Client. apiBase defaults to https://huggingface.co.
func New(apiBase, defaultToken string, cache Cache) *Client {
	if apiBase == "" {
		apiBase = "https://huggingface.co"
	}
	if cache == nil {
		cache = NewMemoryCache(10000)
	}
	return &Client{
		BaseURL:    strings.TrimRight(apiBase, "/"),
		HTTP:       &http.Client{Timeout: 30 * time.Second},
		DefaultTok: defaultToken,
		Cache:      cache,
	}
}

// Fetch returns parsed metadata for hfID@revision. Token is request-scoped
// and never persisted in the cache key.
//
// If the cache already holds the resolved commit_sha, all network IO is
// skipped.
func (c *Client) Fetch(ctx context.Context, hfID, revision, token string) (*ModelMetadata, error) {
	if revision == "" {
		revision = "main"
	}
	if token == "" {
		token = c.DefaultTok
	}

	// 1. Resolve repo metadata + commit_sha. Always required to know the cache key.
	repo, err := c.fetchRepo(ctx, hfID, revision, token)
	if err != nil {
		return nil, err
	}
	cacheKey := hfID + "@" + repo.SHA
	if cached, ok := c.Cache.Get(cacheKey); ok {
		return cached, nil
	}

	// 2. Concurrent fetch of config.json and safetensors index.
	var cfg HFConfig
	var idx SafetensorsIndex
	var idxOK bool
	var weightsBytes int64

	g, gctx := errgroup.WithContext(ctx)
	g.Go(func() error {
		return c.fetchJSON(gctx, hfID, repo.SHA, "config.json", token, &cfg)
	})
	g.Go(func() error {
		err := c.fetchJSON(gctx, hfID, repo.SHA, "model.safetensors.index.json", token, &idx)
		if err == nil {
			idxOK = true
			weightsBytes = idx.TotalBytes()
			return nil
		}
		// Single-shard repos lack the index — fall back to HEAD model.safetensors.
		if errors.Is(err, errNotFound) {
			sz, herr := c.head(gctx, hfID, repo.SHA, "model.safetensors", token)
			if herr == nil {
				weightsBytes = sz
				return nil
			}
			// pytorch_model.bin fallback for older repos.
			sz, herr = c.head(gctx, hfID, repo.SHA, "pytorch_model.bin", token)
			if herr == nil {
				weightsBytes = sz
				return nil
			}
			return nil // tolerate; caller can fall back to param-count math
		}
		return err
	})
	if err := g.Wait(); err != nil {
		return nil, err
	}

	mm := &ModelMetadata{
		HFID:              hfID,
		CommitSHA:         repo.SHA,
		Config:            &cfg,
		WeightsBytesTotal: weightsBytes,
		Gated:             repo.gatedString(),
		Private:           repo.Private,
		IsPooling:         repo.isPooling(),
	}
	if idxOK {
		mm.SfIndex = &idx
	}
	c.Cache.Put(cacheKey, mm)
	return mm, nil
}

// repoInfo is the subset of /api/models/{repo}/revision/{rev} we use.
//
// HF returns `gated` as either bool (false) or string ("auto"/"manual"),
// so we accept it as raw JSON and normalize at use-time.
type repoInfo struct {
	SHA      string          `json:"sha"`
	Gated    json.RawMessage `json:"gated"`
	Private  bool            `json:"private"`
	Tags     []string        `json:"tags"`
	Siblings []sibling       `json:"siblings"`
}

type sibling struct {
	RFilename string `json:"rfilename"`
}

// poolingMarkers are repo file paths that identify a sentence-transformers /
// pooling (embedding) checkpoint. Such repos frequently report a generative
// architectures[0] (e.g. Qwen3-Embedding → Qwen3ForCausalLM), so the file
// layout is the reliable signal.
var poolingMarkers = []string{
	"modules.json",
	"config_sentence_transformers.json",
	"sentence_bert_config.json",
	"1_Pooling/config.json",
}

// isPooling reports whether the repo looks like an embedding/pooling model,
// from its file list or the sentence-transformers tag.
func (r *repoInfo) isPooling() bool {
	if slices.Contains(r.Tags, "sentence-transformers") {
		return true
	}
	for _, s := range r.Siblings {
		for _, m := range poolingMarkers {
			if s.RFilename == m || strings.HasPrefix(s.RFilename, "1_Pooling/") {
				return true
			}
		}
	}
	return false
}

// gatedString normalizes the polymorphic gated field to a string.
// Returns "" for false / null / missing; "auto" or "manual" otherwise.
func (r *repoInfo) gatedString() string {
	if len(r.Gated) == 0 {
		return ""
	}
	var s string
	if err := json.Unmarshal(r.Gated, &s); err == nil {
		return s
	}
	var b bool
	if err := json.Unmarshal(r.Gated, &b); err == nil {
		if b {
			return "auto"
		}
		return ""
	}
	return ""
}

func (c *Client) fetchRepo(ctx context.Context, hfID, rev, tok string) (*repoInfo, error) {
	url := fmt.Sprintf("%s/api/models/%s/revision/%s", c.BaseURL, hfID, rev)
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, &FetchError{Stage: "repo_info", Err: err}
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return nil, &FetchError{Stage: "repo_info", Status: resp.StatusCode, Err: errNotFound}
	}
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return nil, &FetchError{Stage: "repo_info", Status: resp.StatusCode, Err: errGated}
	}
	if resp.StatusCode/100 != 2 {
		return nil, &FetchError{Stage: "repo_info", Status: resp.StatusCode}
	}
	var ri repoInfo
	if err := json.NewDecoder(resp.Body).Decode(&ri); err != nil {
		return nil, &FetchError{Stage: "repo_info", Err: err}
	}
	if ri.SHA == "" {
		// Some endpoints return commit object form.
		var alt struct {
			SHA string `json:"_id"`
		}
		_ = json.NewDecoder(resp.Body).Decode(&alt)
		if alt.SHA != "" {
			ri.SHA = alt.SHA
		} else {
			ri.SHA = rev
		}
	}
	return &ri, nil
}

func (c *Client) fetchJSON(ctx context.Context, hfID, sha, file, tok string, dst any) error {
	url := fmt.Sprintf("%s/%s/resolve/%s/%s", c.BaseURL, hfID, sha, file)
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return &FetchError{Stage: "fetch_" + file, Err: err}
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusNotFound {
		return &FetchError{Stage: "fetch_" + file, Status: 404, Err: errNotFound}
	}
	if resp.StatusCode/100 != 2 {
		return &FetchError{Stage: "fetch_" + file, Status: resp.StatusCode}
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return &FetchError{Stage: "fetch_" + file, Err: err}
	}
	if err := json.Unmarshal(body, dst); err != nil {
		return &FetchError{Stage: "fetch_" + file, Err: err}
	}
	return nil
}

// head returns the Content-Length of file or an error.
func (c *Client) head(ctx context.Context, hfID, sha, file, tok string) (int64, error) {
	url := fmt.Sprintf("%s/%s/resolve/%s/%s", c.BaseURL, hfID, sha, file)
	req, _ := http.NewRequestWithContext(ctx, http.MethodHead, url, nil)
	if tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("HEAD %s: %d", url, resp.StatusCode)
	}
	return resp.ContentLength, nil
}

// Sentinel errors and error type.
var (
	errNotFound = errors.New("hf: not found")
	errGated    = errors.New("hf: gated or unauthorized")
)

// FetchError annotates an HF fetch failure with which stage it happened in.
type FetchError struct {
	Stage  string
	Status int
	Err    error
}

func (e *FetchError) Error() string {
	if e.Err != nil {
		return fmt.Sprintf("hf %s (status=%d): %v", e.Stage, e.Status, e.Err)
	}
	return fmt.Sprintf("hf %s: status=%d", e.Stage, e.Status)
}

func (e *FetchError) Unwrap() error { return e.Err }

// IsNotFound reports whether err is a 404 from the Hub.
func IsNotFound(err error) bool { return errors.Is(err, errNotFound) }

// IsGated reports whether err is a 401/403 from the Hub.
func IsGated(err error) bool { return errors.Is(err, errGated) }
