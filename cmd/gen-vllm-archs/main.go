// gen-vllm-archs scrapes vLLM's model_executor/models/registry.py and emits
// internal/model/vllm_archs.go — a categorized snapshot of every architecture
// vLLM currently dispatches.
//
// Categorization is name-based heuristic: nothing fancy, but good enough to
// give every supported architecture *some* family handler so requests don't
// hit "ARCH_NOT_SUPPORTED" for known-good models.
//
// Refresh with:
//
//	go run ./cmd/gen-vllm-archs > internal/model/vllm_archs.go
//
// or:
//
//	go generate ./internal/model/...
package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"regexp"
	"sort"
	"strings"
)

const registryURL = "https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/registry.py"

func main() {
	src, err := loadSource()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	textArchs := extractDictKeys(src, "_TEXT_GENERATION_MODELS")
	mmArchs := extractDictKeys(src, "_MULTIMODAL_MODELS")

	categorized := categorize(textArchs, mmArchs)

	out := os.Stdout
	fmt.Fprint(out, header)
	for _, name := range []string{
		"Dense", "MoE", "MLAMoE", "HybridSSM",
		"MultimodalVision", "MultimodalAudio", "MultimodalOmni",
		"AudioEncDec",
	} {
		fmt.Fprintf(out, "\nvar Arch%s = []string{\n", name)
		for _, a := range categorized[name] {
			fmt.Fprintf(out, "\t%q,\n", a)
		}
		fmt.Fprintln(out, "}")
	}
}

func loadSource() (string, error) {
	// Prefer a local cache for offline runs.
	if data, err := os.ReadFile("/tmp/vllm_registry.py"); err == nil {
		return string(data), nil
	}
	resp, err := http.Get(registryURL)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	return string(body), nil
}

// extractDictKeys finds the named Python dict literal and returns its keys.
// Tolerant of multi-line entries; we only need the keys.
var keyRE = regexp.MustCompile(`(?m)^\s*"([A-Za-z][A-Za-z0-9_]*)":`)

func extractDictKeys(src, dictName string) []string {
	idx := strings.Index(src, dictName+" = {")
	if idx < 0 {
		return nil
	}
	src = src[idx:]
	end := strings.Index(src, "\n}")
	if end < 0 {
		end = len(src)
	}
	src = src[:end]

	matches := keyRE.FindAllStringSubmatch(src, -1)
	seen := map[string]bool{}
	var out []string
	for _, m := range matches {
		if !seen[m[1]] {
			seen[m[1]] = true
			out = append(out, m[1])
		}
	}
	return out
}

// categorize bins each architecture into a family by name pattern.
func categorize(text, mm []string) map[string][]string {
	bins := map[string][]string{}
	add := func(family, arch string) { bins[family] = append(bins[family], arch) }

	for _, a := range text {
		add(textFamily(a), a)
	}
	for _, a := range mm {
		add(mmFamily(a), a)
	}

	for k := range bins {
		sort.Strings(bins[k])
	}
	return bins
}

// textFamily classifies a text-generation architecture string.
func textFamily(a string) string {
	la := strings.ToLower(a)
	switch {
	case strings.HasPrefix(la, "deepseekv2") || strings.HasPrefix(la, "deepseekv3") ||
		strings.HasPrefix(la, "deepseekv4") || strings.HasPrefix(la, "deepseekv32") ||
		strings.Contains(la, "mlafor") ||
		// DeepSeek Sparse Attention MoE variants (GLM-5.2 GlmMoeDsaForCausalLM, etc).
		strings.Contains(la, "moedsa") || strings.Contains(la, "dsafor"):
		return "MLAMoE"
	case strings.Contains(la, "moe") ||
		strings.Contains(la, "mixtral") ||
		strings.Contains(la, "dbrx") ||
		strings.Contains(la, "gptoss") ||
		strings.Contains(la, "olmoe") ||
		strings.Contains(la, "qwen2moe") ||
		strings.Contains(la, "qwen3moe") ||
		strings.Contains(la, "phimoe") ||
		strings.Contains(la, "arctic") ||
		strings.Contains(la, "deepseekfor"):
		return "MoE"
	case strings.Contains(la, "mamba") ||
		strings.Contains(la, "jamba") ||
		strings.Contains(la, "hybrid") ||
		strings.Contains(la, "falconh1") ||
		strings.Contains(la, "bamba") ||
		strings.Contains(la, "plamo2") ||
		strings.Contains(la, "plamo3") ||
		strings.Contains(la, "nemotronh") ||
		strings.Contains(la, "zamba") ||
		strings.Contains(la, "qwen3next"):
		return "HybridSSM"
	default:
		return "Dense"
	}
}

// mmFamily classifies a multimodal architecture.
func mmFamily(a string) string {
	la := strings.ToLower(a)
	switch {
	case strings.HasPrefix(la, "whisper") || la == "cohereasrforconditionalgeneration":
		return "AudioEncDec"
	case strings.Contains(la, "omni"):
		return "MultimodalOmni"
	case strings.Contains(la, "audio") ||
		strings.Contains(la, "asr") ||
		strings.Contains(la, "voxtral") ||
		strings.Contains(la, "ultravox") ||
		strings.Contains(la, "kimiaudio") ||
		strings.Contains(la, "moonshotkimia") ||
		strings.Contains(la, "midashenglm") ||
		strings.Contains(la, "musicflamingo") ||
		strings.Contains(la, "audioflamingo") ||
		strings.Contains(la, "fireredasr") ||
		strings.Contains(la, "fireredlid") ||
		strings.Contains(la, "funasr") ||
		strings.Contains(la, "funaudiochat") ||
		strings.Contains(la, "glmasr") ||
		strings.Contains(la, "granitespeech"):
		return "MultimodalAudio"
	default:
		return "MultimodalVision"
	}
}

const header = `// Code generated by cmd/gen-vllm-archs. DO NOT EDIT.
//
// Snapshot of vLLM's model_executor/models/registry.py at the time of
// generation. Refresh by running:
//
//	go generate ./internal/model/...
//
// Categorization is name-pattern based; manual overrides for specific
// architectures live in family.go's Registry constructor.

package model
`
