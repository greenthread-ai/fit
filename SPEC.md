# `fit` — Build Spec

A stateless Go HTTP microservice that takes a HuggingFace model ID, a workload description, and a snapshot of GPU inventory, and returns a ranked list of valid vLLM deployment configurations.

This service does **not** schedule, deploy, or talk to a cluster. It is a pure planner: given inputs, it computes valid `(quantization, parallelism, batching, placement)` tuples that fit and meet the SLO, and ranks them. The caller (your orchestrator/scheduler) is responsible for everything else.

---

## 1. Scope

### 1.1 In scope (v1)

- HuggingFace model introspection via the public Hub API (config.json, safetensors index, model card).
- Dense LLMs (Llama, Mistral, Qwen, Gemma, Phi, etc.).
- MoE LLMs with both TP-sharded experts and expert-parallel (EP) topologies (Mixtral, Qwen-MoE, GPT-OSS, DeepSeek family).
- MLA models with their distinct KV cache geometry (DeepSeek V2/V3/R1).
- Multimodal: vision (LLaVA, Qwen-VL, Pixtral, InternVL, etc.) and audio (Whisper-derivative encoders, Qwen-Audio, etc.).
- Sliding window attention (Mistral, Gemma) and hybrid SSM/attention models (Jamba, Qwen3-hybrid).
- Quantization options: bf16, fp16, fp8, int8, AWQ, GPTQ, compressed-tensors. KV cache dtype independently choosable (auto, fp8, int8).
- Tensor Parallel, Pipeline Parallel, Expert Parallel, Data Parallel topology search.
- Throughput estimation (TTFT, TPOT, aggregate decode tok/s) via a roofline model calibrated against vLLM telemetry.
- Verdict: `feasible` or `infeasible` with explicit reasons. No "compromised" middle ground — if the best config misses SLO, it goes in `rejected_configurations`.

### 1.2 Out of scope (v1)

- Any cluster mutation, scheduling, deployment, or health-checking.
- Inference engines other than vLLM (no TGI, SGLang, TensorRT-LLM, llama.cpp).
- GGUF / quantized formats outside the HF safetensors ecosystem.
- CPU offload, NVMe offload, disaggregated prefill/decode.
- LoRA adapter memory (additive, easy to bolt on in v1.1).
- Speculative decoding (draft + target memory).
- Cost / $/token modeling.
- Persistent state beyond a model-metadata cache.

### 1.3 Non-goals

- Perfect accuracy. Target ~10% error on weights+KV memory, ~25% on activations+overhead, ~30% on throughput. The estimator output is a *plan*, not a guarantee.
- Replacing benchmarking. We predict; we don't measure.

---

## 2. API contract

Single endpoint. Stateless. JSON in, JSON out.

```
POST /api/v1/plan
Content-Type: application/json
```

Auxiliary endpoints:

```
GET  /api/v1/healthz                       # liveness
GET  /api/v1/readyz                        # readiness (HF reachable, catalog loaded)
GET  /api/v1/gpus                          # built-in GPU SKU catalog
GET  /api/v1/models/{repo_id}/profile      # model introspection only, no planning
```

### 2.1 Request schema

```json
{
  "model": {
    "hf_id": "meta-llama/Llama-3.3-70B-Instruct",
    "revision": "main",
    "hf_token": "hf_xxx"
  },

  "workload": {
    "max_concurrent_requests": 32,
    "max_context_length": 8192,
    "avg_input_tokens": 1000,
    "avg_output_tokens": 500,

    "multimodal": {
      "avg_images_per_request": 0,
      "avg_image_tokens_per_image": 576,
      "max_images_per_request": 4,
      "avg_audio_seconds_per_request": 0,
      "max_audio_seconds_per_request": 30
    },

    "slo": {
      "target_ttft_p95_ms": 1000,
      "target_tpot_p95_ms": 60,
      "target_decode_tps_per_user": 30
    }
  },

  "constraints": {
    "allowed_quantizations": ["bf16", "fp8", "awq", "gptq"],
    "allowed_kv_cache_dtypes": ["auto", "fp8"],
    "max_tensor_parallel": 8,
    "max_pipeline_parallel": 2,
    "max_data_parallel": 8,
    "allow_cross_node_parallelism": false,
    "allow_kv_head_replication": false,
    "min_gpu_memory_utilization": 0.85,
    "max_gpu_memory_utilization": 0.95,
    "framework_overhead_gb": 2.0,
    "max_results": 10,
    "ranking_weights": {
      "fewest_gpus": 0.3,
      "highest_throughput": 0.4,
      "most_headroom": 0.2,
      "lowest_latency": 0.1
    }
  },

  "inventory": {
    "nodes": [
      {
        "name": "node-01",
        "interconnect": "nvlink",
        "intra_node_bandwidth_gbps": 900,
        "inter_node_bandwidth_gbps": 25,
        "gpus": [
          {
            "id": "node-01-gpu-0",
            "model": "H100-SXM5",
            "memory_total_gb": 80,
            "memory_free_gb": 80,
            "bandwidth_gbps": 3350,
            "fp16_tflops": 989,
            "fp8_tflops": 1979,
            "in_use": false
          }
        ]
      }
    ]
  }
}
```

**Required fields:** `model.hf_id`, `workload.max_concurrent_requests`, `workload.max_context_length`, `inventory.nodes[].gpus[]` with at least `id`, `model`, `memory_total_gb`, `memory_free_gb`.

**GPU spec resolution:** if the caller provides only `model` and memory, the service looks up the rest from its built-in SKU catalog. If `model` is unknown and bandwidth/FLOPS are missing, the GPU is excluded from planning and listed in `warnings`.

**Workload defaults:** if `avg_input_tokens` / `avg_output_tokens` are omitted, the service assumes `avg = max_context_length / 2` and a 50/50 input/output split. If `multimodal` is omitted on a multimodal model, the service assumes 1 image per request at the model's native resolution.

**Interconnect values:** `nvlink` | `nvswitch` | `pcie` | `infiniband` | `ethernet`. Used to gate TP placement decisions.

### 2.2 Response schema

```json
{
  "model_profile": {
    "hf_id": "meta-llama/Llama-3.3-70B-Instruct",
    "commit_sha": "abc123...",
    "architecture": "LlamaForCausalLM",
    "family": "dense_llm",
    "params_total": 70553706496,
    "params_active_per_token": 70553706496,
    "num_layers": 80,
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_kv_heads": 8,
    "head_dim": 128,
    "intermediate_size": 28672,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
    "torch_dtype": "bfloat16",
    "native_quantization": null,
    "sliding_window": null,
    "attention_type": "gqa",
    "moe": null,
    "multimodal": null,
    "supported_quantizations_inferred": ["bf16", "fp8", "awq", "gptq", "int8"]
  },

  "verdict": "feasible",

  "configurations": [
    {
      "rank": 1,
      "score": 0.94,
      "meets_slo": true,
      "placement": {
        "nodes": ["node-01"],
        "gpu_ids": ["node-01-gpu-0", "node-01-gpu-1"],
        "tensor_parallel": 2,
        "pipeline_parallel": 1,
        "expert_parallel": 1,
        "data_parallel": 1
      },
      "engine_config": {
        "quantization": "fp8",
        "kv_cache_dtype": "fp8",
        "max_model_len": 8192,
        "max_num_seqs": 32,
        "max_num_batched_tokens": 2048,
        "enable_chunked_prefill": true,
        "gpu_memory_utilization": 0.92,
        "enforce_eager": false,
        "enable_prefix_caching": true
      },
      "memory_per_gpu_gb": {
        "weights": 35.2,
        "kv_cache_reserved": 18.5,
        "activations_peak": 3.0,
        "framework_overhead": 2.0,
        "total_used": 58.7,
        "total_capacity": 80.0,
        "headroom": 21.3,
        "utilization_pct": 73.4
      },
      "performance_estimate": {
        "ttft_ms_p50": 180,
        "ttft_ms_p95": 320,
        "tpot_ms_p50": 18,
        "tpot_ms_p95": 35,
        "decode_tokens_per_sec_per_user": 55,
        "decode_tokens_per_sec_aggregate": 1760,
        "max_concurrent_users_at_avg_context": 48,
        "max_concurrent_users_at_full_context": 32,
        "bottleneck": "memory_bandwidth",
        "confidence": "medium"
      },
      "vllm_command": "vllm serve meta-llama/Llama-3.3-70B-Instruct --tensor-parallel-size 2 --quantization fp8 --kv-cache-dtype fp8 --max-model-len 8192 --max-num-seqs 32 --max-num-batched-tokens 2048 --enable-chunked-prefill --gpu-memory-utilization 0.92"
    }
  ],

  "rejected_configurations": [
    {
      "summary": "1× H100-80GB, bf16, TP=1",
      "reason_code": "OOM_WEIGHTS",
      "reason": "Weight memory 140.0 GB exceeds GPU capacity 80.0 GB"
    },
    {
      "summary": "2× H100-80GB, bf16, TP=2",
      "reason_code": "OOM_KV_CACHE",
      "reason": "KV budget (3.5 GB/GPU) supports only 4 concurrent users at 8192 ctx; workload requires 32"
    },
    {
      "summary": "4× H100-80GB, bf16, TP=4",
      "reason_code": "SLO_MISS_TPOT",
      "reason": "Estimated TPOT p95 (78 ms) exceeds target (60 ms)"
    },
    {
      "summary": "3× H100-80GB, TP=3",
      "reason_code": "INVALID_TOPOLOGY",
      "reason": "num_kv_heads (8) not divisible by tensor_parallel_size (3)"
    }
  ],

  "warnings": [
    "GPU node-02-gpu-3 has unknown SKU 'RTX-PRO-6000-Blackwell'; excluded from planning."
  ],

  "diagnostics": {
    "search_space_total": 387,
    "search_space_valid_topology": 124,
    "search_space_fit_memory": 18,
    "search_space_meets_slo": 12,
    "estimator_version": "0.3.1",
    "calibration_data_source": "vllm-0.10.x",
    "elapsed_ms": 47
  }
}
```

### 2.3 Verdict values

| Verdict | Meaning |
|---|---|
| `feasible` | At least one configuration fits and meets all SLOs. |
| `infeasible_oom` | No topology can hold weights + KV in available GPUs at any quantization. |
| `infeasible_slo` | Configs fit memory-wise, but none meet the SLO targets. |
| `infeasible_topology` | Cluster shape cannot support required parallelism (e.g., model needs TP=8 but largest node has 4 GPUs and cross-node TP is disallowed). |
| `model_unsupported` | Architecture not recognized or not on vLLM's supported list. |
| `model_unreachable` | HuggingFace fetch failed (gated without token, 404, network). |

### 2.4 Reason codes for rejected configurations

| Code | Meaning |
|---|---|
| `OOM_WEIGHTS` | Weight memory alone exceeds available per-GPU capacity. |
| `OOM_KV_CACHE` | KV budget can't sustain `max_concurrent_requests` at requested context. |
| `OOM_ACTIVATIONS` | Predicted activation peak exceeds remaining budget. |
| `INVALID_TOPOLOGY` | Divisibility constraints (heads, KV heads, experts, layers) not satisfied. |
| `INTERCONNECT_TOO_SLOW` | TP/EP requires NVLink-class bandwidth; only PCIe available. |
| `SLO_MISS_TTFT` | Estimated TTFT exceeds target. |
| `SLO_MISS_TPOT` | Estimated TPOT exceeds target. |
| `SLO_MISS_THROUGHPUT` | Per-user decode tok/s below target. |
| `QUANTIZATION_UNSUPPORTED` | Model architecture doesn't support requested quant in vLLM. |
| `MIXED_GPU_GROUP` | TP group would span GPUs with different memory/SKU. |
| `CROSS_NODE_TP_DISABLED` | TP would span nodes; caller disabled this. |
| `GPU_IN_USE` | All candidate GPUs are flagged `in_use`. |

---

## 3. Model introspection

### 3.1 What we fetch from HuggingFace

For every plan request, the service fetches (with caching, see §3.4):

1. `GET https://huggingface.co/api/models/{repo_id}/revision/{revision}` — repo metadata, sibling files, gated/private flags, commit SHA.
2. `GET https://huggingface.co/{repo_id}/resolve/{commit_sha}/config.json` — architecture config.
3. `GET https://huggingface.co/{repo_id}/resolve/{commit_sha}/model.safetensors.index.json` — shard map and `metadata.total_size` (authoritative byte count). If absent, the repo is single-shard; we fall back to a HEAD on `model.safetensors`.
4. *(Multimodal only)* `GET preprocessor_config.json` and `processor_config.json` for image/audio preprocessing details (resolution, patch size, mel bins).
5. *(Optional)* The first 8 + N bytes of each safetensors shard via HTTP `Range` requests, to read the JSON header and get exact per-tensor shapes. Only invoked when `config.json` is ambiguous about parameter counts (some MoE variants).

We send `Authorization: Bearer {hf_token}` when the caller supplies one. Token is never logged or cached.

### 3.2 Architecture classification

Resolution is **config-shape first, allowlist second** (`model.Registry.HandlerFor`).
The arch-name allowlist alone is brittle: vendors rename classes (GLM-5.2's
`GlmMoeDsaForCausalLM` is MLA+DSA but name-sorts into MoE), reuse a generic
class for a different runner (Qwen3-Embedding ships `Qwen3ForCausalLM` but runs
pooling), or land a hybrid model in the Dense bin (MiniMax-M1). So for text
models we override the allowlist from the config's *attention shape*:

| Signal in `config.json` (or nested `text_config`) | Family | Notes |
|---|---|---|
| sentence-transformers repo markers (`modules.json`, `1_Pooling/`) or pooling tag | `embedding_llm` | Prefill-only; no decode KV, no TPOT/decode SLO. Wins over arch string. |
| `kv_lora_rank>0`, or `qk_rope_head_dim`+`qk_nope_head_dim`, or `model_type` ∈ {`deepseek_v4`,`glm_moe_dsa`} | `mla_moe_llm` | MLA latent KV (§4.3). DeepSeek V4 omits `kv_lora_rank` → `head_dim` is the latent. `index_*` ⇒ DSA. |
| `attn_type_list` contains 0, or `layer_types`/`linear_*_head_dim`/`full_attention_interval` | `hybrid_linear_llm` | Lightning/Gated-DeltaNet. Growing KV only on full-attn layers + fixed linear state (MiniMax Text-01/M1, Qwen3-Next/3.5). |
| `mamba_d_state`/`ssm_state_size` present, or `layer_types` with SSM split | `hybrid_ssm_llm` | Mamba/SSM fixed conv+state per request. |
| `n_routed_experts`/`num_local_experts`/`num_experts > 0` (not caught above) | `moe_llm` | Catches MoE in the Dense bin (MiniMax-M2). |
| `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen3ForCausalLM`, ... | `dense_llm` | Standard GQA decoder. |
| `DeepseekV2/V3/V4ForCausalLM`, `KimiK2`(=`DeepseekV3ForCausalLM`) | `mla_moe_llm` | MLA attention + MoE. KV cache math is *different* (§4.3). |
| `Llava*`, `Qwen2VLForConditionalGeneration`, `InternVLChatModel`, ... | `multimodal_vision_llm` | Vision + LLM. Allowlist-only; text overrides do **not** apply. |
| `WhisperForConditionalGeneration` | `audio_encoder_decoder` | Encoder–decoder. |
| `Qwen2AudioForConditionalGeneration` | `multimodal_audio_llm` | Audio + LLM. |
| Unknown arch, but valid decoder dims | `dense_llm`/`moe_llm` | Config-shape fallback instead of `model_unsupported`. |

Multimodal/audio/omni/enc-dec families are **never** re-routed by the text
overrides. The allowlist is still generated from vLLM's [Supported Models]
(https://docs.vllm.ai/en/latest/models/supported_models.html) registry via
`cmd/gen-vllm-archs`, but is now a fallback, not the sole source of truth.

### 3.3 Quantization detection

If `config.quantization_config` is present:
- `quant_method` ∈ {`awq`, `gptq`, `fp8`, `compressed-tensors`, `bitsandbytes`} → repo is pre-quantized.
- Record `bits`, `group_size`, scheme as part of `model_profile.native_quantization`.

When pre-quantized, the only meaningful weights dtype for planning is the native one. Other quantizations are excluded from the search (we don't re-quantize on the fly).

### 3.4 Caching

- Model metadata cache keyed by `{repo_id}@{commit_sha}`. Cache entries never expire (immutable by content addressing).
- LRU bound by entry count (default 10,000) or total bytes (default 1 GB).
- Cache backend interface so it can be swapped: in-memory `sync.Map` for the default binary, Redis for HA deployments.

---

## 4. Memory estimator

### 4.1 The budget

For each GPU in a planned topology, the memory accounting is:

```
available = memory_free_gb × gpu_memory_utilization
used = weights_per_gpu
     + kv_cache_reserved_per_gpu
     + activations_peak_per_gpu
     + framework_overhead_per_gpu
fits = used ≤ available
headroom = available − used
```

This mirrors vLLM's own startup-time accounting, which logs the four buckets separately.

### 4.2 Weights

```
weights_bytes_total = params_total × bytes_per_param(quantization)
```

**Quantization byte sizes:**

| Quant | Bytes/param | Notes |
|---|---|---|
| `bf16`, `fp16` | 2.0 | Default. |
| `fp8` | 1.0 | E4M3 or E5M2; same memory either way. |
| `int8` | 1.0 | |
| `awq`, `gptq` (4-bit) | 0.5 | Plus ~10% for scales/zero-points; see correction below. |
| `awq`, `gptq` (8-bit) | 1.0 | Plus ~5% for scales. |
| `int3` (rare) | 0.375 | |

**Correction for non-quantized layers:** embeddings, lm_head, and layernorms are usually kept in original dtype even when weights are quantized. Apply per-architecture:

```
weights_bytes = quantized_linear_params × bytes_per_param(q)
              + unquantized_params × bytes_per_param(native_dtype)
```

For most decoder-only LLMs, unquantized = `vocab_size × hidden_size × 2` (embeddings) + `vocab_size × hidden_size × 2` (lm_head, if not tied) + small layernorm contribution. This is 1–4% of total for 7B+ models.

**Per-GPU after parallelism:**

```
weights_per_gpu = weights_bytes / (TP × PP)
```

For MoE with expert parallel:

```
non_expert_params_bytes = ... (attention QKV, output, embed, lm_head, shared experts, ...)
expert_params_bytes = num_experts × params_per_expert × bytes_per_param

weights_per_gpu = non_expert_params_bytes / TP
                + expert_params_bytes / (EP × TP_within_expert)
```

vLLM's modern MoE path uses `TP=1, DP=N, EP=N` for many MoE models; the solver handles this by allowing `TP_within_expert = 1` when EP is enabled.

### 4.3 KV cache

**Standard GQA/MHA:**

```
kv_per_token_bytes = 2 × num_layers × num_kv_heads × head_dim × kv_dtype_bytes
```

(The `2` is for K and V.) Independent of weight quantization. `kv_dtype_bytes` is from `kv_cache_dtype`:

| `kv_cache_dtype` | Bytes |
|---|---|
| `auto` | Same as weights or model native dtype, typically 2. |
| `fp8` | 1.0 |
| `int8` | 1.0 |

**Per-GPU with TP:**

```
if TP ≤ num_kv_heads:
    kv_per_token_per_gpu = kv_per_token / TP
else:
    if allow_kv_head_replication:
        kv_per_token_per_gpu = kv_per_token / num_kv_heads  # then replicated
    else:
        reject_config(INVALID_TOPOLOGY, "TP > num_kv_heads")
```

**Total KV reserved:**

```
kv_reserved_per_gpu = kv_per_token_per_gpu × max_model_len × max_num_seqs
```

This is the *worst case*. vLLM with paged attention only allocates as needed, but the planner reserves the worst case to guarantee no preemption under load.

**Sliding window attention** (Mistral, Gemma): cap the effective context per request:

```
effective_seq_len = min(max_model_len, sliding_window)
```

**MLA (DeepSeek V2/V3/V3.2, Kimi K2, GLM-5.2):**

```
kv_per_token_bytes = num_layers × (kv_lora_rank + qk_rope_head_dim) × kv_dtype_bytes
```

Read `kv_lora_rank` and `qk_rope_head_dim` from config (DeepSeek-V3: 512 and 64).
These are plumbed through `ModelProfile.MLA` — the handler no longer falls back
to a `head_dim+64` approximation. KV does **not** divide by TP (fully replicated
per device), which is why `TP=1, DP=N, EP=N` is the recommended mode.

*DeepSeek V4* (`deepseek_v4`) drops `kv_lora_rank`/`qk_nope_head_dim`/`v_head_dim`
and exposes only `head_dim` (512) as the compressed latent; the handler maps
`head_dim → kv_lora_rank` so the same formula applies (and never errors on the
missing classic fields).

**DSA — DeepSeek Sparse Attention** (`index_*` fields; V3.2-Exp, V4, GLM-5.2):
adds a small FP8 lightning-indexer cache (one MQA-style key per token):

```
dsa_index_bytes = num_layers × index_head_dim × 1   // FP8, regardless of kv_dtype
```

and caps long-context *attention compute* to `index_topk` attended tokens
(O(n·topk), reflected in the prefill TTFT term, §5).

**Hybrid linear attention** (MiniMax Text-01/M1, Qwen3-Next/3.5): only the
full-attention layers hold a growing KV cache; the linear (lightning / Gated
DeltaNet) layers each hold a fixed-size recurrent state per request. Count full
layers from `attn_type_list` (1 = full), `layer_types`, or
`full_attention_interval`:

```
kv_per_token_bytes = 2 × num_full_attn_layers × num_kv_heads × head_dim × kv_dtype_bytes
linear_state_per_layer = num_heads × head_dim² × dtype_bytes        // lightning
                       = value_heads × key_dim × value_dim × dtype  // gated deltanet (+ conv)
fixed_state_total = linear_state_per_layer × num_linear_layers × max_num_seqs
```

Treating these as dense GQA over all layers overestimates KV by the linear:full
ratio (≈8× for MiniMax-M1's 70:10 split).

**Hybrid SSM:** each Mamba layer holds a fixed-size conv+state per request (not
growing with seq_len). For each request:

```
ssm_state_per_layer = (d_inner × d_state + d_inner × d_conv) × dtype_bytes  // d_inner ≈ expand × hidden
ssm_state_total = ssm_state_per_layer × num_ssm_layers × max_num_seqs
```

Add this to the KV cache budget; the attention layers contribute as normal.

**Pooling / embedding models** (Qwen3-Embedding): run a single prefill forward
with no decode loop, so KV is bounded by *input* length, not `max_model_len`,
and decode/TPOT SLOs do not apply.

### 4.4 Activations

The hardest bucket to predict analytically. vLLM measures this empirically with a `profile_run` of `max_num_batched_tokens` tokens. Our analytical proxy:

```
activations_peak_per_gpu = max_num_batched_tokens × hidden_size × A_family × dtype_bytes / TP
                        + cuda_graph_overhead_per_gpu
```

`A_family` is a per-architecture-family constant from calibration (§9):

| Family | Initial `A` estimate | Notes |
|---|---|---|
| `dense_llm` | 18 | Covers QKV projections, attention buffers, FFN intermediate. |
| `moe_llm` | 22 | Router + top-k buffers add overhead. |
| `mla_moe_llm` | 24 | MLA decompression buffers. |
| `hybrid_linear_llm` | 20 | Lightning / Gated-DeltaNet state + full-attn layers. |
| `embedding_llm` | 14 | Prefill-only; no decode activation peak. |
| `multimodal_vision_llm` | 18 + vision tower activations | Vision tower has its own peak during image encoding (§7). |

`cuda_graph_overhead_per_gpu`:
- `enforce_eager=true` → 0
- `enforce_eager=false` → 0.5–2.0 GB depending on number of captured batch sizes.

### 4.5 Framework overhead

Floor of ~1.5–2.0 GB per GPU regardless of model. Covers:
- CUDA context (~300 MB)
- cuBLAS/cuDNN workspaces (~200–500 MB)
- NCCL communication buffers (scale with TP/PP/EP; ~200 MB at TP=2, ~1 GB at TP=8)
- FlashAttention workspace
- PyTorch allocator fragmentation

Calibrated value lives in `constants.json`. Caller can override with `constraints.framework_overhead_gb`.

---

## 5. Throughput estimator

Roofline-based. The decode phase of LLM inference is memory-bandwidth bound at any realistic batch size on modern GPUs; the prefill phase is compute-bound. We model them separately.

### 5.1 Decode (TPOT, sustained tok/s)

Per decode step, the engine reads all model weights (split across TP) plus the active KV cache for the current batch:

```
bytes_per_step = weights_bytes_per_gpu
               + kv_active_bytes_per_step

tpot_seconds = bytes_per_step / (gpu_bandwidth_bytes_per_sec × bandwidth_efficiency)
```

`kv_active_bytes_per_step` for batch size B at average context L:

```
kv_active = B × L × kv_per_token_per_gpu
```

For MoE, **only the active experts contribute to bandwidth**:

```
weights_bandwidth_term = (non_expert_weights / TP)
                       + (active_experts_per_token × expert_params × bytes_per_param) / TP_within_expert
```

`bandwidth_efficiency`:
- Default 0.7 for H100/H200 (vLLM achieves 60–80% of theoretical HBM bandwidth on dense models).
- 0.6 for A100.
- 0.5 for L40S / consumer cards (GDDR latency hurts).
- Per-family override from calibration.

**Aggregate decode throughput** at batch size B:

```
aggregate_tps = B / tpot_seconds        (for small B, memory-bound)
              ≈ min(memory_bound, compute_bound)

compute_bound_tps = (gpu_flops × flops_efficiency × TP × num_gpus) / (2 × params_active)
```

Crossover (the "ridge point") happens around B = 64–256 for 70B-class models on H100. The min() captures it.

### 5.2 Prefill (TTFT)

Prefill is FLOP-dominated:

```
prefill_flops = 2 × input_tokens × params_active
              + attention_flops(input_tokens, num_layers, num_attention_heads, head_dim)

attention_flops = 4 × input_tokens² × hidden_size × num_layers   # quadratic in seq_len

prefill_seconds = prefill_flops / (gpu_flops_per_sec × flops_efficiency × TP × num_gpus_doing_prefill)

ttft_p50 = prefill_seconds + queue_wait_p50
ttft_p95 = prefill_seconds + queue_wait_p95
```

For MoE: `params_active` is the activated count (e.g., 13B for Mixtral 8x7B), not total. This is the big throughput win for MoE prefill.

`flops_efficiency` defaults: 0.5 for H100 BF16, 0.6 for H100 FP8, 0.4 for A100, 0.3 for L40S.

`queue_wait` is the modeled wait time if `max_num_seqs` is already full. With chunked prefill enabled, this gets blended with decode time. Initial heuristic: at requested load, `queue_wait_p95 ≈ tpot × max_num_batched_tokens / max(1, idle_decode_slots)`. Refine via calibration.

### 5.3 Confidence

Each performance estimate reports `confidence`: `low` | `medium` | `high`.

- `high`: model family has ≥10 calibration data points within ±20% of the planned topology.
- `medium`: family is calibrated but this exact (TP, PP, quant) combo wasn't measured.
- `low`: model family wasn't in the calibration set; using generic constants.

---

## 6. Constraint solver

### 6.1 Search space

For each plan request:

```
for each q in allowed_quantizations:
  for each kv_dt in allowed_kv_cache_dtypes:
    for each (TP, PP, EP, DP) in valid_topologies(model, constraints):
      for each placement in placements(inventory, TP × PP × EP × DP):
        cfg = build_engine_config(model, q, kv_dt, TP, PP, EP, DP)
        mem = memory_estimator(model, cfg, placement)
        if not fits(mem, placement): reject(OOM_*); continue
        perf = throughput_estimator(model, cfg, workload, placement)
        if not meets_slo(perf, workload.slo): reject(SLO_*); continue
        score = rank(cfg, mem, perf, workload, constraints.ranking_weights)
        accept(cfg, mem, perf, score)
```

Prune aggressively:
- Skip quantizations not compatible with architecture (e.g., AWQ on a model with no AWQ kernels).
- Skip TP values that violate head divisibility *before* memory math.
- Skip placements that violate the homogeneity/interconnect rules before any math.

Expected evaluations per request: ~100–1000. All in-memory in Go. Sub-100ms even with cold cache.

### 6.2 Valid topology rules

**Tensor parallelism `TP`:**
- `num_attention_heads % TP == 0` (strict).
- `num_kv_heads % TP == 0` unless `allow_kv_head_replication=true` (then `TP % num_kv_heads == 0` is also OK with KV replication, lower memory efficiency).
- For models with quantized kernels (AWQ/GPTQ): `hidden_size / TP` must be divisible by the kernel's tile size (typically 128). Add per-quant-method divisibility check.
- For DeepSeek MLA: prefer `TP=1` with `DP` and `EP` instead; flag `TP>1 MLA` configs with a warning that KV will be replicated.

**Pipeline parallelism `PP`:**
- `num_layers % PP == 0` (vLLM requires balanced stages).
- `PP × TP × DP ≤ total_gpus_in_placement`.
- Disallow `PP > 1` for multimodal-vision unless the vision tower can be placed independently; otherwise the tower runs on stage 0 only and bottlenecks.

**Expert parallelism `EP` (MoE only):**
- `num_experts % EP == 0`.
- `EP × TP_within_expert ≤ num_gpus`.
- For DeepSeek-style: `TP_within_expert = 1` is recommended; the solver enumerates both `TP=1, EP=N` and `TP=k, EP=N/k` modes.

**Data parallelism `DP`:**
- Each DP replica is a full instance. Replicas don't share weights or KV.
- Useful for MoE with EP attention; also useful for serving many concurrent users by horizontal scale.
- `DP × (TP × PP × EP) ≤ num_gpus_total`.

### 6.3 Placement rules

- A TP group must reside on a single node unless `allow_cross_node_parallelism=true` AND the node interconnect is `infiniband`/`nvlink`/`nvswitch`.
- A PP stage can cross nodes more cheaply (less communication), but only with `allow_cross_node_parallelism=true`.
- All GPUs in a TP group must have the same `model` SKU and the same `memory_free_gb` (within 1 GB tolerance). Mixed-SKU TP groups are rejected with `MIXED_GPU_GROUP`.
- GPUs flagged `in_use=true` are excluded unless `constraints.allow_busy_gpus=true` (default false).
- Placements are enumerated as sets, not ordered tuples, modulo SKU/memory homogeneity within a group.

### 6.4 SLO check

After computing `perf`, compare against `workload.slo`:

```
meets_slo = (perf.ttft_ms_p95 ≤ slo.target_ttft_p95_ms)
        AND (perf.tpot_ms_p95 ≤ slo.target_tpot_p95_ms)
        AND (perf.decode_tokens_per_sec_per_user ≥ slo.target_decode_tps_per_user)
        AND (perf.max_concurrent_users_at_avg_context ≥ workload.max_concurrent_requests)
```

If any SLO field is omitted in the request, it's treated as unconstrained.

If `meets_slo=false`, the config goes to `rejected_configurations` with the most-violated reason code. No "feasible_with_compromises" verdict.

### 6.5 Ranking

Default weighted score for configs that pass:

```
score = w_fewest × (1 / num_gpus_used)
      + w_throughput × (aggregate_tps / max_aggregate_tps_seen)
      + w_headroom × mean(headroom_pct_per_gpu)
      + w_latency × (1 - tpot_p95 / slo.target_tpot_p95_ms)
```

Caller can override weights via `constraints.ranking_weights`. Configs are returned sorted by score descending, capped at `constraints.max_results`.

---

## 7. Multimodal handling

Multimodal models have three additional memory contributions:

1. **Vision/audio encoder weights** — separate from LLM backbone, often 100MB–3GB.
2. **Encoder activations** — peak during image/audio preprocessing.
3. **Multimodal-token KV** — image and audio tokens flow into the LLM and consume KV cache like text tokens.

### 7.1 Vision encoders

Read from `config.vision_config` (or equivalent depending on architecture):

```
vision_params = vision_layers × (
    4 × vision_hidden² +                  # QKV + output proj
    2 × vision_hidden × vision_mlp_dim    # MLP up + down
  ) + patch_embed_params + position_embed_params

vision_weights_bytes = vision_params × bytes_per_param(vision_dtype)
```

Vision dtype is usually the same as the LLM dtype. Some models keep the tower in fp16 even when the LLM is quantized.

**Tokens per image:** depends on architecture and image resolution.

| Architecture | Tokens per image | Notes |
|---|---|---|
| LLaVA-1.5 (CLIP-336) | 576 | Fixed: 24×24 patches. |
| LLaVA-NeXT (any-res) | Up to 2880 | Multi-tile, depends on image. |
| Qwen2-VL / Qwen2.5-VL | Variable, up to ~16384 | Dynamic resolution; cap via `max_pixels`. |
| Pixtral | Variable | Per-tile encoding. |
| InternVL2 / InternVL3 | 256 × num_tiles | up to 12 tiles → 3072. |

Caller specifies `avg_image_tokens_per_image` and `max_images_per_request`; the service falls back to model defaults if omitted.

**Memory contributions:**

```
vision_weights_per_gpu = vision_weights_bytes   # replicated across TP by default
                                                # (vLLM does not shard most vision towers)

vision_activations_peak = max_images_per_request
                        × image_size² / patch_size²
                        × vision_hidden
                        × A_vision_family
                        × dtype_bytes
```

`A_vision_family` initial estimate: 16. Calibrate.

**Extra KV cache from image tokens:**

```
mm_kv_extra_per_request = avg_images_per_request × avg_image_tokens_per_image × kv_per_token
```

Add to the standard KV reservation.

### 7.2 Audio encoders

Read from `config.audio_config`. Typically a Whisper-style mel-spectrogram → transformer encoder.

```
audio_params = encoder_layers × (4 × encoder_hidden² + 2 × encoder_hidden × encoder_ffn_dim)
             + conv_subsampling_params
             + position_embed_params

audio_weights_bytes = audio_params × bytes_per_param
```

**Tokens per second of audio:** Whisper-derivative encoders typically produce ~50 tokens/sec (1500 tokens for 30s at 80 Hz mel reduced by 2x conv stride).

```
audio_tokens_per_request = avg_audio_seconds_per_request × audio_tokens_per_second
```

Add to KV cache like image tokens.

**Encoder activations:**

```
audio_activations_peak = max_audio_seconds × audio_tokens_per_second × encoder_hidden × A_audio × dtype_bytes
```

`A_audio` initial estimate: 14.

### 7.3 Multimodal in the response

`model_profile.multimodal`:

```json
"multimodal": {
  "modalities": ["text", "vision"],
  "vision": {
    "params": 303763968,
    "hidden_size": 1024,
    "num_layers": 24,
    "image_size": 336,
    "patch_size": 14,
    "default_tokens_per_image": 576,
    "supports_dynamic_resolution": false
  },
  "audio": null
}
```

Memory breakdown adds a `vision_weights` and `audio_weights` field when applicable. Encoder activations roll into `activations_peak`.

### 7.4 Multimodal-specific constraints

- Vision tower is not TP-sharded in vLLM by default; weights replicate across TP ranks. Solver accounts for this.
- Pipeline parallelism: tower runs on stage 0; if `PP > 1` and the tower is large (e.g., InternVL-G 6B vision encoder), stage 0 will be the memory bottleneck. Solver flags this in `warnings`.
- KV cache reserves must include image+audio tokens even if the workload mostly has none, because vLLM pre-allocates worst case.

---

## 8. MoE handling

### 8.1 Parameter accounting

Read MoE config fields (names vary by architecture; handle Mixtral, Qwen-MoE, DeepSeek, GPT-OSS, DBRX):

```
num_experts                  # total experts per MoE layer
num_experts_per_tok          # active per token (top-k)
moe_intermediate_size        # expert FFN dim
shared_expert_intermediate_size  # 0 if none; DeepSeek has shared experts
first_k_dense_replace        # number of leading dense layers (DeepSeek)
```

Per MoE layer:

```
expert_params = num_experts × 3 × hidden_size × moe_intermediate_size  # SwiGLU: gate+up+down
shared_expert_params = 3 × hidden_size × shared_expert_intermediate_size  # always-on
router_params = hidden_size × num_experts
```

Total model params = dense_layer_params × first_k_dense_replace + moe_layer_params × (num_layers − first_k_dense_replace) + embeddings.

Cross-check against `safetensors.index.json:metadata.total_size` — should match within 0.1%.

### 8.2 MoE parallelism modes

Solver enumerates these modes per request:

| Mode | TP | EP | DP | Use case |
|---|---|---|---|---|
| `tp_only` | N | 1 | 1 | Small MoE, low expert count, fits in one node. |
| `tp_ep_hybrid` | N | M | 1 | Medium MoE, multi-node. Experts EP'd, attention TP'd. |
| `dp_ep` | 1 | N | N | Large MoE (DeepSeek), TP=1 is fastest. Per-rank: full attention, 1/N experts. |
| `pp_within_node` | 1–N | 1 | 1 | Very large MoE, layers split across nodes. |

For DeepSeek-class MLA-MoE: prefer `dp_ep`. Score boost in ranking.

### 8.3 Active-param bandwidth

For decode bandwidth modeling, only `num_experts_per_tok` experts are read per token:

```
expert_bandwidth_term = num_experts_per_tok × expert_params × bytes_per_param / EP_factor
```

This is the reason MoE decode is faster than dense at the same param count.

For prefill compute, also use active params:

```
prefill_flops ≈ 2 × input_tokens × params_active
```

---

## 9. Calibration

### 9.1 What we calibrate

| Constant | Default | Notes |
|---|---|---|
| `A_family[dense_llm]` | 18 | Activation multiplier. |
| `A_family[moe_llm]` | 22 | |
| `A_family[mla_moe_llm]` | 24 | |
| `A_vision_family[*]` | 16 | |
| `A_audio_family[*]` | 14 | |
| `bandwidth_efficiency[H100]` | 0.70 | |
| `bandwidth_efficiency[A100]` | 0.60 | |
| `flops_efficiency[H100_bf16]` | 0.50 | |
| `flops_efficiency[H100_fp8]` | 0.60 | |
| `framework_overhead_floor` | 1.8 GB | |
| `cuda_graph_overhead_per_TP_rank` | 0.6 GB | |
| `ncc_buffer_per_TP_rank` | 0.15 GB | |

These live in a versioned `constants.json` shipped with the binary. The estimator version is reported in `diagnostics.estimator_version`.

### 9.2 How we calibrate

Build a separate `calibrate` Go binary that:

1. Reads a YAML list of `(hf_id, gpus, vllm_args)` calibration jobs.
2. For each: spawns vLLM, parses its startup log for the four memory lines (model weights, non_torch_memory, pytorch_activation_peak, kv_cache), runs a short benchmark to record actual TTFT/TPOT/aggregate-tok/s, kills the process.
3. Feeds `(predicted, measured)` pairs into a per-family least-squares fit.
4. Emits an updated `constants.json` and a calibration report.

Seed calibration set (~30 jobs, ~6 hours wall time on a small cluster):

- Llama 3.1 8B, Llama 3.3 70B (bf16, fp8, awq) × TP ∈ {1, 2, 4, 8}
- Qwen 2.5 7B, 14B, 32B, 72B (bf16, fp8) × TP ∈ {1, 2, 4}
- Mistral 7B, Mixtral 8x7B, Mixtral 8x22B (bf16, awq) × TP ∈ {1, 2, 4, 8}
- DeepSeek-V3 (fp8) × multiple parallelism modes
- Gemma 2 9B, 27B (sliding window)
- Phi 3.5 mini, MoE
- LLaVA 1.5 7B, LLaVA-NeXT 13B, Qwen2-VL 7B/72B
- Whisper-large-v3 (audio reference)

Estimator targets after calibration:
- Weights memory: ±3%
- KV cache: ±5%
- Activations + overhead: ±25%
- TPOT: ±20%
- TTFT: ±30%
- Aggregate decode tok/s: ±25%

### 9.3 Continuous calibration

The service exposes `POST /api/v1/calibrate/feedback`:

```json
{
  "plan_response_id": "uuid",
  "actual": {
    "weights_gb": 35.4,
    "kv_cache_gb": 18.2,
    "activations_gb": 3.4,
    "framework_overhead_gb": 2.1,
    "ttft_ms_p50": 195,
    "tpot_ms_p50": 19.5,
    "aggregate_tps": 1820
  },
  "vllm_version": "0.10.2"
}
```

The orchestrator wires this up after a successful deployment. Service buffers feedback and emits metrics; periodic offline refitting updates `constants.json`. Online refit not in v1.

---

## 10. GPU SKU catalog

Built-in catalog covering current and recent NVIDIA + AMD datacenter GPUs. Schema:

```json
{
  "id": "H100-SXM5",
  "vendor": "nvidia",
  "memory_gb": 80,
  "memory_type": "HBM3",
  "bandwidth_gbps": 3350,
  "fp16_tflops": 989,
  "bf16_tflops": 989,
  "fp8_tflops": 1979,
  "int8_tops": 1979,
  "fp32_tflops": 67,
  "interconnect_native": "nvlink-4",
  "nvlink_bandwidth_gbps": 900
}
```

Minimum SKUs to ship:

- NVIDIA: H100-SXM5, H100-PCIe, H100-NVL, H200-SXM, H200-NVL, A100-SXM-80GB, A100-PCIe-80GB, A100-40GB, L40S, L40, L4, A10, A10G, A6000, RTX-6000-Ada, RTX-4090, RTX-5090, GH200, B200, B100, GB200
- AMD: MI300X, MI325X, MI355X

`GET /api/v1/gpus` returns the full catalog. Callers can override any SKU spec inline per request.

---

## 11. Go architecture

### 11.1 Package layout

```
cmd/
  fit/                  # main.go — HTTP server
  calibrate/            # main.go — calibration runner

internal/
  api/                  # request/response Go types, JSON tags, validation
    request.go
    response.go
    validate.go
  hf/                   # HuggingFace API client
    client.go           # Hub HTTP client, auth, retries
    config.go           # config.json parsing
    safetensors.go      # index.json + header parsing via Range requests
    cache.go            # interface + in-memory impl
  model/                # model families and profile building
    family.go           # interface MemoryEstimator, PerfEstimator
    dense.go
    moe.go
    mla.go
    hybrid_ssm.go
    multimodal_vision.go
    multimodal_audio.go
    registry.go         # arch string → family lookup
  gpu/                  # built-in SKU catalog
    catalog.go
    catalog_data.go     # generated from a YAML at build time
  estimator/            # pure memory + throughput math
    memory.go
    throughput.go
    constants.go        # loads constants.json
  solver/               # combinatorial search + ranking
    topology.go         # enumerate valid (TP, PP, EP, DP)
    placement.go        # assign topologies to inventory
    rank.go
    solver.go
  server/
    handler.go          # POST /api/v1/plan, etc.
    middleware.go       # logging, request ID, panic recovery, timeouts

pkg/
  planner/              # public Go SDK for embedding the planner
    planner.go

testdata/
  configs/              # cached HF configs for offline tests
  golden/               # golden response files for regression
```

### 11.2 Key interfaces

```go
type FamilyHandler interface {
    ParseProfile(cfg HFConfig, sfIndex SafetensorsIndex) (ModelProfile, error)
    EstimateMemory(p ModelProfile, ec EngineConfig, topo Topology) MemoryBreakdown
    EstimatePerformance(p ModelProfile, ec EngineConfig, topo Topology, wl Workload) PerfEstimate
    ValidTopologies(p ModelProfile, c Constraints) []Topology
}

type Planner struct {
    HF       hf.Client
    Catalog  *gpu.Catalog
    Const    *estimator.Constants
}

func (p *Planner) Plan(ctx context.Context, req PlanRequest) (PlanResponse, error)
```

Each family handler is a pure struct implementing the interface. The estimator is pure (no I/O); only the HF client and (optionally) the cache do I/O. Makes testing trivial.

### 11.3 Dependencies

Minimal stdlib-heavy stack:

- `net/http` — server and HF client.
- `encoding/json` — everything.
- `github.com/go-chi/chi/v5` — routing.
- `golang.org/x/sync/errgroup` — concurrent HF fetches.
- `github.com/google/uuid` — request IDs.
- `log/slog` — structured logging.
- `github.com/stretchr/testify` — tests only.

No CGo. Builds to a static binary.

### 11.4 Concurrency

- Each `/api/v1/plan` request handled in its own goroutine (default `net/http`).
- HF fetches inside a request are parallel via `errgroup`.
- Cache uses `sync.Map` or a sharded LRU; no contention on hot paths.
- Solver is single-threaded per request (the search space is small enough). If needed later, parallelize the outer quantization loop.

### 11.5 Observability

- Structured logs via `slog` with request ID, model ID, verdict, elapsed time.
- Prometheus metrics on `/metrics`:
  - `vllm_planner_requests_total{verdict}` counter
  - `vllm_planner_request_duration_seconds{verdict}` histogram
  - `vllm_planner_hf_cache_hits_total` counter
  - `vllm_planner_hf_fetch_duration_seconds` histogram
  - `vllm_planner_search_space_size` histogram
- OpenTelemetry tracing spans for HF fetch, profile build, search, rank.

### 11.6 Configuration

Env vars:

- `PORT` (default 8080)
- `HF_API_BASE` (default `https://huggingface.co`)
- `HF_TOKEN` (fallback if request doesn't provide one; can be empty)
- `CACHE_MAX_ENTRIES` (default 10000)
- `CACHE_BACKEND` (`memory` | `redis`, default `memory`)
- `REDIS_URL` (when `CACHE_BACKEND=redis`)
- `CONSTANTS_PATH` (default `./constants.json`)
- `LOG_LEVEL` (default `info`)
- `REQUEST_TIMEOUT_MS` (default 5000)

### 11.7 Error handling

- Validation errors → 400 with structured error body.
- HF 404 / gated → 200 with `verdict: model_unreachable` (it's a planning outcome, not an HTTP error).
- HF 5xx / timeout → 502 with retry-after.
- Unknown arch → 200 with `verdict: model_unsupported`.
- Panic in solver → 500, logged, request ID returned.

---

## 12. Testing strategy

### 12.1 Unit tests

- Family handlers: assert profile parsing against ~30 cached HF configs in `testdata/configs/`.
- Estimator: golden tests for memory math against known model + topology combos.
- Solver: enumerate-and-check tests for divisibility rules and rejection reasons.
- HF client: mocked with `httptest`.

### 12.2 Golden tests

For each calibration model, store a `(request, expected_response)` pair. Diff against actual on every PR. Use a tolerance comparator that ignores small floats but catches structural changes.

### 12.3 Integration tests

A nightly job runs the planner against the live HF Hub for the top ~50 models. Failures emit alerts. Catches when HF changes API or model configs.

### 12.4 Calibration regression

After each calibration run, compare new constants to previous; alert if any constant moves >15%.

---

## 13. Build & deploy

- Single static binary via `CGO_ENABLED=0 go build`.
- Dockerfile based on `gcr.io/distroless/static`.
- Image size target: <30 MB.
- Health: `/api/v1/healthz` always 200; `/api/v1/readyz` checks HF reachability and constants loaded.
- Graceful shutdown on SIGTERM with 10s drain.

---

## 14. Open questions / decisions deferred

These don't block v1 but should be revisited:

1. **Calibration cadence:** monthly automated runs vs. ad-hoc? Cost of cluster time vs. drift tolerance.
2. **Multi-tenant safety:** should `hf_token` ever be cached server-side? Default: no, request-scoped only.
3. **vLLM version pinning:** the estimator is calibrated against a specific vLLM minor version. Caller should be able to pin a version per request; the response notes which version's constants were used. Out of scope for v1; the response just reports `calibration_data_source`.
4. **Per-request engine version targeting:** `constraints.vllm_version: "0.10.2"` would let the planner adjust constants if multiple versions are calibrated. v1.1.
5. **LoRA stacking:** when v1.1 adds LoRA, account for adapter memory and rank.
6. **Disaggregated prefill/decode:** vLLM is moving toward this; will need a new topology mode and separate memory budgets per role.
7. **Streaming response:** for very large search spaces, stream configs as they're found. Probably not needed; sub-100ms is fine.

---

## 15. Glossary

- **TP** — Tensor Parallel. Splits each layer's weights across GPUs; requires high-bandwidth interconnect.
- **PP** — Pipeline Parallel. Splits layers across GPUs; tolerant of slower interconnect, but pipeline bubbles hurt latency.
- **EP** — Expert Parallel. For MoE: distributes experts across GPUs.
- **DP** — Data Parallel. Independent replicas, no shared state.
- **GQA** — Grouped-Query Attention. Multiple query heads share K/V heads.
- **MLA** — Multi-head Latent Attention. DeepSeek's compressed KV scheme.
- **TTFT** — Time To First Token.
- **TPOT** — Time Per Output Token.
- **ITL** — Inter-Token Latency (≈ TPOT per request).
- **KV cache** — Cached key/value tensors per layer per token, reused across decode steps.
- **Chunked prefill** — Splitting long prefills into smaller pieces, interleaving with decode to improve ITL.
- **PagedAttention** — vLLM's KV cache memory manager; allocates fixed-size blocks on demand.

---

End of spec.