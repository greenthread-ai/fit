# fit

**Does this model fit on your GPUs — and at what shape?**

`fit` is a stateless planner for vLLM deployments. Give it a HuggingFace model
ID, your GPU inventory, and your workload (concurrency, context length, SLOs),
and it returns a ranked list of valid `(quantization, KV dtype, parallelism,
placement)` configurations that fit in memory and meet the SLO — along with
the rejected ones and **why** they were rejected.

It is a pure planning engine. It does not schedule, deploy, or talk to a
cluster. Hand the top-ranked config to your orchestrator and let it act.

The full design spec lives in [SPEC.md](./SPEC.md).

---

## What's in the box

- **Go HTTP server** (`cmd/fit`) — single static binary. Embeds the React UI,
  exposes the planning API at `/api/v1/*`.
- **React UI** (`web/`) — model + workload + inventory editor with live
  re-planning on every edit. Built into the binary; no separate web server.
- **Planner core** (`internal/{estimator,solver,model,gpu,hf}`) — memory and
  throughput math (roofline model), combinatorial config search, HuggingFace
  introspection, GPU SKU catalog, and per-architecture family handlers (dense,
  MoE, MLA-MoE + DSA, hybrid linear-attention, hybrid SSM, embedding/pooling,
  multimodal vision/audio). Family routing is config-shape first (see
  [SPEC.md §3.2](./SPEC.md)) so new/renamed architectures — DeepSeek V4,
  GLM-5.2, Kimi K2, MiniMax M1/M2, Qwen3-Embedding — classify correctly.
- **Calibration tooling** (`cmd/calibrate`) — skeleton for empirical
  calibration against real vLLM runs.
- **vLLM architecture generator** (`cmd/gen-vllm-archs`) — scrapes upstream
  vLLM's model registry and emits Go bindings.

---

## Quick start

```bash
# 1. Configure your HuggingFace token (only required for gated/private models)
cp .env.example .env
echo 'HF_TOKEN=hf_xxx' >> .env

# 2. Build the React UI (output is embedded into the Go binary)
npm --prefix web ci
npm --prefix web run build

# 3. Build the binary
go build -o fit ./cmd/fit

# 4. Run
./fit
# → http://localhost:8080 (UI + API on the same port)
```

The binary serves the SPA at `/` and the JSON API at `/api/v1/*`.

### Frontend dev loop

For live frontend reloads, run Vite separately and let it proxy to the Go
backend:

```bash
go run ./cmd/fit                 # terminal 1 — backend on :8080
npm --prefix web run dev         # terminal 2 — Vite on :5173 proxying /api → :8080
```

---

## Configuration

All configuration is via environment variables. `fit` loads `.env` on startup
(via [godotenv](https://github.com/joho/godotenv)); real env vars always win.
See [`.env.example`](./.env.example) for the complete list.

| Var                  | Default                     | Purpose                                            |
|----------------------|-----------------------------|----------------------------------------------------|
| `HF_TOKEN`           | _(none)_                    | Server-side default HF token. Per-request tokens override. |
| `HF_API_BASE`        | `https://huggingface.co`    | Override for HF Hub mirror.                        |
| `PORT`               | `8080`                      | HTTP port.                                         |
| `LOG_LEVEL`          | `info`                      | One of `debug`, `info`, `warn`, `error`.           |
| `REQUEST_TIMEOUT_MS` | `5000`                      | Per-request timeout.                               |
| `CACHE_MAX_ENTRIES`  | `10000`                     | In-memory HF metadata cache size.                  |
| `CONSTANTS_PATH`     | _(built-in)_                | Path to a custom estimator constants JSON file.    |

---

## API

| Method | Path                                      | Purpose                              |
|--------|-------------------------------------------|--------------------------------------|
| GET    | `/api/v1/healthz`                         | Liveness probe.                      |
| GET    | `/api/v1/readyz`                          | Readiness (constants + HF reachable). |
| GET    | `/api/v1/gpus`                            | Built-in GPU SKU catalog.            |
| GET    | `/api/v1/models/{owner}/{repo}/profile`   | Model introspection (no planning).   |
| POST   | `/api/v1/plan`                            | Single model → ranked configs.       |
| POST   | `/api/v1/fit`                             | **Multiple models on a shared GPU pool** → per-model placement + cluster occupancy, with spatial co-tenancy (models packed onto the same GPU when memory fits). Fitment first; SLO/throughput advisory. |

### Multi-model fit

`/api/v1/fit` takes a working set of models and one shared inventory and returns
how they all fit together: for each model the smallest-footprint memory-feasible
config and its assigned GPUs, plus a `cluster` view of every GPU's tenants and
remaining capacity. Models may **co-tenant** a GPU (the GreenThread sharing
model) or be pinned `dedicated`. The web UI builds this request, shows the
cluster placement map, and encodes the entire setup (models + GPUs + settings)
into the URL hash so a **Share** button copies a link that reproduces it.

Request/response schemas are documented in [SPEC.md §2](./SPEC.md).

---

## Docker

```bash
docker build -t fit .
docker run --rm -p 8080:8080 --env-file .env fit
```

The Dockerfile is a multi-stage build: Node stage builds the React UI into
`internal/webui/dist/`, Go stage compiles the binary (which embeds the dist),
final stage runs distroless static.

---

## Repository layout

```
cmd/
  fit/             # HTTP server entrypoint
  calibrate/       # empirical calibration CLI (skeleton)
  gen-vllm-archs/  # generator for internal/model/vllm_archs.go
internal/
  api/             # request/response wire types + validation
  estimator/       # memory + throughput math, calibration constants
  gpu/             # built-in GPU SKU catalog + inventory resolution
  hf/              # HuggingFace Hub client + in-memory cache
  model/           # per-family handlers (dense, MoE, MLA, hybrid SSM, multimodal)
  server/          # chi routes, middleware, handlers
  solver/          # combinatorial config search + ranking
  webui/           # //go:embed of the built React SPA + static handler
pkg/
  planner/         # public planner type re-exports
web/               # React 19 + Vite TypeScript SPA
testdata/          # golden files + sample configs
```

---

## License

[MIT](./LICENSE)
