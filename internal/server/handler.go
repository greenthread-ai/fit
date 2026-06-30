package server

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"time"

	"github.com/go-chi/chi/v5"

	"github.com/greenthread-ai/fit/internal/api"
	"github.com/greenthread-ai/fit/internal/estimator"
	"github.com/greenthread-ai/fit/internal/gpu"
	"github.com/greenthread-ai/fit/internal/hf"
	"github.com/greenthread-ai/fit/internal/solver"
)

// Handler holds the dependencies for HTTP handlers.
type Handler struct {
	Solver  *solver.Solver
	Catalog *gpu.Catalog
	HF      *hf.Client
	Const   *estimator.Constants
}

// NewRouter wires the chi router with all routes and middleware.
func NewRouter(h *Handler, mws ...func(http.Handler) http.Handler) http.Handler {
	r := chi.NewRouter()
	for _, m := range mws {
		r.Use(m)
	}
	r.Get("/v1/healthz", h.Healthz)
	r.Get("/v1/readyz", h.Readyz)
	r.Get("/v1/gpus", h.GetGPUs)
	r.Get("/v1/models/{owner}/{repo}/profile", h.GetProfile)
	r.Post("/v1/plan", h.PostPlan)
	r.Post("/v1/fit", h.PostFit)
	return r
}

func (h *Handler) Healthz(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (h *Handler) Readyz(w http.ResponseWriter, r *http.Request) {
	if h.Const == nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "constants_not_loaded"})
		return
	}
	// Optional: check HF reachability with a HEAD on a public model.
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodHead, h.HF.BaseURL+"/", nil)
	if _, err := h.HF.HTTP.Do(req); err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "hf_unreachable"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
}

func (h *Handler) GetGPUs(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"gpus": h.Catalog.All()})
}

func (h *Handler) GetProfile(w http.ResponseWriter, r *http.Request) {
	owner := chi.URLParam(r, "owner")
	repo := chi.URLParam(r, "repo")
	hfID := owner + "/" + repo

	tok := stripBearer(r.Header.Get("Authorization"))
	rev := r.URL.Query().Get("revision")

	meta, err := h.HF.Fetch(r.Context(), hfID, rev, tok)
	if err != nil {
		writeError(w, classifyHFError(err))
		return
	}
	arch := ""
	if len(meta.Config.Architectures) > 0 {
		arch = meta.Config.Architectures[0]
	}
	handler, _, ok := h.Solver.Registry.HandlerFor(meta)
	if !ok {
		writeJSON(w, http.StatusOK, map[string]any{
			"verdict":      api.VerdictModelUnsupported,
			"architecture": arch,
		})
		return
	}
	prof, err := handler.ParseProfile(meta)
	if err != nil {
		writeError(w, httpError{Code: http.StatusUnprocessableEntity, Body: api.Error{
			Code: "PROFILE_PARSE_FAILED", Message: err.Error(),
		}})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"model_profile": prof})
}

func (h *Handler) PostPlan(w http.ResponseWriter, r *http.Request) {
	var req api.PlanRequest
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		writeError(w, httpError{Code: http.StatusBadRequest, Body: api.Error{Code: "INVALID_JSON", Message: err.Error()}})
		return
	}
	if err := req.Validate(); err != nil {
		writeError(w, httpError{Code: http.StatusBadRequest, Body: api.Error{Code: "VALIDATION_FAILED", Message: err.Error()}})
		return
	}
	resp := h.Solver.Plan(r.Context(), req)
	resp.ResponseID = RequestIDFromContext(r.Context())
	writeJSON(w, http.StatusOK, resp)
}

func (h *Handler) PostFit(w http.ResponseWriter, r *http.Request) {
	var req api.FitRequest
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&req); err != nil {
		writeError(w, httpError{Code: http.StatusBadRequest, Body: api.Error{Code: "INVALID_JSON", Message: err.Error()}})
		return
	}
	if err := req.Validate(); err != nil {
		writeError(w, httpError{Code: http.StatusBadRequest, Body: api.Error{Code: "VALIDATION_FAILED", Message: err.Error()}})
		return
	}
	resp := h.Solver.Fit(r.Context(), req)
	writeJSON(w, http.StatusOK, resp)
}

// httpError carries an HTTP status + JSON-serializable body.
type httpError struct {
	Code int
	Body api.Error
}

func writeError(w http.ResponseWriter, e httpError) {
	writeJSON(w, e.Code, map[string]any{"error": e.Body})
}

func writeJSON(w http.ResponseWriter, code int, body any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(body)
}

func stripBearer(h string) string {
	const p = "Bearer "
	if strings.HasPrefix(h, p) {
		return h[len(p):]
	}
	return ""
}

func classifyHFError(err error) httpError {
	switch {
	case hf.IsNotFound(err):
		return httpError{Code: http.StatusNotFound, Body: api.Error{Code: "MODEL_NOT_FOUND", Message: err.Error()}}
	case hf.IsGated(err):
		return httpError{Code: http.StatusForbidden, Body: api.Error{Code: "MODEL_GATED", Message: err.Error()}}
	default:
		var fe *hf.FetchError
		if errors.As(err, &fe) && fe.Status >= 500 {
			return httpError{Code: http.StatusBadGateway, Body: api.Error{Code: "HF_UPSTREAM", Message: err.Error()}}
		}
		return httpError{Code: http.StatusBadGateway, Body: api.Error{Code: "HF_FETCH", Message: err.Error()}}
	}
}
