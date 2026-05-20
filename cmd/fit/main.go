package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/joho/godotenv"

	"github.com/greenthread-ai/fit/internal/estimator"
	"github.com/greenthread-ai/fit/internal/gpu"
	"github.com/greenthread-ai/fit/internal/hf"
	"github.com/greenthread-ai/fit/internal/server"
	"github.com/greenthread-ai/fit/internal/solver"
	"github.com/greenthread-ai/fit/internal/webui"
)

const apiPrefix = "/api"

func main() {
	// Load .env if present; missing file is not an error so production deploys
	// using real env vars keep working unchanged.
	_ = godotenv.Load()

	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: parseLevel(os.Getenv("LOG_LEVEL"))}))
	slog.SetDefault(logger)

	port := envInt("PORT", 8080)
	apiBase := envStr("HF_API_BASE", "https://huggingface.co")
	defaultTok := os.Getenv("HF_TOKEN")
	cacheMax := envInt("CACHE_MAX_ENTRIES", 10000)
	constsPath := envStr("CONSTANTS_PATH", "")
	timeoutMS := envInt("REQUEST_TIMEOUT_MS", 5000)

	consts, err := estimator.LoadFromFile(constsPath)
	if err != nil {
		logger.Error("failed to load constants", "err", err)
		os.Exit(1)
	}

	cache := hf.NewMemoryCache(cacheMax)
	hfClient := hf.New(apiBase, defaultTok, cache)
	catalog := gpu.New()
	sv := solver.New(hfClient, catalog, consts)

	h := &server.Handler{Solver: sv, Catalog: catalog, HF: hfClient, Const: consts}
	apiRouter := server.NewRouter(h,
		server.RequestID,
		server.Recover(logger),
		server.AccessLog(logger),
		server.RequestTimeout(time.Duration(timeoutMS)*time.Millisecond),
	)

	root := chi.NewRouter()
	root.Mount(apiPrefix, http.StripPrefix(apiPrefix, apiRouter))

	uiHandler, err := webui.Handler(apiPrefix)
	if err != nil {
		logger.Error("failed to init embedded UI", "err", err)
		os.Exit(1)
	}
	root.Handle("/*", uiHandler)

	srv := &http.Server{
		Addr:              ":" + strconv.Itoa(port),
		Handler:           root,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		logger.Info("starting", "port", port, "estimator_version", consts.Version)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Error("server failed", "err", err)
			os.Exit(1)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop
	logger.Info("shutting down")

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := srv.Shutdown(ctx); err != nil {
		logger.Error("shutdown error", "err", err)
		os.Exit(1)
	}
}

func envStr(k, def string) string {
	if v, ok := os.LookupEnv(k); ok {
		return v
	}
	return def
}

func envInt(k string, def int) int {
	if v, ok := os.LookupEnv(k); ok {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func parseLevel(s string) slog.Level {
	switch s {
	case "debug":
		return slog.LevelDebug
	case "warn":
		return slog.LevelWarn
	case "error":
		return slog.LevelError
	default:
		return slog.LevelInfo
	}
}
