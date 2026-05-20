// Package webui embeds the built React SPA and serves it from the Go binary.
//
// The frontend is built by Vite into ./dist (sibling of this file). The
// production binary serves these assets at "/" with an SPA fallback to
// index.html so client-side routes resolve.
package webui

import (
	"embed"
	"io/fs"
	"net/http"
	"strings"
)

//go:embed all:dist
var distFS embed.FS

// FS returns the embedded dist filesystem rooted at the build output.
func FS() (fs.FS, error) {
	return fs.Sub(distFS, "dist")
}

// Handler returns an http.Handler that serves the embedded SPA. Unknown
// paths fall back to index.html so client-side routing works. API paths
// (anything starting with apiPrefix) are excluded so callers can mount
// the API alongside without collisions.
func Handler(apiPrefix string) (http.Handler, error) {
	sub, err := FS()
	if err != nil {
		return nil, err
	}
	fileServer := http.FileServer(http.FS(sub))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if apiPrefix != "" && strings.HasPrefix(r.URL.Path, apiPrefix) {
			http.NotFound(w, r)
			return
		}
		if f, err := sub.Open(strings.TrimPrefix(r.URL.Path, "/")); err == nil {
			_ = f.Close()
			fileServer.ServeHTTP(w, r)
			return
		}
		r2 := r.Clone(r.Context())
		r2.URL.Path = "/"
		fileServer.ServeHTTP(w, r2)
	}), nil
}
