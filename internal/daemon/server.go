package daemon

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/colab"
	"github.com/satellitedown/collaborator/internal/hf"
	"github.com/satellitedown/collaborator/internal/paths"
)

// httpError carries an HTTP status for API responses.
type httpError struct {
	status int
	msg    string
}

func (e *httpError) Error() string { return e.msg }

func errNotFound(what string) error  { return &httpError{http.StatusNotFound, what + " not found"} }
func errBadRequest(msg string) error { return &httpError{http.StatusBadRequest, msg} }
func errConflict(msg string) error   { return &httpError{http.StatusConflict, msg} }

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeErr(w http.ResponseWriter, err error) {
	status := http.StatusInternalServerError
	var he *httpError
	switch {
	case errors.As(err, &he):
		status = he.status
	case errors.Is(err, hf.ErrNotFound):
		status = http.StatusNotFound
	case errors.Is(err, hf.ErrUnauthorized):
		status = http.StatusForbidden
	case errors.Is(err, colab.ErrAuthRequired):
		status = http.StatusUnauthorized
	case errors.Is(err, context.DeadlineExceeded):
		status = http.StatusGatewayTimeout
	}
	writeJSON(w, status, api.ErrorBody{Error: err.Error()})
}

func decode(r *http.Request, v any) error {
	if r.Body == nil {
		return nil
	}
	dec := json.NewDecoder(io.LimitReader(r.Body, 1<<20))
	if err := dec.Decode(v); err != nil && !errors.Is(err, io.EOF) {
		return errBadRequest("invalid JSON: " + err.Error())
	}
	return nil
}

func (d *Daemon) routes() http.Handler {
	mux := http.NewServeMux()
	ok := func(w http.ResponseWriter) { writeJSON(w, http.StatusOK, map[string]bool{"ok": true}) }

	mux.HandleFunc("GET /v1/state", d.handleState)

	mux.HandleFunc("POST /v1/setup", func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Force bool `json:"force"`
		}
		if err := decode(r, &body); err != nil {
			writeErr(w, err)
			return
		}
		go func() {
			if d.ensureSetup(d.ctx, body.Force) == nil {
				d.checkAuth(d.ctx)
			}
		}()
		ok(w)
	})

	mux.HandleFunc("POST /v1/auth/login", func(w http.ResponseWriter, r *http.Request) {
		if err := d.startLogin(); err != nil {
			writeErr(w, err)
			return
		}
		ok(w)
	})

	mux.HandleFunc("POST /v1/auth/logout", func(w http.ResponseWriter, r *http.Request) {
		d.mu.Lock()
		busy := false
		for _, run := range d.runs {
			busy = busy || run.pub.Active()
		}
		d.mu.Unlock()
		if busy {
			writeErr(w, errConflict("stop running models and downloads before signing out"))
			return
		}
		if err := d.cli().Logout(r.Context()); err != nil {
			writeErr(w, err)
			return
		}
		d.setAuth(api.AuthSignedOut, "", "")
		d.event("info", "", "Signed out of Google")
		ok(w)
	})

	mux.HandleFunc("POST /v1/actions/{id}", func(w http.ResponseWriter, r *http.Request) {
		var req api.ResolveRequest
		if err := decode(r, &req); err != nil {
			writeErr(w, err)
			return
		}
		if err := d.resolveAction(r.PathValue("id"), req); err != nil {
			writeErr(w, err)
			return
		}
		ok(w)
	})

	mux.HandleFunc("POST /v1/models", func(w http.ResponseWriter, r *http.Request) {
		var req api.AddModelRequest
		if err := decode(r, &req); err != nil {
			writeErr(w, err)
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), 2*time.Minute)
		defer cancel()
		m, err := d.addModel(ctx, req)
		if err != nil {
			writeErr(w, err)
			return
		}
		writeJSON(w, http.StatusCreated, m)
	})

	mux.HandleFunc("PATCH /v1/models/{id}", func(w http.ResponseWriter, r *http.Request) {
		var p api.ModelPatch
		if err := decode(r, &p); err != nil {
			writeErr(w, err)
			return
		}
		m, err := d.patchModel(r.PathValue("id"), p)
		if err != nil {
			writeErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, m)
	})

	mux.HandleFunc("DELETE /v1/models/{id}", func(w http.ResponseWriter, r *http.Request) {
		if err := d.removeModel(r.PathValue("id")); err != nil {
			writeErr(w, err)
			return
		}
		ok(w)
	})

	mux.HandleFunc("POST /v1/models/{id}/start", func(w http.ResponseWriter, r *http.Request) {
		var req api.StartRequest
		if err := decode(r, &req); err != nil {
			writeErr(w, err)
			return
		}
		run, err := d.startServe(r.PathValue("id"), req)
		if err != nil {
			writeErr(w, err)
			return
		}
		d.mu.Lock()
		pub := run.copyPub()
		d.mu.Unlock()
		writeJSON(w, http.StatusAccepted, pub)
	})

	mux.HandleFunc("POST /v1/models/{id}/stop", func(w http.ResponseWriter, r *http.Request) {
		d.mu.Lock()
		run := d.activeServeRun(r.PathValue("id"))
		d.mu.Unlock()
		if run == nil {
			writeErr(w, errConflict("the model is not running"))
			return
		}
		d.stopRun(run, "user")
		ok(w)
	})

	mux.HandleFunc("POST /v1/models/{id}/download", func(w http.ResponseWriter, r *http.Request) {
		run, err := d.queueDownload(r.PathValue("id"))
		if err != nil {
			writeErr(w, err)
			return
		}
		d.mu.Lock()
		pub := run.copyPub()
		d.mu.Unlock()
		writeJSON(w, http.StatusAccepted, pub)
	})

	mux.HandleFunc("GET /v1/models/{id}/logs", func(w http.ResponseWriter, r *http.Request) {
		tail, _ := strconv.Atoi(r.URL.Query().Get("tail"))
		if tail <= 0 || tail > 5000 {
			tail = 300
		}
		txt, err := d.modelLogs(r.Context(), r.PathValue("id"), tail)
		if err != nil {
			writeErr(w, err)
			return
		}
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, _ = io.WriteString(w, txt)
	})

	mux.HandleFunc("POST /v1/runs/{id}/cancel", func(w http.ResponseWriter, r *http.Request) {
		run := d.findRun(r.PathValue("id"))
		if run == nil {
			writeErr(w, errNotFound("run"))
			return
		}
		d.cancelRun(run)
		ok(w)
	})

	mux.HandleFunc("POST /v1/search", func(w http.ResponseWriter, r *http.Request) {
		var req api.SearchRequest
		if err := decode(r, &req); err != nil {
			writeErr(w, err)
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), 30*time.Second)
		defer cancel()
		res, err := d.search(ctx, req)
		if err != nil {
			writeErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, res)
	})

	mux.HandleFunc("GET /v1/repo", func(w http.ResponseWriter, r *http.Request) {
		repo := r.URL.Query().Get("repo")
		if repo == "" {
			writeErr(w, errBadRequest("repo is required"))
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), 90*time.Second)
		defer cancel()
		a, err := d.analyzeRepo(ctx, repo, r.URL.Query().Get("revision"))
		if err != nil {
			writeErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, a.details)
	})

	mux.HandleFunc("POST /v1/settings", func(w http.ResponseWriter, r *http.Request) {
		var p api.SettingsPatch
		if err := decode(r, &p); err != nil {
			writeErr(w, err)
			return
		}
		s, err := d.updateSettings(p)
		if err != nil {
			writeErr(w, err)
			return
		}
		writeJSON(w, http.StatusOK, s)
	})

	mux.HandleFunc("POST /v1/omp/sync", func(w http.ResponseWriter, r *http.Request) {
		d.syncOMP()
		d.mu.Lock()
		st := d.omp
		d.mu.Unlock()
		if st.Error != "" {
			writeErr(w, errConflict(st.Error))
			return
		}
		writeJSON(w, http.StatusOK, st)
	})

	mux.HandleFunc("POST /v1/sessions/{name}/stop", func(w http.ResponseWriter, r *http.Request) {
		name := r.PathValue("name")
		d.mu.Lock()
		var owner *run
		for _, run := range d.runs {
			if run.pub.Session == name && run.pub.Active() {
				owner = run
			}
		}
		d.mu.Unlock()
		if owner != nil {
			d.stopRun(owner, "user")
			ok(w)
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), 3*time.Minute)
		defer cancel()
		if err := d.cli().Stop(ctx, name); err != nil {
			writeErr(w, err)
			return
		}
		d.event("info", "", "Stopped Colab session %s", name)
		go func() { _, _ = d.refreshSessions(d.ctx) }()
		d.refreshUsage()
		ok(w)
	})

	mux.HandleFunc("POST /v1/usage/refresh", func(w http.ResponseWriter, r *http.Request) {
		d.refreshUsage()
		ok(w)
	})

	mux.HandleFunc("POST /v1/shutdown", func(w http.ResponseWriter, r *http.Request) {
		ok(w)
		go func() {
			time.Sleep(100 * time.Millisecond)
			d.requestQuit()
		}()
	})
	return mux
}

// handleState serves snapshots with long-polling.
func (d *Daemon) handleState(w http.ResponseWriter, r *http.Request) {
	since, _ := strconv.ParseUint(r.URL.Query().Get("since"), 10, 64)
	wait, _ := strconv.Atoi(r.URL.Query().Get("wait"))
	if wait > 60 {
		wait = 60
	}
	var timeout <-chan time.Time
	if wait > 0 {
		t := time.NewTimer(time.Duration(wait) * time.Second)
		defer t.Stop()
		timeout = t.C
	}
	for {
		d.mu.Lock()
		if wait <= 0 || d.version > since {
			st := d.snapshotLocked()
			d.mu.Unlock()
			writeJSON(w, http.StatusOK, st)
			return
		}
		ch := d.notify
		d.mu.Unlock()
		select {
		case <-ch:
		case <-timeout:
			wait = 0
		case <-r.Context().Done():
			return
		case <-d.ctx.Done():
			wait = 0
		}
	}
}

// modelLogs returns the daemon-side log plus live runtime logs.
func (d *Daemon) modelLogs(ctx context.Context, id string, tail int) (string, error) {
	d.mu.Lock()
	m := d.modelLocked(id)
	var agentRT *runtimeConn
	if r := d.activeServeRun(id); r != nil {
		agentRT = r.rt
	}
	d.mu.Unlock()
	if m == nil {
		return "", errNotFound("model")
	}
	var b strings.Builder
	raw, err := os.ReadFile(filepath.Join(paths.LogDir(), sanitizeFile(id)+".log"))
	if err == nil {
		b.WriteString("── collaborator ──\n")
		b.WriteString(tailLines(string(raw), tail))
	}
	if agentRT != nil {
		agentRT.mu.Lock()
		agent := agentRT.agent
		agentRT.mu.Unlock()
		if agent != nil {
			cctx, cancel := context.WithTimeout(ctx, 15*time.Second)
			defer cancel()
			for _, name := range []string{"install", "server"} {
				txt, err := agent.Logs(cctx, name, tail)
				if err == nil && strings.TrimSpace(txt) != "" {
					fmt.Fprintf(&b, "\n── runtime %s.log ──\n%s", name, strings.TrimRight(txt, "\n")+"\n")
				}
			}
		}
	}
	if b.Len() == 0 {
		return "No logs yet.\n", nil
	}
	return b.String(), nil
}

func tailLines(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n") + "\n"
}
