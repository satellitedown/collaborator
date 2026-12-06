package tui

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"charm.land/bubbles/v2/spinner"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/satellitedown/collaborator/internal/api"
)

// call is one request received by the fake daemon.
type call struct {
	Method, Path, Body string
}

// fakeDaemon implements the daemon routes the TUI uses on a unix socket.
type fakeDaemon struct {
	mu     sync.Mutex
	st     api.State
	calls  []call
	search []api.HFModel
	repos  map[string]*api.RepoDetails
	logs   string
	closed chan struct{}
}

func newFakeDaemon(t *testing.T, st api.State) (*fakeDaemon, *api.Client) {
	t.Helper()
	// Unix socket paths are limited to ~100 bytes; t.TempDir() can exceed that.
	dir, err := os.MkdirTemp("", "tui")
	if err != nil {
		t.Fatal(err)
	}
	sock := filepath.Join(dir, "d.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	fd := &fakeDaemon{st: st, repos: map[string]*api.RepoDetails{}, closed: make(chan struct{})}
	srv := httptest.NewUnstartedServer(fd.handler())
	srv.Listener = ln
	srv.Start()
	t.Cleanup(func() {
		close(fd.closed)
		srv.Close()
		os.RemoveAll(dir)
	})
	return fd, api.NewClient(sock)
}

func (fd *fakeDaemon) handler() http.Handler {
	mux := http.NewServeMux()
	record := func(r *http.Request) string {
		b, _ := io.ReadAll(r.Body)
		fd.mu.Lock()
		fd.calls = append(fd.calls, call{r.Method, r.URL.Path, string(b)})
		fd.mu.Unlock()
		return string(b)
	}
	ok := func(w http.ResponseWriter, r *http.Request) {
		record(r)
		w.WriteHeader(http.StatusNoContent)
	}
	writeJSON := func(w http.ResponseWriter, v any) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(v)
	}
	mux.HandleFunc("GET /v1/state", func(w http.ResponseWriter, r *http.Request) {
		since, _ := strconv.ParseUint(r.URL.Query().Get("since"), 10, 64)
		wait, _ := strconv.Atoi(r.URL.Query().Get("wait"))
		fd.mu.Lock()
		v := fd.st.Version
		fd.mu.Unlock()
		if since >= v && wait > 0 {
			select {
			case <-r.Context().Done():
				return
			case <-fd.closed:
			case <-time.After(time.Duration(wait) * time.Second):
			}
		}
		fd.mu.Lock()
		st := fd.st
		fd.mu.Unlock()
		writeJSON(w, st)
	})
	for _, p := range []string{
		"POST /v1/setup", "POST /v1/auth/login", "POST /v1/auth/logout", "POST /v1/actions/{id}",
		"DELETE /v1/models/{id}", "POST /v1/models/{id}/start", "POST /v1/models/{id}/stop",
		"POST /v1/models/{id}/download", "POST /v1/runs/{id}/cancel", "POST /v1/omp/sync",
		"POST /v1/sessions/{name}/stop", "POST /v1/usage/refresh",
	} {
		mux.HandleFunc(p, ok)
	}
	mux.HandleFunc("POST /v1/models", func(w http.ResponseWriter, r *http.Request) {
		var req api.AddModelRequest
		_ = json.Unmarshal([]byte(record(r)), &req)
		name := req.Name
		if name == "" {
			name = req.Repo[strings.LastIndex(req.Repo, "/")+1:]
		}
		writeJSON(w, api.Model{ID: strings.ToLower(name), Name: name, Repo: req.Repo})
	})
	mux.HandleFunc("PATCH /v1/models/{id}", func(w http.ResponseWriter, r *http.Request) {
		record(r)
		fd.mu.Lock()
		md := fd.st.Model(r.PathValue("id"))
		fd.mu.Unlock()
		if md == nil {
			w.WriteHeader(http.StatusNotFound)
			writeJSON(w, api.ErrorBody{Error: "no such model"})
			return
		}
		writeJSON(w, md)
	})
	mux.HandleFunc("GET /v1/models/{id}/logs", func(w http.ResponseWriter, r *http.Request) {
		record(r)
		_, _ = io.WriteString(w, fd.logs)
	})
	mux.HandleFunc("POST /v1/search", func(w http.ResponseWriter, r *http.Request) {
		record(r)
		writeJSON(w, fd.search)
	})
	mux.HandleFunc("GET /v1/repo", func(w http.ResponseWriter, r *http.Request) {
		record(r)
		d := fd.repos[r.URL.Query().Get("repo")]
		if d == nil {
			w.WriteHeader(http.StatusNotFound)
			writeJSON(w, api.ErrorBody{Error: "repository not found on Hugging Face"})
			return
		}
		writeJSON(w, d)
	})
	mux.HandleFunc("POST /v1/settings", func(w http.ResponseWriter, r *http.Request) {
		record(r)
		writeJSON(w, fd.st.Settings)
	})
	return mux
}

func (fd *fakeDaemon) callsTo(method, path string) []call {
	fd.mu.Lock()
	defer fd.mu.Unlock()
	var out []call
	for _, c := range fd.calls {
		if c.Method == method && c.Path == path {
			out = append(out, c)
		}
	}
	return out
}

// onlyCall returns the single call to method+path and decodes its body into v.
func (fd *fakeDaemon) onlyCall(t *testing.T, method, path string, v any) {
	t.Helper()
	cs := fd.callsTo(method, path)
	if len(cs) != 1 {
		fd.mu.Lock()
		all := fd.calls
		fd.mu.Unlock()
		t.Fatalf("want exactly 1 %s %s, got %d (all calls: %+v)", method, path, len(cs), all)
	}
	if v != nil {
		if err := json.Unmarshal([]byte(cs[0].Body), v); err != nil {
			t.Fatalf("%s %s body %q: %v", method, path, cs[0].Body, err)
		}
	}
}

// ---- driving the model ----

var testNow = time.Date(2026, 12, 1, 15, 4, 5, 0, time.UTC)

// newTestModel returns a model wired to a fake daemon with st applied.
func newTestModel(t *testing.T, st api.State, w, h int) (*model, *fakeDaemon) {
	t.Helper()
	fd, c := newFakeDaemon(t, st)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	m := newModel(ctx, c, Options{Version: "v0.9.0"})
	m.openURL = func(string) error { return nil }
	m.now = testNow
	m.Update(tea.WindowSizeMsg{Width: w, Height: h})
	cp := st
	m.applyState(&cp)
	return m, fd
}

// drive runs cmd and feeds every message it produces back into the model,
// skipping timers (ticks, debounces, long polls) that would not fire within
// the step deadline.
func drive(t *testing.T, m *model, cmd tea.Cmd) {
	t.Helper()
	queue := []tea.Cmd{cmd}
	for steps := 0; len(queue) > 0; steps++ {
		if steps > 200 {
			t.Fatal("command loop did not settle")
		}
		c := queue[0]
		queue = queue[1:]
		if c == nil {
			continue
		}
		ch := make(chan tea.Msg, 1)
		go func() { ch <- c() }()
		var msg tea.Msg
		select {
		case msg = <-ch:
		case <-time.After(400 * time.Millisecond):
			continue
		}
		switch msg := msg.(type) {
		case nil, spinner.TickMsg, clockMsg, pollRetryMsg, tea.QuitMsg:
		case tea.BatchMsg:
			queue = append(queue, msg...)
		case stateMsg:
			m.applyState(msg.st)
		default:
			_, next := m.Update(msg)
			queue = append(queue, next)
		}
	}
}

func keyMsg(s string) tea.KeyPressMsg {
	switch s {
	case "enter":
		return tea.KeyPressMsg{Code: tea.KeyEnter}
	case "esc":
		return tea.KeyPressMsg{Code: tea.KeyEscape}
	case "tab":
		return tea.KeyPressMsg{Code: tea.KeyTab}
	case "shift+tab":
		return tea.KeyPressMsg{Code: tea.KeyTab, Mod: tea.ModShift}
	case "up":
		return tea.KeyPressMsg{Code: tea.KeyUp}
	case "down":
		return tea.KeyPressMsg{Code: tea.KeyDown}
	case "left":
		return tea.KeyPressMsg{Code: tea.KeyLeft}
	case "right":
		return tea.KeyPressMsg{Code: tea.KeyRight}
	case "space":
		return tea.KeyPressMsg{Code: tea.KeySpace, Text: " "}
	case "backspace":
		return tea.KeyPressMsg{Code: tea.KeyBackspace}
	case "ctrl+c":
		return tea.KeyPressMsg{Code: 'c', Mod: tea.ModCtrl}
	case "ctrl+u":
		return tea.KeyPressMsg{Code: 'u', Mod: tea.ModCtrl}
	}
	r := []rune(s)
	return tea.KeyPressMsg{Code: r[0], Text: s}
}

// press sends keys one at a time, running the resulting commands.
func press(t *testing.T, m *model, keys ...string) {
	t.Helper()
	for _, k := range keys {
		_, cmd := m.Update(keyMsg(k))
		drive(t, m, cmd)
	}
}

// typeText types each rune of s as a key press.
func typeText(t *testing.T, m *model, s string) {
	t.Helper()
	for _, r := range s {
		_, cmd := m.Update(tea.KeyPressMsg{Code: r, Text: string(r)})
		drive(t, m, cmd)
	}
}

// screen renders the model and checks the frame geometry.
func screen(t *testing.T, m *model) string {
	t.Helper()
	out := m.View().Content
	lines := strings.Split(out, "\n")
	if len(lines) != m.height {
		t.Errorf("rendered %d lines, want %d", len(lines), m.height)
	}
	for i, l := range lines {
		if w := lipgloss.Width(l); w > m.width {
			t.Errorf("line %d is %d cells wide (> %d): %q", i, w, m.width, ansi.Strip(l))
		}
	}
	return ansi.Strip(out)
}

func wantContains(t *testing.T, s string, subs ...string) {
	t.Helper()
	for _, sub := range subs {
		if !strings.Contains(s, sub) {
			t.Errorf("screen is missing %q:\n%s", sub, s)
		}
	}
}

// ---- fixtures ----

func ago(d time.Duration) time.Time { return testNow.Add(-d) }

func fixtureState() api.State {
	fits := func(rec string) []api.GPUFit {
		return []api.GPUFit{
			{GPU: "T4", VRAMMiB: 15360, Fits: rec == "T4", MaxContext: 8192, CUPerHour: 1.19},
			{GPU: "L4", VRAMMiB: 23034, Fits: true, MaxContext: 32768, CUPerHour: 1.71},
			{GPU: "A100", VRAMMiB: 40960, Fits: true, MaxContext: 131072, CUPerHour: 5.40, Note: "full context"},
		}
	}
	serving := &api.Run{
		ID: "run-1", Kind: api.RunServe, ModelID: "qwen3-8b-abl", Session: "collab-qwen", GPU: "L4",
		Phase: api.PhaseReady, CreatedAt: ago(40 * time.Minute), ReadyAt: ago(35 * time.Minute),
		Engine: api.EngineLlamaCpp, Context: 32768, Endpoint: "http://127.0.0.1:7745/v1",
		IdleStopAt: testNow.Add(23 * time.Minute), Requests: 42, InFlight: 1, CUPerHour: 1.71, CUApprox: true,
		GPUStats: &api.GPUStats{Name: "NVIDIA L4", MemoryUsedMiB: 18000, MemoryTotalMiB: 23034, UtilizationPct: 87},
		Steps: []api.Step{
			{Phase: api.PhaseAllocating, Started: ago(40 * time.Minute), Ended: ago(39 * time.Minute)},
			{Phase: api.PhaseFetching, Started: ago(39 * time.Minute), Ended: ago(36 * time.Minute), Note: "from Drive"},
			{Phase: api.PhaseLoading, Started: ago(36 * time.Minute), Ended: ago(35 * time.Minute)},
		},
		Tasks: []api.Task{{Label: "saving to Drive", State: "running", Progress: &api.Progress{Done: 2e9, Total: 5e9, Rate: 40e6}}},
	}
	starting := &api.Run{
		ID: "run-2", Kind: api.RunServe, ModelID: "llama-70b", Session: "collab-llama", GPU: "A100",
		Phase: api.PhaseFetching, Message: "downloading from Hugging Face", CreatedAt: ago(3 * time.Minute),
		Progress: &api.Progress{Label: "weights", Done: 12e9, Total: 40e9, Rate: 120e6},
		Steps: []api.Step{
			{Phase: api.PhaseAllocating, Started: ago(3 * time.Minute), Ended: ago(2 * time.Minute)},
			{Phase: api.PhaseFetching, Started: ago(2 * time.Minute)},
		},
	}
	return api.State{
		Version: 7, DaemonVersion: "v0.9.0", StartedAt: ago(2 * time.Hour),
		Setup: api.SetupStatus{State: api.SetupReady, ColabVersion: "0.4.1", ColabPath: "/home/u/.local/share/collaborator/bin/colab"},
		Auth:  api.AuthStatus{State: api.AuthSignedIn, Account: "ada@example.com"},
		Usage: api.Usage{Balance: 187.4, RatePerHour: 7.11, Assignments: 2, UpdatedAt: ago(time.Minute)},
		Models: []api.Model{
			{
				ID: "qwen3-8b-abl", Name: "Qwen3 8B abliterated", Repo: "huihui-ai/Qwen3-8B-abliterated-GGUF", Format: api.FormatGGUF,
				Quant: "Q4_K_M", SizeBytes: 5_030_000_000, Engine: api.EngineLlamaCpp, GPU: "L4", Context: 32768,
				Arch: "qwen3", ContextTrain: 40960, Params: 8_190_000_000, Reasoning: true, ToolCalls: true,
				Drive: api.DrivePresent, DriveCheckedAt: ago(10 * time.Minute), Fits: fits("L4"), Recommended: "L4", Run: serving,
			},
			{
				ID: "llama-70b", Name: "Llama 3.3 70B", Repo: "bartowski/Llama-3.3-70B-Instruct-GGUF", Format: api.FormatGGUF,
				Quant: "Q4_K_M", SizeBytes: 42_500_000_000, Engine: api.EngineLlamaCpp, GPU: "A100",
				Drive: api.DriveAbsent, Fits: fits("A100"), Recommended: "A100", Run: starting,
			},
			{
				ID: "gemma-12b", Name: "Gemma 3 12B uncensored", Repo: "mlabonne/gemma-3-12b-it-abliterated-GGUF", Format: api.FormatGGUF,
				Quant: "Q5_K_M", SizeBytes: 8_440_000_000, Engine: api.EngineLlamaCpp, Vision: true, MMProj: "mmproj-f16.gguf",
				Drive: api.DrivePresent, Fits: fits("L4"), Recommended: "L4",
			},
		},
		Runs:     []api.Run{*serving, *starting},
		Endpoint: api.Endpoint{BaseURL: "http://127.0.0.1:7745/v1", APIKey: "sk-collab-0123456789abcdef", Port: 7745, Listening: true},
		OMP:      api.OMPStatus{Enabled: true, Detected: true, Path: "/home/u/.omp/agent/models.yml", Provider: "collaborator", SyncedAt: ago(5 * time.Minute), ModelRefs: []string{"collaborator/qwen3-8b-abl"}},
		Settings: api.Settings{
			Storage: api.StorageDrive, DriveFolder: "collaborator/models", IdleTimeoutMinutes: 30, OrphanTimeoutMinutes: 60,
			DefaultGPU: "", Port: 7745, HFTokenSet: true, OMPEnabled: true, OMPProvider: "collaborator", AutoStopOnFailure: true, VLLMPackage: "vllm",
		},
		GPUs: []api.GPUInfo{
			{Name: "T4", Label: "NVIDIA T4 · 16 GB", VRAMMiB: 15360, CUPerHour: 1.19},
			{Name: "L4", Label: "NVIDIA L4 · 24 GB", VRAMMiB: 23034, CUPerHour: 1.71, CUObserved: true},
			{Name: "A100", Label: "NVIDIA A100 · 40 GB", VRAMMiB: 40960, CUPerHour: 5.40, Unavailable: "no A100 available right now"},
		},
		Sessions: []api.RemoteSession{
			{Name: "collab-qwen", Hardware: "L4", Shape: "standard", Ours: true},
			{Name: "browser-notebook", Hardware: "T4", Shape: "standard", Ours: false},
		},
		Events: []api.Event{
			{Time: ago(40 * time.Minute), Level: "info", ModelID: "qwen3-8b-abl", Text: "runtime assigned (L4)"},
			{Time: ago(35 * time.Minute), Level: "info", ModelID: "qwen3-8b-abl", Text: "serving at http://127.0.0.1:7745/v1"},
			{Time: ago(2 * time.Minute), Level: "warn", ModelID: "llama-70b", Text: "A100 unavailable, retrying"},
		},
	}
}

func setupFixture() api.State {
	st := fixtureState()
	st.Models, st.Runs, st.Sessions = nil, nil, nil
	st.Setup = api.SetupStatus{
		State: api.SetupInstalling, Step: "installing Google Colab CLI",
		Progress: &api.Progress{Done: 3, Total: 5, Unit: "packages"},
		Log:      []string{"Resolved 14 packages in 120ms", "Downloading google-colab-cli (1.2 MB)", "Installed 14 packages in 30ms"},
	}
	st.Auth = api.AuthStatus{State: api.AuthSignedOut}
	st.Usage = api.Usage{}
	st.Settings.HFTokenSet = false
	return st
}
