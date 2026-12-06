package remote

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

// Progress mirrors the agent's progress object.
type Progress struct {
	Done  int64   `json:"done"`
	Total int64   `json:"total"`
	Rate  float64 `json:"rate"`
}

// GPU is the runtime accelerator as reported by nvidia-smi.
type GPU struct {
	Name           string  `json:"name"`
	Count          int     `json:"count"`
	MemoryTotalMiB int     `json:"memory_total_mib"`
	MemoryUsedMiB  int     `json:"memory_used_mib"`
	UtilizationPct float64 `json:"utilization_pct"`
	Driver         string  `json:"driver"`
	CUDA           string  `json:"cuda"`
	ComputeCap     string  `json:"compute_cap"`
}

// System is the runtime machine.
type System struct {
	GPU             *GPU  `json:"gpu"`
	CPUCount        int   `json:"cpu_count"`
	MemTotalMiB     int   `json:"mem_total_mib"`
	MemAvailableMiB int   `json:"mem_available_mib"`
	DiskFreeBytes   int64 `json:"disk_free_bytes"`
	DiskTotalBytes  int64 `json:"disk_total_bytes"`
}

// Drive is the Google Drive mount state on the runtime.
type Drive struct {
	Mounted bool   `json:"mounted"`
	Path    string `json:"path"`
}

// Task is a fetch/save task.
type Task struct {
	ID         string    `json:"id"`
	Kind       string    `json:"kind"`
	ModelID    string    `json:"model_id"`
	State      string    `json:"state"`
	Phase      string    `json:"phase"`
	Message    string    `json:"message"`
	Progress   *Progress `json:"progress"`
	Error      string    `json:"error"`
	StartedAt  float64   `json:"started_at"`
	FinishedAt float64   `json:"finished_at"`
}

// Server is the model server state.
type Server struct {
	State      string    `json:"state"`
	Message    string    `json:"message"`
	Progress   *Progress `json:"progress"`
	ModelID    string    `json:"model_id"`
	ServedName string    `json:"served_name"`
	Engine     string    `json:"engine"`
	Port       int       `json:"port"`
	PID        int       `json:"pid"`
	Context    int       `json:"context"`
	Source     string    `json:"source"`
	StartedAt  float64   `json:"started_at"`
	ReadyAt    float64   `json:"ready_at"`
	Error      string    `json:"error"`
	ExitCode   *int      `json:"exit_code"`
	LogTail    []string  `json:"log_tail"`
}

// Hold is the keep-alive cell state.
type Hold struct {
	ActiveID string   `json:"active_id"`
	LastSeen *float64 `json:"last_seen"`
	Released bool     `json:"released"`
}

// Watchdog is the orphan watchdog state.
type Watchdog struct {
	LastContact   float64  `json:"last_contact"`
	OrphanTimeout int      `json:"orphan_timeout"`
	FiredAt       *float64 `json:"fired_at"`
}

// Status is GET /v1/status.
type Status struct {
	Version   string   `json:"version"`
	PID       int      `json:"pid"`
	StartedAt float64  `json:"started_at"`
	Now       float64  `json:"now"`
	Root      string   `json:"root"`
	System    System   `json:"system"`
	Drive     Drive    `json:"drive"`
	Tasks     []Task   `json:"tasks"`
	Server    Server   `json:"server"`
	Hold      Hold     `json:"hold"`
	Watchdog  Watchdog `json:"watchdog"`
}

// Task returns the task with id, or nil.
func (s *Status) Task(id string) *Task {
	for i := range s.Tasks {
		if s.Tasks[i].ID == id {
			return &s.Tasks[i]
		}
	}
	return nil
}

// HoldAge is how long ago the keep-alive cell checked in (or -1 if never).
func (s *Status) HoldAge() time.Duration {
	if s.Hold.LastSeen == nil || s.Now == 0 {
		return -1
	}
	return time.Duration((s.Now - *s.Hold.LastSeen) * float64(time.Second))
}

// FileSpec is one file to fetch.
type FileSpec struct {
	Path   string  `json:"path"`
	Size   int64   `json:"size"`
	SHA256 *string `json:"sha256"`
}

// Sizing feeds the agent's context auto-sizing.
type Sizing struct {
	WeightsBytes    int64 `json:"weights_bytes"`
	KVBytesPerToken int64 `json:"kv_bytes_per_token"`
	MaxContext      int   `json:"max_context"`
	MinContext      int   `json:"min_context"`
}

// LlamaBuild is one prebuilt llama.cpp variant.
type LlamaBuild struct {
	CUDA      string `json:"cuda,omitempty"`
	URL       string `json:"url"`
	CudartURL string `json:"cudart_url,omitempty"`
}

// LlamaCpp selects the llama.cpp release.
type LlamaCpp struct {
	Tag       string                `json:"tag"`
	Builds    map[string]LlamaBuild `json:"builds"`
	SourceURL string                `json:"source_url"`
}

// VLLM configures vLLM.
type VLLM struct {
	Package         string `json:"package"`
	ToolParser      string `json:"tool_parser"`
	ReasoningParser string `json:"reasoning_parser"`
	TrustRemoteCode bool   `json:"trust_remote_code"`
}

// ServeRequest is POST /v1/serve.
type ServeRequest struct {
	ModelID     string     `json:"model_id"`
	ServedName  string     `json:"served_name"`
	Engine      string     `json:"engine"`
	Repo        string     `json:"repo"`
	Revision    string     `json:"revision"`
	Files       []FileSpec `json:"files"`
	HFToken     string     `json:"hf_token"`
	DriveDir    string     `json:"drive_dir"`
	SaveToDrive bool       `json:"save_to_drive"`
	ModelFile   string     `json:"model_file"`
	MMProjFile  string     `json:"mmproj_file"`
	Context     int        `json:"context"`
	Sizing      Sizing     `json:"sizing"`
	KVCacheType string     `json:"kv_cache_type"`
	ExtraArgs   []string   `json:"extra_args"`
	LlamaCpp    *LlamaCpp  `json:"llama_cpp,omitempty"`
	VLLM        *VLLM      `json:"vllm,omitempty"`
	CacheDir    string     `json:"cache_dir"`
}

// FetchRequest is POST /v1/fetch.
type FetchRequest struct {
	TaskID   string         `json:"task_id"`
	ModelID  string         `json:"model_id"`
	Repo     string         `json:"repo"`
	Revision string         `json:"revision"`
	Files    []FileSpec     `json:"files"`
	HFToken  string         `json:"hf_token"`
	DriveDir string         `json:"drive_dir"`
	Meta     map[string]any `json:"meta"`
}

// DriveModel is one entry of GET /v1/drive/models.
type DriveModel struct {
	Dir      string          `json:"dir"`
	Complete bool            `json:"complete"`
	Size     int64           `json:"size"`
	Manifest json.RawMessage `json:"manifest"`
}

// DriveListing is GET /v1/drive/models.
type DriveListing struct {
	Mounted bool         `json:"mounted"`
	Models  []DriveModel `json:"models"`
}

// Client talks to the agent through a dialer (the SSH transport).
type Client struct {
	http *http.Client
	base string
}

// NewClient returns a client for the agent listening on the runtime's
// 127.0.0.1:port, reached through dial.
func NewClient(dial func(ctx context.Context, addr string) (net.Conn, error), port int) *Client {
	addr := net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	tr := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dial(ctx, addr)
		},
		MaxIdleConnsPerHost: 2,
		IdleConnTimeout:     60 * time.Second,
	}
	return &Client{http: &http.Client{Transport: tr, Timeout: 60 * time.Second}, base: "http://agent"}
}

// AgentError is an error response from the agent.
type AgentError struct {
	Status  int
	Message string
}

func (e *AgentError) Error() string { return "runtime agent: " + e.Message }

func (c *Client) do(ctx context.Context, method, path string, in, out any) error {
	var body io.Reader
	if in != nil {
		b, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+path, body)
	if err != nil {
		return err
	}
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil {
		return err
	}
	if resp.StatusCode/100 != 2 {
		var eb struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(raw, &eb) != nil || eb.Error == "" {
			eb.Error = fmt.Sprintf("%s: %s", resp.Status, strings.TrimSpace(string(raw)))
		}
		return &AgentError{Status: resp.StatusCode, Message: eb.Error}
	}
	switch o := out.(type) {
	case nil:
		return nil
	case *string:
		*o = string(raw)
		return nil
	default:
		return json.Unmarshal(raw, out)
	}
}

// Status fetches the agent status.
func (c *Client) Status(ctx context.Context) (*Status, error) {
	var s Status
	return &s, c.do(ctx, http.MethodGet, "/v1/status", nil, &s)
}

// Heartbeat records daemon contact and sets the orphan timeout (seconds).
func (c *Client) Heartbeat(ctx context.Context, orphanTimeout int) (*Status, error) {
	var s Status
	return &s, c.do(ctx, http.MethodPost, "/v1/heartbeat", map[string]int{"orphan_timeout": orphanTimeout}, &s)
}

// Serve starts the serve pipeline.
func (c *Client) Serve(ctx context.Context, r ServeRequest) (*Status, error) {
	var s Status
	return &s, c.do(ctx, http.MethodPost, "/v1/serve", r, &s)
}

// Fetch starts a Drive fetch task.
func (c *Client) Fetch(ctx context.Context, r FetchRequest) error {
	return c.do(ctx, http.MethodPost, "/v1/fetch", r, nil)
}

// StopServer stops the model server.
func (c *Client) StopServer(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/stop", struct{}{}, nil)
}

// Cancel cancels a task.
func (c *Client) Cancel(ctx context.Context, taskID string) error {
	return c.do(ctx, http.MethodPost, "/v1/cancel", map[string]string{"task_id": taskID}, nil)
}

// ReleaseHold makes the keep-alive cell finish.
func (c *Client) ReleaseHold(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/release-hold", struct{}{}, nil)
}

// ResumeHold allows a keep-alive cell to hold again.
func (c *Client) ResumeHold(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/resume-hold", struct{}{}, nil)
}

// Logs returns the tail of a runtime log (server, agent, install).
func (c *Client) Logs(ctx context.Context, name string, tail int) (string, error) {
	var s string
	err := c.do(ctx, http.MethodGet, "/v1/logs?name="+url.QueryEscape(name)+"&tail="+strconv.Itoa(tail), nil, &s)
	return s, err
}

// DriveModels lists model folders under a Drive-relative directory.
func (c *Client) DriveModels(ctx context.Context, dir string) (*DriveListing, error) {
	var l DriveListing
	return &l, c.do(ctx, http.MethodGet, "/v1/drive/models?dir="+url.QueryEscape(dir), nil, &l)
}

// Shutdown stops everything on the runtime agent.
func (c *Client) Shutdown(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/shutdown", struct{}{}, nil)
}

// Runner executes shell commands on the runtime (the SSH transport).
type Runner interface {
	Run(ctx context.Context, cmd string, stdin io.Reader) (stdout, stderr string, code int, err error)
}

// agentInfo is agent.json.
type agentInfo struct {
	Version string `json:"version"`
	PID     int    `json:"pid"`
	Port    int    `json:"port"`
}

const rootExpr = `"${COLLAB_ROOT:-/content}"`

// Deploy uploads the agent (unless an identical version is already running)
// and returns its port.
func Deploy(ctx context.Context, r Runner) (int, error) {
	if info, ok := readAgentInfo(ctx, r); ok && info.Version == AgentVersion {
		return info.Port, nil
	}
	script := `set -e; R=` + rootExpr + `; mkdir -p "$R/collaborator/logs"; cat > "$R/collaborator/agent.py.tmp"; mv "$R/collaborator/agent.py.tmp" "$R/collaborator/agent.py"`
	if _, se, code, err := r.Run(ctx, script, bytes.NewReader(AgentSource)); err != nil || code != 0 {
		return 0, fmt.Errorf("upload runtime agent: %v %s", err, strings.TrimSpace(se))
	}
	// A stale agent from an older version is replaced.
	start := `R=` + rootExpr + `; cd "$R/collaborator" || exit 1
if [ -f agent.json ]; then pid=$(python3 -c 'import json;print(json.load(open("agent.json")).get("pid",0))' 2>/dev/null || echo 0); [ "$pid" -gt 0 ] && kill "$pid" 2>/dev/null; rm -f agent.json; sleep 1; fi
setsid nohup python3 agent.py --root "$R" >> logs/agent.out 2>&1 < /dev/null &
echo started`
	if _, se, code, err := r.Run(ctx, start, nil); err != nil || code != 0 {
		return 0, fmt.Errorf("start runtime agent: %v %s", err, strings.TrimSpace(se))
	}
	deadline := time.Now().Add(45 * time.Second)
	for time.Now().Before(deadline) {
		if info, ok := readAgentInfo(ctx, r); ok {
			return info.Port, nil
		}
		select {
		case <-ctx.Done():
			return 0, ctx.Err()
		case <-time.After(time.Second):
		}
	}
	out, _, _, _ := r.Run(ctx, `tail -n 20 `+rootExpr+`/collaborator/logs/agent.out 2>/dev/null`, nil)
	return 0, fmt.Errorf("runtime agent did not start: %s", strings.TrimSpace(out))
}

func readAgentInfo(ctx context.Context, r Runner) (agentInfo, bool) {
	out, _, code, err := r.Run(ctx, `R=`+rootExpr+`; f="$R/collaborator/agent.json"; [ -f "$f" ] || exit 3; cat "$f"; pid=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["pid"])' "$f"); kill -0 "$pid" 2>/dev/null || exit 4`, nil)
	if err != nil || code != 0 {
		return agentInfo{}, false
	}
	var info agentInfo
	if json.Unmarshal([]byte(strings.TrimSpace(out)), &info) != nil || info.Port == 0 {
		return agentInfo{}, false
	}
	return info, true
}

// ErrNotRunning is returned when an agent request finds no agent.
var ErrNotRunning = errors.New("runtime agent is not running")
