package api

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
	"os"
	"os/exec"
	"strconv"
	"syscall"
	"time"
)

// Routes served by the daemon on its unix socket:
//
//	GET    /v1/state?since=N&wait=SECONDS   → State (long-poll until Version > N)
//	POST   /v1/setup                        {"force":bool} install/repair toolchain
//	POST   /v1/auth/login                   start Google sign-in (creates an Action)
//	POST   /v1/auth/logout
//	POST   /v1/actions/{id}                 ResolveRequest
//	POST   /v1/models                       AddModelRequest → Model
//	PATCH  /v1/models/{id}                  ModelPatch → Model
//	DELETE /v1/models/{id}
//	POST   /v1/models/{id}/start            StartRequest
//	POST   /v1/models/{id}/stop
//	POST   /v1/models/{id}/download         copy into the Drive library
//	GET    /v1/models/{id}/logs?tail=N      text/plain
//	POST   /v1/runs/{id}/cancel
//	POST   /v1/search                       SearchRequest → []HFModel
//	GET    /v1/repo?repo=R&revision=V       RepoDetails
//	POST   /v1/settings                     SettingsPatch → Settings
//	POST   /v1/omp/sync
//	POST   /v1/sessions/{name}/stop         stop any Colab session by name
//	POST   /v1/usage/refresh
//	POST   /v1/shutdown

// Client talks to the daemon over its unix socket.
type Client struct {
	Socket string
	http   *http.Client
}

// NewClient returns a client for the daemon socket at path.
func NewClient(socket string) *Client {
	tr := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			var d net.Dialer
			return d.DialContext(ctx, "unix", socket)
		},
		MaxIdleConns:    4,
		IdleConnTimeout: 30 * time.Second,
	}
	return &Client{Socket: socket, http: &http.Client{Transport: tr}}
}

// Error is a non-2xx daemon response.
type Error struct {
	Status  int
	Message string
}

func (e *Error) Error() string { return e.Message }

// IsNotRunning reports whether err means the daemon socket is not reachable.
func IsNotRunning(err error) bool {
	var ne *net.OpError
	return errors.As(err, &ne) || errors.Is(err, syscall.ENOENT) || errors.Is(err, syscall.ECONNREFUSED)
}

func (c *Client) do(ctx context.Context, method, path string, in, out any) error {
	var body io.Reader
	if in != nil {
		b, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body = bytes.NewReader(b)
	}
	req, err := http.NewRequestWithContext(ctx, method, "http://collaborator"+path, body)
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
	if resp.StatusCode/100 != 2 {
		var eb ErrorBody
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		if json.Unmarshal(raw, &eb) != nil || eb.Error == "" {
			eb.Error = fmt.Sprintf("daemon: %s", resp.Status)
		}
		return &Error{Status: resp.StatusCode, Message: eb.Error}
	}
	switch o := out.(type) {
	case nil:
		_, _ = io.Copy(io.Discard, resp.Body)
		return nil
	case *string:
		raw, err := io.ReadAll(resp.Body)
		*o = string(raw)
		return err
	default:
		return json.NewDecoder(resp.Body).Decode(out)
	}
}

// Ping checks that the daemon answers.
func (c *Client) Ping(ctx context.Context) error {
	_, err := c.State(ctx, 0, 0)
	return err
}

// State fetches the snapshot. With wait > 0 the call blocks until the state
// version exceeds since or wait elapses.
func (c *Client) State(ctx context.Context, since uint64, wait time.Duration) (*State, error) {
	q := url.Values{}
	if since > 0 {
		q.Set("since", strconv.FormatUint(since, 10))
	}
	if wait > 0 {
		q.Set("wait", strconv.Itoa(int(wait/time.Second)))
	}
	var s State
	if err := c.do(ctx, http.MethodGet, "/v1/state?"+q.Encode(), nil, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// Setup installs or repairs the managed toolchain.
func (c *Client) Setup(ctx context.Context, force bool) error {
	return c.do(ctx, http.MethodPost, "/v1/setup", map[string]bool{"force": force}, nil)
}

// Login starts Google sign-in; watch State.Actions for the auth_code action.
func (c *Client) Login(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/auth/login", struct{}{}, nil)
}

// Logout clears the Colab CLI credentials.
func (c *Client) Logout(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/auth/logout", struct{}{}, nil)
}

// ResolveAction completes or cancels a pending action.
func (c *Client) ResolveAction(ctx context.Context, id string, r ResolveRequest) error {
	return c.do(ctx, http.MethodPost, "/v1/actions/"+url.PathEscape(id), r, nil)
}

// AddModel adds a model to the library.
func (c *Client) AddModel(ctx context.Context, r AddModelRequest) (*Model, error) {
	var m Model
	if err := c.do(ctx, http.MethodPost, "/v1/models", r, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

// UpdateModel edits a library model.
func (c *Client) UpdateModel(ctx context.Context, id string, p ModelPatch) (*Model, error) {
	var m Model
	if err := c.do(ctx, http.MethodPatch, "/v1/models/"+url.PathEscape(id), p, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

// RemoveModel deletes a model from the library (Drive files are kept).
func (c *Client) RemoveModel(ctx context.Context, id string) error {
	return c.do(ctx, http.MethodDelete, "/v1/models/"+url.PathEscape(id), nil, nil)
}

// StartModel starts serving a model.
func (c *Client) StartModel(ctx context.Context, id string, r StartRequest) error {
	return c.do(ctx, http.MethodPost, "/v1/models/"+url.PathEscape(id)+"/start", r, nil)
}

// StopModel stops serving a model and releases its runtime.
func (c *Client) StopModel(ctx context.Context, id string) error {
	return c.do(ctx, http.MethodPost, "/v1/models/"+url.PathEscape(id)+"/stop", struct{}{}, nil)
}

// DownloadModel queues a copy of the model into the Google Drive library.
func (c *Client) DownloadModel(ctx context.Context, id string) error {
	return c.do(ctx, http.MethodPost, "/v1/models/"+url.PathEscape(id)+"/download", struct{}{}, nil)
}

// Logs returns recent log text for a model (daemon + runtime logs).
func (c *Client) Logs(ctx context.Context, id string, tail int) (string, error) {
	var s string
	err := c.do(ctx, http.MethodGet, "/v1/models/"+url.PathEscape(id)+"/logs?tail="+strconv.Itoa(tail), nil, &s)
	return s, err
}

// CancelRun cancels an active run (serve or download).
func (c *Client) CancelRun(ctx context.Context, id string) error {
	return c.do(ctx, http.MethodPost, "/v1/runs/"+url.PathEscape(id)+"/cancel", struct{}{}, nil)
}

// Search searches Hugging Face.
func (c *Client) Search(ctx context.Context, r SearchRequest) ([]HFModel, error) {
	var out []HFModel
	err := c.do(ctx, http.MethodPost, "/v1/search", r, &out)
	return out, err
}

// Repo inspects a Hugging Face repo (variants, sizes, GPU fits).
func (c *Client) Repo(ctx context.Context, repo, revision string) (*RepoDetails, error) {
	q := url.Values{"repo": {repo}}
	if revision != "" {
		q.Set("revision", revision)
	}
	var d RepoDetails
	if err := c.do(ctx, http.MethodGet, "/v1/repo?"+q.Encode(), nil, &d); err != nil {
		return nil, err
	}
	return &d, nil
}

// UpdateSettings changes preferences and returns the result.
func (c *Client) UpdateSettings(ctx context.Context, p SettingsPatch) (*Settings, error) {
	var s Settings
	if err := c.do(ctx, http.MethodPost, "/v1/settings", p, &s); err != nil {
		return nil, err
	}
	return &s, nil
}

// SyncOMP rewrites the oh-my-pi provider entry now.
func (c *Client) SyncOMP(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/omp/sync", struct{}{}, nil)
}

// StopSession stops any Colab session by CLI session name.
func (c *Client) StopSession(ctx context.Context, name string) error {
	return c.do(ctx, http.MethodPost, "/v1/sessions/"+url.PathEscape(name)+"/stop", struct{}{}, nil)
}

// RefreshUsage re-reads the compute-unit balance.
func (c *Client) RefreshUsage(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/usage/refresh", struct{}{}, nil)
}

// Shutdown stops the daemon process (remote runtimes keep running).
func (c *Client) Shutdown(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/v1/shutdown", struct{}{}, nil)
}

// Connect returns a client for socket, starting the daemon with
// `exe daemon` (detached, output appended to logPath) when it is not running.
func Connect(ctx context.Context, socket, exe, logPath string) (*Client, error) {
	c := NewClient(socket)
	pctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	err := c.Ping(pctx)
	cancel()
	if err == nil {
		return c, nil
	}
	if err := SpawnDaemon(exe, logPath); err != nil {
		return nil, fmt.Errorf("start daemon: %w", err)
	}
	deadline := time.Now().Add(10 * time.Second)
	for {
		pctx, cancel := context.WithTimeout(ctx, time.Second)
		err = c.Ping(pctx)
		cancel()
		if err == nil {
			return c, nil
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("daemon did not come up (see %s): %w", logPath, err)
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(150 * time.Millisecond):
		}
	}
}

// SpawnDaemon starts `exe daemon` in its own session without a controlling
// terminal so that child Colab CLI prompts can never read the user's tty.
func SpawnDaemon(exe, logPath string) error {
	logf, err := os.OpenFile(logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	defer logf.Close()
	devnull, err := os.Open(os.DevNull)
	if err != nil {
		return err
	}
	defer devnull.Close()
	cmd := exec.Command(exe, "daemon")
	cmd.Stdin = devnull
	cmd.Stdout = logf
	cmd.Stderr = logf
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		return err
	}
	return cmd.Process.Release()
}
