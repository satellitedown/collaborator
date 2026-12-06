package daemon

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
)

// proxy is the local OpenAI-compatible router: one endpoint for every running
// model, routed by the request's "model" field over each runtime's SSH link.
type proxy struct {
	d *Daemon

	mu     sync.Mutex
	srv    *http.Server
	routes map[string]*route
}

type route struct {
	r  *run
	rp *httputil.ReverseProxy
}

func newProxy(d *Daemon) *proxy {
	return &proxy{d: d, routes: map[string]*route{}}
}

// restartProxy (re)binds the router to the configured port.
func (d *Daemon) restartProxy() {
	d.mu.Lock()
	port := d.settings.Server.Port
	key := d.settings.Server.APIKey
	d.mu.Unlock()
	p := d.proxy
	p.mu.Lock()
	old := p.srv
	p.srv = nil
	p.mu.Unlock()
	if old != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		_ = old.Shutdown(ctx)
		cancel()
	}
	addr := net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	ep := api.Endpoint{BaseURL: fmt.Sprintf("http://%s/v1", addr), APIKey: key, Port: port}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		ep.Error = fmt.Sprintf("cannot listen on %s: %v (change the port in Settings)", addr, err)
		d.mu.Lock()
		d.endpoint = ep
		d.changedLocked()
		d.mu.Unlock()
		d.event("error", "", "Local endpoint unavailable: %v", err)
		return
	}
	srv := &http.Server{Handler: p, ReadHeaderTimeout: 30 * time.Second}
	p.mu.Lock()
	p.srv = srv
	p.mu.Unlock()
	go func() { _ = srv.Serve(ln) }()
	ep.Listening = true
	d.mu.Lock()
	d.endpoint = ep
	for _, r := range d.runs {
		if r.pub.Phase == api.PhaseReady {
			r.pub.Endpoint = ep.BaseURL
		}
	}
	d.changedLocked()
	d.mu.Unlock()
}

func (p *proxy) close() {
	p.mu.Lock()
	srv := p.srv
	p.srv = nil
	p.mu.Unlock()
	if srv != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		_ = srv.Shutdown(ctx)
		cancel()
	}
}

// register routes r's model to its runtime server.
func (p *proxy) register(r *run) {
	tr := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			r.rt.mu.Lock()
			t := r.rt.tr
			r.rt.mu.Unlock()
			if t == nil {
				return nil, errors.New("runtime connection closed")
			}
			p.d.mu.Lock()
			port := r.serverPort
			p.d.mu.Unlock()
			return t.Dial(ctx, net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
		},
		MaxIdleConnsPerHost:   8,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 0, // long prompts can take minutes before the first byte
		DisableCompression:    true,
	}
	rp := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.Out.URL.Scheme = "http"
			pr.Out.URL.Host = "runtime"
			pr.Out.Host = "127.0.0.1"
			pr.Out.Header.Del("Authorization")
			pr.Out.Header.Del("X-Api-Key")
		},
		Transport:     tr,
		FlushInterval: -1,
		ErrorHandler: func(w http.ResponseWriter, req *http.Request, err error) {
			if errors.Is(err, context.Canceled) {
				return
			}
			writeOpenAIError(w, http.StatusBadGateway, "upstream_error", "the Colab runtime did not answer: "+err.Error())
		},
	}
	p.mu.Lock()
	p.routes[r.model.ID] = &route{r: r, rp: rp}
	p.mu.Unlock()
}

func (p *proxy) unregister(r *run) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if rt, ok := p.routes[r.model.ID]; ok && rt.r == r {
		delete(p.routes, r.model.ID)
		if t, ok := rt.rp.Transport.(*http.Transport); ok {
			t.CloseIdleConnections()
		}
	}
}

func writeOpenAIError(w http.ResponseWriter, status int, typ, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": msg, "type": typ, "code": status}})
}

func (p *proxy) authorized(req *http.Request) bool {
	p.d.mu.Lock()
	key := p.d.settings.Server.APIKey
	p.d.mu.Unlock()
	got := strings.TrimSpace(strings.TrimPrefix(req.Header.Get("Authorization"), "Bearer "))
	if got == "" {
		got = strings.TrimSpace(req.Header.Get("X-Api-Key"))
	}
	return got != "" && subtle.ConstantTimeCompare([]byte(got), []byte(key)) == 1
}

const maxBody = 64 << 20

func (p *proxy) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if req.URL.Path == "/health" || req.URL.Path == "/" {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"status":"ok","service":"collaborator"}`)
		return
	}
	if !p.authorized(req) {
		writeOpenAIError(w, http.StatusUnauthorized, "invalid_api_key", "missing or wrong API key (see `collaborator endpoint`)")
		return
	}
	if req.Method == http.MethodGet && (req.URL.Path == "/v1/models" || req.URL.Path == "/models") {
		p.listModels(w)
		return
	}
	if !strings.HasPrefix(req.URL.Path, "/v1/") {
		writeOpenAIError(w, http.StatusNotFound, "not_found", "unknown path "+req.URL.Path)
		return
	}
	var body []byte
	model := ""
	if req.Body != nil && req.Method != http.MethodGet {
		var err error
		body, err = io.ReadAll(io.LimitReader(req.Body, maxBody+1))
		if err != nil {
			writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "could not read request body")
			return
		}
		if len(body) > maxBody {
			writeOpenAIError(w, http.StatusRequestEntityTooLarge, "invalid_request_error", "request body too large")
			return
		}
		var probe struct {
			Model string `json:"model"`
		}
		_ = json.Unmarshal(body, &probe)
		model = probe.Model
	}
	rt, status, msg := p.resolve(model)
	if rt == nil {
		writeOpenAIError(w, status, "model_not_available", msg)
		return
	}
	if model != rt.r.model.ID && len(body) > 0 {
		body = rewriteModel(body, rt.r.model.ID)
	}
	req.Body = io.NopCloser(bytes.NewReader(body))
	req.ContentLength = int64(len(body))
	req.Header.Set("Content-Length", strconv.Itoa(len(body)))

	p.d.touch(rt.r, +1)
	defer p.d.touch(rt.r, -1)
	rt.rp.ServeHTTP(w, req)
}

// resolve finds the route for a requested model id.
func (p *proxy) resolve(model string) (*route, int, string) {
	p.mu.Lock()
	rt := p.routes[model]
	n := len(p.routes)
	var only *route
	for _, r := range p.routes {
		only = r
	}
	p.mu.Unlock()
	if rt != nil {
		return rt, 0, ""
	}
	// Tolerate clients that send a repo id or another alias: if exactly one
	// model is running, route to it.
	p.d.mu.Lock()
	m := p.d.modelLocked(model)
	if m == nil {
		for i := range p.d.library {
			if strings.EqualFold(p.d.library[i].Repo, model) {
				m = &p.d.library[i]
				break
			}
		}
	}
	var phase string
	if m != nil {
		if r := p.d.activeServeRun(m.ID); r != nil {
			phase = r.pub.Phase.Label()
			if r.pub.Progress != nil && r.pub.Progress.Total > 0 {
				phase += fmt.Sprintf(" %.0f%%", 100*r.pub.Progress.Fraction())
			}
		}
	}
	p.d.mu.Unlock()
	if m != nil {
		p.mu.Lock()
		rt = p.routes[m.ID]
		p.mu.Unlock()
		if rt != nil {
			return rt, 0, ""
		}
		if phase != "" {
			return nil, http.StatusServiceUnavailable, fmt.Sprintf("%s is starting on Colab (%s); try again when it is ready", m.Name, phase)
		}
		return nil, http.StatusServiceUnavailable, fmt.Sprintf("%s is not running. Start it with `collaborator start %s` or from the Collaborator app", m.Name, m.ID)
	}
	if n == 1 {
		return only, 0, ""
	}
	if n == 0 {
		return nil, http.StatusServiceUnavailable, "no model is running. Start one with `collaborator start <model>` or from the Collaborator app"
	}
	return nil, http.StatusNotFound, fmt.Sprintf("model %q is not running; running models: %s", model, strings.Join(p.runningIDs(), ", "))
}

func (p *proxy) runningIDs() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	ids := make([]string, 0, len(p.routes))
	for id := range p.routes {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

func (p *proxy) listModels(w http.ResponseWriter) {
	type model struct {
		ID      string `json:"id"`
		Object  string `json:"object"`
		Created int64  `json:"created"`
		OwnedBy string `json:"owned_by"`
		Context int    `json:"context_length,omitempty"`
	}
	out := struct {
		Object string  `json:"object"`
		Data   []model `json:"data"`
	}{Object: "list", Data: []model{}}
	p.mu.Lock()
	for id, rt := range p.routes {
		p.d.mu.Lock()
		out.Data = append(out.Data, model{ID: id, Object: "model", Created: rt.r.pub.ReadyAt.Unix(), OwnedBy: "collaborator", Context: rt.r.pub.Context})
		p.d.mu.Unlock()
	}
	p.mu.Unlock()
	sort.Slice(out.Data, func(i, j int) bool { return out.Data[i].ID < out.Data[j].ID })
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(out)
}

// rewriteModel replaces the top-level "model" field.
func rewriteModel(body []byte, model string) []byte {
	var m map[string]json.RawMessage
	if json.Unmarshal(body, &m) != nil {
		return body
	}
	b, _ := json.Marshal(model)
	m["model"] = b
	out, err := json.Marshal(m)
	if err != nil {
		return body
	}
	return out
}

// touch records request activity for idle tracking.
func (d *Daemon) touch(r *run, delta int) {
	d.mu.Lock()
	r.pub.InFlight += delta
	if delta > 0 {
		r.pub.Requests++
	}
	if r.pub.InFlight < 0 {
		r.pub.InFlight = 0
	}
	r.pub.LastActive = time.Now()
	d.updateIdleLocked(r)
	d.changedLocked()
	d.mu.Unlock()
}
