package daemon

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/colab"
	"github.com/satellitedown/collaborator/internal/config"
	"github.com/satellitedown/collaborator/internal/paths"
	"github.com/satellitedown/collaborator/internal/remote"
)

// sessionPrefix marks Colab sessions created by collaborator.
const sessionPrefix = "cb-"

// runtimeConn is one allocated Colab runtime and the channels to it.
type runtimeConn struct {
	session   string
	gpuID     string // GPU option id, "CPU" for CPU runtimes
	allocated bool

	mu    sync.Mutex
	tr    *colab.Transport
	agent *remote.Client
	hold  *exec.Cmd
}

func (rt *runtimeConn) holdRunning() bool {
	rt.mu.Lock()
	defer rt.mu.Unlock()
	return rt.hold != nil
}

func (rt *runtimeConn) close() {
	rt.mu.Lock()
	tr, hold := rt.tr, rt.hold
	rt.tr, rt.agent, rt.hold = nil, nil, nil
	rt.mu.Unlock()
	if hold != nil && hold.Process != nil {
		_ = hold.Process.Kill()
	}
	if tr != nil {
		tr.Close()
	}
}

// run is a serve or download operation.
type run struct {
	pub         api.Run // guarded by Daemon.mu
	model       config.Model
	gpuID       string
	explicitGPU bool
	candidates  []string
	rt          *runtimeConn

	ctx        context.Context
	cancel     context.CancelFunc
	done       chan struct{}
	stopReason string      // set under Daemon.mu before cancel
	detached   atomic.Bool // daemon shutdown: leave the runtime running
	serverPort int
	routed     bool
	claimed    bool   // download runs: picked up by the library worker (guarded by Daemon.mu)
	recovering bool   // re-attaching after a daemon restart: no new timeline steps (guarded by Daemon.mu)
	taskID     string // download runs
}

func (r *run) copyPub() api.Run {
	c := r.pub
	c.Steps = append([]api.Step(nil), r.pub.Steps...)
	c.Tasks = append([]api.Task(nil), r.pub.Tasks...)
	if r.pub.Progress != nil {
		p := *r.pub.Progress
		c.Progress = &p
	}
	if r.pub.GPUStats != nil {
		g := *r.pub.GPUStats
		c.GPUStats = &g
	}
	return c
}

// errStopped marks a deliberate stop.
var errStopped = errors.New("stopped")

// ---- state helpers ----

func (d *Daemon) setPhase(r *run, p api.Phase, msg string) {
	d.mu.Lock()
	now := time.Now()
	if !r.recovering || p.Terminal() {
		if n := len(r.pub.Steps); n > 0 && r.pub.Steps[n-1].Ended.IsZero() {
			r.pub.Steps[n-1].Ended = now
		}
		if p != r.pub.Phase || len(r.pub.Steps) == 0 {
			r.pub.Steps = append(r.pub.Steps, api.Step{Phase: p, Started: now, Note: msg})
		}
	}
	r.pub.Phase = p
	r.pub.Message = msg
	r.pub.Progress = nil
	if p.Terminal() {
		r.pub.EndedAt = now
		if n := len(r.pub.Steps); n > 0 {
			r.pub.Steps[n-1].Ended = now
		}
	}
	d.savePersistedLocked()
	d.changedLocked()
	d.mu.Unlock()
	appendModelLog(r.pub.ModelID, fmt.Sprintf("[%s] %s: %s", r.pub.ID, p.Label(), msg))
}

func (d *Daemon) setMsg(r *run, msg string, prog *api.Progress) {
	d.mu.Lock()
	r.pub.Message = msg
	r.pub.Progress = prog
	d.changedLocked()
	d.mu.Unlock()
}

func (d *Daemon) findRun(id string) *run {
	d.mu.Lock()
	defer d.mu.Unlock()
	for _, r := range d.runs {
		if r.pub.ID == id {
			return r
		}
	}
	return nil
}

func (d *Daemon) activeServeRun(modelID string) *run {
	for _, r := range d.runs {
		if r.pub.Kind == api.RunServe && r.pub.ModelID == modelID && r.pub.Active() {
			return r
		}
	}
	return nil
}

func (d *Daemon) orphanSeconds() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.settings.Colab.OrphanTimeoutMinutes * 60
}

// ---- starting ----

func sessionName(modelID string) string {
	s := strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9':
			return r
		case r >= 'A' && r <= 'Z':
			return r + 32
		}
		return '-'
	}, modelID)
	s = strings.Trim(s, "-")
	if len(s) > 24 {
		s = strings.TrimRight(s[:24], "-")
	}
	return sessionPrefix + s + "-" + randHex(2)
}

// startServe validates and launches a serve run.
func (d *Daemon) startServe(modelID string, req api.StartRequest) (*run, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.setup.State != api.SetupReady {
		return nil, errConflict("the Colab tools are still being installed")
	}
	if d.auth.State != api.AuthSignedIn {
		return nil, errConflict("sign in to Google first")
	}
	m := d.modelLocked(modelID)
	if m == nil {
		return nil, errNotFound("model")
	}
	if r := d.activeServeRun(modelID); r != nil {
		return nil, errConflict(fmt.Sprintf("%s is already %s", m.Name, r.pub.Phase.Label()))
	}
	if m.MetaError != "" && len(m.Files) == 0 {
		return nil, errConflict("model metadata is incomplete: " + m.MetaError)
	}
	gpu, explicit, candidates, err := d.chooseGPULocked(m, req.GPU)
	if err != nil {
		return nil, err
	}
	highMem := d.settings.Colab.HighMem
	if req.HighMem != nil {
		highMem = *req.HighMem
	}
	ctx, cancel := context.WithCancel(d.ctx)
	r := &run{
		model:       *m,
		gpuID:       gpu,
		explicitGPU: explicit,
		candidates:  candidates,
		ctx:         ctx,
		cancel:      cancel,
		done:        make(chan struct{}),
		rt:          &runtimeConn{session: sessionName(m.ID), gpuID: gpu},
	}
	r.pub = api.Run{
		ID:        "run-" + randHex(4),
		Kind:      api.RunServe,
		ModelID:   m.ID,
		Session:   r.rt.session,
		GPU:       gpu,
		HighMem:   highMem,
		Phase:     api.PhaseQueued,
		Message:   "Queued",
		CreatedAt: time.Now(),
		Engine:    m.Engine,
		CUPerHour: d.rateLocked(gpu),
		CUApprox:  !d.rateObservedLocked(gpu),
	}
	d.runs = append(d.runs, r)
	d.trimRunsLocked()
	d.savePersistedLocked()
	d.changedLocked()
	go d.serveRun(r, false)
	return r, nil
}

// trimRunsLocked forgets old ended runs.
func (d *Daemon) trimRunsLocked() {
	ended := 0
	for i := len(d.runs) - 1; i >= 0; i-- {
		if !d.runs[i].pub.Active() {
			ended++
			if ended > 30 {
				d.runs = append(d.runs[:i], d.runs[i+1:]...)
			}
		}
	}
}

// stopRun requests a stop; the run goroutine releases the runtime.
func (d *Daemon) stopRun(r *run, reason string) {
	d.mu.Lock()
	if !r.pub.Active() {
		d.mu.Unlock()
		return
	}
	if r.stopReason == "" {
		r.stopReason = reason
	}
	if r.pub.Phase != api.PhaseStopping {
		r.pub.Message = "Stopping…"
		d.changedLocked()
	}
	d.mu.Unlock()
	r.cancel()
}

// ---- the serve pipeline ----

func (d *Daemon) serveRun(r *run, recovering bool) {
	defer close(r.done)
	err := d.serveRunInner(r, recovering)
	d.finishServe(r, err)
}

func (d *Daemon) serveRunInner(r *run, recovering bool) error {
	ctx := r.ctx
	cli := d.cliFor(r.pub.ModelID)
	if !recovering {
		if err := d.allocate(ctx, r, cli); err != nil {
			return err
		}
	}
	st, err := d.attach(ctx, r, cli)
	if err != nil {
		return err
	}
	driveOK := st.Drive.Mounted
	d.mu.Lock()
	useDrive := d.settings.Colab.Storage == api.StorageDrive
	d.mu.Unlock()
	if useDrive && !driveOK {
		driveOK, err = d.ensureDrive(ctx, r, cli, false)
		if err != nil {
			return err
		}
	}
	if driveOK {
		d.scanDrive(ctx, r.rt)
	}
	d.ensureHold(ctx, r, cli, st)
	return d.serveAndMonitor(ctx, r, cli, useDrive && driveOK)
}

// allocate reserves a runtime, falling back across candidate GPUs.
func (d *Daemon) allocate(ctx context.Context, r *run, cli *colab.CLI) error {
	var lastErr error
	for i, id := range r.candidates {
		g, _ := gpuOption(id)
		d.mu.Lock()
		r.gpuID, r.rt.gpuID, r.pub.GPU = id, id, id
		r.pub.CUPerHour, r.pub.CUApprox = d.rateLocked(id), !d.rateObservedLocked(id)
		highMem := g.HighMem || r.pub.HighMem
		d.mu.Unlock()
		d.setPhase(r, api.PhaseAllocating, fmt.Sprintf("Reserving a %s runtime on Colab", g.Label))
		// Never kill an allocation mid-flight: the backend could assign a VM
		// the CLI never records, which would then burn compute units.
		err := cli.New(context.WithoutCancel(ctx), r.rt.session, g.CLI, highMem)
		if err == nil {
			r.rt.allocated = true
			d.clearUnavailable(id)
			d.event("info", r.pub.ModelID, "Reserved %s runtime %s", g.Label, r.rt.session)
			d.refreshUsage()
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return nil
		}
		var ae *colab.AllocError
		if !errors.As(err, &ae) {
			if errors.Is(err, colab.ErrAuthRequired) {
				d.setAuth(api.AuthSignedOut, "", "")
			}
			return err
		}
		lastErr = err
		d.markUnavailable(id, ae.Message)
		if i+1 < len(r.candidates) && ctx.Err() == nil {
			next, _ := gpuOption(r.candidates[i+1])
			d.event("warn", r.pub.ModelID, "%s — trying %s instead", ae.Message, next.Label)
			continue
		}
	}
	if lastErr == nil {
		return errors.New("no GPU candidates")
	}
	if len(r.candidates) > 1 {
		return fmt.Errorf("Colab refused every suitable GPU (%s); last answer: %w", strings.Join(r.candidates, ", "), lastErr)
	}
	return lastErr
}

// attach connects SSH, deploys the agent and returns its first status.
func (d *Daemon) attach(ctx context.Context, r *run, cli *colab.CLI) (*remote.Status, error) {
	signer, err := colab.EnsureKey(paths.SSHKey())
	if err != nil {
		return nil, fmt.Errorf("SSH key: %w", err)
	}
	d.setPhase(r, api.PhaseConnecting, "Opening an SSH channel to the runtime")
	tr := &colab.Transport{
		CLI: cli, Session: r.rt.session, KeyPath: paths.SSHKey(), Signer: signer,
		Log: func(l string) { appendModelLog(r.pub.ModelID, l) },
	}
	r.rt.mu.Lock()
	r.rt.tr = tr
	r.rt.mu.Unlock()
	deadline := time.Now().Add(2 * time.Minute)
	for {
		_, err := tr.Client(ctx)
		if err == nil {
			break
		}
		if errors.Is(err, colab.ErrAuthRequired) {
			d.setAuth(api.AuthSignedOut, "", "")
			return nil, err
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if errors.Is(err, colab.ErrSessionGone) {
			return nil, err
		}
		if time.Now().After(deadline) || strings.Contains(err.Error(), "does not expose SSH") {
			return nil, err
		}
		d.setMsg(r, "Waiting for the runtime's SSH service…", nil)
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(5 * time.Second):
		}
	}
	d.setPhase(r, api.PhaseDeploying, "Starting the runtime agent")
	port, err := remote.Deploy(ctx, sshRunner{tr})
	if err != nil {
		return nil, err
	}
	agent := remote.NewClient(tr.Dial, port)
	r.rt.mu.Lock()
	r.rt.agent = agent
	r.rt.mu.Unlock()
	st, err := agent.Heartbeat(ctx, d.orphanSeconds())
	if err != nil {
		return nil, fmt.Errorf("runtime agent: %w", err)
	}
	d.observeSystem(r, st)
	return st, nil
}

// sshRunner adapts the transport to remote.Runner.
type sshRunner struct{ t *colab.Transport }

func (s sshRunner) Run(ctx context.Context, cmd string, stdin io.Reader) (string, string, int, error) {
	res, err := s.t.Run(ctx, cmd, stdin)
	return res.Stdout, res.Stderr, res.Code, err
}

// observeSystem records the runtime's GPU (VRAM per option, telemetry).
func (d *Daemon) observeSystem(r *run, st *remote.Status) {
	d.mu.Lock()
	defer d.mu.Unlock()
	g := st.System.GPU
	if g == nil {
		r.pub.GPUStats = nil
		return
	}
	r.pub.GPUStats = &api.GPUStats{Name: g.Name, MemoryUsedMiB: g.MemoryUsedMiB, MemoryTotalMiB: g.MemoryTotalMiB, UtilizationPct: g.UtilizationPct}
	if r.gpuID != "" && r.gpuID != "CPU" && g.MemoryTotalMiB > 0 {
		o := d.persist.GPU[r.gpuID]
		if o.VRAMMiB != g.MemoryTotalMiB {
			o.VRAMMiB = g.MemoryTotalMiB
			d.persist.GPU[r.gpuID] = o
			d.savePersistedLocked()
		}
	}
	d.changedLocked()
}

// ensureDrive mounts Google Drive, asking the user for consent when needed.
func (d *Daemon) ensureDrive(ctx context.Context, r *run, cli *colab.CLI, required bool) (bool, error) {
	d.mu.Lock()
	folder := d.settings.Colab.DriveFolder
	d.mu.Unlock()
	d.setPhase(r, api.PhaseMounting, "Mounting Google Drive")
	r.rt.mu.Lock()
	agent := r.rt.agent
	r.rt.mu.Unlock()
	// A keep-alive cell (possibly from an earlier daemon) occupies the
	// kernel, and drivemount runs in the kernel: release it first. The CLI's
	// request simply queues until the cell notices (≤30 s).
	_ = agent.ReleaseHold(ctx)
	confirm := make(chan bool, 1)
	var act *action
	err := cli.DriveMount(ctx, r.rt.session, func(url string) {
		act = d.addAction(api.Action{
			Kind:  api.ActionDriveConsent,
			Title: "Allow Google Drive access",
			Message: fmt.Sprintf("Colab needs your permission to mount Google Drive so models are kept in My Drive/%s. "+
				"Approve in the browser with the same Google account, then continue.", folder),
			URL:   url,
			RunID: r.pub.ID,
		})
		d.setMsg(r, "Waiting for you to approve Google Drive access in the browser", nil)
		go func(a *action) {
			select {
			case res := <-a.resolve:
				confirm <- !res.Cancel
			case <-ctx.Done():
			}
		}(act)
	}, confirm)
	if act != nil {
		d.removeAction(act.pub.ID)
	}
	_ = agent.ResumeHold(context.WithoutCancel(ctx))
	if ctx.Err() != nil {
		return false, ctx.Err()
	}
	if errors.Is(err, colab.ErrAuthRequired) {
		d.setAuth(api.AuthSignedOut, "", "")
		return false, err
	}
	st, serr := agent.Status(ctx)
	if serr == nil && st.Drive.Mounted {
		d.event("info", r.pub.ModelID, "Google Drive mounted")
		return true, nil
	}
	if err == nil {
		err = errors.New("Google Drive is not mounted on the runtime")
	}
	if required {
		return false, fmt.Errorf("Google Drive: %w", err)
	}
	d.event("warn", r.pub.ModelID, "Google Drive unavailable (%v); downloading from Hugging Face without saving to Drive", err)
	return false, nil
}

// holdCell keeps the notebook kernel busy (Colab treats that as activity)
// until the agent releases it. See docs/agent-protocol.md.
const holdCell = `import json, os, time, urllib.request, uuid
root = os.environ.get("COLLAB_ROOT", "/content")
hid, fails = "h-" + uuid.uuid4().hex[:8], 0
print("collaborator keep-alive", hid, flush=True)
while True:
    try:
        port = json.load(open(root + "/collaborator/agent.json"))["port"]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/hold",
              data=json.dumps({"id": hid}).encode(), method="POST",
              headers={"Content-Type": "application/json"})
        if not json.load(urllib.request.urlopen(req, timeout=10)).get("continue"):
            break
        fails = 0
    except Exception:
        fails += 1
        if fails >= 10:
            break
    time.sleep(30)
print("collaborator keep-alive released", flush=True)
`

// ensureHold starts the keep-alive cell unless one checked in recently.
func (d *Daemon) ensureHold(ctx context.Context, r *run, cli *colab.CLI, st *remote.Status) {
	if r.rt.holdRunning() {
		return
	}
	if st != nil {
		if age := st.HoldAge(); age >= 0 && age < 2*time.Minute && !st.Hold.Released {
			return
		}
	}
	logf, err := os.OpenFile(filepath.Join(paths.LogDir(), sanitizeFile(r.pub.ModelID)+".hold.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	var out io.Writer = io.Discard
	if err == nil {
		out = logf
	}
	cmd, err := cli.StartExec(context.Background(), r.rt.session, holdCell, out)
	if err != nil {
		if logf != nil {
			logf.Close()
		}
		d.event("warn", r.pub.ModelID, "Could not start the keep-alive cell: %v", err)
		return
	}
	r.rt.mu.Lock()
	r.rt.hold = cmd
	r.rt.mu.Unlock()
	go func() {
		_ = cmd.Wait()
		if logf != nil {
			logf.Close()
		}
		r.rt.mu.Lock()
		if r.rt.hold == cmd {
			r.rt.hold = nil
		}
		r.rt.mu.Unlock()
	}()
}

// serveRequest builds the agent's /v1/serve payload.
func (d *Daemon) serveRequest(ctx context.Context, r *run, useDrive bool) (remote.ServeRequest, error) {
	d.mu.Lock()
	s := d.settings
	d.mu.Unlock()
	m := r.model
	req := remote.ServeRequest{
		ModelID:     m.ID,
		ServedName:  m.ID,
		Engine:      m.Engine,
		Repo:        m.Repo,
		Revision:    m.Revision,
		HFToken:     s.HF.Token,
		SaveToDrive: useDrive,
		ModelFile:   m.ModelFile,
		Context:     m.Context,
		Sizing: remote.Sizing{
			WeightsBytes:    m.WeightsBytes(),
			KVBytesPerToken: m.KVBytesPerToken(),
			MaxContext:      m.ContextTrain,
			MinContext:      min(4096, max(m.ContextTrain, 2048)),
		},
		KVCacheType: m.EffectiveKVType(),
		ExtraArgs:   m.ExtraArgs,
		CacheDir:    s.Colab.DriveFolder + "/cache",
	}
	if useDrive {
		req.DriveDir = driveModelDir(s.Colab.DriveFolder, m.ID)
	}
	for _, f := range m.AllFiles() {
		fs := remote.FileSpec{Path: f.Path, Size: f.Size}
		if f.SHA256 != "" {
			sum := f.SHA256
			fs.SHA256 = &sum
		}
		req.Files = append(req.Files, fs)
	}
	if m.MMProj != nil {
		req.MMProjFile = m.MMProj.Path
	}
	switch m.Engine {
	case api.EngineVLLM:
		req.VLLM = &remote.VLLM{Package: s.Engines.VLLMPackage, ToolParser: m.ToolParser, ReasoningParser: m.ReasoningParser}
	default:
		lc, err := d.llama.resolve(ctx, d, s.Engines.LlamaCppTag)
		if err != nil {
			return req, err
		}
		req.LlamaCpp = &lc
	}
	return req, nil
}

func driveModelDir(folder, modelID string) string { return folder + "/models/" + modelID }

// serveAndMonitor starts the server and supervises it until stopped.
func (d *Daemon) serveAndMonitor(ctx context.Context, r *run, cli *colab.CLI, useDrive bool) error {
	r.rt.mu.Lock()
	agent := r.rt.agent
	r.rt.mu.Unlock()
	st, err := agent.Status(ctx)
	if err != nil {
		return err
	}
	inFlight := st.Server.ModelID == r.model.ID && map[string]bool{"fetching": true, "installing": true, "loading": true, "ready": true}[st.Server.State]
	if !inFlight {
		d.setPhase(r, api.PhaseFetching, "Preparing model files")
		req, err := d.serveRequest(ctx, r, useDrive)
		if err != nil {
			return err
		}
		if _, err := agent.Serve(ctx, req); err != nil {
			var ae *remote.AgentError
			if errors.As(err, &ae) && ae.Status == 409 {
				return fmt.Errorf("the runtime is busy with another model: %s", ae.Message)
			}
			return err
		}
	}
	failures := 0
	lastHoldCheck := time.Now()
	var lostSince time.Time
	for {
		interval := time.Second
		d.mu.Lock()
		ready := r.pub.Phase == api.PhaseReady
		d.mu.Unlock()
		if ready {
			interval = 5 * time.Second
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(interval):
		}
		st, err := agent.Heartbeat(ctx, d.orphanSeconds())
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			if errors.Is(err, colab.ErrSessionGone) {
				return colab.ErrSessionGone
			}
			failures++
			if lostSince.IsZero() {
				lostSince = time.Now()
			}
			if failures == 3 {
				d.setMsg(r, "Lost contact with the runtime; reconnecting…", nil)
			}
			if time.Since(lostSince) > 45*time.Second && failures%10 == 0 {
				if gone, _ := d.sessionGone(ctx, r.rt.session); gone {
					return errors.New("the Colab runtime is gone (stopped elsewhere, out of compute units, or reclaimed by Colab)")
				}
			}
			continue
		}
		if failures >= 3 {
			d.event("info", r.pub.ModelID, "Reconnected to the runtime")
		}
		failures, lostSince = 0, time.Time{}
		if err := d.applyServeStatus(r, st); err != nil {
			return err
		}
		if time.Since(lastHoldCheck) > time.Minute {
			lastHoldCheck = time.Now()
			d.ensureHold(ctx, r, cli, st)
		}
		if d.idleExpired(r) {
			d.mu.Lock()
			if r.stopReason == "" {
				r.stopReason = "idle"
			}
			d.mu.Unlock()
			return errStopped
		}
	}
}

// applyServeStatus maps agent status onto the run; returns a fatal error.
func (d *Daemon) applyServeStatus(r *run, st *remote.Status) error {
	srv := st.Server
	if st.Watchdog.FiredAt != nil && srv.State != "ready" {
		return errors.New("the runtime agent stopped the model after losing contact with collaborator")
	}
	if srv.ModelID != "" && srv.ModelID != r.model.ID {
		return fmt.Errorf("the runtime is serving another model (%s)", srv.ModelID)
	}
	d.observeSystem(r, st)
	phase := map[string]api.Phase{
		"fetching": api.PhaseFetching, "installing": api.PhaseInstalling,
		"loading": api.PhaseLoading, "ready": api.PhaseReady,
	}[srv.State]
	switch srv.State {
	case "failed":
		return fmt.Errorf("%s", firstNonEmpty(srv.Error, srv.Message, "the model server failed"))
	case "exited":
		code := ""
		if srv.ExitCode != nil {
			code = fmt.Sprintf(" (exit %d)", *srv.ExitCode)
		}
		return fmt.Errorf("the model server stopped unexpectedly%s: %s", code, firstNonEmpty(srv.Error, lastOf(srv.LogTail)))
	}
	var prog *api.Progress
	if srv.Progress != nil {
		prog = &api.Progress{Label: srv.Message, Done: srv.Progress.Done, Total: srv.Progress.Total, Rate: srv.Progress.Rate, Unit: "bytes"}
	}
	becameReady := false
	d.mu.Lock()
	if phase != "" && phase != r.pub.Phase {
		d.mu.Unlock()
		d.setPhase(r, phase, srv.Message)
		d.mu.Lock()
		becameReady = phase == api.PhaseReady
	}
	if srv.Message != "" {
		r.pub.Message = srv.Message
	}
	r.pub.Progress = prog
	if srv.Context > 0 {
		r.pub.Context = srv.Context
	}
	r.serverPort = srv.Port
	r.pub.Tasks = r.pub.Tasks[:0]
	savedToDrive := false
	for _, t := range st.Tasks {
		if t.ModelID != r.model.ID || t.Kind != "save_to_drive" {
			continue
		}
		at := api.Task{Label: "Saving to Google Drive", State: t.State, Error: t.Error}
		if t.Progress != nil {
			at.Progress = &api.Progress{Label: t.Message, Done: t.Progress.Done, Total: t.Progress.Total, Rate: t.Progress.Rate, Unit: "bytes"}
		}
		r.pub.Tasks = append(r.pub.Tasks, at)
		if t.State == "done" {
			savedToDrive = true
		}
	}
	if savedToDrive && d.persist.Drive[r.model.ID].State != api.DrivePresent {
		d.persist.Drive[r.model.ID] = driveObs{State: api.DrivePresent, CheckedAt: time.Now()}
		d.savePersistedLocked()
	}
	d.changedLocked()
	d.mu.Unlock()
	if becameReady {
		d.onReady(r)
	}
	return nil
}

// onReady publishes the endpoint and records the context.
func (d *Daemon) onReady(r *run) {
	d.mu.Lock()
	r.recovering = false
	if r.pub.ReadyAt.IsZero() {
		r.pub.ReadyAt = time.Now()
	}
	r.pub.LastActive = time.Now()
	r.pub.Endpoint = d.endpoint.BaseURL
	ctxChanged := r.pub.Context > 0 && d.persist.Context[r.model.ID] != r.pub.Context
	if ctxChanged {
		d.persist.Context[r.model.ID] = r.pub.Context
	}
	d.updateIdleLocked(r)
	d.savePersistedLocked()
	d.changedLocked()
	d.mu.Unlock()
	d.proxy.register(r)
	r.routed = true
	ctxNote := ""
	if r.pub.Context > 0 {
		ctxNote = fmt.Sprintf(" with %dK context", r.pub.Context/1024)
	}
	d.event("info", r.pub.ModelID, "%s is ready on %s%s", r.model.Name, r.pub.GPU, ctxNote)
	if ctxChanged {
		d.syncOMP()
	}
}

func (d *Daemon) updateIdleLocked(r *run) {
	mins := d.settings.Colab.IdleTimeoutMinutes
	if mins <= 0 || r.pub.Phase != api.PhaseReady {
		r.pub.IdleStopAt = time.Time{}
		return
	}
	r.pub.IdleStopAt = r.pub.LastActive.Add(time.Duration(mins) * time.Minute)
}

func (d *Daemon) idleExpired(r *run) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.updateIdleLocked(r)
	return !r.pub.IdleStopAt.IsZero() && r.pub.InFlight == 0 && time.Now().After(r.pub.IdleStopAt)
}

// sessionGone reports whether `colab sessions` no longer lists name.
func (d *Daemon) sessionGone(ctx context.Context, name string) (bool, error) {
	ss, err := d.refreshSessions(ctx)
	if err != nil {
		return false, err
	}
	for _, s := range ss {
		if s.Name == name {
			return false, nil
		}
	}
	return true, nil
}

// finishServe tears the run down and records the outcome.
func (d *Daemon) finishServe(r *run, runErr error) {
	if r.routed {
		d.proxy.unregister(r)
	}
	if r.detached.Load() {
		r.rt.close()
		return
	}
	d.mu.Lock()
	reason := r.stopReason
	autoStop := d.settings.Colab.AutoStopOnFailure
	d.mu.Unlock()
	failed := runErr != nil && reason == "" && !errors.Is(runErr, context.Canceled)
	if failed {
		d.collectLogs(r)
	}
	keep := failed && !autoStop && r.rt.allocated
	if r.rt.allocated && !keep {
		d.setPhase(r, api.PhaseStopping, "Releasing the Colab runtime")
		r.rt.close()
		ctx, cancel := context.WithTimeout(d.ctx, 3*time.Minute)
		if err := d.cliFor(r.pub.ModelID).Stop(ctx, r.rt.session); err != nil {
			d.event("warn", r.pub.ModelID, "Could not stop Colab session %s: %v — stop it from the Activity tab", r.rt.session, err)
		}
		cancel()
	} else {
		r.rt.close()
	}
	switch {
	case failed:
		msg := runErr.Error()
		d.mu.Lock()
		r.pub.Error = msg
		d.mu.Unlock()
		d.setPhase(r, api.PhaseFailed, msg)
		if keep {
			d.event("error", r.pub.ModelID, "%s failed: %s (runtime %s kept for inspection)", r.model.Name, msg, r.rt.session)
		} else {
			d.event("error", r.pub.ModelID, "%s failed: %s", r.model.Name, msg)
		}
	default:
		note := map[string]string{
			"idle":    "Stopped after being idle",
			"user":    "Stopped",
			"removed": "Stopped (model removed)",
		}[reason]
		if note == "" {
			note = "Stopped"
		}
		if runErr != nil && reason == "" {
			note = runErr.Error()
		}
		d.setPhase(r, api.PhaseStopped, note)
		d.event("info", r.pub.ModelID, "%s: %s", r.model.Name, strings.ToLower(note[:1])+note[1:])
	}
	d.refreshUsage()
	go func() { _, _ = d.refreshSessions(d.ctx) }()
}

// collectLogs copies the runtime's log tails into the model log.
func (d *Daemon) collectLogs(r *run) {
	r.rt.mu.Lock()
	agent := r.rt.agent
	r.rt.mu.Unlock()
	if agent == nil {
		return
	}
	ctx, cancel := context.WithTimeout(d.ctx, 20*time.Second)
	defer cancel()
	for _, name := range []string{"install", "server", "agent"} {
		if txt, err := agent.Logs(ctx, name, 80); err == nil && strings.TrimSpace(txt) != "" {
			appendModelLog(r.pub.ModelID, "---- runtime "+name+".log (tail) ----\n"+strings.TrimRight(txt, "\n"))
		}
	}
}

// ---- recovery after a daemon restart ----

func (d *Daemon) recoverRuns() {
	d.mu.Lock()
	prs := append([]persistedRun(nil), d.persist.Runs...)
	var toRecover []*run
	for _, pr := range prs {
		r := &run{pub: pr.Run, explicitGPU: pr.ExplicitGPU, gpuID: pr.Run.GPU, done: make(chan struct{})}
		r.rt = &runtimeConn{session: pr.Run.Session, gpuID: pr.Run.GPU, allocated: true}
		if m := d.modelLocked(pr.Run.ModelID); m != nil {
			r.model = *m
		}
		r.ctx, r.cancel = context.WithCancel(d.ctx)
		if !pr.Run.Active() {
			close(r.done)
			d.runs = append(d.runs, r)
			continue
		}
		d.runs = append(d.runs, r)
		toRecover = append(toRecover, r)
	}
	d.changedLocked()
	d.mu.Unlock()
	for _, r := range toRecover {
		go d.recoverRun(r)
	}
}

func (d *Daemon) recoverRun(r *run) {
	defer close(r.done)
	interrupted := func(msg string) {
		d.mu.Lock()
		r.pub.Error = msg
		d.mu.Unlock()
		d.setPhase(r, api.PhaseFailed, msg)
	}
	// Wait (bounded) for the toolchain and sign-in check.
	for i := 0; i < 120 && (!d.setupReady() || !d.signedIn()); i++ {
		if !d.sleep(time.Second) {
			return
		}
	}
	if !d.setupReady() || !d.signedIn() {
		interrupted("could not re-attach after restart: not signed in")
		return
	}
	gone, err := d.sessionGone(r.ctx, r.rt.session)
	if err == nil && gone {
		d.setPhase(r, api.PhaseStopped, "The runtime ended while collaborator was not running")
		return
	}
	if r.pub.Phase == api.PhaseStopping {
		ctx, cancel := context.WithTimeout(d.ctx, 3*time.Minute)
		err := d.cliFor(r.pub.ModelID).Stop(ctx, r.rt.session)
		cancel()
		if err != nil {
			interrupted("could not stop runtime " + r.rt.session + ": " + err.Error())
			return
		}
		d.setPhase(r, api.PhaseStopped, "Stopped")
		return
	}
	if r.pub.Kind == api.RunDownload || r.model.ID == "" || r.pub.Phase == api.PhaseQueued || r.pub.Phase == api.PhaseAllocating {
		if !gone {
			ctx, cancel := context.WithTimeout(d.ctx, 3*time.Minute)
			_ = d.cliFor(r.pub.ModelID).Stop(ctx, r.rt.session)
			cancel()
		}
		interrupted("interrupted by a collaborator restart")
		return
	}
	d.event("info", r.pub.ModelID, "Re-attaching to runtime %s", r.rt.session)
	d.mu.Lock()
	r.recovering = true
	d.mu.Unlock()
	err = d.serveRunInner(r, true)
	d.finishServe(r, err)
}

// lastOf returns the last non-empty string.
func lastOf(ss []string) string {
	for i := len(ss) - 1; i >= 0; i-- {
		if strings.TrimSpace(ss[i]) != "" {
			return ss[i]
		}
	}
	return ""
}

func firstNonEmpty(ss ...string) string {
	for _, s := range ss {
		if strings.TrimSpace(s) != "" {
			return s
		}
	}
	return ""
}
