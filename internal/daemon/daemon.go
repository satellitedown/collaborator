// Package daemon is collaborator's background orchestrator: it owns the
// settings and model library, drives the Colab CLI, supervises runtime runs,
// serves the local OpenAI-compatible router and the client API.
package daemon

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/bootstrap"
	"github.com/satellitedown/collaborator/internal/colab"
	"github.com/satellitedown/collaborator/internal/config"
	"github.com/satellitedown/collaborator/internal/hf"
	"github.com/satellitedown/collaborator/internal/paths"
)

// Options configure the daemon.
type Options struct {
	Version string
	Socket  string
}

// Daemon is the orchestrator.
type Daemon struct {
	opts Options
	log  *slog.Logger

	mu       sync.Mutex
	version  uint64
	notify   chan struct{} // closed and replaced on every change
	settings config.Settings
	library  []config.Model
	setup    api.SetupStatus
	auth     api.AuthStatus
	usage    api.Usage
	runs     []*run
	actions  []*action
	sessions []api.RemoteSession
	events   []api.Event
	omp      api.OMPStatus
	endpoint api.Endpoint
	persist  persisted
	login    context.CancelFunc // active sign-in flow
	repoMemo map[string]repoMemo

	tools    bootstrap.Toolchain
	hf       *hf.Client
	proxy    *proxy
	llama    llamaResolver
	lib      *libraryWorker
	setupMu  sync.Mutex
	authMu   sync.Mutex
	usageCh  chan struct{}
	quit     chan struct{}
	quitOnce sync.Once

	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup
}

// persisted is state.json.
type persisted struct {
	GPU      map[string]gpuObs   `json:"gpu"`
	Drive    map[string]driveObs `json:"drive"`
	Context  map[string]int      `json:"context"` // last served context per model
	Runs     []persistedRun      `json:"runs"`
	Account  string              `json:"account,omitempty"`
	LlamaTag string              `json:"llama_tag,omitempty"`
	LlamaAt  time.Time           `json:"llama_at,omitzero"`
}

type gpuObs struct {
	CUPerHour     float64   `json:"cu_per_hour,omitempty"`
	VRAMMiB       int       `json:"vram_mib,omitempty"`
	Unavailable   string    `json:"unavailable,omitempty"`
	UnavailableAt time.Time `json:"unavailable_at,omitzero"`
}

type driveObs struct {
	State     string    `json:"state"`
	CheckedAt time.Time `json:"checked_at"`
}

type persistedRun struct {
	Run         api.Run `json:"run"`
	ExplicitGPU bool    `json:"explicit_gpu,omitempty"`
}

// New loads settings, library and state.
func New(opts Options) (*Daemon, error) {
	if err := paths.Ensure(); err != nil {
		return nil, err
	}
	settings, err := config.LoadSettings(paths.ConfigFile())
	if err != nil {
		return nil, err
	}
	lib, err := config.LoadLibrary(libraryPath())
	if err != nil {
		return nil, err
	}
	d := &Daemon{
		opts:     opts,
		notify:   make(chan struct{}),
		settings: settings,
		library:  lib,
		setup:    api.SetupStatus{State: api.SetupMissing},
		auth:     api.AuthStatus{State: api.AuthUnknown},
		tools:    bootstrap.Toolchain{Dir: paths.ToolsDir(), CacheDir: filepath.Join(paths.CacheDir(), "uv")},
		usageCh:  make(chan struct{}, 1),
		quit:     make(chan struct{}),
		repoMemo: map[string]repoMemo{},
	}
	d.log = slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo}))
	d.hf = hf.New(settings.HF.Token)
	d.persist = loadPersisted()
	d.auth.Account = d.persist.Account
	d.lib = &libraryWorker{d: d, wake: make(chan struct{}, 1)}
	return d, nil
}

func libraryPath() string { return filepath.Join(paths.ConfigDir(), "library.json") }

func loadPersisted() persisted {
	p := persisted{}
	raw, err := os.ReadFile(paths.StateFile())
	if err == nil {
		_ = json.Unmarshal(raw, &p)
	} else if !errors.Is(err, fs.ErrNotExist) {
		slog.Warn("read state", "err", err)
	}
	if p.GPU == nil {
		p.GPU = map[string]gpuObs{}
	}
	if p.Drive == nil {
		p.Drive = map[string]driveObs{}
	}
	if p.Context == nil {
		p.Context = map[string]int{}
	}
	return p
}

// savePersistedLocked writes state.json; d.mu must be held.
func (d *Daemon) savePersistedLocked() {
	d.persist.Runs = d.persist.Runs[:0]
	for _, r := range d.runs {
		if r.pub.Kind == api.RunServe || r.pub.Active() {
			d.persist.Runs = append(d.persist.Runs, persistedRun{Run: r.pub, ExplicitGPU: r.explicitGPU})
		}
	}
	// Keep only the last 20 ended runs.
	if n := len(d.persist.Runs); n > 30 {
		d.persist.Runs = d.persist.Runs[n-30:]
	}
	raw, err := json.MarshalIndent(d.persist, "", "  ")
	if err == nil {
		err = config.WriteFileAtomic(paths.StateFile(), raw, 0o600)
	}
	if err != nil {
		d.log.Warn("save state", "err", err)
	}
}

// changedLocked bumps the version and wakes long-pollers; d.mu must be held.
func (d *Daemon) changedLocked() {
	d.version++
	close(d.notify)
	d.notify = make(chan struct{})
}

func (d *Daemon) changed() {
	d.mu.Lock()
	d.changedLocked()
	d.mu.Unlock()
}

// event records a notice (and logs it).
func (d *Daemon) event(level, modelID, format string, a ...any) {
	text := fmt.Sprintf(format, a...)
	switch level {
	case "error":
		d.log.Error(text, "model", modelID)
	case "warn":
		d.log.Warn(text, "model", modelID)
	default:
		d.log.Info(text, "model", modelID)
	}
	d.mu.Lock()
	d.events = append(d.events, api.Event{Time: time.Now(), Level: level, ModelID: modelID, Text: text})
	if len(d.events) > 200 {
		d.events = d.events[len(d.events)-200:]
	}
	d.changedLocked()
	d.mu.Unlock()
	if modelID != "" {
		appendModelLog(modelID, level+": "+text)
	}
}

// appendModelLog appends a line to logs/<model>.log.
func appendModelLog(modelID, line string) {
	f, err := os.OpenFile(filepath.Join(paths.LogDir(), sanitizeFile(modelID)+".log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	fmt.Fprintf(f, "%s %s\n", time.Now().Format("2006-01-02 15:04:05"), line)
}

func sanitizeFile(s string) string {
	return strings.Map(func(r rune) rune {
		if r == '/' || r == '\\' || r == 0 {
			return '_'
		}
		return r
	}, s)
}

// cli returns a Colab CLI wrapper for the current settings.
func (d *Daemon) cli() *colab.CLI {
	d.mu.Lock()
	path := d.settings.Colab.CLIPath
	d.mu.Unlock()
	c := &colab.CLI{Path: path, Config: paths.ColabSessions(), Log: func(l string) { d.log.Debug(l) }}
	if path == "" {
		c.Path, c.Python = d.tools.ColabPath(), d.tools.ColabPython()
	}
	return c
}

// cliFor returns a CLI wrapper that also transcribes into a model's log.
func (d *Daemon) cliFor(modelID string) *colab.CLI {
	c := d.cli()
	c.Log = func(l string) { appendModelLog(modelID, l) }
	return c
}

// Run serves until ctx is canceled, a signal arrives or a shutdown is
// requested. Remote runtimes keep running; the next daemon re-attaches.
func (d *Daemon) Run(ctx context.Context) error {
	// Run contexts must outlive the parent until serve runs are marked
	// detached, otherwise their teardown would release the runtimes.
	d.ctx, d.cancel = context.WithCancel(context.WithoutCancel(ctx))
	defer d.cancel()

	ln, err := listenUnix(d.opts.Socket)
	if err != nil {
		return err
	}
	srv := &http.Server{Handler: d.routes(), ReadHeaderTimeout: 10 * time.Second}
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			d.log.Error("api server", "err", err)
			d.requestQuit()
		}
	}()
	d.log.Info("collaborator daemon started", "version", d.opts.Version, "socket", d.opts.Socket)

	d.proxy = newProxy(d)
	d.restartProxy()

	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP)
	defer signal.Stop(sigs)

	d.recoverRuns()
	d.goLoop(d.setupAndAuthLoop)
	d.goLoop(d.usageLoop)
	d.goLoop(d.sessionsLoop)
	d.goLoop(d.lib.loop)
	d.syncOMP()

	select {
	case <-ctx.Done():
	case <-d.quit:
	case s := <-sigs:
		d.log.Info("signal received; shutting down", "signal", s.String())
	}
	d.mu.Lock()
	runs := append([]*run(nil), d.runs...)
	d.mu.Unlock()
	for _, r := range runs {
		r.detached.Store(true)
	}
	d.cancel()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_ = srv.Shutdown(shutdownCtx)
	d.proxy.close()
	for _, r := range runs {
		if r.done == nil {
			continue
		}
		select {
		case <-r.done:
		case <-time.After(10 * time.Second):
		}
	}
	d.wg.Wait()
	d.mu.Lock()
	d.savePersistedLocked()
	d.mu.Unlock()
	_ = os.Remove(d.opts.Socket)
	return nil
}

// requestQuit asks Run to shut down (idempotent).
func (d *Daemon) requestQuit() { d.quitOnce.Do(func() { close(d.quit) }) }

func (d *Daemon) goLoop(f func()) {
	d.wg.Add(1)
	go func() {
		defer d.wg.Done()
		f()
	}()
}

func listenUnix(sock string) (net.Listener, error) {
	if err := os.MkdirAll(filepath.Dir(sock), 0o700); err != nil {
		return nil, err
	}
	if c, err := net.DialTimeout("unix", sock, time.Second); err == nil {
		c.Close()
		return nil, fmt.Errorf("another collaborator daemon is already running (%s)", sock)
	}
	_ = os.Remove(sock)
	ln, err := net.Listen("unix", sock)
	if err != nil {
		return nil, err
	}
	_ = os.Chmod(sock, 0o600)
	return ln, nil
}

// sleep waits for d or the daemon context; false when shutting down.
func (d *Daemon) sleep(dur time.Duration) bool {
	select {
	case <-d.ctx.Done():
		return false
	case <-time.After(dur):
		return true
	}
}

// ---- setup + auth ----

func (d *Daemon) setSetup(f func(s *api.SetupStatus)) {
	d.mu.Lock()
	f(&d.setup)
	d.changedLocked()
	d.mu.Unlock()
}

func (d *Daemon) setAuth(state, account, errText string) {
	d.mu.Lock()
	d.auth.State = state
	if account != "" {
		d.auth.Account = account
		d.persist.Account = account
	}
	if state == api.AuthSignedOut {
		d.auth.Account = ""
		d.persist.Account = ""
	}
	d.auth.Error = errText
	d.auth.Checked = time.Now()
	d.savePersistedLocked()
	d.changedLocked()
	d.mu.Unlock()
}

// setupAndAuthLoop makes sure the toolchain exists, then checks sign-in.
func (d *Daemon) setupAndAuthLoop() {
	if err := d.ensureSetup(d.ctx, false); err != nil {
		return
	}
	d.checkAuth(d.ctx)
}

// ensureSetup installs the toolchain when it is missing, broken or not the
// release this build pins (or force). A CLI path set by the user is left alone.
func (d *Daemon) ensureSetup(ctx context.Context, force bool) error {
	d.setupMu.Lock()
	defer d.setupMu.Unlock()
	d.mu.Lock()
	override := d.settings.Colab.CLIPath
	d.mu.Unlock()
	colabPath := d.tools.ColabPath()
	if override != "" {
		colabPath = override
	}
	if override != "" || (!force && d.tools.Installed()) {
		v, err := bootstrap.ColabVersion(ctx, colabPath)
		if err == nil && (override != "" || v == bootstrap.ColabRelease) {
			d.setSetup(func(s *api.SetupStatus) {
				*s = api.SetupStatus{State: api.SetupReady, ColabVersion: v, ColabPath: colabPath}
			})
			return nil
		}
		if override != "" {
			d.setSetup(func(s *api.SetupStatus) {
				*s = api.SetupStatus{State: api.SetupError, ColabPath: colabPath, Error: err.Error()}
			})
			return err
		}
		if err != nil {
			d.log.Warn("managed Colab CLI is broken; reinstalling", "err", err)
		} else {
			d.log.Info("replacing managed Colab CLI", "installed", v, "wanted", bootstrap.ColabRelease)
		}
	}
	d.setSetup(func(s *api.SetupStatus) {
		*s = api.SetupStatus{State: api.SetupInstalling, Step: "Preparing", ColabPath: colabPath}
	})
	err := d.tools.Install(ctx, force, func(step string, done, total int64, line string) {
		d.setSetup(func(s *api.SetupStatus) {
			s.Step = step
			if total > 0 || done > 0 {
				s.Progress = &api.Progress{Label: step, Done: done, Total: total, Unit: "bytes"}
			} else {
				s.Progress = nil
			}
			if line != "" {
				s.Log = append(s.Log, line)
				if len(s.Log) > 40 {
					s.Log = s.Log[len(s.Log)-40:]
				}
			}
		})
	})
	if err != nil {
		d.setSetup(func(s *api.SetupStatus) {
			s.State = api.SetupError
			s.Error = err.Error()
			s.Progress = nil
		})
		d.event("error", "", "Setup failed: %v", err)
		return err
	}
	v, _ := bootstrap.ColabVersion(ctx, colabPath)
	d.setSetup(func(s *api.SetupStatus) {
		*s = api.SetupStatus{State: api.SetupReady, ColabVersion: v, ColabPath: colabPath, Log: s.Log}
	})
	d.event("info", "", "Google Colab CLI %s installed", v)
	return nil
}

func (d *Daemon) setupReady() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.setup.State == api.SetupReady
}

// checkAuth probes sign-in with `colab usage`. Checks are serialized, and a
// result is dropped if the CLI path changed meanwhile (a newer check follows).
func (d *Daemon) checkAuth(ctx context.Context) {
	d.authMu.Lock()
	defer d.authMu.Unlock()
	if !d.setupReady() {
		return
	}
	cli := d.cli()
	u, err := cli.Usage(ctx)
	if d.cli().Path != cli.Path {
		return
	}
	switch {
	case errors.Is(err, colab.ErrAuthRequired):
		d.setAuth(api.AuthSignedOut, "", "")
	case err != nil:
		d.setAuth(api.AuthError, "", err.Error())
	default:
		d.setUsage(u, nil)
		acct, werr := cli.Whoami(ctx)
		if werr != nil {
			d.mu.Lock()
			acct = d.persist.Account
			d.mu.Unlock()
		}
		d.setAuth(api.AuthSignedIn, acct, "")
	}
}

func (d *Daemon) signedIn() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.auth.State == api.AuthSignedIn
}

// startLogin begins the copy-paste OAuth flow.
func (d *Daemon) startLogin() error {
	if !d.setupReady() {
		return errors.New("the Colab tools are not installed yet")
	}
	d.mu.Lock()
	if d.login != nil {
		d.mu.Unlock()
		return nil
	}
	ctx, cancel := context.WithTimeout(d.ctx, 15*time.Minute)
	d.login = cancel
	d.auth.State = api.AuthSigningIn
	d.auth.Error = ""
	d.changedLocked()
	d.mu.Unlock()

	go func() {
		defer cancel()
		codes := make(chan string, 1)
		var act *action
		u, err := d.cli().Login(ctx, func(url string) {
			act = d.addAction(api.Action{
				Kind:       api.ActionAuthCode,
				Title:      "Sign in to Google",
				Message:    "Open the link, choose the Google account that has your Google AI plan, approve access, then paste the code Google shows.",
				URL:        url,
				NeedsInput: true,
			})
			go func() {
				select {
				case res := <-act.resolve:
					if res.Cancel {
						cancel()
						return
					}
					codes <- res.Input
				case <-ctx.Done():
				}
			}()
		}, codes)
		if act != nil {
			d.removeAction(act.pub.ID)
		}
		d.mu.Lock()
		d.login = nil
		d.mu.Unlock()
		if err != nil {
			if errors.Is(err, context.Canceled) {
				d.setAuth(api.AuthSignedOut, "", "")
				return
			}
			d.setAuth(api.AuthError, "", err.Error())
			d.event("error", "", "Sign-in failed: %v", err)
			return
		}
		d.setUsage(u, nil)
		acct, _ := d.cli().Whoami(d.ctx)
		d.setAuth(api.AuthSignedIn, acct, "")
		d.event("info", "", "Signed in to Google%s", map[bool]string{true: " as " + acct, false: ""}[acct != ""])
	}()
	return nil
}

// ---- usage + sessions ----

func (d *Daemon) setUsage(u colab.Usage, err error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if err != nil {
		d.usage.Error = err.Error()
		d.changedLocked()
		return
	}
	d.usage = api.Usage{Balance: u.Balance, RatePerHour: u.RatePerHour, Assignments: u.Assignments, UpdatedAt: time.Now()}
	// With exactly one runtime of ours alive the aggregate rate is that GPU's.
	var active []*run
	for _, r := range d.runs {
		if r.pub.Active() && r.pub.Phase != api.PhaseQueued && r.pub.Phase != api.PhaseAllocating {
			active = append(active, r)
		}
	}
	if u.Assignments == 1 && len(active) == 1 && u.RatePerHour > 0 {
		id := active[0].gpuID
		if id == "" {
			id = "CPU"
		}
		o := d.persist.GPU[id]
		o.CUPerHour = u.RatePerHour
		d.persist.GPU[id] = o
		active[0].pub.CUPerHour = u.RatePerHour
		active[0].pub.CUApprox = false
		d.savePersistedLocked()
	}
	d.changedLocked()
}

func (d *Daemon) refreshUsage() {
	select {
	case d.usageCh <- struct{}{}:
	default:
	}
}

func (d *Daemon) usageLoop() {
	for {
		interval := 15 * time.Minute
		d.mu.Lock()
		for _, r := range d.runs {
			if r.pub.Active() {
				interval = time.Minute
				break
			}
		}
		d.mu.Unlock()
		select {
		case <-d.ctx.Done():
			return
		case <-time.After(interval):
		case <-d.usageCh:
		}
		if !d.setupReady() || !d.signedIn() {
			continue
		}
		u, err := d.cli().Usage(d.ctx)
		if errors.Is(err, colab.ErrAuthRequired) {
			d.setAuth(api.AuthSignedOut, "", "")
			continue
		}
		d.setUsage(u, err)
	}
}

func (d *Daemon) sessionsLoop() {
	for {
		if d.setupReady() && d.signedIn() {
			d.refreshSessions(d.ctx)
		}
		if !d.sleep(2 * time.Minute) {
			return
		}
	}
}

// refreshSessions re-reads `colab sessions`.
func (d *Daemon) refreshSessions(ctx context.Context) ([]colab.Session, error) {
	ss, err := d.cli().Sessions(ctx)
	if err != nil {
		if errors.Is(err, colab.ErrAuthRequired) {
			d.setAuth(api.AuthSignedOut, "", "")
		}
		return nil, err
	}
	d.mu.Lock()
	ours := map[string]bool{}
	for _, r := range d.runs {
		ours[r.pub.Session] = true
	}
	d.sessions = d.sessions[:0]
	for _, s := range ss {
		d.sessions = append(d.sessions, api.RemoteSession{
			Name: s.Name, Endpoint: s.Endpoint, Hardware: s.Hardware, Shape: s.Shape,
			Ours: ours[s.Name] || strings.HasPrefix(s.Name, sessionPrefix),
		})
	}
	d.changedLocked()
	d.mu.Unlock()
	return ss, nil
}

// ---- actions ----

type action struct {
	pub     api.Action
	resolve chan api.ResolveRequest
}

func (d *Daemon) addAction(a api.Action) *action {
	a.ID = "act-" + randHex(4)
	a.CreatedAt = time.Now()
	act := &action{pub: a, resolve: make(chan api.ResolveRequest, 1)}
	d.mu.Lock()
	d.actions = append(d.actions, act)
	d.changedLocked()
	d.mu.Unlock()
	return act
}

func (d *Daemon) removeAction(id string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	for i, a := range d.actions {
		if a.pub.ID == id {
			d.actions = append(d.actions[:i], d.actions[i+1:]...)
			d.changedLocked()
			return
		}
	}
}

func (d *Daemon) resolveAction(id string, req api.ResolveRequest) error {
	d.mu.Lock()
	var act *action
	for _, a := range d.actions {
		if a.pub.ID == id {
			act = a
		}
	}
	d.mu.Unlock()
	if act == nil {
		return errNotFound("action")
	}
	if act.pub.NeedsInput && !req.Cancel && strings.TrimSpace(req.Input) == "" {
		return errBadRequest("this step needs the code Google showed you")
	}
	select {
	case act.resolve <- req:
	default:
	}
	return nil
}

// ---- snapshot ----

// snapshot builds the API state; d.mu must be held.
func (d *Daemon) snapshotLocked() api.State {
	st := api.State{
		Version:       d.version,
		DaemonVersion: d.opts.Version,
		StartedAt:     startedAt,
		Setup:         d.setup,
		Auth:          d.auth,
		Usage:         d.usage,
		Endpoint:      d.endpoint,
		OMP:           d.omp,
		Settings:      d.apiSettingsLocked(),
		Sessions:      append([]api.RemoteSession{}, d.sessions...),
		Events:        append([]api.Event(nil), d.events...),
		GPUs:          d.gpuInfosLocked(),
	}
	st.Setup.Log = append([]string(nil), d.setup.Log...)
	for _, a := range d.actions {
		st.Actions = append(st.Actions, a.pub)
	}
	latest := map[string]*run{}
	latestDL := map[string]*run{}
	for _, r := range d.runs {
		if r.pub.Kind == api.RunServe {
			latest[r.pub.ModelID] = r
		} else {
			latestDL[r.pub.ModelID] = r
		}
	}
	for i := range d.library {
		m := d.modelViewLocked(&d.library[i])
		if r := latest[m.ID]; r != nil {
			rc := r.copyPub()
			m.Run = &rc
		}
		if r := latestDL[m.ID]; r != nil {
			rc := r.copyPub()
			m.Download = &rc
		}
		st.Models = append(st.Models, m)
	}
	runs := append([]*run(nil), d.runs...)
	sort.SliceStable(runs, func(i, j int) bool {
		ai, aj := runs[i].pub.Active(), runs[j].pub.Active()
		if ai != aj {
			return ai
		}
		return runs[i].pub.CreatedAt.After(runs[j].pub.CreatedAt)
	})
	for i, r := range runs {
		if i >= 40 {
			break
		}
		st.Runs = append(st.Runs, r.copyPub())
	}
	return st
}

var startedAt = time.Now()

func (d *Daemon) apiSettingsLocked() api.Settings {
	s := d.settings
	return api.Settings{
		Storage:              s.Colab.Storage,
		DriveFolder:          s.Colab.DriveFolder,
		IdleTimeoutMinutes:   s.Colab.IdleTimeoutMinutes,
		OrphanTimeoutMinutes: s.Colab.OrphanTimeoutMinutes,
		DefaultGPU:           s.Colab.DefaultGPU,
		HighMem:              s.Colab.HighMem,
		Port:                 s.Server.Port,
		HFTokenSet:           s.HF.Token != "",
		OMPEnabled:           s.OMP.Enabled,
		OMPProvider:          s.OMP.Provider,
		AutoStopOnFailure:    s.Colab.AutoStopOnFailure,
		LlamaCppTag:          s.Engines.LlamaCppTag,
		VLLMPackage:          s.Engines.VLLMPackage,
		ColabCLIPath:         s.Colab.CLIPath,
	}
}

// updateSettings applies a patch, persists it and reacts to changes.
func (d *Daemon) updateSettings(p api.SettingsPatch) (api.Settings, error) {
	d.mu.Lock()
	s := d.settings
	set := func(dst *string, v *string) {
		if v != nil {
			*dst = strings.TrimSpace(*v)
		}
	}
	set(&s.Colab.Storage, p.Storage)
	set(&s.Colab.DriveFolder, p.DriveFolder)
	set(&s.Colab.DefaultGPU, p.DefaultGPU)
	set(&s.OMP.Provider, p.OMPProvider)
	set(&s.Engines.LlamaCppTag, p.LlamaCppTag)
	set(&s.Engines.VLLMPackage, p.VLLMPackage)
	set(&s.Colab.CLIPath, p.ColabCLIPath)
	set(&s.HF.Token, p.HFToken)
	if p.IdleTimeoutMinutes != nil {
		s.Colab.IdleTimeoutMinutes = *p.IdleTimeoutMinutes
	}
	if p.OrphanTimeoutMinutes != nil {
		s.Colab.OrphanTimeoutMinutes = *p.OrphanTimeoutMinutes
	}
	if p.HighMem != nil {
		s.Colab.HighMem = *p.HighMem
	}
	if p.Port != nil {
		s.Server.Port = *p.Port
	}
	if p.OMPEnabled != nil {
		s.OMP.Enabled = *p.OMPEnabled
	}
	if p.AutoStopOnFailure != nil {
		s.Colab.AutoStopOnFailure = *p.AutoStopOnFailure
	}
	if s.Colab.DefaultGPU != "" && !knownGPU(s.Colab.DefaultGPU) {
		d.mu.Unlock()
		return api.Settings{}, errBadRequest(fmt.Sprintf("unknown GPU %q", s.Colab.DefaultGPU))
	}
	if s.Engines.VLLMPackage == "" {
		s.Engines.VLLMPackage = "vllm"
	}
	if err := s.Validate(); err != nil {
		d.mu.Unlock()
		return api.Settings{}, errBadRequest(err.Error())
	}
	old := d.settings
	if err := config.SaveSettings(paths.ConfigFile(), s); err != nil {
		d.mu.Unlock()
		return api.Settings{}, err
	}
	d.settings = s
	if p.HFToken != nil {
		d.hf = hf.New(s.HF.Token)
		d.repoMemo = map[string]repoMemo{}
	}
	out := d.apiSettingsLocked()
	d.changedLocked()
	d.mu.Unlock()

	if old.Server.Port != s.Server.Port {
		d.restartProxy()
	}
	if old.OMP != s.OMP || old.Server != s.Server {
		if old.OMP.Enabled && (!s.OMP.Enabled || old.OMP.Provider != s.OMP.Provider) {
			d.removeOMP(old.OMP.Provider)
		}
		d.syncOMP()
	}
	if old.Colab.CLIPath != s.Colab.CLIPath {
		go func() {
			if d.ensureSetup(d.ctx, false) == nil {
				d.checkAuth(d.ctx)
			}
		}()
	}
	return out, nil
}

func randHex(n int) string {
	b := make([]byte, n)
	if _, err := randRead(b); err != nil {
		return fmt.Sprintf("%x", time.Now().UnixNano())
	}
	const hexd = "0123456789abcdef"
	out := make([]byte, 2*n)
	for i, v := range b {
		out[2*i], out[2*i+1] = hexd[v>>4], hexd[v&15]
	}
	return string(out)
}

// openBrowser best-effort opens url for the user.
func openBrowser(url string) {
	name := "xdg-open"
	if isDarwin {
		name = "open"
	}
	cmd := exec.Command(name, url)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err == nil {
		go func() { _ = cmd.Wait() }()
	}
}
