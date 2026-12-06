// Command fakecolab emulates Google's `colab` CLI (v0.8.0) on the local
// machine so collaborator can be tested end to end without Google.
//
// Every "VM" is a directory under $FAKECOLAB_HOME/vms/<name>/; its /content
// lives at vms/<name>/content and processes started on it carry
// COLLAB_ROOT=<that path>. A persistent fake Google Drive lives at
// $FAKECOLAB_HOME/drive and survives sessions.
//
// Test knobs (environment):
//
//	FAKECOLAB_HOME           world root (default $XDG_CACHE_HOME/fakecolab)
//	FAKECOLAB_BALANCE        starting compute-unit balance (default 100)
//	FAKECOLAB_NEW_DELAY      seconds `new` takes to allocate
//	FAKECOLAB_FAIL_NEW       412 or 400 to make `new` fail like the backend
//	FAKECOLAB_DRIVE_CONSENT  never | always (default: ask once per world)
//
// Variables named COLLAB_* (other than COLLAB_ROOT) are passed through to
// processes started on a VM.
package main

import (
	"bufio"
	"crypto/rand"
	"encoding/base32"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const cliVersion = "0.8.0"

func main() {
	os.Exit(run(os.Args[1:]))
}

// cli holds the process-wide I/O and the fake world.
type cli struct {
	in  *bufio.Reader // shared stdin reader (auth prompt, exec code, SSH transport)
	out io.Writer     // informational output; stderr in ssh proxy mode
	err io.Writer
	w   *world
}

func run(args []string) int {
	c := &cli{in: bufio.NewReader(os.Stdin), out: os.Stdout, err: os.Stderr}

	g, rest, perr := parseOpts(args, []optSpec{
		{names: []string{"--config"}, value: true},
		{names: []string{"--auth"}, value: true},
		{names: []string{"-c", "--client-oauth-config"}, value: true},
		{names: []string{"--logtostderr"}},
		{names: []string{"-h", "--help"}},
	}, true)
	if perr != nil {
		return c.usageError("", perr.Error())
	}
	if g.has("-h") {
		c.help()
		return 0
	}
	if len(rest) == 0 {
		return c.usageError("", "Missing command.")
	}

	w, err := newWorld(g.get("--config"))
	if err != nil {
		fmt.Fprintf(c.err, "[colab] %v\n", err)
		return 1
	}
	c.w = w

	cmd, cargs := rest[0], rest[1:]
	switch cmd {
	case "version":
		fmt.Fprintln(c.out, cliVersion)
		return 0
	case "help":
		c.help()
		return 0
	case "logout":
		return c.cmdLogout(cargs)
	case "whoami":
		return c.cmdWhoami(cargs)
	case "usage":
		return c.cmdUsage(cargs)
	case "new":
		return c.cmdNew(cargs)
	case "sessions":
		return c.cmdSessions(cargs, false)
	case "status":
		return c.cmdSessions(cargs, true)
	case "stop":
		return c.cmdStop(cargs)
	case "exec":
		return c.cmdExec(cargs)
	case "drivemount":
		return c.cmdDrivemount(cargs)
	case "ssh":
		return c.cmdSSH(cargs)
	default:
		return c.usageError("", fmt.Sprintf("No such command '%s'.", cmd))
	}
}

func (c *cli) help() {
	fmt.Fprint(c.out, `Usage: colab [OPTIONS] COMMAND [ARGS]...

  Fake Colab CLI (collaborator test double).

Options:
  --config PATH                   Sessions file.
  --auth TEXT                     Auth provider (ignored).
  -c, --client-oauth-config PATH  OAuth client config (ignored).
  --logtostderr                   Log to stderr (ignored).
  -h, --help                      Show this message and exit.

Commands:
  new         Create a session
  sessions    List active sessions
  status      Show session status
  stop        Stop a session
  exec        Execute code in a session
  drivemount  Mount Google Drive in a session
  ssh         Connect to a session over SSH
  usage       Show compute unit usage
  logout      Remove stored credentials
  version     Show the version
`)
}

// usageError prints a click-style usage error and returns exit status 2.
func (c *cli) usageError(cmd, msg string) int {
	usage := "colab [OPTIONS] COMMAND [ARGS]..."
	help := "colab --help"
	if cmd != "" {
		usage = "colab " + cmd + " [OPTIONS]"
		help = "colab " + cmd + " --help"
	}
	fmt.Fprintf(c.err, "Usage: %s\nTry '%s' for help.\n\nError: %s\n", usage, help, msg)
	return 2
}

// ---------------------------------------------------------------------------
// Option parsing (click-like: options and positionals may interleave).

type optSpec struct {
	names []string // first name is the key
	value bool
}

type opts struct {
	vals map[string][]string
	pos  []string
}

func (o opts) has(key string) bool { return len(o.vals[key]) > 0 }

func (o opts) get(key string) string {
	v := o.vals[key]
	if len(v) == 0 {
		return ""
	}
	return v[len(v)-1]
}

// parseOpts parses args against specs. With stopAtPositional it stops at the
// first positional argument and returns it and everything after as rest.
func parseOpts(args []string, specs []optSpec, stopAtPositional bool) (opts, []string, error) {
	o := opts{vals: map[string][]string{}}
	lookup := func(name string) (optSpec, bool) {
		for _, s := range specs {
			for _, n := range s.names {
				if n == name {
					return s, true
				}
			}
		}
		return optSpec{}, false
	}
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			o.pos = append(o.pos, args[i+1:]...)
			return o, nil, nil
		}
		if len(a) < 2 || a[0] != '-' {
			if stopAtPositional {
				return o, args[i:], nil
			}
			o.pos = append(o.pos, a)
			continue
		}
		name, val, hasVal := strings.Cut(a, "=")
		if !strings.HasPrefix(a, "--") {
			name, val, hasVal = a, "", false
		}
		s, ok := lookup(name)
		if !ok {
			return o, nil, fmt.Errorf("No such option: %s", name)
		}
		key := s.names[0]
		switch {
		case !s.value && hasVal:
			return o, nil, fmt.Errorf("Option '%s' does not take a value.", name)
		case !s.value:
			o.vals[key] = append(o.vals[key], "true")
		case hasVal:
			o.vals[key] = append(o.vals[key], val)
		case i+1 < len(args):
			i++
			o.vals[key] = append(o.vals[key], args[i])
		default:
			return o, nil, fmt.Errorf("Option '%s' requires an argument.", name)
		}
	}
	return o, nil, nil
}

// ---------------------------------------------------------------------------
// The fake world.

type world struct {
	root   string // $FAKECOLAB_HOME
	config string // client sessions file (--config)
}

func newWorld(config string) (*world, error) {
	root := os.Getenv("FAKECOLAB_HOME")
	if root == "" {
		cache := os.Getenv("XDG_CACHE_HOME")
		if cache == "" {
			home, err := os.UserHomeDir()
			if err != nil {
				return nil, fmt.Errorf("cannot locate the fake world: set FAKECOLAB_HOME (%v)", err)
			}
			cache = filepath.Join(home, ".cache")
		}
		root = filepath.Join(cache, "fakecolab")
	}
	root, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	if config == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return nil, fmt.Errorf("cannot locate the sessions file: pass --config (%v)", err)
		}
		config = filepath.Join(home, ".config", "colab-cli", "sessions.json")
	}
	if err := os.MkdirAll(filepath.Join(root, "vms"), 0o755); err != nil {
		return nil, fmt.Errorf("create fake world: %w", err)
	}
	return &world{root: root, config: config}, nil
}

func (w *world) vmDir(name string) string   { return filepath.Join(w.root, "vms", name) }
func (w *world) content(name string) string { return filepath.Join(w.vmDir(name), "content") }
func (w *world) home(name string) string    { return filepath.Join(w.vmDir(name), "root") }
func (w *world) record(name string) string  { return filepath.Join(w.vmDir(name), "session.json") }
func (w *world) tokenPath() string          { return filepath.Join(w.root, "token") }
func (w *world) drive() string              { return filepath.Join(w.root, "drive") }
func (w *world) consentMarker() string      { return filepath.Join(w.root, "drive-consented") }
func (w *world) billingPath() string        { return filepath.Join(w.root, "billing.json") }

// lock takes the world-wide exclusive lock for state mutations.
func (w *world) lock() (func(), error) {
	f, err := os.OpenFile(filepath.Join(w.root, ".lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		f.Close()
		return nil, fmt.Errorf("lock fake world: %w", err)
	}
	return func() {
		syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		f.Close()
	}, nil
}

// serverSession is the backend's view of an assignment.
type serverSession struct {
	Name     string    `json:"name"`
	Endpoint string    `json:"endpoint"`
	Hardware string    `json:"hardware"` // CPU, T4, L4, A100, H100, G4 or a TPU type
	Variant  string    `json:"variant"`  // DEFAULT, GPU, TPU
	HighMem  bool      `json:"high_mem"`
	Rate     float64   `json:"rate"` // compute units per hour
	Token    string    `json:"token"`
	URL      string    `json:"url"`
	Created  time.Time `json:"created"`
}

func (s serverSession) shape() string {
	if s.HighMem {
		return "High-RAM"
	}
	return "Standard"
}

func (s serverSession) line() string {
	return fmt.Sprintf("[%s] %s | Hardware: %s | Shape: %s | Variant: %s", s.Name, s.Endpoint, s.Hardware, s.shape(), s.Variant)
}

// clientSession mirrors colab_cli.state.SessionState.
type clientSession struct {
	Name           string    `json:"name"`
	Token          string    `json:"token"`
	URL            string    `json:"url"`
	Endpoint       string    `json:"endpoint"`
	TokenExpiresAt *string   `json:"token_expires_at"`
	Variant        string    `json:"variant"`
	Accelerator    string    `json:"accelerator"`
	MachineShape   string    `json:"machine_shape"`
	KernelID       *string   `json:"kernel_id"`
	SessionID      *string   `json:"session_id"`
	LastExecution  []*string `json:"last_execution"`
	Running        *string   `json:"running"`
}

func (w *world) serverSessions() ([]serverSession, error) {
	entries, err := os.ReadDir(filepath.Join(w.root, "vms"))
	if err != nil {
		return nil, err
	}
	var out []serverSession
	for _, e := range entries {
		s, ok, err := w.serverSession(e.Name())
		if err != nil {
			return nil, err
		}
		if ok {
			out = append(out, s)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].Created.Equal(out[j].Created) {
			return out[i].Created.Before(out[j].Created)
		}
		return out[i].Name < out[j].Name
	})
	return out, nil
}

func (w *world) serverSession(name string) (serverSession, bool, error) {
	var s serverSession
	data, err := os.ReadFile(w.record(name))
	if errors.Is(err, fs.ErrNotExist) {
		return s, false, nil
	}
	if err != nil {
		return s, false, err
	}
	if err := json.Unmarshal(data, &s); err != nil {
		return s, false, fmt.Errorf("corrupt fake session %s: %w", w.record(name), err)
	}
	return s, true, nil
}

func (w *world) loadClient() (map[string]clientSession, error) {
	m := map[string]clientSession{}
	data, err := os.ReadFile(w.config)
	if errors.Is(err, fs.ErrNotExist) {
		return m, nil
	}
	if err != nil {
		return nil, err
	}
	if len(strings.TrimSpace(string(data))) == 0 {
		return m, nil
	}
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("corrupt sessions file %s: %w", w.config, err)
	}
	return m, nil
}

func (w *world) saveClient(m map[string]clientSession) error {
	if err := os.MkdirAll(filepath.Dir(w.config), 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return writeFileAtomic(w.config, append(data, '\n'), 0o600)
}

// updateClient applies fn to the named local session, if it still exists.
func (w *world) updateClient(name string, fn func(*clientSession)) error {
	unlock, err := w.lock()
	if err != nil {
		return err
	}
	defer unlock()
	m, err := w.loadClient()
	if err != nil {
		return err
	}
	s, ok := m[name]
	if !ok {
		return nil
	}
	fn(&s)
	m[name] = s
	return w.saveClient(m)
}

func writeFileAtomic(path string, data []byte, perm os.FileMode) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".tmp*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// ---------------------------------------------------------------------------
// Billing.

type billing struct {
	Balance   float64   `json:"balance"`
	ChargedAt time.Time `json:"charged_at"`
}

// accrue charges active sessions for the time since the last charge.
// The caller holds the world lock.
func (w *world) accrue(now time.Time) (billing, []serverSession, error) {
	sessions, err := w.serverSessions()
	if err != nil {
		return billing{}, nil, err
	}
	var b billing
	data, err := os.ReadFile(w.billingPath())
	switch {
	case errors.Is(err, fs.ErrNotExist):
		b.Balance = 100
		if v := os.Getenv("FAKECOLAB_BALANCE"); v != "" {
			if b.Balance, err = strconv.ParseFloat(v, 64); err != nil {
				return b, nil, fmt.Errorf("FAKECOLAB_BALANCE=%q is not a number", v)
			}
		}
	case err != nil:
		return b, nil, err
	default:
		if err := json.Unmarshal(data, &b); err != nil {
			return b, nil, fmt.Errorf("corrupt %s: %w", w.billingPath(), err)
		}
		if elapsed := now.Sub(b.ChargedAt).Hours(); elapsed > 0 {
			b.Balance -= totalRate(sessions) * elapsed
		}
		b.Balance = max(b.Balance, 0)
	}
	b.ChargedAt = now
	data, err = json.Marshal(b)
	if err != nil {
		return b, nil, err
	}
	return b, sessions, writeFileAtomic(w.billingPath(), data, 0o644)
}

func totalRate(sessions []serverSession) float64 {
	var r float64
	for _, s := range sessions {
		r += s.Rate
	}
	return r
}

// rate is the fake compute-unit price per hour for a runtime.
func rate(hardware, variant string, highMem bool) float64 {
	switch {
	case variant == "TPU":
		return 1.76
	case hardware == "T4":
		return 1.19
	case hardware == "L4":
		return 1.71
	case hardware == "A100" && highMem:
		return 7.52
	case hardware == "A100":
		return 5.40
	case hardware == "H100":
		return 11.0
	case hardware == "G4":
		return 8.9
	default:
		return 0.08
	}
}

// ---------------------------------------------------------------------------
// Auth and session resolution.

// ensureAuth runs the OAuth console flow when no token is stored.
func (c *cli) ensureAuth() bool {
	if _, err := os.Stat(c.w.tokenPath()); err == nil {
		return true
	}
	fmt.Fprint(c.err, "\nTo authorize colab-cli, visit this URL in any browser:\n\n"+
		"  https://accounts.google.com/o/oauth2/auth?client_id=fake&state=fake\n\n"+
		"After approving, Google will display an authorization code.\n")
	fmt.Fprint(c.out, "Enter the authorization code: ")
	line, _ := c.in.ReadString('\n')
	code := strings.TrimSpace(line)
	if code == "" {
		fmt.Fprintln(c.out)
		fmt.Fprintln(c.err, "[colab] Authorization failed: no authorization code was entered.")
		return false
	}
	if err := writeFileAtomic(c.w.tokenPath(), []byte(code+"\n"), 0o600); err != nil {
		fmt.Fprintf(c.err, "[colab] Cannot store credentials: %v\n", err)
		return false
	}
	return true
}

// pruneLocal drops local sessions whose assignment is gone and reports it.
// The caller holds the world lock.
func (c *cli) pruneLocal(server []serverSession) (map[string]clientSession, error) {
	local, err := c.w.loadClient()
	if err != nil {
		return nil, err
	}
	live := map[string]bool{}
	for _, s := range server {
		live[s.Endpoint] = true
	}
	pruned := 0
	for name, s := range local {
		if !live[s.Endpoint] {
			delete(local, name)
			pruned++
		}
	}
	if pruned > 0 {
		if err := c.w.saveClient(local); err != nil {
			return nil, err
		}
		fmt.Fprintf(c.out, "[colab] Pruned %d stale local session(s).\n", pruned)
	}
	return local, nil
}

// resolveSession mirrors State.resolve_session. It returns the session name
// or a non-negative exit status.
func (c *cli) resolveSession(name string) (string, int) {
	if name != "" {
		return name, -1
	}
	local, err := c.w.loadClient()
	if err != nil {
		return "", c.fail(err)
	}
	if len(local) == 0 {
		fmt.Fprintln(c.out, "[colab] Error: No active sessions found. Create one with 'colab new'.")
		return "", 1
	}
	if !c.ensureAuth() {
		return "", 1
	}
	unlock, err := c.w.lock()
	if err != nil {
		return "", c.fail(err)
	}
	server, err := c.w.serverSessions()
	if err == nil {
		local, err = c.pruneLocal(server)
	}
	unlock()
	if err != nil {
		return "", c.fail(err)
	}
	names := make([]string, 0, len(local))
	for n := range local {
		names = append(names, n)
	}
	sort.Strings(names)
	switch len(names) {
	case 1:
		fmt.Fprintf(c.out, "[colab] Using unique session '%s'.\n", names[0])
		return names[0], -1
	case 0:
		fmt.Fprintln(c.out, "[colab] Error: No active sessions found. Create one with 'colab new'.")
	default:
		fmt.Fprintf(c.out, "[colab] Error: Multiple active sessions found. Specify one with -s: %s\n", strings.Join(names, ", "))
	}
	return "", 1
}

// getSession mirrors State.get_session: the session must be known locally and
// still assigned on the backend. It returns a non-negative exit status on failure.
func (c *cli) getSession(name string) (clientSession, int) {
	local, err := c.w.loadClient()
	if err != nil {
		return clientSession{}, c.fail(err)
	}
	cs, ok := local[name]
	if ok {
		ss, live, err := c.w.serverSession(name)
		if err != nil {
			return cs, c.fail(err)
		}
		if !live || ss.Endpoint != cs.Endpoint {
			ok = false
			unlock, err := c.w.lock()
			if err != nil {
				return cs, c.fail(err)
			}
			if local, err = c.w.loadClient(); err == nil {
				delete(local, name)
				err = c.w.saveClient(local)
			}
			unlock()
			if err != nil {
				return cs, c.fail(err)
			}
		}
	}
	if !ok {
		fmt.Fprintf(c.out, "[colab] Session '%s' not found.\n", name)
		return cs, 1
	}
	return cs, -1
}

func (c *cli) fail(err error) int {
	fmt.Fprintf(c.err, "[colab] Error: %v\n", err)
	return 1
}

// ---------------------------------------------------------------------------
// Commands.

func (c *cli) cmdLogout(args []string) int {
	if _, _, err := parseOpts(args, nil, false); err != nil {
		return c.usageError("logout", err.Error())
	}
	if err := os.Remove(c.w.tokenPath()); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return c.fail(err)
	}
	fmt.Fprintln(c.out, "[colab] Logged out.")
	return 0
}

func (c *cli) cmdWhoami(args []string) int {
	if _, _, err := parseOpts(args, nil, false); err != nil {
		return c.usageError("whoami", err.Error())
	}
	if !c.ensureAuth() {
		return 1
	}
	email := os.Getenv("FAKECOLAB_EMAIL")
	if email == "" {
		email = "fake@example.com"
	}
	fmt.Fprintf(c.out, "Auth provider: oauth2\nEmail:         %s\nCredentials:   %s\n", email, c.w.tokenPath())
	return 0
}

func (c *cli) cmdUsage(args []string) int {
	if _, _, err := parseOpts(args, nil, false); err != nil {
		return c.usageError("usage", err.Error())
	}
	if !c.ensureAuth() {
		return 1
	}
	unlock, err := c.w.lock()
	if err != nil {
		return c.fail(err)
	}
	b, sessions, err := c.w.accrue(time.Now())
	unlock()
	if err != nil {
		return c.fail(err)
	}
	fmt.Fprintf(c.out, "Current balance: %.2f compute units\nUsage rate: %.2f/hr\nActive assignments: %d\n",
		b.Balance, totalRate(sessions), len(sessions))
	return 0
}

var (
	gpuChoices  = []string{"T4", "L4", "G4", "H100", "A100"}
	sessionName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)
)

func (c *cli) cmdNew(args []string) int {
	o, _, err := parseOpts(args, []optSpec{
		{names: []string{"-s", "--session"}, value: true},
		{names: []string{"--gpu"}, value: true},
		{names: []string{"--tpu"}, value: true},
		{names: []string{"--high-mem"}},
	}, false)
	if err != nil {
		return c.usageError("new", err.Error())
	}
	if len(o.pos) > 0 {
		return c.usageError("new", fmt.Sprintf("Got unexpected extra argument (%s)", o.pos[0]))
	}
	gpu, tpu, highMem := strings.ToUpper(o.get("--gpu")), strings.ToUpper(o.get("--tpu")), o.has("--high-mem")
	if gpu != "" {
		valid := false
		for _, g := range gpuChoices {
			valid = valid || g == gpu
		}
		if !valid {
			return c.usageError("new", fmt.Sprintf("Invalid value for '--gpu': '%s' is not one of 'T4', 'L4', 'G4', 'H100', 'A100'.", o.get("--gpu")))
		}
	}
	if gpu != "" && tpu != "" {
		return c.usageError("new", "--gpu and --tpu are mutually exclusive.")
	}
	name := o.get("-s")
	if name == "" {
		name = randHex(3)
	}
	if !sessionName.MatchString(name) {
		return c.usageError("new", fmt.Sprintf("Invalid session name '%s'.", name))
	}
	if !c.ensureAuth() {
		return 1
	}

	hardware, variant, accel, prefix := "CPU", "DEFAULT", "NONE", "m"
	switch {
	case gpu != "":
		hardware, variant, accel, prefix = gpu, "GPU", gpu, "gpu-"+strings.ToLower(gpu)
	case tpu != "":
		hardware, variant, accel, prefix = tpu, "TPU", tpu, "tpu-"+strings.ToLower(tpu)
	}
	if highMem {
		prefix += "-hm"
	}

	fmt.Fprintf(c.out, "[colab] Creating session '%s'...\n", name)
	if d := os.Getenv("FAKECOLAB_NEW_DELAY"); d != "" {
		secs, err := strconv.ParseFloat(d, 64)
		if err != nil {
			return c.fail(fmt.Errorf("FAKECOLAB_NEW_DELAY=%q is not a number", d))
		}
		time.Sleep(time.Duration(secs * float64(time.Second)))
	}
	switch os.Getenv("FAKECOLAB_FAIL_NEW") {
	case "412":
		fmt.Fprintln(c.err, "[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a temporary usage or capacity limit for the requested runtime. Run `colab stop` to free up a session, wait and retry, or try a different accelerator.")
		return 1
	case "400":
		fmt.Fprintf(c.err, "[colab] Backend rejected accelerator '%s'. You may not have quota or entitlement for this accelerator on your account.\n", accel)
		return 1
	}

	unlock, err := c.w.lock()
	if err != nil {
		return c.fail(err)
	}
	defer unlock()
	now := time.Now()
	if _, _, err := c.w.accrue(now); err != nil {
		return c.fail(err)
	}
	if _, exists, err := c.w.serverSession(name); err != nil {
		return c.fail(err)
	} else if exists {
		fmt.Fprintf(c.err, "[colab] Session '%s' already exists.\n", name)
		return 1
	}
	endpoint := prefix + "-s-" + randBase32(13)
	ss := serverSession{
		Name:     name,
		Endpoint: endpoint,
		Hardware: hardware,
		Variant:  variant,
		HighMem:  highMem,
		Rate:     rate(hardware, variant, highMem),
		Token:    randHex(24),
		URL:      "https://" + endpoint + ".fake-colab.invalid",
		Created:  now,
	}
	for _, d := range []string{c.w.content(name), c.w.home(name)} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return c.fail(err)
		}
	}
	data, err := json.MarshalIndent(ss, "", "  ")
	if err != nil {
		return c.fail(err)
	}
	if err := writeFileAtomic(c.w.record(name), data, 0o644); err != nil {
		return c.fail(err)
	}
	local, err := c.w.loadClient()
	if err != nil {
		return c.fail(err)
	}
	shape := "STANDARD"
	if highMem {
		shape = "HIGHMEM"
	}
	expires := now.Add(time.Hour).UTC().Format("2006-01-02T15:04:05.000000Z")
	local[name] = clientSession{
		Name:           name,
		Token:          ss.Token,
		URL:            ss.URL,
		Endpoint:       endpoint,
		TokenExpiresAt: &expires,
		Variant:        variant,
		Accelerator:    accel,
		MachineShape:   shape,
	}
	if err := c.w.saveClient(local); err != nil {
		return c.fail(err)
	}
	fmt.Fprintln(c.out, "[colab] Session READY.")
	return 0
}

func (c *cli) cmdSessions(args []string, status bool) int {
	cmd := "sessions"
	var specs []optSpec
	if status {
		cmd = "status"
		specs = []optSpec{{names: []string{"-s", "--session"}, value: true}}
	}
	o, _, err := parseOpts(args, specs, false)
	if err != nil {
		return c.usageError(cmd, err.Error())
	}
	if len(o.pos) > 0 {
		return c.usageError(cmd, fmt.Sprintf("Got unexpected extra argument (%s)", o.pos[0]))
	}
	if !c.ensureAuth() {
		return 1
	}
	unlock, err := c.w.lock()
	if err != nil {
		return c.fail(err)
	}
	_, server, err := c.w.accrue(time.Now())
	if err == nil {
		_, err = c.pruneLocal(server)
	}
	unlock()
	if err != nil {
		return c.fail(err)
	}
	suffix := ""
	if status {
		suffix = " | Status: IDLE"
	}
	if want := o.get("-s"); want != "" {
		for _, s := range server {
			if s.Name == want {
				fmt.Fprintln(c.out, s.line()+suffix)
				return 0
			}
		}
		fmt.Fprintf(c.out, "[colab] Session '%s' not found.\n", want)
		return 1
	}
	if len(server) == 0 {
		fmt.Fprintln(c.out, "[colab] No active sessions found on server.")
		return 0
	}
	for _, s := range server {
		fmt.Fprintln(c.out, s.line()+suffix)
	}
	return 0
}

func (c *cli) cmdStop(args []string) int {
	o, _, err := parseOpts(args, []optSpec{{names: []string{"-s", "--session"}, value: true}}, false)
	if err != nil {
		return c.usageError("stop", err.Error())
	}
	if len(o.pos) > 0 {
		return c.usageError("stop", fmt.Sprintf("Got unexpected extra argument (%s)", o.pos[0]))
	}
	if !c.ensureAuth() {
		return 1
	}
	name, rc := c.resolveSession(o.get("-s"))
	if rc >= 0 {
		return rc
	}
	unlock, err := c.w.lock()
	if err != nil {
		return c.fail(err)
	}
	defer unlock()
	if _, _, err := c.w.accrue(time.Now()); err != nil {
		return c.fail(err)
	}
	_, exists, err := c.w.serverSession(name)
	if err != nil {
		return c.fail(err)
	}
	if !exists || !sessionName.MatchString(name) {
		fmt.Fprintf(c.out, "[colab] Session '%s' not found.\n", name)
		return 0
	}
	fmt.Fprintf(c.out, "[colab] Stopping session '%s'...\n", name)
	// Unassign first so SSH proxies and lookups see the session gone.
	if err := os.Remove(c.w.record(name)); err != nil {
		return c.fail(err)
	}
	killVM(c.w.content(name))
	if err := os.RemoveAll(c.w.vmDir(name)); err != nil {
		return c.fail(err)
	}
	local, err := c.w.loadClient()
	if err != nil {
		return c.fail(err)
	}
	if _, ok := local[name]; ok {
		delete(local, name)
		if err := c.w.saveClient(local); err != nil {
			return c.fail(err)
		}
	}
	fmt.Fprintln(c.out, "[colab] Session terminated.")
	return 0
}

func (c *cli) cmdDrivemount(args []string) int {
	o, _, err := parseOpts(args, []optSpec{{names: []string{"-s", "--session"}, value: true}}, false)
	if err != nil {
		return c.usageError("drivemount", err.Error())
	}
	if len(o.pos) > 1 {
		return c.usageError("drivemount", fmt.Sprintf("Got unexpected extra argument (%s)", o.pos[1]))
	}
	mount := "/content/drive"
	if len(o.pos) == 1 {
		mount = o.pos[0]
	}
	if !c.ensureAuth() {
		return 1
	}
	name, rc := c.resolveSession(o.get("-s"))
	if rc >= 0 {
		return rc
	}
	if _, rc := c.getSession(name); rc >= 0 {
		return rc
	}

	consent := os.Getenv("FAKECOLAB_DRIVE_CONSENT")
	_, markErr := os.Stat(c.w.consentMarker())
	if consent == "always" || (consent != "never" && markErr != nil) {
		fmt.Fprint(c.out, "\n[colab] REQUIRED: Google Drive Authorization needed.\nPlease visit:\n\n"+
			"https://accounts.google.com/o/oauth2/drive-consent?fake=1\n")
		fmt.Fprint(c.out, "Press Enter after you have granted access... ")
		in := c.in
		if tty, err := os.Open("/dev/tty"); err == nil {
			defer tty.Close()
			in = bufio.NewReader(tty)
		}
		if line, err := in.ReadString('\n'); err != nil && line == "" {
			fmt.Fprintln(c.out)
			fmt.Fprintln(c.err, "EOFError: EOF when reading a line")
			return 1
		}
		fmt.Fprintln(c.out, "[colab] Authorizing VM...")
		fmt.Fprintln(c.out, "[colab] Credentials propagated. Resuming mount...")
		if consent != "always" {
			if err := os.WriteFile(c.w.consentMarker(), nil, 0o644); err != nil {
				return c.fail(err)
			}
		}
	}

	target := vmPath(c.w, name, mount)
	if err := os.MkdirAll(target, 0o755); err != nil {
		return c.fail(err)
	}
	if err := os.MkdirAll(c.w.drive(), 0o755); err != nil {
		return c.fail(err)
	}
	link := filepath.Join(target, "MyDrive")
	if fi, err := os.Lstat(link); err == nil {
		if fi.Mode()&os.ModeSymlink == 0 {
			return c.fail(fmt.Errorf("mountpoint %s/MyDrive already exists and is not a Drive mount", mount))
		}
		if err := os.Remove(link); err != nil {
			return c.fail(err)
		}
	}
	if err := os.Symlink(c.w.drive(), link); err != nil {
		return c.fail(err)
	}
	fmt.Fprintf(c.out, "Mounted at %s\n", mount)
	return 0
}

// vmPath maps a path on the VM to the host: /content/... lives in the VM's
// content dir, other absolute paths under the VM dir, relative ones under /content.
func vmPath(w *world, name, p string) string {
	switch {
	case p == "/content" || strings.HasPrefix(p, "/content/"):
		return filepath.Join(w.content(name), strings.TrimPrefix(p, "/content"))
	case filepath.IsAbs(p):
		return filepath.Join(w.vmDir(name), "fs", p)
	default:
		return filepath.Join(w.content(name), p)
	}
}

// vmEnv is the environment of a process running on the VM.
func vmEnv(w *world, name string, extra []string) []string {
	path := os.Getenv("PATH")
	if path == "" {
		path = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
	}
	env := []string{
		"COLLAB_ROOT=" + w.content(name),
		"HOME=" + w.home(name),
		"PATH=" + path,
		"LANG=C.UTF-8",
		"SHELL=/bin/bash",
	}
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		switch k {
		case "http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
			"SSL_CERT_FILE", "SSL_CERT_DIR", "TMPDIR":
			env = append(env, kv)
		default:
			if strings.HasPrefix(k, "COLLAB_") && k != "COLLAB_ROOT" {
				env = append(env, kv)
			}
		}
	}
	return append(env, extra...)
}

func randHex(n int) string {
	b := make([]byte, n)
	rand.Read(b)
	return hex.EncodeToString(b)
}

func randBase32(n int) string {
	b := make([]byte, n)
	rand.Read(b)
	return strings.ToLower(base32.StdEncoding.WithPadding(base32.NoPadding).EncodeToString(b))[:n]
}

func randUUID() string {
	b := make([]byte, 16)
	rand.Read(b)
	b[6] = b[6]&0x0f | 0x40
	b[8] = b[8]&0x3f | 0x80
	h := hex.EncodeToString(b)
	return h[:8] + "-" + h[8:12] + "-" + h[12:16] + "-" + h[16:20] + "-" + h[20:]
}
