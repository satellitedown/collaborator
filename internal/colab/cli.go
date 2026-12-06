// Package colab wraps Google's Colab CLI (`colab`, google-colab-cli 0.8.x).
// The CLI has no machine-readable output, so this package parses its
// `[colab]`-prefixed text and keeps every invocation non-interactive unless a
// flow explicitly hands the user a prompt (sign-in, Drive consent).
package colab

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// CLI runs the colab executable with an isolated sessions file.
type CLI struct {
	Path   string            // colab executable
	Config string            // --config sessions.json
	Python string            // interpreter of the CLI's venv (logout fallback)
	Log    func(line string) // optional transcript of commands and output
	Env    []string          // extra environment
}

// ErrAuthRequired means the CLI wanted to run its Google sign-in flow.
var ErrAuthRequired = errors.New("not signed in to Google (run sign-in from Collaborator)")

// ErrSessionGone means the CLI no longer knows the runtime (stopped elsewhere
// or reclaimed by Colab).
var ErrSessionGone = errors.New("the Colab runtime is gone (stopped elsewhere, out of compute units, or reclaimed by Colab)")

// AllocError is a runtime allocation refusal from `colab new`.
type AllocError struct {
	Kind    string // AllocCapacity | AllocEntitlement
	Message string
}

// Allocation refusal kinds.
const (
	AllocCapacity    = "capacity"    // 412: too many sessions / temporary capacity
	AllocEntitlement = "entitlement" // 400: accelerator not available on this account
)

func (e *AllocError) Error() string { return e.Message }

// CmdError is a failed CLI invocation.
type CmdError struct {
	Args   []string
	Code   int
	Detail string
}

func (e *CmdError) Error() string {
	if e.Detail == "" {
		return fmt.Sprintf("colab %s failed (exit %d)", strings.Join(e.Args, " "), e.Code)
	}
	return e.Detail
}

func (c *CLI) logf(format string, a ...any) {
	if c.Log != nil {
		c.Log(fmt.Sprintf(format, a...))
	}
}

// Command builds an exec.Cmd for `colab [--config X] args...`, detached from
// any controlling terminal so `/dev/tty` reads in the CLI fall back to stdin.
func (c *CLI) Command(ctx context.Context, args ...string) *exec.Cmd {
	full := args
	if c.Config != "" {
		full = append([]string{"--config", c.Config}, args...)
	}
	cmd := exec.CommandContext(ctx, c.Path, full...)
	cmd.Env = append(append(os.Environ(), "PYTHONUNBUFFERED=1", "NO_COLOR=1", "TERM=dumb", "COLUMNS=200"), c.Env...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	cmd.Cancel = func() error { return killGroup(cmd) }
	cmd.WaitDelay = 5 * time.Second
	return cmd
}

func killGroup(cmd *exec.Cmd) error {
	if cmd.Process == nil {
		return nil
	}
	if err := syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM); err != nil {
		return cmd.Process.Kill()
	}
	return nil
}

// result of a non-interactive run.
type result struct {
	stdout, stderr string
	code           int
}

// run executes a non-interactive command with stdin closed. A sign-in prompt
// therefore hits EOF and is reported as ErrAuthRequired.
func (c *CLI) run(ctx context.Context, stdin io.Reader, args ...string) (result, error) {
	cmd := c.Command(ctx, args...)
	var so, se bytes.Buffer
	cmd.Stdout = &so
	cmd.Stderr = &se
	if stdin != nil {
		cmd.Stdin = stdin
	}
	c.logf("$ colab %s", strings.Join(args, " "))
	err := cmd.Run()
	r := result{stdout: so.String(), stderr: se.String()}
	for _, l := range nonEmptyLines(filterBanner(r.stdout + "\n" + r.stderr)) {
		c.logf("  %s", l)
	}
	if strings.Contains(r.stderr, "To authorize colab-cli") {
		return r, ErrAuthRequired
	}
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			r.code = ee.ExitCode()
			if ctx.Err() != nil {
				return r, ctx.Err()
			}
			return r, &CmdError{Args: args, Code: r.code, Detail: explain(r)}
		}
		if errors.Is(err, exec.ErrNotFound) || errors.Is(err, os.ErrNotExist) {
			return r, fmt.Errorf("Colab CLI not found at %s (run setup)", c.Path)
		}
		return r, err
	}
	return r, nil
}

// explain extracts the most useful line from a failed invocation.
func explain(r result) string {
	lines := nonEmptyLines(filterBanner(r.stderr))
	if len(lines) == 0 {
		lines = nonEmptyLines(filterBanner(r.stdout))
	}
	// Prefer [colab]-prefixed messages; else the last line (traceback tail).
	for _, l := range lines {
		if strings.HasPrefix(l, "[colab]") && !strings.Contains(l, "Creating session") {
			return strings.TrimSpace(strings.TrimPrefix(l, "[colab]"))
		}
	}
	if len(lines) > 0 {
		last := lines[len(lines)-1]
		if len(last) > 400 {
			last = last[:400] + "…"
		}
		return last
	}
	return ""
}

// filterBanner drops the auto-update banner the CLI prints on stdout.
func filterBanner(s string) string {
	var b strings.Builder
	for _, l := range strings.Split(s, "\n") {
		t := strings.TrimSpace(l)
		if strings.HasPrefix(t, "[colab] A new version of Colab CLI") ||
			strings.HasPrefix(t, "[colab] You can run 'colab update") ||
			strings.HasPrefix(t, "[colab] Run '") && strings.Contains(t, "to update") ||
			strings.HasPrefix(t, "[colab] To silence this check") ||
			strings.HasPrefix(t, "[colab] Run 'colab update'") {
			continue
		}
		b.WriteString(l)
		b.WriteByte('\n')
	}
	return b.String()
}

func nonEmptyLines(s string) []string {
	var out []string
	for _, l := range strings.Split(s, "\n") {
		if t := strings.TrimSpace(l); t != "" {
			out = append(out, t)
		}
	}
	return out
}

// Usage is the account compute-unit picture.
type Usage struct {
	Balance     float64
	RatePerHour float64
	Assignments int
}

var (
	reBalance     = regexp.MustCompile(`Current balance:\s*([0-9.,]+)`)
	reRate        = regexp.MustCompile(`Usage rate:\s*([0-9.,]+)`)
	reAssignments = regexp.MustCompile(`Active assignments:\s*([0-9]+)`)
)

func parseFloat(s string) float64 {
	f, _ := strconv.ParseFloat(strings.ReplaceAll(s, ",", ""), 64)
	return f
}

// ParseUsage parses `colab usage` output.
func ParseUsage(out string) (Usage, error) {
	m := reBalance.FindStringSubmatch(out)
	if m == nil {
		return Usage{}, fmt.Errorf("unexpected `colab usage` output: %q", strings.TrimSpace(out))
	}
	u := Usage{Balance: parseFloat(m[1])}
	if m := reRate.FindStringSubmatch(out); m != nil {
		u.RatePerHour = parseFloat(m[1])
	}
	if m := reAssignments.FindStringSubmatch(out); m != nil {
		u.Assignments, _ = strconv.Atoi(m[1])
	}
	return u, nil
}

// Usage runs `colab usage` (the cheapest authenticated call).
func (c *CLI) Usage(ctx context.Context) (Usage, error) {
	ctx, cancel := context.WithTimeout(ctx, 90*time.Second)
	defer cancel()
	r, err := c.run(ctx, nil, "usage")
	if err != nil {
		return Usage{}, err
	}
	return ParseUsage(r.stdout)
}

// Whoami returns the signed-in Google account email (hidden `colab whoami`).
func (c *CLI) Whoami(ctx context.Context) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	r, err := c.run(ctx, nil, "whoami")
	if err != nil {
		return "", err
	}
	for _, l := range nonEmptyLines(r.stdout) {
		if strings.HasPrefix(l, "Email:") {
			return strings.TrimSpace(strings.TrimPrefix(l, "Email:")), nil
		}
	}
	return "", errors.New("whoami: no Email line")
}

// Session is one line of `colab sessions`.
type Session struct {
	Name, Endpoint, Hardware, Shape, Variant string
}

var reSession = regexp.MustCompile(`^\[([^\]]+)\]\s+(\S+)\s*\|\s*Hardware:\s*([^|]+?)\s*\|\s*Shape:\s*([^|]+?)\s*\|\s*Variant:\s*([^|]+?)\s*(?:\||$)`)

// ParseSessions parses `colab sessions` output.
func ParseSessions(out string) []Session {
	var ss []Session
	for _, l := range nonEmptyLines(out) {
		m := reSession.FindStringSubmatch(l)
		if m == nil {
			continue
		}
		ss = append(ss, Session{Name: m[1], Endpoint: m[2], Hardware: m[3], Shape: m[4], Variant: m[5]})
	}
	return ss
}

// Sessions lists runtime assignments on the backend.
func (c *CLI) Sessions(ctx context.Context) ([]Session, error) {
	ctx, cancel := context.WithTimeout(ctx, 90*time.Second)
	defer cancel()
	r, err := c.run(ctx, nil, "sessions")
	if err != nil {
		return nil, err
	}
	return ParseSessions(r.stdout), nil
}

// New allocates a runtime. gpu "" requests a CPU runtime.
func (c *CLI) New(ctx context.Context, name, gpu string, highMem bool) error {
	args := []string{"new", "-s", name}
	if gpu != "" {
		args = append(args, "--gpu", gpu)
	}
	if highMem {
		args = append(args, "--high-mem")
	}
	ctx, cancel := context.WithTimeout(ctx, 15*time.Minute)
	defer cancel()
	r, err := c.run(ctx, nil, args...)
	all := r.stdout + "\n" + r.stderr
	switch {
	case strings.Contains(all, "Allocation refused"):
		return &AllocError{Kind: AllocCapacity, Message: "Colab refused the allocation: too many active sessions, or no " + orCPU(gpu) + " capacity right now"}
	case strings.Contains(all, "Backend rejected accelerator"):
		return &AllocError{Kind: AllocEntitlement, Message: "Colab rejected " + orCPU(gpu) + ": your plan may not include it or its quota is used up"}
	case err != nil:
		return err
	case !strings.Contains(r.stdout, "Session READY"):
		return fmt.Errorf("colab new did not report READY: %s", explain(r))
	}
	return nil
}

func orCPU(gpu string) string {
	if gpu == "" {
		return "CPU"
	}
	return gpu
}

// Stop releases a runtime. A missing session counts as stopped.
func (c *CLI) Stop(ctx context.Context, name string) error {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Minute)
	defer cancel()
	r, err := c.run(ctx, nil, "stop", "-s", name)
	if strings.Contains(r.stdout+r.stderr, "not found") {
		return nil
	}
	return err
}

// Logout clears the CLI's stored Google credentials. CLI 0.8.0 has no
// `logout` command, so the keyring entry is then removed through the CLI's
// own interpreter (the same keyring backend it reads from).
func (c *CLI) Logout(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	r, err := c.run(ctx, nil, "logout")
	if err == nil || !strings.Contains(r.stdout+r.stderr, "No such command") {
		return err
	}
	if c.Python == "" {
		return errors.New("this Colab CLI version cannot sign out; remove the google-colab-cli entry from your keyring")
	}
	const script = `import os, keyring
try:
    keyring.delete_password("google-colab-cli", "oauth_token")
except keyring.errors.PasswordDeleteError:
    pass
legacy = os.path.expanduser("~/.config/colab-cli/token.json")
if os.path.exists(legacy):
    os.remove(legacy)
`
	cmd := exec.CommandContext(ctx, c.Python, "-c", script)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("sign out: %v: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}

// StartExec launches `colab exec -s NAME --timeout 0` with code on stdin and
// returns the running process; output goes to out. The remote cell keeps
// running even if this process exits.
func (c *CLI) StartExec(ctx context.Context, name, code string, out io.Writer) (*exec.Cmd, error) {
	cmd := c.Command(ctx, "exec", "-s", name, "--timeout", "0")
	cmd.Stdin = strings.NewReader(code)
	cmd.Stdout = out
	cmd.Stderr = out
	c.logf("$ colab exec -s %s --timeout 0  (keep-alive cell)", name)
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	return cmd, nil
}

// Login runs the copy-paste OAuth flow via `colab usage`. onURL is called
// with the authorization URL when the CLI asks for a code; the code is then
// read from codes. Returns nil when already signed in.
func (c *CLI) Login(ctx context.Context, onURL func(url string), codes <-chan string) (Usage, error) {
	cmd := c.Command(ctx, "usage")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return Usage{}, err
	}
	var so bytes.Buffer
	cmd.Stdout = &so
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return Usage{}, err
	}
	c.logf("$ colab usage  (sign-in)")
	if err := cmd.Start(); err != nil {
		return Usage{}, err
	}
	var (
		errLines []string
		mu       sync.Mutex
		urlCh    = make(chan string, 1)
		done     = make(chan struct{})
	)
	go func() {
		defer close(done)
		sc := bufio.NewScanner(stderr)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		for sc.Scan() {
			l := strings.TrimSpace(sc.Text())
			if l == "" {
				continue
			}
			mu.Lock()
			errLines = append(errLines, l)
			mu.Unlock()
			if strings.HasPrefix(l, "https://") {
				select {
				case urlCh <- l:
				default:
				}
			}
		}
	}()
	waitErr := make(chan error, 1)
	go func() {
		<-done
		waitErr <- cmd.Wait()
	}()
	for {
		select {
		case u := <-urlCh:
			onURL(u)
			select {
			case code := <-codes:
				if _, err := io.WriteString(stdin, strings.TrimSpace(code)+"\n"); err != nil {
					return Usage{}, err
				}
				_ = stdin.Close()
			case <-ctx.Done():
				_ = killGroup(cmd)
				<-waitErr
				return Usage{}, ctx.Err()
			case err := <-waitErr:
				return Usage{}, c.loginErr(err, errLines, &mu)
			}
		case err := <-waitErr:
			if err != nil {
				return Usage{}, c.loginErr(err, errLines, &mu)
			}
			mu.Lock()
			joined := strings.Join(errLines, "\n")
			mu.Unlock()
			if strings.Contains(joined, "Could not save the OAuth token") {
				return Usage{}, errors.New("signed in, but the token could not be saved to the OS keyring; you may be asked again")
			}
			return ParseUsage(so.String())
		case <-ctx.Done():
			_ = killGroup(cmd)
			<-waitErr
			return Usage{}, ctx.Err()
		}
	}
}

func (c *CLI) loginErr(err error, lines []string, mu *sync.Mutex) error {
	mu.Lock()
	defer mu.Unlock()
	for i := len(lines) - 1; i >= 0; i-- {
		l := lines[i]
		if strings.Contains(l, "invalid_grant") || strings.Contains(l, "Malformed auth code") {
			return errors.New("Google rejected the code (it may have expired); try signing in again")
		}
	}
	if len(lines) > 0 {
		return fmt.Errorf("sign-in failed: %s", lines[len(lines)-1])
	}
	return fmt.Errorf("sign-in failed: %w", err)
}

// DriveMount runs `colab drivemount`. When Google needs consent, onConsent is
// called with the URL and DriveMount waits on confirm (user approved) before
// letting the CLI continue. Success is decided by the caller (the agent sees
// the mount); the returned error reflects only CLI-reported failures.
func (c *CLI) DriveMount(ctx context.Context, name string, onConsent func(url string), confirm <-chan bool) error {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Minute)
	defer cancel()
	cmd := c.Command(ctx, "drivemount", "-s", name)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	var se bytes.Buffer
	cmd.Stderr = &se
	c.logf("$ colab drivemount -s %s", name)
	if err := cmd.Start(); err != nil {
		return err
	}
	var (
		lines   []string
		mu      sync.Mutex
		consent = make(chan string, 1)
		done    = make(chan struct{})
	)
	go func() {
		defer close(done)
		r := bufio.NewReader(stdout)
		expectURL := false
		for {
			l, err := r.ReadString('\n')
			t := strings.TrimSpace(l)
			if t != "" {
				c.logf("  %s", t)
				mu.Lock()
				lines = append(lines, t)
				mu.Unlock()
				switch {
				case strings.HasPrefix(t, "Please visit"):
					expectURL = true
				case expectURL && strings.HasPrefix(t, "http"):
					expectURL = false
					select {
					case consent <- t:
					default:
					}
				}
			}
			if err != nil {
				return
			}
		}
	}()
	waitErr := make(chan error, 1)
	go func() {
		<-done
		waitErr <- cmd.Wait()
	}()
	for {
		select {
		case u := <-consent:
			onConsent(u)
			select {
			case ok := <-confirm:
				if !ok {
					_ = killGroup(cmd)
					<-waitErr
					return errors.New("Google Drive access was not approved")
				}
				_, _ = io.WriteString(stdin, "\n")
			case err := <-waitErr:
				return c.mountResult(err, lines, &mu, se.String())
			case <-ctx.Done():
				_ = killGroup(cmd)
				<-waitErr
				return ctx.Err()
			}
		case err := <-waitErr:
			return c.mountResult(err, lines, &mu, se.String())
		case <-ctx.Done():
			_ = killGroup(cmd)
			<-waitErr
			return ctx.Err()
		}
	}
}

func (c *CLI) mountResult(err error, lines []string, mu *sync.Mutex, stderr string) error {
	mu.Lock()
	out := strings.Join(lines, "\n")
	mu.Unlock()
	if strings.Contains(stderr, "To authorize colab-cli") {
		return ErrAuthRequired
	}
	if strings.Contains(out, "Mounted at") || strings.Contains(out, "already mounted") {
		return nil
	}
	if err != nil {
		return fmt.Errorf("drivemount failed: %s", explain(result{stdout: out, stderr: stderr}))
	}
	if msg := explain(result{stdout: "", stderr: stderr}); msg != "" {
		return fmt.Errorf("drivemount: %s", msg)
	}
	return nil
}
