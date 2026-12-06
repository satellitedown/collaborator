package main

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/rsa"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"golang.org/x/crypto/ssh"
)

// The test binary doubles as the fakecolab executable.
func TestMain(m *testing.M) {
	if os.Getenv("FAKECOLAB_TEST_AS_CLI") == "1" {
		os.Exit(run(os.Args[1:]))
	}
	os.Exit(m.Run())
}

type fakeWorld struct {
	t      *testing.T
	home   string
	config string
}

func newFakeWorld(t *testing.T) *fakeWorld {
	t.Helper()
	return &fakeWorld{t: t, home: t.TempDir(), config: filepath.Join(t.TempDir(), "colab-cli", "sessions.json")}
}

func (f *fakeWorld) command(env []string, args ...string) *exec.Cmd {
	exe, err := os.Executable()
	if err != nil {
		f.t.Fatal(err)
	}
	cmd := exec.Command(exe, append([]string{"--config", f.config}, args...)...)
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "FAKECOLAB_") {
			cmd.Env = append(cmd.Env, kv)
		}
	}
	cmd.Env = append(cmd.Env, "FAKECOLAB_TEST_AS_CLI=1", "FAKECOLAB_HOME="+f.home, "FAKECOLAB_DRIVE_CONSENT=never")
	cmd.Env = append(cmd.Env, env...)
	return cmd
}

type result struct {
	stdout, stderr string
	code           int
}

func (f *fakeWorld) runEnv(env []string, stdin string, args ...string) result {
	f.t.Helper()
	cmd := f.command(env, args...)
	cmd.Stdin = strings.NewReader(stdin)
	var out, errb bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &errb
	err := cmd.Run()
	var ee *exec.ExitError
	if err != nil && !errors.As(err, &ee) {
		f.t.Fatalf("run %v: %v", args, err)
	}
	return result{out.String(), errb.String(), cmd.ProcessState.ExitCode()}
}

func (f *fakeWorld) run(stdin string, args ...string) result {
	f.t.Helper()
	return f.runEnv(nil, stdin, args...)
}

func (f *fakeWorld) mustRun(stdin string, args ...string) string {
	f.t.Helper()
	r := f.run(stdin, args...)
	if r.code != 0 {
		f.t.Fatalf("%v: exit %d\nstdout: %s\nstderr: %s", args, r.code, r.stdout, r.stderr)
	}
	return r.stdout
}

func (f *fakeWorld) login() {
	if err := os.WriteFile(filepath.Join(f.home, "token"), []byte("tok\n"), 0o600); err != nil {
		f.t.Fatal(err)
	}
}

func requireTools(t *testing.T, tools ...string) {
	t.Helper()
	for _, tool := range tools {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s not available", tool)
		}
	}
}

func TestAuthPrompt(t *testing.T) {
	f := newFakeWorld(t)

	if r := f.run("", "version"); r.code != 0 || r.stdout != "0.8.0\n" || r.stderr != "" {
		t.Fatalf("version without auth = %+v", r)
	}

	r := f.runEnv([]string{"FAKECOLAB_BALANCE=42.5"}, "4/abc\n", "usage")
	if r.code != 0 {
		t.Fatalf("usage after entering a code: %+v", r)
	}
	wantErr := "\nTo authorize colab-cli, visit this URL in any browser:\n\n" +
		"  https://accounts.google.com/o/oauth2/auth?client_id=fake&state=fake\n\n" +
		"After approving, Google will display an authorization code.\n"
	if r.stderr != wantErr {
		t.Errorf("auth stderr = %q, want %q", r.stderr, wantErr)
	}
	wantOut := "Enter the authorization code: Current balance: 42.50 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
	if r.stdout != wantOut {
		t.Errorf("stdout = %q, want %q", r.stdout, wantOut)
	}

	// Signed in now: no prompt.
	if r := f.run("", "usage"); r.code != 0 || strings.Contains(r.stdout, "Enter the authorization code") {
		t.Fatalf("usage while signed in = %+v", r)
	}

	if out := f.mustRun("", "logout"); out != "[colab] Logged out.\n" {
		t.Errorf("logout = %q", out)
	}
	r = f.run("", "sessions")
	if r.code != 1 || !strings.HasPrefix(r.stdout, "Enter the authorization code: ") || strings.Contains(r.stdout, "[colab] No active") {
		t.Fatalf("sessions with empty code = %+v", r)
	}
	if _, err := os.Stat(filepath.Join(f.home, "token")); !os.IsNotExist(err) {
		t.Fatalf("token stored after an empty code: %v", err)
	}
}

func TestSessionsUsageAndBilling(t *testing.T) {
	f := newFakeWorld(t)
	f.login()

	if out := f.mustRun("", "sessions"); out != "[colab] No active sessions found on server.\n" {
		t.Fatalf("empty sessions = %q", out)
	}
	if out := f.mustRun("", "new", "-s", "t4", "--gpu", "T4"); out != "[colab] Creating session 't4'...\n[colab] Session READY.\n" {
		t.Fatalf("new = %q", out)
	}
	f.mustRun("", "new", "-s", "big", "--gpu", "a100", "--high-mem")

	r := f.runEnv([]string{"FAKECOLAB_FAIL_NEW=412"}, "", "new", "-s", "refused", "--gpu", "L4")
	if r.code != 1 || r.stderr != "[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a temporary usage or capacity limit for the requested runtime. Run `colab stop` to free up a session, wait and retry, or try a different accelerator.\n" {
		t.Fatalf("412 = %+v", r)
	}
	r = f.runEnv([]string{"FAKECOLAB_FAIL_NEW=400"}, "", "new", "--gpu", "H100")
	if r.code != 1 || r.stderr != "[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement for this accelerator on your account.\n" {
		t.Fatalf("400 = %+v", r)
	}

	sessions := regexp.MustCompile(`^\[t4\] gpu-t4-s-[a-z0-9]{13} \| Hardware: T4 \| Shape: Standard \| Variant: GPU\n` +
		`\[big\] gpu-a100-hm-s-[a-z0-9]{13} \| Hardware: A100 \| Shape: High-RAM \| Variant: GPU\n$`)
	if out := f.mustRun("", "sessions"); !sessions.MatchString(out) {
		t.Fatalf("sessions = %q", out)
	}
	status := regexp.MustCompile(`^\[big\] gpu-a100-hm-s-[a-z0-9]{13} \| Hardware: A100 \| Shape: High-RAM \| Variant: GPU \| Status: IDLE\n$`)
	if out := f.mustRun("", "status", "-s", "big"); !status.MatchString(out) {
		t.Fatalf("status = %q", out)
	}

	// Pretend the last charge was an hour ago: both runtimes bill for it.
	b, err := json.Marshal(billing{Balance: 50, ChargedAt: time.Now().Add(-time.Hour)})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(f.home, "billing.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	want := "Current balance: 41.29 compute units\nUsage rate: 8.71/hr\nActive assignments: 2\n"
	if out := f.mustRun("", "usage"); out != want {
		t.Fatalf("usage = %q, want %q", out, want)
	}
	// The charge persisted; stopping a runtime lowers the rate.
	f.mustRun("", "stop", "-s", "big")
	want = "Current balance: 41.29 compute units\nUsage rate: 1.19/hr\nActive assignments: 1\n"
	if out := f.mustRun("", "usage"); out != want {
		t.Fatalf("usage after stop = %q, want %q", out, want)
	}

	// Stopping an unknown session is not an error in 0.8.0.
	r = f.run("", "stop", "-s", "big")
	if r.code != 0 || r.stdout != "[colab] Session 'big' not found.\n" {
		t.Fatalf("stop unknown = %+v", r)
	}
	// The local sessions file tracks the assignment.
	data, err := os.ReadFile(f.config)
	if err != nil {
		t.Fatal(err)
	}
	var local map[string]clientSession
	if err := json.Unmarshal(data, &local); err != nil {
		t.Fatal(err)
	}
	if len(local) != 1 || local["t4"].Accelerator != "T4" || local["t4"].Variant != "GPU" {
		t.Fatalf("sessions file = %s", data)
	}
}

func TestExec(t *testing.T) {
	requireTools(t, "python3")
	f := newFakeWorld(t)
	f.login()
	f.mustRun("", "new", "-s", "vm")
	content := filepath.Join(f.home, "vms", "vm", "content")

	code := "import os\nprint(os.getcwd(), os.environ['COLLAB_ROOT'], os.environ['FOO'])\nraise ValueError('boom')\n"
	r := f.run(code, "exec", "-s", "vm", "--env", "FOO=bar")
	if r.code != 0 {
		t.Fatalf("exec of failing code must exit 0 (0.8.0): %+v", r)
	}
	// The working directory comes back resolved; macOS temp dirs sit behind a symlink.
	cwd, err := filepath.EvalSymlinks(content)
	if err != nil {
		t.Fatal(err)
	}
	if want := cwd + " " + content + " bar\n"; r.stdout != want {
		t.Errorf("stdout = %q, want %q", r.stdout, want)
	}
	if !strings.Contains(r.stderr, "ValueError: boom") {
		t.Errorf("stderr = %q", r.stderr)
	}

	r = f.run("print(1)", "exec", "-s", "vm", "--env", "1X=y")
	if r.code != 2 || r.stderr != "[colab] Invalid --env key '1X'. Expected a valid environment variable name.\n" {
		t.Errorf("bad --env = %+v", r)
	}
	r = f.run("import time; time.sleep(30)", "exec", "-s", "vm", "--timeout", "0.5")
	if r.code != 1 || !strings.Contains(r.stderr, "TimeoutError") {
		t.Errorf("idle timeout = %+v", r)
	}
	r = f.run("print(1)", "exec", "-s", "nope")
	if r.code != 1 || r.stdout != "[colab] Session 'nope' not found.\n" {
		t.Errorf("exec unknown session = %+v", r)
	}
}

func TestDrivemountConsent(t *testing.T) {
	f := newFakeWorld(t)
	f.login()
	f.mustRun("", "new", "-s", "vm")

	mount := func(stdin string) result {
		cmd := f.command([]string{"FAKECOLAB_DRIVE_CONSENT="}, "drivemount", "-s", "vm")
		cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true} // no controlling tty: read stdin
		cmd.Stdin = strings.NewReader(stdin)
		var out, errb bytes.Buffer
		cmd.Stdout, cmd.Stderr = &out, &errb
		cmd.Run()
		return result{out.String(), errb.String(), cmd.ProcessState.ExitCode()}
	}

	if r := mount(""); r.code != 1 {
		t.Fatalf("consent prompt without an answer = %+v", r)
	}
	r := mount("\n")
	want := "\n[colab] REQUIRED: Google Drive Authorization needed.\nPlease visit:\n\n" +
		"https://accounts.google.com/o/oauth2/drive-consent?fake=1\n" +
		"Press Enter after you have granted access... " +
		"[colab] Authorizing VM...\n[colab] Credentials propagated. Resuming mount...\n" +
		"Mounted at /content/drive\n"
	if r.code != 0 || r.stdout != want {
		t.Fatalf("drivemount = %+v\nwant stdout %q", r, want)
	}
	if r := mount(""); r.code != 0 || r.stdout != "Mounted at /content/drive\n" {
		t.Fatalf("second drivemount must not ask again: %+v", r)
	}

	// Drive is shared and outlives the session.
	link := filepath.Join(f.home, "vms", "vm", "content", "drive", "MyDrive")
	if err := os.WriteFile(filepath.Join(link, "kept.txt"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	f.mustRun("", "stop", "-s", "vm")
	if _, err := os.Stat(filepath.Join(f.home, "drive", "kept.txt")); err != nil {
		t.Fatalf("drive content lost with the session: %v", err)
	}
}

// pipeConn is the client side of `colab ssh --proxy-mode`.
type pipeConn struct {
	io.Reader
	io.WriteCloser
}

func (pipeConn) LocalAddr() net.Addr              { return stdioAddr{} }
func (pipeConn) RemoteAddr() net.Addr             { return stdioAddr{} }
func (pipeConn) SetDeadline(time.Time) error      { return nil }
func (pipeConn) SetReadDeadline(time.Time) error  { return nil }
func (pipeConn) SetWriteDeadline(time.Time) error { return nil }

type proxy struct {
	cmd    *exec.Cmd
	conn   net.Conn
	stderr *bytes.Buffer
}

func (f *fakeWorld) startProxy(session, identity string) *proxy {
	f.t.Helper()
	cmd := f.command(nil, "ssh", "--proxy-mode", "-s", session, "--identity", identity)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		f.t.Fatal(err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		f.t.Fatal(err)
	}
	p := &proxy{cmd: cmd, conn: pipeConn{stdout, stdin}, stderr: &bytes.Buffer{}}
	cmd.Stderr = p.stderr
	if err := cmd.Start(); err != nil {
		f.t.Fatal(err)
	}
	f.t.Cleanup(func() {
		stdin.Close()
		cmd.Process.Kill()
		cmd.Wait()
	})
	return p
}

func (p *proxy) dial(signer ssh.Signer) (*ssh.Client, error) {
	c, chans, reqs, err := ssh.NewClientConn(p.conn, "vm", &ssh.ClientConfig{
		User:            "root",
		Auth:            []ssh.AuthMethod{ssh.PublicKeys(signer)},
		HostKeyCallback: ssh.InsecureIgnoreHostKey(),
	})
	if err != nil {
		return nil, err
	}
	return ssh.NewClient(c, chans, reqs), nil
}

func writeKey(t *testing.T, dir string) (ssh.Signer, string) {
	t.Helper()
	_, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	signer, err := ssh.NewSignerFromKey(priv)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, fmt.Sprintf("id_%d.pub", time.Now().UnixNano()))
	if err := os.WriteFile(path, ssh.MarshalAuthorizedKey(signer.PublicKey()), 0o644); err != nil {
		t.Fatal(err)
	}
	return signer, path
}

func TestSSHProxyAndStop(t *testing.T) {
	requireTools(t, "bash", "setsid", "nohup", "sleep")
	f := newFakeWorld(t)
	f.login()
	f.mustRun("", "new", "-s", "vm", "--gpu", "L4")
	keys := t.TempDir()
	signer, pub := writeKey(t, keys)

	// RSA keys are refused before any SSH traffic.
	rsaKey, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatal(err)
	}
	rsaPub, err := ssh.NewPublicKey(&rsaKey.PublicKey)
	if err != nil {
		t.Fatal(err)
	}
	rsaPath := filepath.Join(keys, "id_rsa.pub")
	os.WriteFile(rsaPath, ssh.MarshalAuthorizedKey(rsaPub), 0o644)
	r := f.run("", "ssh", "--proxy-mode", "-s", "vm", "-i", rsaPath)
	if r.code != 1 || r.stdout != "" || !strings.Contains(r.stderr, keyTypesMessage) {
		t.Fatalf("RSA identity = %+v", r)
	}
	if r := f.run("", "ssh", "--proxy-mode", "-s", "gone", "-i", pub); r.code != 1 || r.stdout != "" {
		t.Fatalf("missing session = %+v", r)
	}

	// Only the registered key gets in.
	other, _ := writeKey(t, keys)
	if c, err := f.startProxy("vm", pub).dial(other); err == nil {
		c.Close()
		t.Fatal("proxy accepted an unregistered key")
	}

	p := f.startProxy("vm", pub)
	client, err := p.dial(signer)
	if err != nil {
		t.Fatalf("ssh: %v (proxy stderr: %s)", err, p.stderr)
	}
	defer client.Close()

	if ok, _, err := client.SendRequest("keepalive@openssh.com", true, nil); err != nil || !ok {
		t.Fatalf("keepalive = %v, %v", ok, err)
	}

	remote := func(cmd string) (string, error) {
		s, err := client.NewSession()
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		out, err := s.Output(cmd)
		return string(out), err
	}
	content := filepath.Join(f.home, "vms", "vm", "content")
	if out, err := remote("echo $COLLAB_ROOT; pwd"); err != nil || out != content+"\n"+content+"\n" {
		t.Fatalf("echo $COLLAB_ROOT = %q, %v", out, err)
	}
	var exitErr *ssh.ExitError
	if _, err := remote("exit 3"); !errors.As(err, &exitErr) || exitErr.ExitStatus() != 3 {
		t.Fatalf("exit 3 = %v", err)
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "hello from the vm")
	}))
	defer srv.Close()
	hc := &http.Client{Transport: &http.Transport{
		DialContext: func(_ context.Context, network, addr string) (net.Conn, error) {
			return client.Dial(network, addr)
		},
	}}
	resp, err := hc.Get(srv.URL)
	if err != nil {
		t.Fatalf("GET through direct-tcpip: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if string(body) != "hello from the vm" {
		t.Fatalf("body = %q", body)
	}

	out, err := remote("setsid nohup sleep 300 & echo $!")
	if err != nil {
		t.Fatalf("background start: %v", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(out))
	if err != nil || !processAlive(pid) {
		t.Fatalf("background pid %q not running (%v)", out, err)
	}
	t.Cleanup(func() { syscall.Kill(pid, syscall.SIGKILL) })

	if out := f.mustRun("", "stop", "-s", "vm"); out != "[colab] Stopping session 'vm'...\n[colab] Session terminated.\n" {
		t.Fatalf("stop = %q", out)
	}
	for deadline := time.Now().Add(5 * time.Second); processAlive(pid); time.Sleep(50 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("pid %d survived colab stop", pid)
		}
	}
	if _, err := os.Stat(filepath.Join(f.home, "vms", "vm")); !os.IsNotExist(err) {
		t.Fatalf("VM dir left behind: %v", err)
	}

	// The proxy notices the VM is gone and drops the connection.
	done := make(chan error, 1)
	go func() { done <- p.cmd.Wait() }()
	select {
	case err := <-done:
		if !errors.As(err, new(*exec.ExitError)) {
			t.Fatalf("proxy exit after stop = %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("proxy kept running after its session was stopped")
	}
}
