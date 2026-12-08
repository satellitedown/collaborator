package colab

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"golang.org/x/crypto/ssh"
)

// EnsureKey loads the ed25519 key at path, generating it (and path.pub) when
// missing. Colab rejects RSA keys.
func EnsureKey(path string) (ssh.Signer, error) {
	if raw, err := os.ReadFile(path); err == nil {
		s, err := ssh.ParsePrivateKey(raw)
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", path, err)
		}
		if _, err := os.Stat(path + ".pub"); err != nil {
			if err := os.WriteFile(path+".pub", ssh.MarshalAuthorizedKey(s.PublicKey()), 0o644); err != nil {
				return nil, err
			}
		}
		return s, nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return nil, err
	}
	_, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return nil, err
	}
	block, err := ssh.MarshalPrivateKey(priv, "collaborator")
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(path, pem.EncodeToMemory(block), 0o600); err != nil {
		return nil, err
	}
	s, err := ssh.NewSignerFromKey(priv)
	if err != nil {
		return nil, err
	}
	if err := os.WriteFile(path+".pub", ssh.MarshalAuthorizedKey(s.PublicKey()), 0o644); err != nil {
		return nil, err
	}
	return s, nil
}

// Transport is a reconnecting SSH connection to one runtime, carried over
// `colab ssh --proxy-mode` (the CLI bridges stdio to its authenticated
// WebSocket). All forwards and commands share one SSH connection, which keeps
// within the runtime's concurrent SSH session limit.
type Transport struct {
	CLI     *CLI
	Session string
	KeyPath string // private key; KeyPath+".pub" is sent to Colab
	Signer  ssh.Signer
	Log     func(string)

	mu      sync.Mutex
	client  *ssh.Client
	proc    *exec.Cmd
	stderr  *tailBuffer
	closed  bool
	connect chan struct{} // non-nil while a connect is in flight
}

// Client returns a live SSH client, connecting if needed.
func (t *Transport) Client(ctx context.Context) (*ssh.Client, error) {
	for {
		t.mu.Lock()
		if t.closed {
			t.mu.Unlock()
			return nil, errors.New("transport closed")
		}
		if t.client != nil {
			c := t.client
			t.mu.Unlock()
			return c, nil
		}
		if wait := t.connect; wait != nil {
			t.mu.Unlock()
			select {
			case <-wait:
				continue
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		done := make(chan struct{})
		t.connect = done
		t.mu.Unlock()

		c, err := t.dial(ctx)

		t.mu.Lock()
		t.connect = nil
		close(done)
		if err != nil {
			t.mu.Unlock()
			return nil, err
		}
		if t.closed {
			t.mu.Unlock()
			c.Close()
			return nil, errors.New("transport closed")
		}
		t.client = c
		t.mu.Unlock()
		go t.keepalive(c)
		go func() {
			_ = c.Wait()
			t.drop(c)
		}()
		return c, nil
	}
}

func (t *Transport) logf(format string, a ...any) {
	if t.Log != nil {
		t.Log(fmt.Sprintf(format, a...))
	}
}

func (t *Transport) dial(ctx context.Context) (*ssh.Client, error) {
	// --colab-internal-mode cmd: only resolve the session. The default proxy
	// mode silently allocates a fresh runtime when the name is unknown (e.g.
	// after Colab reclaimed ours), which would leak compute units.
	cmd := t.CLI.Command(context.Background(), "ssh", "--proxy-mode", "--colab-internal-mode", "cmd", "-s", t.Session, "--identity", t.KeyPath+".pub")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	tb := &tailBuffer{max: 8192}
	cmd.Stderr = tb
	t.logf("$ colab ssh --proxy-mode -s %s", t.Session)
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	conn := &pipeConn{r: stdout, w: stdin, cmd: cmd}
	type res struct {
		c   *ssh.Client
		err error
	}
	ch := make(chan res, 1)
	go func() {
		cfg := &ssh.ClientConfig{
			User: "root",
			Auth: []ssh.AuthMethod{ssh.PublicKeys(t.Signer)},
			// The runtime's host key changes every session; the channel is
			// already authenticated end to end by the Colab CLI's OAuth
			// session and TLS, so there is nothing stable to pin.
			HostKeyCallback: ssh.InsecureIgnoreHostKey(),
			Timeout:         2 * time.Minute,
		}
		c, chans, reqs, err := ssh.NewClientConn(conn, "colab-runtime:22", cfg)
		if err != nil {
			ch <- res{err: err}
			return
		}
		ch <- res{c: ssh.NewClient(c, chans, reqs)}
	}()
	select {
	case r := <-ch:
		if r.err != nil {
			conn.Close()
			_ = cmd.Wait()
			return nil, t.explainDial(r.err, tb.String())
		}
		t.mu.Lock()
		t.proc, t.stderr = cmd, tb
		t.mu.Unlock()
		go func() {
			_ = cmd.Wait()
			t.logf("ssh bridge for %s exited: %s", t.Session, lastLine(tb.String()))
		}()
		return r.c, nil
	case <-ctx.Done():
		conn.Close()
		_ = cmd.Wait()
		return nil, ctx.Err()
	case <-time.After(3 * time.Minute):
		conn.Close()
		_ = cmd.Wait()
		return nil, t.explainDial(errors.New("SSH handshake timed out"), tb.String())
	}
}

func (t *Transport) explainDial(err error, stderr string) error {
	s := strings.TrimSpace(stderr)
	switch {
	case strings.Contains(s, "To authorize colab-cli"):
		return ErrAuthRequired
	case strings.Contains(s, "' not found"):
		return ErrSessionGone
	case strings.Contains(s, "HTTP 403"):
		// The CLI's own 403 text mentions 404, so this must come first.
		return fmt.Errorf("Colab refused the SSH connection (403). This is not about your plan; the Colab CLI is usually out of date: %s", lastLine(s))
	case strings.Contains(s, "404"):
		return fmt.Errorf("this runtime does not expose SSH (Colab answered 404). SSH needs a paid plan with a positive compute-unit balance: %s", lastLine(s))
	case strings.Contains(s, "429"):
		return fmt.Errorf("the runtime's SSH session limit is reached: %s", lastLine(s))
	case s != "":
		return fmt.Errorf("SSH to runtime failed: %s (%v)", lastLine(s), err)
	}
	return fmt.Errorf("SSH to runtime failed: %w", err)
}

func lastLine(s string) string {
	lines := nonEmptyLines(s)
	if len(lines) == 0 {
		return ""
	}
	return lines[len(lines)-1]
}

func (t *Transport) keepalive(c *ssh.Client) {
	tick := time.NewTicker(20 * time.Second)
	defer tick.Stop()
	for range tick.C {
		errc := make(chan error, 1)
		go func() {
			_, _, err := c.SendRequest("keepalive@openssh.com", true, nil)
			errc <- err
		}()
		var err error
		select {
		case err = <-errc:
		case <-time.After(30 * time.Second):
			err = errors.New("keepalive timed out")
		}
		if err != nil {
			t.logf("SSH connection to %s lost: %v", t.Session, err)
			t.drop(c)
			return
		}
		t.mu.Lock()
		current := t.client == c
		t.mu.Unlock()
		if !current {
			return
		}
	}
}

// drop discards c (if current) so the next use reconnects.
func (t *Transport) drop(c *ssh.Client) {
	t.mu.Lock()
	if t.client == c {
		t.client = nil
		if t.proc != nil {
			_ = killGroup(t.proc)
			t.proc = nil
		}
	}
	t.mu.Unlock()
	c.Close()
}

// Dial opens a TCP connection to addr on the runtime (e.g. 127.0.0.1:8080).
func (t *Transport) Dial(ctx context.Context, addr string) (net.Conn, error) {
	for attempt := 0; ; attempt++ {
		c, err := t.Client(ctx)
		if err != nil {
			return nil, err
		}
		conn, err := c.DialContext(ctx, "tcp", addr)
		if err == nil {
			return conn, nil
		}
		var oe *ssh.OpenChannelError
		if errors.As(err, &oe) || attempt > 0 || ctx.Err() != nil {
			return nil, err
		}
		// The connection itself is broken: reconnect once.
		t.drop(c)
	}
}

// RunResult is a finished remote command.
type RunResult struct {
	Stdout, Stderr string
	Code           int
}

// Run executes cmd through the runtime's shell, feeding stdin if non-nil.
func (t *Transport) Run(ctx context.Context, cmd string, stdin io.Reader) (RunResult, error) {
	for attempt := 0; ; attempt++ {
		c, err := t.Client(ctx)
		if err != nil {
			return RunResult{}, err
		}
		sess, err := c.NewSession()
		if err != nil {
			if attempt == 0 && ctx.Err() == nil {
				t.drop(c)
				continue
			}
			return RunResult{}, err
		}
		var so, se bytes.Buffer
		sess.Stdout, sess.Stderr = &so, &se
		if stdin != nil {
			sess.Stdin = stdin
		}
		done := make(chan error, 1)
		go func() { done <- sess.Run(cmd) }()
		select {
		case err = <-done:
		case <-ctx.Done():
			_ = sess.Signal(ssh.SIGTERM)
			sess.Close()
			return RunResult{}, ctx.Err()
		}
		sess.Close()
		r := RunResult{Stdout: so.String(), Stderr: se.String()}
		var ee *ssh.ExitError
		switch {
		case err == nil:
		case errors.As(err, &ee):
			r.Code = ee.ExitStatus()
		default:
			return r, err
		}
		return r, nil
	}
}

// Close tears the connection down for good.
func (t *Transport) Close() {
	t.mu.Lock()
	t.closed = true
	c, p := t.client, t.proc
	t.client, t.proc = nil, nil
	t.mu.Unlock()
	if c != nil {
		c.Close()
	}
	if p != nil {
		_ = killGroup(p)
	}
}

// pipeConn adapts the proxy process's stdio to net.Conn.
type pipeConn struct {
	r    io.ReadCloser
	w    io.WriteCloser
	cmd  *exec.Cmd
	once sync.Once
}

func (p *pipeConn) Read(b []byte) (int, error)  { return p.r.Read(b) }
func (p *pipeConn) Write(b []byte) (int, error) { return p.w.Write(b) }
func (p *pipeConn) Close() error {
	p.once.Do(func() {
		p.w.Close()
		p.r.Close()
		_ = killGroup(p.cmd)
	})
	return nil
}
func (p *pipeConn) LocalAddr() net.Addr              { return pipeAddr{} }
func (p *pipeConn) RemoteAddr() net.Addr             { return pipeAddr{} }
func (p *pipeConn) SetDeadline(time.Time) error      { return nil }
func (p *pipeConn) SetReadDeadline(time.Time) error  { return nil }
func (p *pipeConn) SetWriteDeadline(time.Time) error { return nil }

type pipeAddr struct{}

func (pipeAddr) Network() string { return "colab" }
func (pipeAddr) String() string  { return "colab-runtime" }

// tailBuffer keeps the last max bytes written.
type tailBuffer struct {
	mu  sync.Mutex
	buf []byte
	max int
}

func (b *tailBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.buf = append(b.buf, p...)
	if len(b.buf) > b.max {
		b.buf = b.buf[len(b.buf)-b.max:]
	}
	return len(p), nil
}

func (b *tailBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return string(b.buf)
}
