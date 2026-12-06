package main

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"golang.org/x/crypto/ssh"
)

const keyTypesMessage = "Accepted key types: ssh-ed25519, ecdsa-sha2-nistp{256,384,521}. RSA keys (ssh-rsa) are NOT accepted."

// cmdSSH emulates `colab ssh --proxy-mode`: stdin/stdout carry an SSH
// connection to the VM, terminated by an in-process SSH server.
func (c *cli) cmdSSH(args []string) int {
	o, _, err := parseOpts(args, []optSpec{
		{names: []string{"-s", "--session"}, value: true},
		{names: []string{"-i", "--identity"}, value: true},
		{names: []string{"--proxy-mode"}},
		{names: []string{"--colab-internal-mode"}, value: true}, // the fake never auto-creates
	}, false)
	if err != nil {
		return c.usageError("ssh", err.Error())
	}
	if len(o.pos) > 0 {
		return c.usageError("ssh", fmt.Sprintf("Got unexpected extra argument (%s)", o.pos[0]))
	}
	if !o.has("--proxy-mode") {
		fmt.Fprintln(c.err, "[colab] fakecolab only emulates `colab ssh --proxy-mode`.")
		return 2
	}
	identity := o.get("-i")
	if identity == "" {
		return c.usageError("ssh", "Option '--identity' is required with --proxy-mode.")
	}
	// stdout is the SSH transport from here on.
	c.out = c.err
	if !c.ensureAuth() {
		return 1
	}
	key, err := loadPublicKey(identity)
	if err != nil {
		fmt.Fprintf(c.err, "[colab] %v\n", err)
		return 1
	}
	if !acceptedKeyType(key.Type()) {
		fmt.Fprintln(c.err, keyTypesMessage)
		return 1
	}
	name, rc := c.resolveSession(o.get("-s"))
	if rc >= 0 {
		return rc
	}
	if _, rc := c.getSession(name); rc >= 0 {
		return rc
	}
	return serveSSH(c, name, key)
}

func acceptedKeyType(t string) bool {
	switch t {
	case ssh.KeyAlgoED25519, ssh.KeyAlgoECDSA256, ssh.KeyAlgoECDSA384, ssh.KeyAlgoECDSA521:
		return true
	}
	return false
}

// loadPublicKey reads an OpenSSH public key; given a private key path it
// falls back to PATH.pub.
func loadPublicKey(path string) (ssh.PublicKey, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("cannot read identity: %w", err)
	}
	key, _, _, _, err := ssh.ParseAuthorizedKey(data)
	if err != nil && !strings.HasSuffix(path, ".pub") {
		if pub, rerr := os.ReadFile(path + ".pub"); rerr == nil {
			key, _, _, _, err = ssh.ParseAuthorizedKey(pub)
		}
	}
	if err != nil {
		return nil, fmt.Errorf("%s is not an OpenSSH public key: %v", path, err)
	}
	return key, nil
}

// stdioConn adapts the process's stdin/stdout to net.Conn.
type stdioConn struct {
	r io.Reader
	w io.WriteCloser
}

type stdioAddr struct{}

func (stdioAddr) Network() string { return "stdio" }
func (stdioAddr) String() string  { return "stdio" }

func (c stdioConn) Read(p []byte) (int, error)     { return c.r.Read(p) }
func (c stdioConn) Write(p []byte) (int, error)    { return c.w.Write(p) }
func (c stdioConn) Close() error                   { return c.w.Close() }
func (stdioConn) LocalAddr() net.Addr              { return stdioAddr{} }
func (stdioConn) RemoteAddr() net.Addr             { return stdioAddr{} }
func (stdioConn) SetDeadline(time.Time) error      { return nil }
func (stdioConn) SetReadDeadline(time.Time) error  { return nil }
func (stdioConn) SetWriteDeadline(time.Time) error { return nil }

func serveSSH(c *cli, name string, authorized ssh.PublicKey) int {
	_, hostKey, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return c.fail(err)
	}
	signer, err := ssh.NewSignerFromKey(hostKey)
	if err != nil {
		return c.fail(err)
	}
	want := authorized.Marshal()
	cfg := &ssh.ServerConfig{
		ServerVersion: "SSH-2.0-OpenSSH_9.6p1 fakecolab",
		PublicKeyCallback: func(meta ssh.ConnMetadata, key ssh.PublicKey) (*ssh.Permissions, error) {
			if meta.User() != "root" {
				return nil, fmt.Errorf("user %q not allowed", meta.User())
			}
			if !bytes.Equal(key.Marshal(), want) {
				return nil, errors.New("public key not authorized")
			}
			return &ssh.Permissions{}, nil
		},
	}
	cfg.AddHostKey(signer)

	conn, chans, reqs, err := ssh.NewServerConn(stdioConn{r: c.in, w: os.Stdout}, cfg)
	if err != nil {
		if errors.Is(err, io.EOF) {
			return 0
		}
		fmt.Fprintf(c.err, "[colab] SSH handshake failed: %v\n", err)
		return 1
	}

	go func() {
		for req := range reqs {
			req.Reply(req.Type == "keepalive@openssh.com", nil)
		}
	}()

	// The VM going away (colab stop) drops the connection.
	gone := make(chan struct{})
	go func() {
		for range time.Tick(time.Second) {
			if _, err := os.Stat(c.w.record(name)); errors.Is(err, fs.ErrNotExist) {
				close(gone)
				conn.Close()
				return
			}
		}
	}()

	s := &sshServer{w: c.w, name: name}
	go func() {
		for nc := range chans {
			switch nc.ChannelType() {
			case "session":
				go s.session(nc)
			case "direct-tcpip":
				go s.directTCPIP(nc)
			default:
				nc.Reject(ssh.UnknownChannelType, "unknown channel type: "+nc.ChannelType())
			}
		}
	}()
	conn.Wait()
	select {
	case <-gone:
		fmt.Fprintf(c.err, "[colab] Session '%s' was terminated.\n", name)
		return 1
	default:
		return 0
	}
}

type sshServer struct {
	w    *world
	name string
}

// session serves a "session" channel: env and pty-req are accepted, exec
// and shell run bash on the VM.
func (s *sshServer) session(nc ssh.NewChannel) {
	ch, reqs, err := nc.Accept()
	if err != nil {
		return
	}
	var env []string
	var proc *os.Process
	for req := range reqs {
		switch req.Type {
		case "env":
			var p struct{ Name, Value string }
			if ssh.Unmarshal(req.Payload, &p) != nil {
				req.Reply(false, nil)
				continue
			}
			env = append(env, p.Name+"="+p.Value)
			req.Reply(true, nil)
		case "pty-req", "window-change":
			req.Reply(true, nil)
		case "exec", "shell":
			var p struct{ Command string }
			if req.Type == "exec" && ssh.Unmarshal(req.Payload, &p) != nil || proc != nil {
				req.Reply(false, nil)
				continue
			}
			proc, err = s.start(ch, p.Command, env)
			if err != nil {
				fmt.Fprintf(ch.Stderr(), "fakecolab: %v\r\n", err)
				req.Reply(false, nil)
				ch.Close()
				continue
			}
			req.Reply(true, nil)
		case "signal":
			var p struct{ Signal string }
			if proc != nil && ssh.Unmarshal(req.Payload, &p) == nil {
				if sig, ok := signalsByName[p.Signal]; ok {
					syscall.Kill(-proc.Pid, sig)
				}
			}
			req.Reply(false, nil)
		default:
			req.Reply(false, nil)
		}
	}
}

// start runs command (an interactive bash when empty) in /content and
// reports its exit through the channel when it finishes.
func (s *sshServer) start(ch ssh.Channel, command string, env []string) (*os.Process, error) {
	args := []string{"-c", command}
	if command == "" {
		args = nil
	}
	cmd := exec.Command("bash", args...)
	cmd.Dir = s.w.content(s.name)
	cmd.Env = vmEnv(s.w, s.name, env)
	cmd.Stdout = ch
	cmd.Stderr = ch.Stderr()
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	// Background jobs that keep stdout open must not hold the channel forever.
	cmd.WaitDelay = time.Second
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	go func() {
		io.Copy(stdin, ch)
		stdin.Close()
	}()
	go func() {
		cmd.Wait()
		ws, _ := cmd.ProcessState.Sys().(syscall.WaitStatus)
		if ws.Signaled() {
			sig := ws.Signal()
			if name, ok := signalNames[sig]; ok {
				ch.SendRequest("exit-signal", false, ssh.Marshal(struct {
					Signal     string
					CoreDumped bool
					Message    string
					Lang       string
				}{name, ws.CoreDump(), "", ""}))
			} else {
				ch.SendRequest("exit-status", false, ssh.Marshal(struct{ Status uint32 }{uint32(128 + int(sig))}))
			}
		} else {
			ch.SendRequest("exit-status", false, ssh.Marshal(struct{ Status uint32 }{uint32(ws.ExitStatus())}))
		}
		ch.Close()
	}()
	return cmd.Process, nil
}

// directTCPIP forwards a channel to host:port as seen from the VM.
func (s *sshServer) directTCPIP(nc ssh.NewChannel) {
	var p struct {
		Host     string
		Port     uint32
		OrigHost string
		OrigPort uint32
	}
	if err := ssh.Unmarshal(nc.ExtraData(), &p); err != nil {
		nc.Reject(ssh.Prohibited, "malformed direct-tcpip request")
		return
	}
	addr := net.JoinHostPort(p.Host, strconv.Itoa(int(p.Port)))
	conn, err := net.DialTimeout("tcp", addr, 10*time.Second)
	if err != nil {
		nc.Reject(ssh.ConnectionFailed, err.Error())
		return
	}
	ch, reqs, err := nc.Accept()
	if err != nil {
		conn.Close()
		return
	}
	go ssh.DiscardRequests(reqs)
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		io.Copy(conn, ch)
		if tc, ok := conn.(*net.TCPConn); ok {
			tc.CloseWrite()
		} else {
			conn.Close()
		}
	}()
	go func() {
		defer wg.Done()
		io.Copy(ch, conn)
		ch.CloseWrite()
	}()
	wg.Wait()
	ch.Close()
	conn.Close()
}

var signalNames = map[syscall.Signal]string{
	syscall.SIGABRT: "ABRT", syscall.SIGALRM: "ALRM", syscall.SIGFPE: "FPE",
	syscall.SIGHUP: "HUP", syscall.SIGILL: "ILL", syscall.SIGINT: "INT",
	syscall.SIGKILL: "KILL", syscall.SIGPIPE: "PIPE", syscall.SIGQUIT: "QUIT",
	syscall.SIGSEGV: "SEGV", syscall.SIGTERM: "TERM", syscall.SIGUSR1: "USR1",
	syscall.SIGUSR2: "USR2",
}

var signalsByName = func() map[string]syscall.Signal {
	m := make(map[string]syscall.Signal, len(signalNames))
	for sig, name := range signalNames {
		m[name] = sig
	}
	return m
}()
