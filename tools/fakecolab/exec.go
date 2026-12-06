package main

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

var envKey = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)

// cmdExec runs code on the VM the way `colab exec` runs a notebook cell:
// output streams through, and (as in 0.8.0) the exit status is 0 even when
// the code raises.
func (c *cli) cmdExec(args []string) int {
	o, _, err := parseOpts(args, []optSpec{
		{names: []string{"-s", "--session"}, value: true},
		{names: []string{"-f", "--file"}, value: true},
		{names: []string{"--output-image"}, value: true},
		{names: []string{"--timeout"}, value: true},
		{names: []string{"--env"}, value: true},
	}, false)
	if err != nil {
		return c.usageError("exec", err.Error())
	}
	if len(o.pos) > 0 {
		return c.usageError("exec", fmt.Sprintf("Got unexpected extra argument (%s)", o.pos[0]))
	}
	var extraEnv []string
	for _, item := range o.vals["--env"] {
		key, _, ok := strings.Cut(item, "=")
		if !ok {
			fmt.Fprintf(c.err, "[colab] Invalid --env value '%s'. Expected KEY=VALUE.\n", item)
			return 2
		}
		if !envKey.MatchString(key) {
			fmt.Fprintf(c.err, "[colab] Invalid --env key '%s'. Expected a valid environment variable name.\n", key)
			return 2
		}
		extraEnv = append(extraEnv, item)
	}
	timeout := 30.0
	if v := o.get("--timeout"); v != "" {
		if timeout, err = strconv.ParseFloat(v, 64); err != nil || timeout < 0 {
			return c.usageError("exec", fmt.Sprintf("Invalid value for '--timeout': '%s' is not a valid float.", v))
		}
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

	file := o.get("-f")
	var pyArgs []string
	source := "stdin"
	if file != "" {
		if strings.HasSuffix(file, ".ipynb") {
			fmt.Fprintln(c.err, "[colab] fakecolab does not emulate notebook (.ipynb) execution.")
			return 2
		}
		abs, err := filepath.Abs(file)
		if err != nil {
			return c.fail(err)
		}
		code, err := os.ReadFile(abs)
		if err != nil {
			fmt.Fprintf(c.err, "FileNotFoundError: [Errno 2] No such file or directory: '%s'\n", file)
			return 1
		}
		if strings.TrimSpace(string(code)) == "" {
			return 0
		}
		pyArgs, source = []string{abs}, file
	} else {
		if fi, err := os.Stdin.Stat(); err == nil && fi.Mode()&os.ModeCharDevice != 0 {
			fmt.Fprintln(c.out, "[colab] Error: No input provided. Pipe code or provide a file.")
			return 1
		}
		code, err := io.ReadAll(c.in)
		if err != nil {
			return c.fail(err)
		}
		if strings.TrimSpace(string(code)) == "" {
			return 0
		}
		pyArgs = []string{"-c", string(code)}
	}

	running := "exec(" + source + ")"
	started := time.Now().Format("2006-01-02 15:04:05")
	if err := c.w.updateClient(name, func(s *clientSession) {
		if s.KernelID == nil {
			id := randUUID()
			s.KernelID = &id
		}
		if s.SessionID == nil {
			id := randUUID()
			s.SessionID = &id
		}
		s.LastExecution = []*string{&source, nil, &started}
		s.Running = &running
	}); err != nil {
		return c.fail(err)
	}
	defer c.w.updateClient(name, func(s *clientSession) { s.Running = nil })

	var last atomic.Int64
	last.Store(time.Now().UnixNano())
	cmd := exec.Command("python3", pyArgs...)
	cmd.Dir = c.w.content(name)
	cmd.Env = vmEnv(c.w, name, extraEnv)
	cmd.Stdout = activityWriter{w: c.out, last: &last}
	cmd.Stderr = activityWriter{w: c.err, last: &last}
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.WaitDelay = time.Second
	if err := cmd.Start(); err != nil {
		return c.fail(fmt.Errorf("start python3: %w", err))
	}
	pgid := cmd.Process.Pid

	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGINT, syscall.SIGTERM, syscall.SIGHUP)
	defer signal.Stop(sigs)
	done := make(chan struct{})
	var timedOut atomic.Bool
	go func() {
		tick := time.NewTicker(100 * time.Millisecond)
		defer tick.Stop()
		for {
			select {
			case <-done:
				return
			case s := <-sigs:
				syscall.Kill(-pgid, s.(syscall.Signal))
			case <-tick.C:
				idle := time.Since(time.Unix(0, last.Load()))
				if timeout > 0 && idle > time.Duration(timeout*float64(time.Second)) {
					timedOut.Store(true)
					syscall.Kill(-pgid, syscall.SIGKILL)
					return
				}
			}
		}
	}()
	cmd.Wait()
	close(done)
	if timedOut.Load() {
		fmt.Fprintf(c.err, "TimeoutError: Execution produced no output for %ss.\n", strconv.FormatFloat(timeout, 'f', -1, 64))
		return 1
	}
	return 0
}

// activityWriter records the time of the last output for the idle timeout.
type activityWriter struct {
	w    io.Writer
	last *atomic.Int64
}

func (a activityWriter) Write(p []byte) (int, error) {
	a.last.Store(time.Now().UnixNano())
	return a.w.Write(p)
}

// killVM terminates every process running on a VM (identified by its
// COLLAB_ROOT) and their process groups: SIGTERM, then SIGKILL after 3 s.
func killVM(content string) {
	self := syscall.Getpgrp()
	signalAll := func(pids []int, sig syscall.Signal) {
		groups := map[int]bool{}
		for _, pid := range pids {
			if pgid, err := syscall.Getpgid(pid); err == nil && pgid > 1 && pgid != self && !groups[pgid] {
				groups[pgid] = true
				syscall.Kill(-pgid, sig)
			}
			syscall.Kill(pid, sig)
		}
	}
	survivors := func(pids []int) []int {
		seen := map[int]bool{}
		var out []int
		for _, pid := range append(pids, vmProcesses(content)...) {
			if !seen[pid] && processAlive(pid) {
				seen[pid] = true
				out = append(out, pid)
			}
		}
		return out
	}

	pids := vmProcesses(content)
	if len(pids) == 0 {
		return
	}
	signalAll(pids, syscall.SIGTERM)
	for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); time.Sleep(100 * time.Millisecond) {
		if pids = survivors(pids); len(pids) == 0 {
			return
		}
	}
	signalAll(survivors(pids), syscall.SIGKILL)
	for deadline := time.Now().Add(time.Second); time.Now().Before(deadline); time.Sleep(50 * time.Millisecond) {
		if len(survivors(nil)) == 0 {
			return
		}
	}
}
