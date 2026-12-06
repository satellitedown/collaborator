//go:build linux || darwin

package tray

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

// spawn starts a GUI helper in its own session so that it outlives the tray
// and never shares its terminal; the child is reaped in the background.
func spawn(argv []string) error {
	path, err := exec.LookPath(argv[0])
	if err != nil {
		return err
	}
	devnull, err := os.Open(os.DevNull)
	if err != nil {
		return err
	}
	defer devnull.Close()
	cmd := exec.Command(path, argv[1:]...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = devnull, devnull, devnull
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := cmd.Start(); err != nil {
		return err
	}
	go func() { _ = cmd.Wait() }() // reap; a detached helper's exit status is irrelevant
	return nil
}

// copyText puts s on the clipboard using the first available tool.
func copyText(s string) error {
	var tried []string
	for _, argv := range clipboardCommands() {
		if _, err := exec.LookPath(argv[0]); err != nil {
			tried = append(tried, argv[0])
			continue
		}
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		cmd := exec.CommandContext(ctx, argv[0], argv[1:]...)
		cmd.Stdin = strings.NewReader(s)
		out, err := cmd.CombinedOutput()
		cancel()
		if err != nil {
			return fmt.Errorf("%s: %v %s", argv[0], err, strings.TrimSpace(string(out)))
		}
		return nil
	}
	return fmt.Errorf("no clipboard tool found (install one of: %s)", strings.Join(tried, ", "))
}

// lockInstance takes an exclusive lock next to the daemon socket so that a
// second tray (e.g. autostart plus a manual start) exits instead of adding a
// duplicate icon. The lock is held until the process exits.
func lockInstance(socket string) error {
	dir := filepath.Dir(socket)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	path := filepath.Join(dir, "tray.lock")
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) {
			return errors.New("the Collaborator tray is already running")
		}
		return fmt.Errorf("lock %s: %w", path, err)
	}
	lockFile = f // keep the descriptor (and the lock) alive
	return nil
}

var lockFile *os.File
