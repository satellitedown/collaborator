package autostart

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fakeSystemd replaces run so that tests never reach the real user manager.
type fakeSystemd struct {
	available, graphical bool
	enabled              map[string]bool
	calls                []string
}

func (f *fakeSystemd) run(name string, args ...string) (string, error) {
	call := name + " " + strings.Join(args, " ")
	f.calls = append(f.calls, call)
	if name != "systemctl" || len(args) < 2 || args[0] != "--user" {
		return "", errors.New("unexpected command: " + call)
	}
	if !f.available {
		return "", errors.New("Failed to connect to bus")
	}
	switch args[1] {
	case "is-active":
		if f.graphical {
			return "", nil
		}
		return "", errors.New("inactive")
	case "enable":
		for _, u := range args[3:] {
			f.enabled[u] = true
		}
	case "disable":
		for _, u := range args[3:] {
			delete(f.enabled, u)
		}
	case "is-enabled":
		if f.enabled[args[2]] {
			return "enabled", nil
		}
		return "disabled", errors.New("exit status 1")
	}
	return "", nil
}

func setup(t *testing.T, available, graphical bool) (*fakeSystemd, linuxPaths, string) {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("XDG_CONFIG_HOME", filepath.Join(dir, "config"))
	exe := filepath.Join(dir, "bin dir", "collaborator")
	if err := os.MkdirAll(filepath.Dir(exe), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(exe, nil, 0o755); err != nil {
		t.Fatal(err)
	}
	f := &fakeSystemd{available: available, graphical: graphical, enabled: map[string]bool{}}
	old := run
	run = f.run
	t.Cleanup(func() { run = old })
	p, err := paths()
	if err != nil {
		t.Fatal(err)
	}
	return f, p, exe
}

func hasCall(f *fakeSystemd, call string) bool {
	for _, c := range f.calls {
		if c == call {
			return true
		}
	}
	return false
}

func TestEnableSystemd(t *testing.T) {
	f, p, exe := setup(t, true, true)
	if err := Enable(exe, true); err != nil {
		t.Fatal(err)
	}
	unit, err := os.ReadFile(p.daemonUnit)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(unit), "ExecStart="+systemdArg(exe)+" daemon\n") {
		t.Fatalf("daemon unit does not run %s:\n%s", exe, unit)
	}
	if !exists(p.trayUnit) || exists(p.trayDesktop) {
		t.Fatal("tray should be a systemd unit, not an XDG entry")
	}
	if !hasCall(f, "systemctl --user daemon-reload") || !hasCall(f, "systemctl --user enable --now "+daemonUnit+" "+trayUnit) {
		t.Fatalf("calls = %q", f.calls)
	}
	st, err := Get()
	if err != nil || !st.Daemon || !st.Tray || st.Method != MethodSystemd {
		t.Fatalf("Get = %+v, %v", st, err)
	}

	// Turning the tray off keeps the daemon and unregisters the tray.
	if err := Enable(exe, false); err != nil {
		t.Fatal(err)
	}
	if exists(p.trayUnit) || f.enabled[trayUnit] || !f.enabled[daemonUnit] {
		t.Fatalf("tray not removed: file=%v enabled=%v", exists(p.trayUnit), f.enabled)
	}

	if err := Disable(); err != nil {
		t.Fatal(err)
	}
	if exists(p.daemonUnit) || len(f.enabled) != 0 {
		t.Fatalf("Disable left %v / %v", p.daemonUnit, f.enabled)
	}
	if st, _ := Get(); st.Daemon || st.Tray || st.Method != "" {
		t.Fatalf("Get after Disable = %+v", st)
	}
}

func TestEnableSystemdWithoutGraphicalTarget(t *testing.T) {
	_, p, exe := setup(t, true, false)
	if err := Enable(exe, true); err != nil {
		t.Fatal(err)
	}
	if exists(p.trayUnit) || !exists(p.trayDesktop) || !exists(p.daemonUnit) {
		t.Fatal("tray should fall back to XDG autostart when graphical-session.target is inactive")
	}
	st, err := Get()
	if err != nil || !st.Daemon || !st.Tray || st.Method != MethodSystemd+"+"+MethodXDG {
		t.Fatalf("Get = %+v, %v", st, err)
	}
}

func TestEnableXDGFallback(t *testing.T) {
	f, p, exe := setup(t, false, false)
	if err := Enable(exe, true); err != nil {
		t.Fatal(err)
	}
	if exists(p.daemonUnit) {
		t.Fatal("systemd unit written without a user manager")
	}
	entry, err := os.ReadFile(p.trayDesktop)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(entry), "\nExec="+desktopExecArg(exe)+" tray\n") {
		t.Fatalf("desktop entry:\n%s", entry)
	}
	for _, c := range f.calls {
		if !strings.HasSuffix(c, "show-environment") {
			t.Fatalf("unexpected systemctl call without a user manager: %s", c)
		}
	}
	if st, _ := Get(); !st.Tray || st.Method != MethodXDG {
		t.Fatalf("Get = %+v", st)
	}

	if err := Enable(exe, false); err != nil {
		t.Fatal(err)
	}
	if exists(p.trayDesktop) || !exists(p.daemonDesktop) {
		t.Fatal("daemon-only XDG registration expected")
	}
	if err := Disable(); err != nil {
		t.Fatal(err)
	}
	if exists(p.daemonDesktop) {
		t.Fatal("Disable left the daemon desktop entry")
	}
}

func TestEnableRejectsMissingExe(t *testing.T) {
	setup(t, true, true)
	if err := Enable(filepath.Join(t.TempDir(), "missing"), true); err == nil {
		t.Fatal("Enable accepted a missing executable")
	}
}
