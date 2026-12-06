package autostart

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"
)

type linuxPaths struct {
	daemonUnit, trayUnit, daemonDesktop, trayDesktop string
}

func paths() (linuxPaths, error) {
	cfg, err := configHome()
	if err != nil {
		return linuxPaths{}, fmt.Errorf("autostart: %w", err)
	}
	units := filepath.Join(cfg, "systemd", "user")
	auto := filepath.Join(cfg, "autostart")
	return linuxPaths{
		daemonUnit:    filepath.Join(units, daemonUnit),
		trayUnit:      filepath.Join(units, trayUnit),
		daemonDesktop: filepath.Join(auto, daemonDesktop),
		trayDesktop:   filepath.Join(auto, trayDesktop),
	}, nil
}

func systemctl(args ...string) (string, error) {
	return run("systemctl", append([]string{"--user"}, args...)...)
}

// systemdAvailable reports whether a systemd user manager answers.
func systemdAvailable() bool {
	_, err := systemctl("show-environment")
	return err == nil
}

// graphicalSession reports whether graphical-session.target is active, i.e.
// whether units wanted by it will start at the next login.
func graphicalSession() bool {
	_, err := systemctl("is-active", "--quiet", "graphical-session.target")
	return err == nil
}

// Enable registers the daemon (and the tray when tray is set) to start at
// login and starts them now. Without a systemd user manager it falls back to
// XDG autostart entries.
func Enable(exe string, tray bool) error {
	exe, err := absExe(exe)
	if err != nil {
		return err
	}
	p, err := paths()
	if err != nil {
		return err
	}
	if !systemdAvailable() {
		return enableXDG(p, exe, tray)
	}

	if err := writeFile(p.daemonUnit, []byte(systemdDaemonUnit(exe)), 0o644); err != nil {
		return fmt.Errorf("autostart: write %s: %w", p.daemonUnit, err)
	}
	units := []string{daemonUnit}
	// Desktops that never reach graphical-session.target (compositors started
	// without a session manager) would never start a unit wanted by it; use
	// XDG autostart for the tray there.
	trayViaSystemd := tray && graphicalSession()
	if trayViaSystemd {
		if err := writeFile(p.trayUnit, []byte(systemdTrayUnit(exe)), 0o644); err != nil {
			return fmt.Errorf("autostart: write %s: %w", p.trayUnit, err)
		}
		units = append(units, trayUnit)
	} else if err := removeTrayUnit(p); err != nil {
		return err
	}
	if tray && !trayViaSystemd {
		if err := writeFile(p.trayDesktop, []byte(trayDesktopEntry(exe)), 0o644); err != nil {
			return fmt.Errorf("autostart: write %s: %w", p.trayDesktop, err)
		}
	} else if err := removeFile(p.trayDesktop); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	if err := removeFile(p.daemonDesktop); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}

	if _, err := systemctl("daemon-reload"); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	if _, err := systemctl(append([]string{"enable", "--now"}, units...)...); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	return nil
}

// removeTrayUnit disables and deletes the tray unit when present.
func removeTrayUnit(p linuxPaths) error {
	if !exists(p.trayUnit) {
		return nil
	}
	// The unit may already be gone from the manager; deleting the file is
	// what matters.
	_, _ = systemctl("disable", "--now", trayUnit)
	if err := removeFile(p.trayUnit); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	return nil
}

func enableXDG(p linuxPaths, exe string, tray bool) error {
	// The tray starts the daemon on demand, so one entry is enough.
	keep, drop := p.daemonDesktop, p.trayDesktop
	entry := daemonDesktopEntry(exe)
	if tray {
		keep, drop = p.trayDesktop, p.daemonDesktop
		entry = trayDesktopEntry(exe)
	}
	if err := writeFile(keep, []byte(entry), 0o644); err != nil {
		return fmt.Errorf("autostart: write %s: %w", keep, err)
	}
	if err := removeFile(drop); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	return nil
}

// Disable stops and unregisters everything Enable registered.
func Disable() error {
	p, err := paths()
	if err != nil {
		return err
	}
	var errs []error
	var units []string
	for _, u := range []struct{ name, path string }{{daemonUnit, p.daemonUnit}, {trayUnit, p.trayUnit}} {
		if exists(u.path) {
			units = append(units, u.name)
		}
	}
	if len(units) > 0 && systemdAvailable() {
		if _, err := systemctl(append([]string{"disable", "--now"}, units...)...); err != nil {
			errs = append(errs, err)
		}
	}
	for _, f := range []string{p.daemonUnit, p.trayUnit, p.daemonDesktop, p.trayDesktop} {
		if err := removeFile(f); err != nil {
			errs = append(errs, err)
		}
	}
	if len(units) > 0 && systemdAvailable() {
		if _, err := systemctl("daemon-reload"); err != nil {
			errs = append(errs, err)
		}
	}
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	return nil
}

// Get reports the current registration.
func Get() (Status, error) {
	p, err := paths()
	if err != nil {
		return Status{}, err
	}
	var st Status
	var methods, detail []string
	addMethod := func(m string) {
		for _, x := range methods {
			if x == m {
				return
			}
		}
		methods = append(methods, m)
	}

	sd := (exists(p.daemonUnit) || exists(p.trayUnit)) && systemdAvailable()
	unitState := func(name, path string) bool {
		if !exists(path) {
			return false
		}
		if !sd {
			detail = append(detail, path+" (systemd user manager unavailable)")
			return false
		}
		out, _ := systemctl("is-enabled", name)
		state := strings.TrimSpace(out)
		if state == "" {
			state = "unknown"
		}
		detail = append(detail, name+": "+state)
		if state == "enabled" {
			addMethod(MethodSystemd)
			return true
		}
		return false
	}
	st.Daemon = unitState(daemonUnit, p.daemonUnit)
	st.Tray = unitState(trayUnit, p.trayUnit)

	if exists(p.trayDesktop) {
		st.Tray = true
		addMethod(MethodXDG)
		detail = append(detail, p.trayDesktop)
	}
	if exists(p.daemonDesktop) {
		st.Daemon = true
		addMethod(MethodXDG)
		detail = append(detail, p.daemonDesktop)
	}
	st.Method = strings.Join(methods, "+")
	st.Detail = strings.Join(detail, "; ")
	return st, nil
}
