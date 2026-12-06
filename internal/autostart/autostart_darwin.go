package autostart

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type agent struct {
	label, plist, log string
}

func agents() (daemon, tray agent, err error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return agent{}, agent{}, fmt.Errorf("autostart: %w", err)
	}
	dir := filepath.Join(home, "Library", "LaunchAgents")
	logs := filepath.Join(home, "Library", "Logs", "collaborator")
	daemon = agent{daemonLabel, filepath.Join(dir, daemonLabel+".plist"), filepath.Join(logs, "daemon.log")}
	tray = agent{trayLabel, filepath.Join(dir, trayLabel+".plist"), filepath.Join(logs, "tray.log")}
	return daemon, tray, nil
}

func domain() string { return "gui/" + strconv.Itoa(os.Getuid()) }

// load (re)bootstraps a LaunchAgent so that the current plist takes effect.
func load(a agent) error {
	// A previous version may be loaded; bootout fails harmlessly when not.
	_, _ = run("launchctl", "bootout", domain()+"/"+a.label)
	if _, err := run("launchctl", "bootstrap", domain(), a.plist); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	return nil
}

func unload(a agent) error {
	if !loaded(a) {
		return nil
	}
	if _, err := run("launchctl", "bootout", domain()+"/"+a.label); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	return nil
}

func loaded(a agent) bool {
	_, err := run("launchctl", "print", domain()+"/"+a.label)
	return err == nil
}

// Enable installs LaunchAgents for the daemon (and the menu bar item when
// tray is set) and loads them now.
func Enable(exe string, tray bool) error {
	exe, err := absExe(exe)
	if err != nil {
		return err
	}
	d, t, err := agents()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(d.log), 0o755); err != nil {
		return fmt.Errorf("autostart: %w", err)
	}
	if err := writeFile(d.plist, []byte(launchdPlist(d.label, []string{exe, "daemon"}, d.log, false)), 0o644); err != nil {
		return fmt.Errorf("autostart: write %s: %w", d.plist, err)
	}
	if err := load(d); err != nil {
		return err
	}
	if !tray {
		if err := unload(t); err != nil {
			return err
		}
		return removeFile(t.plist)
	}
	if err := writeFile(t.plist, []byte(launchdPlist(t.label, []string{exe, "tray"}, t.log, true)), 0o644); err != nil {
		return fmt.Errorf("autostart: write %s: %w", t.plist, err)
	}
	return load(t)
}

// Disable unloads and deletes the LaunchAgents.
func Disable() error {
	d, t, err := agents()
	if err != nil {
		return err
	}
	var errs []error
	for _, a := range []agent{t, d} {
		if err := unload(a); err != nil {
			errs = append(errs, err)
		}
		if err := removeFile(a.plist); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// Get reports which LaunchAgents are installed and loaded.
func Get() (Status, error) {
	d, t, err := agents()
	if err != nil {
		return Status{}, err
	}
	var st Status
	var detail []string
	check := func(a agent) bool {
		if !exists(a.plist) {
			return false
		}
		state := "installed, not loaded"
		if loaded(a) {
			state = "loaded"
		}
		detail = append(detail, a.label+": "+state)
		return true
	}
	st.Daemon = check(d)
	st.Tray = check(t)
	if st.Daemon || st.Tray {
		st.Method = MethodLaunchd
	}
	st.Detail = strings.Join(detail, "; ")
	return st, nil
}
