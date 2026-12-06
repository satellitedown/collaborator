// Package autostart registers collaborator to start at login: systemd user
// units (or XDG autostart) on Linux and LaunchAgents on macOS.
package autostart

import (
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Status reports what is registered to start at login.
type Status struct {
	Daemon, Tray bool
	Method       string // MethodSystemd, MethodXDG, MethodLaunchd, a "+"-joined mix, or "" when nothing is registered
	Detail       string // human-readable registration details (files, enablement)
}

// Registration methods reported in Status.Method.
const (
	MethodSystemd = "systemd"
	MethodXDG     = "xdg-autostart"
	MethodLaunchd = "launchd"
)

// Names of the registered units/entries.
const (
	daemonUnit    = "collaborator.service"
	trayUnit      = "collaborator-tray.service"
	daemonDesktop = "collaborator-daemon.desktop"
	trayDesktop   = "collaborator-tray.desktop"
	daemonLabel   = "com.collaborator.daemon"
	trayLabel     = "com.collaborator.tray"
)

// run executes a service-manager command. Tests replace it so that the real
// user session is never touched.
var run = func(name string, args ...string) (string, error) {
	out, err := exec.Command(name, args...).CombinedOutput()
	s := strings.TrimSpace(string(out))
	if err != nil {
		if s == "" {
			return s, fmt.Errorf("%s %s: %w", name, strings.Join(args, " "), err)
		}
		return s, fmt.Errorf("%s %s: %w: %s", name, strings.Join(args, " "), err, s)
	}
	return s, nil
}

// configHome is $XDG_CONFIG_HOME when absolute, else ~/.config.
func configHome() (string, error) {
	if d := os.Getenv("XDG_CONFIG_HOME"); filepath.IsAbs(d) {
		return d, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(home, ".config"), nil
}

func absExe(exe string) (string, error) {
	if exe == "" {
		return "", errors.New("autostart: executable path is empty")
	}
	abs, err := filepath.Abs(exe)
	if err != nil {
		return "", err
	}
	if _, err := os.Stat(abs); err != nil {
		return "", fmt.Errorf("autostart: %w", err)
	}
	return abs, nil
}

func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}

// writeFile writes data atomically, skipping the write when unchanged.
func writeFile(path string, data []byte, mode fs.FileMode) error {
	if old, err := os.ReadFile(path); err == nil && bytes.Equal(old, data) {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(mode); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

func removeFile(path string) error {
	if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	return nil
}

// ---- systemd ----

// systemdArg quotes one ExecStart argument (systemd.service(5) "Command
// lines"): specifiers and variables are escaped, and arguments with
// whitespace or quoting characters are double-quoted.
func systemdArg(s string) string {
	s = strings.NewReplacer("%", "%%", "$", "$$").Replace(s)
	if s != "" && !strings.ContainsAny(s, " \t\n\"'\\;") {
		return s
	}
	return `"` + strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`, "\t", `\t`).Replace(s) + `"`
}

func systemdDaemonUnit(exe string) string {
	return `[Unit]
Description=Collaborator daemon (Hugging Face models on Google Colab GPUs)

[Service]
Type=simple
ExecStart=` + systemdArg(exe) + ` daemon
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
`
}

func systemdTrayUnit(exe string) string {
	return `[Unit]
Description=Collaborator tray icon
PartOf=graphical-session.target
After=graphical-session.target ` + daemonUnit + `
Wants=` + daemonUnit + `
StartLimitIntervalSec=120
StartLimitBurst=5

[Service]
Type=simple
ExecStart=` + systemdArg(exe) + ` tray
Restart=on-failure
RestartSec=5

[Install]
WantedBy=graphical-session.target
`
}

// ---- XDG autostart ----

// desktopExecArg quotes one Exec argument per the Desktop Entry
// Specification: reserved characters force double quotes with \ " ` $
// backslash-escaped, then the value is escaped again as a string value and
// field codes are protected by doubling %.
func desktopExecArg(s string) string {
	if s != "" && !strings.ContainsAny(s, " \t\n\"'\\><~|&;$*?#()`") {
		return strings.ReplaceAll(s, "%", "%%")
	}
	q := `"` + strings.NewReplacer(`\`, `\\`, `"`, `\"`, "`", "\\`", "$", `\$`).Replace(s) + `"`
	q = strings.ReplaceAll(q, `\`, `\\`)
	return strings.ReplaceAll(q, "%", "%%")
}

func desktopEntry(name, comment, exe, arg string) string {
	return `[Desktop Entry]
Type=Application
Name=` + name + `
Comment=` + comment + `
Exec=` + desktopExecArg(exe) + ` ` + arg + `
Terminal=false
NoDisplay=true
X-GNOME-Autostart-enabled=true
`
}

func trayDesktopEntry(exe string) string {
	return desktopEntry("Collaborator", "Collaborator tray icon (starts the daemon on demand)", exe, "tray")
}

func daemonDesktopEntry(exe string) string {
	return desktopEntry("Collaborator daemon", "Serves Hugging Face models from Google Colab GPUs", exe, "daemon")
}

// ---- launchd ----

func xmlText(s string) string {
	var b strings.Builder
	_ = xml.EscapeText(&b, []byte(s))
	return b.String()
}

// launchdPlist renders a LaunchAgent property list. aqua restricts the agent
// to GUI login sessions.
func launchdPlist(label string, args []string, logPath string, aqua bool) string {
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>
	<string>` + xmlText(label) + `</string>
	<key>ProgramArguments</key>
	<array>
`)
	for _, a := range args {
		b.WriteString("\t\t<string>" + xmlText(a) + "</string>\n")
	}
	b.WriteString(`	</array>
	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>ThrottleInterval</key>
	<integer>10</integer>
	<key>EnvironmentVariables</key>
	<dict>
		<key>PATH</key>
		<string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
	</dict>
	<key>StandardOutPath</key>
	<string>` + xmlText(logPath) + `</string>
	<key>StandardErrorPath</key>
	<string>` + xmlText(logPath) + `</string>
`)
	if aqua {
		b.WriteString(`	<key>LimitLoadToSessionType</key>
	<string>Aqua</string>
	<key>ProcessType</key>
	<string>Interactive</string>
`)
	}
	b.WriteString("</dict>\n</plist>\n")
	return b.String()
}
