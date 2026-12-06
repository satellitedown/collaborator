// Package paths resolves collaborator's per-user directories. XDG variables
// are honored on every platform (macOS included) so the layout is predictable
// for CLI users:
//
//	config  $XDG_CONFIG_HOME/collaborator   (~/.config/collaborator)
//	data    $XDG_DATA_HOME/collaborator     (~/.local/share/collaborator)
//	state   $XDG_STATE_HOME/collaborator    (~/.local/state/collaborator)
//	cache   $XDG_CACHE_HOME/collaborator    (~/.cache/collaborator)
//	socket  $XDG_RUNTIME_DIR/collaborator/daemon.sock, else <state>/daemon.sock
//
// COLLABORATOR_HOME, when set, roots everything under one directory (tests,
// portable installs).
package paths

import (
	"os"
	"path/filepath"
)

const app = "collaborator"

func home() string {
	h, err := os.UserHomeDir()
	if err != nil || h == "" {
		return os.TempDir()
	}
	return h
}

func xdg(env, fallback string) string {
	if root := os.Getenv("COLLABORATOR_HOME"); root != "" {
		return filepath.Join(root, filepath.Base(fallback))
	}
	if v := os.Getenv(env); v != "" && filepath.IsAbs(v) {
		return filepath.Join(v, app)
	}
	return filepath.Join(home(), fallback, app)
}

// ConfigDir holds config.toml.
func ConfigDir() string { return xdg("XDG_CONFIG_HOME", ".config") }

// DataDir holds the managed toolchain, SSH key and Colab CLI session file.
func DataDir() string { return xdg("XDG_DATA_HOME", filepath.Join(".local", "share")) }

// StateDir holds daemon state and logs.
func StateDir() string { return xdg("XDG_STATE_HOME", filepath.Join(".local", "state")) }

// CacheDir holds disposable caches (uv cache, HF metadata).
func CacheDir() string { return xdg("XDG_CACHE_HOME", ".cache") }

// ConfigFile is the user configuration (settings + model library).
func ConfigFile() string { return filepath.Join(ConfigDir(), "config.toml") }

// StateFile is the daemon's persisted runtime state.
func StateFile() string { return filepath.Join(StateDir(), "state.json") }

// LogDir holds daemon and per-model logs.
func LogDir() string { return filepath.Join(StateDir(), "logs") }

// DaemonLog is the daemon's own log file.
func DaemonLog() string { return filepath.Join(LogDir(), "daemon.log") }

// ToolsDir holds uv, the managed Python and the Colab CLI.
func ToolsDir() string { return filepath.Join(DataDir(), "tools") }

// ColabSessions is the --config file passed to the Colab CLI so collaborator's
// sessions are tracked separately from the user's own `colab` usage.
func ColabSessions() string { return filepath.Join(DataDir(), "colab", "sessions.json") }

// SSHKey is the private key presented to Colab runtimes.
func SSHKey() string { return filepath.Join(DataDir(), "ssh", "id_ed25519") }

// Socket is the daemon's unix socket.
func Socket() string {
	if os.Getenv("COLLABORATOR_HOME") == "" {
		if rt := os.Getenv("XDG_RUNTIME_DIR"); rt != "" && filepath.IsAbs(rt) {
			return filepath.Join(rt, app, "daemon.sock")
		}
	}
	return filepath.Join(StateDir(), "daemon.sock")
}

// Ensure creates the directories collaborator writes to.
func Ensure() error {
	for _, d := range []string{ConfigDir(), DataDir(), StateDir(), LogDir(), CacheDir(), filepath.Dir(Socket()), filepath.Dir(ColabSessions()), filepath.Dir(SSHKey())} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			return err
		}
	}
	return nil
}
