package tray

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

func openURL(u string) error {
	if err := spawn([]string{"xdg-open", u}); err != nil {
		return fmt.Errorf("open %s: %w", u, err)
	}
	return nil
}

func clipboardCommands() [][]string {
	var cmds [][]string
	if os.Getenv("WAYLAND_DISPLAY") != "" {
		cmds = append(cmds, []string{"wl-copy"})
	}
	return append(cmds,
		[]string{"xclip", "-selection", "clipboard"},
		[]string{"xsel", "--clipboard", "--input"},
	)
}

// knownTerminals are tried in order after $TERMINAL and xdg-terminal-exec.
var knownTerminals = []string{"kitty", "alacritty", "foot", "ghostty", "wezterm", "gnome-terminal", "konsole", "xterm"}

// terminalArgs returns the arguments that make terminal run exe.
func terminalArgs(terminal, exe string) []string {
	switch terminal {
	case "xdg-terminal-exec", "kitty", "foot":
		return []string{exe}
	case "wezterm":
		return []string{"start", "--", exe}
	case "gnome-terminal", "kgx", "ptyxis", "tilix":
		return []string{"--", exe}
	default: // alacritty, ghostty, konsole, xterm, urxvt, st, …
		return []string{"-e", exe}
	}
}

// terminalCommands lists candidate command lines that open exe in a terminal
// emulator, most preferred first.
func terminalCommands(exe string, getenv func(string) string) [][]string {
	var cmds [][]string
	if f := strings.Fields(getenv("TERMINAL")); len(f) > 0 {
		cmds = append(cmds, append(f, terminalArgs(filepath.Base(f[0]), exe)...))
	}
	for _, t := range append([]string{"xdg-terminal-exec"}, knownTerminals...) {
		cmds = append(cmds, append([]string{t}, terminalArgs(t, exe)...))
	}
	return cmds
}

// openTUI opens the Collaborator TUI (exe without arguments) in a terminal.
func openTUI(exe string) error {
	for _, argv := range terminalCommands(exe, os.Getenv) {
		if _, err := exec.LookPath(argv[0]); err != nil {
			continue
		}
		return spawn(argv)
	}
	return errors.New("no terminal emulator found: set $TERMINAL or install xdg-terminal-exec, then run collaborator")
}
