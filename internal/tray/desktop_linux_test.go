package tray

import (
	"strings"
	"testing"
)

func TestTerminalCommands(t *testing.T) {
	exe := "/opt/my apps/collaborator"
	env := map[string]string{"TERMINAL": "alacritty --class collab"}
	cmds := terminalCommands(exe, func(k string) string { return env[k] })

	got := map[string]string{}
	for _, c := range cmds[1:] {
		got[c[0]] = strings.Join(c[1:], "|")
	}
	if first := strings.Join(cmds[0], "|"); first != "alacritty|--class|collab|-e|"+exe {
		t.Errorf("$TERMINAL command = %s", first)
	}
	for term, want := range map[string]string{
		"xdg-terminal-exec": exe,
		"kitty":             exe,
		"foot":              exe,
		"alacritty":         "-e|" + exe,
		"ghostty":           "-e|" + exe,
		"konsole":           "-e|" + exe,
		"xterm":             "-e|" + exe,
		"wezterm":           "start|--|" + exe,
		"gnome-terminal":    "--|" + exe,
	} {
		if got[term] != want {
			t.Errorf("%s args = %q, want %q", term, got[term], want)
		}
	}
	if cmds[1][0] != "xdg-terminal-exec" {
		t.Errorf("xdg-terminal-exec should follow $TERMINAL, got %v", cmds[1])
	}

	if cmds := terminalCommands(exe, func(string) string { return "" }); cmds[0][0] != "xdg-terminal-exec" {
		t.Errorf("without $TERMINAL the first candidate is %v", cmds[0])
	}
}
