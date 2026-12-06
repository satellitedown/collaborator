package tray

import (
	"fmt"
	"strings"
)

func openURL(u string) error {
	if err := spawn([]string{"open", u}); err != nil {
		return fmt.Errorf("open %s: %w", u, err)
	}
	return nil
}

func clipboardCommands() [][]string {
	return [][]string{{"pbcopy"}}
}

// shellQuote quotes s for a POSIX shell.
func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

// appleScriptString quotes s as an AppleScript string literal.
func appleScriptString(s string) string {
	return `"` + strings.NewReplacer(`\`, `\\`, `"`, `\"`).Replace(s) + `"`
}

// openTUI opens the Collaborator TUI (exe without arguments) in Terminal.app.
func openTUI(exe string) error {
	return spawn([]string{"osascript",
		"-e", `tell application "Terminal" to do script ` + appleScriptString(shellQuote(exe)),
		"-e", `tell application "Terminal" to activate`,
	})
}
