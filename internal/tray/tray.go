// Package tray is the system tray (Linux StatusNotifierItem) and macOS menu
// bar client of the collaborator daemon.
//
// Run must be called from the main goroutine: fyne.io/systray locks the main
// OS thread at init, which macOS requires for its event loop.
package tray

// Options configure the tray client.
type Options struct {
	Socket  string // daemon unix socket
	Exe     string // collaborator executable (starts the daemon and the TUI)
	LogPath string // daemon log file used when the tray has to start it
	Version string // collaborator version shown in the tooltip
}
