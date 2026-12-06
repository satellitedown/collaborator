//go:build darwin && cgo

package tray

import "fyne.io/systray"

// checkHost always succeeds: the macOS menu bar is part of every GUI session.
func checkHost() error { return nil }

func setIcon(k iconKind) {
	systray.SetTemplateIcon(templateIcons[k], colorIcons[k])
}

func platformInit() {}
