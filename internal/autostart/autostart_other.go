//go:build !linux && !darwin

package autostart

import (
	"fmt"
	"runtime"
)

func unsupported() error {
	return fmt.Errorf("autostart: not supported on %s", runtime.GOOS)
}

// Enable is not supported on this platform.
func Enable(exe string, tray bool) error { return unsupported() }

// Disable is not supported on this platform.
func Disable() error { return unsupported() }

// Get is not supported on this platform.
func Get() (Status, error) { return Status{}, unsupported() }
