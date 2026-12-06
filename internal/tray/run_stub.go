//go:build !linux && !(darwin && cgo)

package tray

import (
	"errors"
	"fmt"
	"runtime"
)

// Run reports that this build cannot show a tray icon.
func Run(opts Options) error {
	if runtime.GOOS == "darwin" {
		return errors.New("menu bar support requires a cgo build")
	}
	return fmt.Errorf("system tray is not supported on %s", runtime.GOOS)
}
