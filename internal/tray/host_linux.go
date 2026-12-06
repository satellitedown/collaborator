package tray

import (
	"context"
	"errors"
	"fmt"
	"time"

	"fyne.io/systray"
	"github.com/godbus/dbus/v5"
)

const watcherName = "org.kde.StatusNotifierWatcher"

// checkHost verifies that a StatusNotifierItem host can show the icon.
// fyne.io/systray only logs D-Bus failures and then blocks forever, so a
// missing session bus or watcher must be detected up front.
func checkHost() error {
	conn, err := dbus.ConnectSessionBus()
	if err != nil {
		return fmt.Errorf("no system tray available: cannot reach the D-Bus session bus (%v); use the terminal UI (run collaborator) instead", err)
	}
	defer conn.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	var owned bool
	if err := conn.BusObject().CallWithContext(ctx, "org.freedesktop.DBus.NameHasOwner", 0, watcherName).Store(&owned); err != nil {
		return fmt.Errorf("no system tray available: D-Bus query failed: %w", err)
	}
	if !owned {
		return errors.New("no system tray available: the desktop has no StatusNotifierItem host " +
			"(GNOME: enable the AppIndicator extension; Hyprland/Sway: run a bar with a tray such as waybar); " +
			"use the terminal UI (run collaborator) instead")
	}
	v, err := conn.Object(watcherName, "/StatusNotifierWatcher").GetProperty(watcherName + ".IsStatusNotifierHostRegistered")
	if err == nil {
		if registered, ok := v.Value().(bool); ok && !registered {
			return errors.New("no system tray available: a StatusNotifierWatcher runs but no tray host is registered " +
				"(is the panel's tray module enabled?); use the terminal UI (run collaborator) instead")
		}
	}
	return nil
}

func setIcon(k iconKind) {
	systray.SetIcon(colorIcons[k])
}

func platformInit() {
	systray.SetTitle("Collaborator")
}
