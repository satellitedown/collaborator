//go:build linux || (darwin && cgo)

package tray

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"fyne.io/systray"

	"github.com/satellitedown/collaborator/internal/api"
)

const (
	pollWait    = 25 * time.Second
	maxBackoff  = 30 * time.Second
	callTimeout = 30 * time.Second
	infoTTL     = 5 * time.Second
	errorTTL    = 20 * time.Second
)

// Run shows the tray icon and blocks until the user quits it (or the process
// receives SIGINT/SIGTERM). It returns an error without blocking when no tray
// host is available or another tray instance is running.
func Run(opts Options) error {
	if opts.Socket == "" || opts.Exe == "" {
		return errors.New("tray: socket and executable paths are required")
	}
	if err := checkHost(); err != nil {
		return err
	}
	if err := lockInstance(opts.Socket); err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	t := &tray{opts: opts, ctx: ctx, cancel: cancel, icon: -1}

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(sig)
	go func() {
		select {
		case <-sig:
			systray.Quit()
		case <-ctx.Done():
		}
	}()

	systray.Run(t.onReady, cancel)
	return nil
}

// entry tracks what a menu item currently shows so that only real changes
// are sent to the tray host.
type entry struct {
	item             *systray.MenuItem
	title            string
	visible, enabled bool
}

// addEntry appends a top-level menu item in the given state.
func addEntry(title, tooltip string, enabled, visible bool) *entry {
	e := &entry{item: systray.AddMenuItem(title, tooltip), title: title, visible: true, enabled: true}
	if !enabled {
		e.item.Disable()
		e.enabled = false
	}
	if !visible {
		e.hide()
	}
	return e
}

func (e *entry) hide() {
	if e.visible {
		e.item.Hide()
		e.visible = false
	}
}

func (e *entry) show(title string, enabled bool) {
	if title != e.title {
		e.item.SetTitle(title)
		e.title = title
	}
	if enabled != e.enabled {
		if enabled {
			e.item.Enable()
		} else {
			e.item.Disable()
		}
		e.enabled = enabled
	}
	if !e.visible {
		e.item.Show()
		e.visible = true
	}
}

type modelSlot struct {
	plain *entry // stopped model: click starts it
	sub   *entry // running model: submenu below
	copy  *systray.MenuItem
	stop  *systray.MenuItem
}

type actionSlot struct {
	main *entry
	cont *entry
}

type tray struct {
	opts   Options
	ctx    context.Context
	cancel context.CancelFunc

	mu          sync.Mutex
	client      *api.Client
	state       *api.State
	unavailable string // last connection error; empty when the daemon answers
	view        view
	notice      string
	noticeUntil time.Time
	icon        iconKind

	header, noticeItem, placeholder, more *entry
	models                                [maxModels]modelSlot
	actions                               [maxActions]actionSlot
	copyKey, stopAll                      *entry
}

func (t *tray) onReady() {
	platformInit()
	t.mu.Lock()
	t.build()
	t.renderLocked()
	t.mu.Unlock()
	go t.poll()
}

// build creates the fixed pool of menu items.
func (t *tray) build() {
	t.header = addEntry("Collaborator", "", false, true)
	t.noticeItem = addEntry("", "", false, false)

	for i := range t.actions {
		s := &t.actions[i]
		s.main = addEntry("", "", true, false)
		s.cont = addEntry("Continue — I approved access", "Tell Collaborator the browser step is done", true, false)
		t.onClick(s.main.item, func() { t.runAction(i) })
		t.onClick(s.cont.item, func() { t.resolveAction(i) })
	}
	systray.AddSeparator()

	t.placeholder = addEntry("", "", false, false)
	for i := range t.models {
		s := &t.models[i]
		s.plain = addEntry("", "Start this model", true, false)
		s.sub = addEntry("", "", true, true)
		s.copy = s.sub.item.AddSubMenuItem("Copy endpoint", "Copy the OpenAI-compatible base URL")
		s.stop = s.sub.item.AddSubMenuItem("Stop", "Stop serving and release the Colab runtime")
		s.sub.hide()
		t.onClick(s.plain.item, func() { t.startModel(i) })
		t.onClick(s.copy, t.copyEndpoint)
		t.onClick(s.stop, func() { t.stopModel(i) })
	}
	t.more = addEntry("", "", false, false)
	systray.AddSeparator()

	open := systray.AddMenuItem("Open Collaborator", "Open the terminal UI")
	t.onClick(open, t.openWindow)
	t.copyKey = addEntry("Copy API key", "Copy the local API key", true, true)
	t.onClick(t.copyKey.item, t.copyAPIKey)
	t.stopAll = addEntry("Stop all models", "Stop every model and release the runtimes", true, true)
	t.onClick(t.stopAll.item, t.stopAllModels)
	systray.AddSeparator()
	quit := systray.AddMenuItem("Quit tray", "Quit the tray icon (the daemon keeps running)")
	t.onClick(quit, systray.Quit)
}

func (t *tray) onClick(item *systray.MenuItem, fn func()) {
	go func() {
		for {
			select {
			case <-t.ctx.Done():
				return
			case _, ok := <-item.ClickedCh:
				if !ok {
					return
				}
				go fn()
			}
		}
	}()
}

func (t *tray) renderLocked() {
	v := unavailableView()
	if t.state != nil && t.unavailable == "" {
		v = buildView(t.state)
	}
	t.view = v

	t.header.show(v.Header, false)
	tip := v.Header
	if t.unavailable != "" {
		tip += "\n" + t.unavailable
	}
	if t.opts.Version != "" {
		tip += "\nversion " + t.opts.Version
	}
	systray.SetTooltip(tip)

	if t.notice != "" && time.Now().Before(t.noticeUntil) {
		t.noticeItem.show(t.notice, false)
	} else {
		t.notice = ""
		t.noticeItem.hide()
	}

	for i := range t.actions {
		s := &t.actions[i]
		if i >= len(v.Actions) {
			s.main.hide()
			s.cont.hide()
			continue
		}
		row := v.Actions[i]
		s.main.show(row.Label, true)
		if row.Continue {
			s.cont.show("Continue — I approved access", true)
		} else {
			s.cont.hide()
		}
	}

	if len(v.Models) == 0 && v.Placeholder != "" {
		t.placeholder.show(v.Placeholder, false)
	} else {
		t.placeholder.hide()
	}
	for i := range t.models {
		s := &t.models[i]
		switch {
		case i >= len(v.Models):
			s.plain.hide()
			s.sub.hide()
		case v.Models[i].Active:
			s.plain.hide()
			s.sub.show(v.Models[i].Label, true)
		default:
			s.sub.hide()
			s.plain.show(v.Models[i].Label, v.Models[i].Enabled)
		}
	}
	if v.More != "" {
		t.more.show(v.More, false)
	} else {
		t.more.hide()
	}
	t.copyKey.show("Copy API key", v.CanCopyKey)
	t.stopAll.show("Stop all models", v.CanStopAll)

	if v.Icon != t.icon {
		setIcon(v.Icon)
		t.icon = v.Icon
	}
}

func (t *tray) render() {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.renderLocked()
}

// poll long-polls the daemon state, reconnecting (and starting the daemon)
// with exponential backoff while it is unavailable.
func (t *tray) poll() {
	backoff := time.Second
	sleep := func() bool {
		select {
		case <-t.ctx.Done():
			return false
		case <-time.After(backoff):
		}
		backoff = min(backoff*2, maxBackoff)
		return true
	}
	var since uint64
	for t.ctx.Err() == nil {
		t.mu.Lock()
		c := t.client
		t.mu.Unlock()
		if c == nil {
			var err error
			c, err = api.Connect(t.ctx, t.opts.Socket, t.opts.Exe, t.opts.LogPath)
			if err != nil {
				if t.ctx.Err() != nil {
					return
				}
				t.setUnavailable(nil, err)
				if !sleep() {
					return
				}
				continue
			}
			since = 0
		}
		start := time.Now()
		st, err := c.State(t.ctx, since, pollWait)
		if err != nil {
			if t.ctx.Err() != nil {
				return
			}
			if !api.IsNotRunning(err) {
				t.setUnavailable(c, err)
			} else {
				t.setUnavailable(nil, err)
			}
			since = 0
			if !sleep() {
				return
			}
			continue
		}
		backoff = time.Second
		if st.Version == since && time.Since(start) < time.Second {
			// The daemon answered without waiting; avoid a busy loop.
			select {
			case <-t.ctx.Done():
				return
			case <-time.After(time.Second):
			}
		}
		since = st.Version
		t.mu.Lock()
		t.client, t.state, t.unavailable = c, st, ""
		t.renderLocked()
		t.mu.Unlock()
	}
}

// setUnavailable records a daemon error; c is kept for retries unless nil.
func (t *tray) setUnavailable(c *api.Client, err error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.client = c
	t.unavailable = err.Error()
	t.renderLocked()
}

func (t *tray) setNotice(text string, ttl time.Duration) {
	t.mu.Lock()
	t.notice, t.noticeUntil = text, time.Now().Add(ttl)
	t.renderLocked()
	t.mu.Unlock()
	time.AfterFunc(ttl, t.render)
}

func (t *tray) fail(what string, err error) {
	t.setNotice(fmt.Sprintf("⚠ %s: %v", what, err), errorTTL)
}

// call runs fn against the daemon, reporting failures in the menu.
func (t *tray) call(what string, fn func(ctx context.Context, c *api.Client) error) {
	t.mu.Lock()
	c := t.client
	t.mu.Unlock()
	if c == nil {
		t.fail(what, errors.New("Collaborator daemon unavailable"))
		return
	}
	ctx, cancel := context.WithTimeout(t.ctx, callTimeout)
	defer cancel()
	if err := fn(ctx, c); err != nil && t.ctx.Err() == nil {
		t.fail(what, err)
	}
}

// snapshot returns the current view and state under the lock.
func (t *tray) snapshot() (view, *api.State) {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.view, t.state
}

func (t *tray) startModel(i int) {
	v, _ := t.snapshot()
	if i >= len(v.Models) {
		return
	}
	id := v.Models[i].ID
	t.call("Start "+id, func(ctx context.Context, c *api.Client) error {
		return c.StartModel(ctx, id, api.StartRequest{})
	})
}

func (t *tray) stopModel(i int) {
	v, _ := t.snapshot()
	if i >= len(v.Models) {
		return
	}
	id := v.Models[i].ID
	t.call("Stop "+id, func(ctx context.Context, c *api.Client) error {
		return c.StopModel(ctx, id)
	})
}

func (t *tray) stopAllModels() {
	_, st := t.snapshot()
	if st == nil {
		return
	}
	var ids []string
	for i := range st.Models {
		if st.Models[i].Serving() {
			ids = append(ids, st.Models[i].ID)
		}
	}
	t.call("Stop all models", func(ctx context.Context, c *api.Client) error {
		var errs []error
		for _, id := range ids {
			if err := c.StopModel(ctx, id); err != nil {
				errs = append(errs, fmt.Errorf("%s: %w", id, err))
			}
		}
		return errors.Join(errs...)
	})
}

func (t *tray) copyEndpoint() {
	_, st := t.snapshot()
	if st == nil || st.Endpoint.BaseURL == "" {
		t.fail("Copy endpoint", errors.New("the local endpoint is not known yet"))
		return
	}
	if err := copyText(st.Endpoint.BaseURL); err != nil {
		t.fail("Copy endpoint", err)
		return
	}
	t.setNotice("✓ Copied "+st.Endpoint.BaseURL, infoTTL)
}

func (t *tray) copyAPIKey() {
	_, st := t.snapshot()
	if st == nil || st.Endpoint.APIKey == "" {
		return
	}
	if err := copyText(st.Endpoint.APIKey); err != nil {
		t.fail("Copy API key", err)
		return
	}
	t.setNotice("✓ API key copied", infoTTL)
}

func (t *tray) runAction(i int) {
	v, _ := t.snapshot()
	if i >= len(v.Actions) {
		return
	}
	if u := v.Actions[i].URL; u != "" {
		if err := openURL(u); err != nil {
			t.fail("Open browser", err)
		}
		return
	}
	t.openWindow()
}

func (t *tray) resolveAction(i int) {
	v, _ := t.snapshot()
	if i >= len(v.Actions) || v.Actions[i].ID == "" {
		return
	}
	id := v.Actions[i].ID
	t.call("Continue", func(ctx context.Context, c *api.Client) error {
		return c.ResolveAction(ctx, id, api.ResolveRequest{})
	})
}

func (t *tray) openWindow() {
	if err := openTUI(t.opts.Exe); err != nil {
		t.fail("Open Collaborator", err)
	}
}
