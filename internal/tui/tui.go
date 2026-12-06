// Package tui is the interactive terminal client for the collaborator daemon.
package tui

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"time"

	"charm.land/bubbles/v2/help"
	"charm.land/bubbles/v2/key"
	"charm.land/bubbles/v2/spinner"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/satellitedown/collaborator/internal/api"
)

// Options configures the TUI.
type Options struct {
	Version string
}

const (
	pollWait   = 25 * time.Second
	minWidth   = 40
	minHeight  = 12
	retryDelay = 2 * time.Second
	opTimeout  = 2 * time.Minute
)

// Run starts the TUI and blocks until the user quits. Quitting only closes the
// client: the daemon and any running models keep going.
func Run(ctx context.Context, c *api.Client, opts Options) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	m := newModel(ctx, c, opts)
	final, err := tea.NewProgram(m, tea.WithContext(ctx)).Run()
	cancel()
	if err != nil && !errors.Is(err, tea.ErrProgramKilled) && !errors.Is(err, tea.ErrInterrupted) {
		return fmt.Errorf("terminal UI: %w", err)
	}
	if fm, ok := final.(*model); ok {
		fmt.Fprintln(os.Stdout, fm.exitMessage())
	}
	return nil
}

type tabID int

const (
	tabLibrary tabID = iota
	tabDiscover
	tabActivity
	tabSettings
	tabCount
)

var tabNames = [tabCount]string{"Library", "Discover", "Activity", "Settings"}

type statusKind int

const (
	stInfo statusKind = iota
	stOK
	stWarn
	stErr
)

type status struct {
	text string
	kind statusKind
	at   time.Time
}

// modal is a dialog drawn over the current screen that owns the keyboard.
type modal interface {
	title() string
	// width is the preferred inner width given the screen width.
	width(m *model, screenW int) int
	// view renders the dialog body in w×maxH cells.
	view(m *model, w, maxH int) string
	key(m *model, k tea.KeyPressMsg) tea.Cmd
	paste(m *model, s string)
	hints(m *model) []key.Binding
}

type model struct {
	ctx     context.Context
	c       *api.Client
	opts    Options
	openURL func(string) error

	st      *api.State
	connErr error

	width, height int
	th            theme
	help          help.Model
	spin          spinner.Model
	spinning      bool
	frame         int
	now           time.Time

	tab      tabID
	inSetup  bool
	showHelp bool
	status   status
	modal    modal

	resolving map[string]bool
	actID     string
	actInput  lineInput

	setup setupState
	lib   libraryState
	disc  discoverState
	act   activityState
	set   settingsState
}

func newModel(ctx context.Context, c *api.Client, opts Options) *model {
	m := &model{
		ctx:       ctx,
		c:         c,
		opts:      opts,
		openURL:   openBrowser,
		width:     80,
		height:    24,
		help:      help.New(),
		spin:      spinner.New(spinner.WithSpinner(spinner.MiniDot)),
		now:       time.Now(),
		resolving: map[string]bool{},
		actInput:  newInput("paste the code Google shows"),
		disc:      newDiscoverState(),
		setup:     setupState{hf: newInput("hf_… (optional, for gated models)")},
	}
	m.setup.hf.secret = true
	m.applyTheme(true)
	return m
}

func (m *model) applyTheme(dark bool) {
	m.th = newTheme(dark)
	m.help.Styles = m.th.helpStyles()
	m.help.ShortSeparator = " · "
	m.spin.Style = m.th.accent
}

// ---- messages ----

type (
	stateMsg     struct{ st *api.State }
	pollErrMsg   struct{ err error }
	pollRetryMsg struct{}
	clockMsg     time.Time
	opMsg        struct {
		ok    string
		err   error
		after func(m *model, err error) tea.Cmd
	}
)

func (m *model) Init() tea.Cmd {
	return tea.Batch(m.poll(), clock(), tea.RequestBackgroundColor)
}

func clock() tea.Cmd {
	return tea.Tick(time.Second, func(t time.Time) tea.Msg { return clockMsg(t) })
}

// poll long-polls the daemon for the next state version.
func (m *model) poll() tea.Cmd {
	var since uint64
	wait := time.Duration(0)
	if m.st != nil {
		since, wait = m.st.Version, pollWait
	}
	ctx, c := m.ctx, m.c
	return func() tea.Msg {
		st, err := c.State(ctx, since, wait)
		if err != nil {
			return pollErrMsg{err}
		}
		return stateMsg{st}
	}
}

// op runs a daemon call in the background and reports the outcome in the
// status line.
func (m *model) op(okText string, fn func(ctx context.Context) error) tea.Cmd {
	return m.opThen(okText, fn, nil)
}

func (m *model) opThen(okText string, fn func(ctx context.Context) error, after func(*model, error) tea.Cmd) tea.Cmd {
	ctx := m.ctx
	return func() tea.Msg {
		cctx, cancel := context.WithTimeout(ctx, opTimeout)
		defer cancel()
		return opMsg{ok: okText, err: fn(cctx), after: after}
	}
}

func (m *model) setStatus(kind statusKind, format string, a ...any) {
	m.status = status{text: fmt.Sprintf(format, a...), kind: kind, at: m.now}
}

func (m *model) setErr(err error) { m.setStatus(stErr, "%s", errText(err)) }

func errText(err error) string {
	var ae *api.Error
	switch {
	case err == nil:
		return ""
	case errors.As(err, &ae):
		return ae.Message
	case api.IsNotRunning(err):
		return "the collaborator daemon is not reachable (start it with `collaborator daemon`)"
	case errors.Is(err, context.DeadlineExceeded):
		return "timed out waiting for the daemon"
	}
	return err.Error()
}

// ---- update ----

func (m *model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		return m, nil
	case tea.BackgroundColorMsg:
		m.applyTheme(msg.IsDark())
		return m, nil
	case clockMsg:
		m.now = time.Time(msg)
		return m, tea.Batch(clock(), m.tickTabs())
	case spinner.TickMsg:
		if !m.animating() {
			m.spinning = false
			return m, nil
		}
		var cmd tea.Cmd
		m.spin, cmd = m.spin.Update(msg)
		m.frame++
		return m, cmd
	case stateMsg:
		m.connErr = nil
		m.applyState(msg.st)
		return m, tea.Batch(m.poll(), m.startSpinner())
	case pollErrMsg:
		if m.ctx.Err() != nil {
			return m, nil
		}
		m.connErr = msg.err
		return m, tea.Tick(retryDelay, func(time.Time) tea.Msg { return pollRetryMsg{} })
	case pollRetryMsg:
		return m, m.poll()
	case opMsg:
		if msg.err != nil {
			m.setErr(msg.err)
		} else if msg.ok != "" {
			m.setStatus(stOK, "%s", msg.ok)
		}
		if msg.after != nil {
			return m, msg.after(m, msg.err)
		}
		return m, nil
	case openedMsg:
		if msg.err != nil {
			m.setStatus(stWarn, "could not open a browser (%v) — copy the URL instead", msg.err)
		} else {
			m.setStatus(stInfo, "opened %s in your browser", msg.url)
		}
		return m, nil
	case searchMsg, repoMsg, debounceMsg, logsMsg:
		return m, m.routeAsync(msg)
	case tea.PasteMsg:
		m.paste(msg.Content)
		return m, nil
	case tea.KeyPressMsg:
		return m, m.handleKey(msg)
	}
	return m, nil
}

func (m *model) routeAsync(msg tea.Msg) tea.Cmd {
	switch msg := msg.(type) {
	case searchMsg:
		return m.onSearch(msg)
	case repoMsg:
		return m.onRepo(msg)
	case debounceMsg:
		return m.onDebounce(msg)
	case logsMsg:
		if lm, ok := m.modal.(*logsModal); ok {
			return lm.onLogs(m, msg)
		}
	}
	return nil
}

// applyState installs a new snapshot and reconciles view state with it.
func (m *model) applyState(st *api.State) {
	first := m.st == nil
	m.st = st
	if needsSetup(st) {
		m.inSetup = true
	} else if first {
		m.inSetup = false
	}
	if m.inSetup {
		// Move on automatically when the focused required step completes.
		f := m.setup.focus
		if first || (f == stepTools && st.Setup.State == api.SetupReady) || (f == stepSignIn && st.Auth.State == api.AuthSignedIn) {
			m.setup.focus = m.setup.firstOpen(m)
		}
	}
	// Forget resolutions once the daemon dropped the action.
	for id := range m.resolving {
		found := false
		for _, a := range st.Actions {
			if a.ID == id {
				found = true
			}
		}
		if !found {
			delete(m.resolving, id)
		}
	}
	if a := m.pendingAction(); a != nil && a.ID != m.actID {
		m.actID = a.ID
		m.actInput.Reset()
	}
	m.lib.reconcile(m)
	m.act.reconcile(m)
	m.disc.reconcile(m)
}

func needsSetup(st *api.State) bool {
	return st.Setup.State != api.SetupReady || st.Auth.State != api.AuthSignedIn
}

// pendingAction is the first action the user still has to handle.
func (m *model) pendingAction() *api.Action {
	if m.st == nil {
		return nil
	}
	for i := range m.st.Actions {
		if !m.resolving[m.st.Actions[i].ID] {
			return &m.st.Actions[i]
		}
	}
	return nil
}

// overlayAction is the pending action shown as a modal (auth codes are shown
// inline in the setup view).
func (m *model) overlayAction() *api.Action {
	a := m.pendingAction()
	if a == nil || (m.inSetup && a.Kind == api.ActionAuthCode) {
		return nil
	}
	return a
}

// animating reports whether anything on screen needs the spinner.
func (m *model) animating() bool {
	if m.st == nil {
		return true
	}
	if m.st.Setup.State == api.SetupInstalling || m.st.Auth.State == api.AuthSigningIn {
		return true
	}
	for i := range m.st.Runs {
		if r := &m.st.Runs[i]; r.Active() && r.Phase != api.PhaseReady {
			return true
		}
		for _, t := range m.st.Runs[i].Tasks {
			if t.State == "running" {
				return true
			}
		}
	}
	return m.disc.loading || m.disc.repoLoading != ""
}

func (m *model) startSpinner() tea.Cmd {
	if m.spinning || !m.animating() {
		return nil
	}
	m.spinning = true
	return m.spin.Tick
}

func (m *model) tickTabs() tea.Cmd {
	if lm, ok := m.modal.(*logsModal); ok {
		return lm.autoRefresh(m)
	}
	return nil
}

func (m *model) paste(s string) {
	switch {
	case m.showHelp:
	case m.overlayAction() != nil:
		if m.overlayAction().NeedsInput {
			m.actInput.Insert(strings.TrimSpace(s))
		}
	case m.modal != nil:
		m.modal.paste(m, s)
	case m.st == nil:
	case m.inSetup:
		m.setupPaste(s)
	case m.tab == tabDiscover:
		m.discPaste(s)
	case m.tab == tabSettings:
		m.settingsPaste(s)
	}
}

func (m *model) handleKey(k tea.KeyPressMsg) tea.Cmd {
	ks := k.String()
	if ks == "ctrl+c" {
		return tea.Quit
	}
	if m.showHelp {
		m.showHelp = false
		return nil
	}
	if a := m.overlayAction(); a != nil {
		return m.actionKey(a, k)
	}
	if m.modal != nil {
		return m.modal.key(m, k)
	}
	if m.st == nil {
		if ks == "q" || ks == "esc" {
			return tea.Quit
		}
		return nil
	}
	if m.inSetup {
		return m.setupKey(k)
	}
	// Tabs with a focused text field get the keyboard first.
	if m.typing() {
		switch m.tab {
		case tabDiscover:
			return m.discKey(k)
		case tabSettings:
			return m.settingsKey(k)
		}
	}
	switch ks {
	case "q":
		return tea.Quit
	case "?":
		m.showHelp = true
		return nil
	case "1", "2", "3", "4":
		return m.switchTab(tabID(ks[0] - '1'))
	case "tab":
		return m.switchTab((m.tab + 1) % tabCount)
	case "shift+tab":
		return m.switchTab((m.tab + tabCount - 1) % tabCount)
	case "U":
		return m.op("compute-unit balance refreshed", m.c.RefreshUsage)
	}
	switch m.tab {
	case tabLibrary:
		return m.libKey(k)
	case tabDiscover:
		return m.discKey(k)
	case tabActivity:
		return m.actKey(k)
	case tabSettings:
		return m.settingsKey(k)
	}
	return nil
}

// typing reports whether the current tab has a focused text input.
func (m *model) typing() bool {
	switch m.tab {
	case tabDiscover:
		return m.disc.focus == discFocusSearch
	case tabSettings:
		return m.set.editing
	}
	return false
}

func (m *model) switchTab(t tabID) tea.Cmd {
	m.tab = t
	if t == tabDiscover {
		return m.discEnter()
	}
	return nil
}

// ---- actions (auth code / drive consent) ----

type openedMsg struct {
	url string
	err error
}

func (m *model) open(url string) tea.Cmd {
	opener := m.openURL
	return func() tea.Msg { return openedMsg{url: url, err: opener(url)} }
}

func openBrowser(url string) error {
	name := "xdg-open"
	if runtime.GOOS == "darwin" {
		name = "open"
	}
	cmd := exec.Command(name, url)
	if err := cmd.Start(); err != nil {
		return err
	}
	go func() { _ = cmd.Wait() }()
	return nil
}

func (m *model) copy(what, text string) tea.Cmd {
	m.setStatus(stOK, "copied %s to the clipboard", what)
	return tea.SetClipboard(text)
}

func (m *model) resolve(a *api.Action, r api.ResolveRequest) tea.Cmd {
	id := a.ID
	m.resolving[id] = true
	okText := "thanks — continuing"
	if r.Cancel {
		okText = a.Title + " canceled"
	} else if a.Kind == api.ActionAuthCode {
		okText = "code sent — finishing sign-in"
	}
	return m.opThen(okText, func(ctx context.Context) error {
		return m.c.ResolveAction(ctx, id, r)
	}, func(m *model, err error) tea.Cmd {
		if err != nil {
			delete(m.resolving, id)
		}
		return nil
	})
}

func (m *model) actionKey(a *api.Action, k tea.KeyPressMsg) tea.Cmd {
	ks := k.String()
	switch ks {
	case "esc":
		return m.resolve(a, api.ResolveRequest{Cancel: true})
	case "ctrl+o":
		return m.open(a.URL)
	case "ctrl+y":
		return m.copy("the URL", a.URL)
	case "enter":
		if a.NeedsInput {
			code := strings.TrimSpace(m.actInput.Value())
			if code == "" {
				m.setStatus(stWarn, "paste the code from the browser first")
				return nil
			}
			return m.resolve(a, api.ResolveRequest{Input: code})
		}
		return m.resolve(a, api.ResolveRequest{})
	}
	if a.NeedsInput {
		if ks == "o" && m.actInput.Value() == "" && a.URL != "" {
			return m.open(a.URL)
		}
		m.actInput.HandleKey(k)
		return nil
	}
	switch ks {
	case "o":
		if a.URL != "" {
			return m.open(a.URL)
		}
	case "c", "y":
		if a.URL != "" {
			return m.copy("the URL", a.URL)
		}
	}
	return nil
}

// actionBody renders an action (URL, instructions, optional code input).
func (m *model) actionBody(a *api.Action, w int) string {
	t := m.th
	var b strings.Builder
	if a.Message != "" {
		b.WriteString(wrap(a.Message, w) + "\n\n")
	}
	if a.URL != "" {
		b.WriteString(t.label.Render("Open this link") + "\n")
		// URLs are long; hard-wrap them so they can be read and selected.
		// OSC 8 makes every fragment clickable in terminals that support it.
		link := t.url.Hyperlink(a.URL)
		u := a.URL
		for len(u) > 0 {
			n := min(len(u), w)
			b.WriteString(link.Render(u[:n]) + "\n")
			u = u[n:]
		}
		b.WriteString("\n")
	}
	if a.NeedsInput {
		b.WriteString(t.label.Render("Code") + "\n")
		b.WriteString(t.accent.Render("❯ ") + m.actInput.View(t, w-2, true) + "\n")
	}
	return strings.TrimRight(b.String(), "\n")
}

func (m *model) actionHints(a *api.Action) []key.Binding {
	if a.NeedsInput {
		return []key.Binding{
			kb("o", "open link"), kb("ctrl+y", "copy link"), kb("enter", "submit code"), kb("esc", "cancel"),
		}
	}
	return []key.Binding{
		kb("o", "open link"), kb("c", "copy link"), kb("enter", "I approved"), kb("esc", "cancel"),
	}
}

func kb(keys, desc string) key.Binding {
	return key.NewBinding(key.WithKeys(strings.Split(keys, "/")...), key.WithHelp(keys, desc))
}

// ---- view ----

func (m *model) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	v.WindowTitle = "collaborator"
	return v
}

func (m *model) render() string {
	w, h := m.width, m.height
	if w < minWidth || h < minHeight {
		msg := fmt.Sprintf("Terminal too small (%d×%d)\nneed at least %d×%d", w, h, minWidth, minHeight)
		return lipgloss.Place(w, h, lipgloss.Center, lipgloss.Center, m.th.warn.Render(msg))
	}
	if m.st == nil {
		return m.connectingView(w, h)
	}
	header := m.headerView(w)
	footer := m.footerView(w)
	bodyH := h - 1 - lipgloss.Height(footer)
	var body string
	if m.inSetup {
		body = m.setupView(w, bodyH)
	} else {
		tabs := m.tabsView(w)
		inner := bodyH - 2
		var content string
		switch m.tab {
		case tabLibrary:
			content = m.libView(w, inner)
		case tabDiscover:
			content = m.discView(w, inner)
		case tabActivity:
			content = m.actView(w, inner)
		case tabSettings:
			content = m.settingsView(w, inner)
		}
		body = tabs + "\n" + m.th.faint.Render(strings.Repeat("─", w)) + "\n" + block(content, w, inner)
	}
	screen := header + "\n" + block(body, w, bodyH) + "\n" + footer
	switch {
	case m.showHelp:
		screen = overlay(screen, m.helpOverlay(w, h), w, h)
	case m.overlayAction() != nil:
		screen = overlay(screen, m.actionOverlay(m.overlayAction(), w, h), w, h)
	case m.modal != nil:
		screen = overlay(screen, m.modalBox(m.modal, w, h), w, h)
	}
	return screen
}

func (m *model) connectingView(w, h int) string {
	t := m.th
	var msg string
	if m.connErr != nil {
		msg = t.err.Render("✗ ") + t.bold.Render("Cannot reach the collaborator daemon") + "\n\n" +
			t.muted.Render(wrap(errText(m.connErr), min(w-4, 70))) + "\n\n" +
			t.muted.Render("retrying every few seconds · q to quit")
	} else {
		msg = m.spin.View() + " " + t.bold.Render("Connecting to the collaborator daemon…")
	}
	logo := t.brand.Render("◆ collaborator") + " " + t.muted.Render(m.opts.Version)
	return lipgloss.Place(w, h, lipgloss.Center, lipgloss.Center, logo+"\n\n"+msg)
}

// box wraps a dialog body with a title and key hints.
func (m *model) box(title, body string, hints []key.Binding, innerW int) string {
	t := m.th
	hv := m.help
	hv.SetWidth(innerW)
	content := t.boxTitle.Render(trunc(title, innerW)) + "\n\n" + body
	if len(hints) > 0 {
		content += "\n\n" + hv.ShortHelpView(hints)
	}
	return t.box.Render(block(content, innerW, lipgloss.Height(content)))
}

func (m *model) modalBox(md modal, w, h int) string {
	innerW := min(md.width(m, w), w-4)
	maxH := max(3, h-8)
	return m.box(md.title(), md.view(m, innerW, maxH), md.hints(m), innerW)
}

func (m *model) actionOverlay(a *api.Action, w, h int) string {
	innerW := min(72, w-4)
	title := a.Title
	if title == "" {
		title = "Action needed"
	}
	return m.box("⚑ "+title, m.actionBody(a, innerW), m.actionHints(a), innerW)
}

// headerView renders the top bar. On narrow terminals it degrades step by
// step: version, endpoint, wide separators, CU rate, starting count, account.
func (m *model) headerView(w int) string {
	t := m.th
	st := m.st
	var account string
	switch st.Auth.State {
	case api.AuthSignedIn:
		account = t.ok.Render("●") + " " + t.bold.Render(orDefault(st.Auth.Account, "signed in"))
	case api.AuthSigningIn:
		account = m.spin.View() + " " + t.warn.Render("signing in")
	case api.AuthError:
		account = t.err.Render("✗ sign-in error")
	default:
		account = t.warn.Render("○ signed out")
	}
	var cu, rate string
	if u := st.Usage; !u.UpdatedAt.IsZero() || u.Balance > 0 {
		cu = t.accent.Render("⚡") + " " + t.bold.Render(fmt.Sprintf("%.1f CU", u.Balance))
		if u.RatePerHour > 0 {
			rate = t.warn.Render(fmt.Sprintf(" −%.2f/h", u.RatePerHour))
		}
	} else if u.Error != "" {
		cu = t.warn.Render("⚡ CU unknown")
	}
	running, starting := 0, 0
	for i := range st.Models {
		if r := st.Models[i].Run; r.Active() {
			if r.Phase == api.PhaseReady {
				running++
			} else {
				starting++
			}
		}
	}
	var run, startingS string
	if running+starting > 0 {
		run = t.ok.Render("▶") + " " + t.bold.Render(fmt.Sprintf("%d running", running))
		if starting > 0 {
			startingS = t.accent.Render(fmt.Sprintf(" +%d starting", starting))
		}
	}
	var endpoint string
	if st.Endpoint.Listening {
		endpoint = t.muted.Render(st.Endpoint.BaseURL)
	} else if st.Endpoint.Error != "" || st.Endpoint.BaseURL != "" {
		endpoint = t.err.Render("endpoint down")
	}
	brand := t.brand.Render("◆ collaborator")
	ver := ""
	if m.opts.Version != "" {
		ver = t.faint.Render(" " + m.opts.Version)
	}
	sep := t.faint.Render("  │  ")
	compose := func() string {
		var segs []string
		for _, s := range []string{account, cu + rate, run + startingS, endpoint} {
			if s != "" {
				segs = append(segs, s)
			}
		}
		return strings.Join(segs, sep)
	}
	degrade := []func(){
		func() { ver = "" },
		func() { endpoint = "" },
		func() { sep = "  " },
		func() { rate = "" },
		func() { startingS = "" },
		func() { account = "" },
		func() { cu = "" },
	}
	for _, step := range degrade {
		if lipgloss.Width(brand+ver)+lipgloss.Width(compose())+2 <= w {
			break
		}
		step()
	}
	return spread(brand+ver, compose(), w)
}

func (m *model) tabsView(w int) string {
	t := m.th
	var parts []string
	for i, name := range tabNames {
		label := fmt.Sprintf("%d %s", i+1, name)
		if tabID(i) == m.tab {
			parts = append(parts, t.tabActive.Render(label))
		} else {
			parts = append(parts, t.tab.Render(label))
		}
	}
	left := strings.Join(parts, " ")
	var right string
	if m.connErr != nil {
		right = t.err.Render("● daemon unreachable")
	} else if n := len(m.st.ActiveRuns()); n > 0 {
		right = t.muted.Render(plural(n, "active run", "active runs"))
	}
	return spread(left, right, w)
}

func (m *model) footerView(w int) string {
	t := m.th
	var line string
	s := m.status
	ttl := 10 * time.Second
	if s.kind == stErr {
		ttl = 30 * time.Second
	}
	switch {
	case m.connErr != nil && m.st != nil:
		line = t.err.Render("✗ ") + t.err.Render("lost connection to the daemon: "+errText(m.connErr)+" — retrying")
	case s.text != "" && m.now.Sub(s.at) < ttl:
		switch s.kind {
		case stOK:
			line = t.ok.Render("✓ ") + s.text
		case stWarn:
			line = t.warn.Render("! " + s.text)
		case stErr:
			line = t.err.Render("✗ " + s.text)
		default:
			line = t.muted.Render("• " + s.text)
		}
	}
	hv := m.help
	hv.SetWidth(w)
	return trunc(line, w) + "\n" + hv.ShortHelpView(m.shortHelp())
}

func (m *model) shortHelp() []key.Binding {
	if a := m.overlayAction(); a != nil {
		return m.actionHints(a)
	}
	if m.modal != nil {
		return m.modal.hints(m)
	}
	if m.inSetup {
		return m.setupHints()
	}
	var ks []key.Binding
	switch m.tab {
	case tabLibrary:
		ks = m.libHints()
	case tabDiscover:
		ks = m.discHints()
	case tabActivity:
		ks = m.actHints()
	case tabSettings:
		ks = m.settingsHints()
	}
	if m.typing() {
		return ks
	}
	return append(ks, kb("1-4", "tabs"), kb("?", "help"), kb("q", "quit"))
}

func (m *model) helpOverlay(w, h int) string {
	groups := [][]key.Binding{
		{kb("1-4/tab", "switch tab"), kb("?", "this help"), kb("U", "refresh CU balance"), kb("q", "quit (models keep running)"), kb("ctrl+c", "quit")},
		{kb("↑/↓", "select model"), kb("enter", "start / stop"), kb("d", "save to Drive"), kb("e", "edit settings"), kb("l", "logs"), kb("c", "copy model id"), kb("x", "remove"), kb("pgup/pgdn", "scroll details")},
		{kb("/", "search"), kb("←/→", "category"), kb("enter", "inspect repo"), kb("a", "add by repo id"), kb("s", "sort")},
		{kb("↑/↓", "select session"), kb("s", "stop session"), kb("enter", "edit setting"), kb("space", "toggle"), kb("v", "reveal API key"), kb("o", "sync OMP")},
	}
	titles := []string{"General", "Library", "Discover", "Activity · Settings"}
	hv := m.help
	var cols []string
	for i, g := range groups {
		cols = append(cols, m.th.section.Render(titles[i])+"\n"+hv.FullHelpView([][]key.Binding{g}))
	}
	var body string
	if w >= 110 {
		body = lipgloss.JoinHorizontal(lipgloss.Top, padCols(cols, 3)...)
	} else if w >= 64 {
		top := lipgloss.JoinHorizontal(lipgloss.Top, padCols(cols[:2], 3)...)
		bottom := lipgloss.JoinHorizontal(lipgloss.Top, padCols(cols[2:], 3)...)
		body = top + "\n\n" + bottom
	} else {
		body = strings.Join(cols, "\n\n")
	}
	innerW := min(lipgloss.Width(body), w-4)
	body, _ = scrollLines(body, h-6, 0)
	return m.box("Keyboard shortcuts", body, []key.Binding{kb("any key", "close")}, innerW)
}

func padCols(cols []string, gap int) []string {
	out := make([]string, len(cols))
	for i, c := range cols {
		if i < len(cols)-1 {
			c = lipgloss.NewStyle().PaddingRight(gap).Render(c)
		}
		out[i] = c
	}
	return out
}

func (m *model) exitMessage() string {
	if m.st == nil {
		return "collaborator: closed."
	}
	var names []string
	for i := range m.st.Models {
		if m.st.Models[i].Serving() {
			names = append(names, m.st.Models[i].Name)
		}
	}
	if len(names) == 0 {
		return "collaborator: closed. The daemon keeps running in the background; run `collaborator` to reopen."
	}
	until := "until you stop them"
	if n := m.st.Settings.IdleTimeoutMinutes; n > 0 {
		until = fmt.Sprintf("until stopped or idle for %d min", n)
	}
	return fmt.Sprintf("collaborator: closed the UI — %s still running on Colab (%s) at %s.\nThey keep using compute units %s. Run `collaborator` to manage them.",
		plural(len(names), "model is", "models are"), strings.Join(names, ", "), m.st.Endpoint.BaseURL, until)
}
