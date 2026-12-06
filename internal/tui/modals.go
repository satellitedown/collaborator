package tui

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"charm.land/bubbles/v2/key"
	"charm.land/bubbles/v2/viewport"
	tea "charm.land/bubbletea/v2"

	"github.com/satellitedown/collaborator/internal/api"
)

// ---- confirm ----

type confirmModal struct {
	titleText string
	message   string
	yes       string
	danger    bool
	onYes     func(m *model) tea.Cmd
}

func (c *confirmModal) title() string                  { return c.titleText }
func (c *confirmModal) width(_ *model, sw int) int     { return min(60, sw-4) }
func (c *confirmModal) paste(*model, string)           {}
func (c *confirmModal) view(m *model, w, _ int) string { return wrap(c.message, w) }

func (c *confirmModal) hints(*model) []key.Binding {
	return []key.Binding{kb("y/enter", c.yes), kb("n/esc", "keep")}
}

func (c *confirmModal) key(m *model, k tea.KeyPressMsg) tea.Cmd {
	switch k.String() {
	case "y", "Y", "enter":
		m.modal = nil
		return c.onYes(m)
	case "n", "N", "esc", "q":
		m.modal = nil
	}
	return nil
}

// ---- generic form ----

type fieldKind int

const (
	fText fieldKind = iota
	fInt
	fChoice
	fToggle
)

type formField struct {
	label   string
	kind    fieldKind
	in      lineInput
	choices []string // values
	labels  []string // display labels (same length as choices)
	idx     int
	on      bool
	hint    string
}

func (f *formField) choice() string {
	if len(f.choices) == 0 {
		return ""
	}
	return f.choices[f.idx]
}

// intValue parses an int field; empty means 0.
func (f *formField) intValue() (int, error) {
	s := strings.TrimSpace(f.in.Value())
	if s == "" {
		return 0, nil
	}
	n, err := strconv.Atoi(s)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("%s must be a whole number ≥ 0", strings.ToLower(f.label))
	}
	return n, nil
}

type formModal struct {
	titleText string
	intro     string
	fields    []formField
	focus     int
	w         int
	err       string
	submitTxt string
	submit    func(m *model, f *formModal) tea.Cmd
}

func (f *formModal) title() string              { return f.titleText }
func (f *formModal) width(_ *model, sw int) int { return min(f.w, sw-4) }

func (f *formModal) paste(_ *model, s string) {
	fd := &f.fields[f.focus]
	if fd.kind == fText || fd.kind == fInt {
		fd.in.Insert(strings.TrimSpace(s))
	}
}

func (f *formModal) hints(*model) []key.Binding {
	hs := []key.Binding{kb("↑/↓", "field")}
	switch f.fields[f.focus].kind {
	case fChoice:
		hs = append(hs, kb("←/→", "change"))
	case fToggle:
		hs = append(hs, kb("space", "toggle"))
	}
	return append(hs, kb("enter", f.submitTxt), kb("esc", "cancel"))
}

func (f *formModal) key(m *model, k tea.KeyPressMsg) tea.Cmd {
	fd := &f.fields[f.focus]
	switch k.String() {
	case "esc":
		m.modal = nil
		return nil
	case "up", "shift+tab":
		f.focus = (f.focus + len(f.fields) - 1) % len(f.fields)
		return nil
	case "down", "tab":
		f.focus = (f.focus + 1) % len(f.fields)
		return nil
	case "enter":
		f.err = ""
		return f.submit(m, f)
	}
	switch fd.kind {
	case fChoice:
		switch k.String() {
		case "left", "h":
			fd.idx = (fd.idx + len(fd.choices) - 1) % len(fd.choices)
		case "right", "l", "space":
			fd.idx = (fd.idx + 1) % len(fd.choices)
		}
	case fToggle:
		switch k.String() {
		case "space", "left", "right", "h", "l", "x":
			fd.on = !fd.on
		}
	case fInt:
		if k.Text != "" && (k.Text < "0" || k.Text > "9") {
			return nil
		}
		fd.in.HandleKey(k)
	default:
		fd.in.HandleKey(k)
	}
	return nil
}

func (f *formModal) view(m *model, w, _ int) string {
	t := m.th
	var b strings.Builder
	if f.intro != "" {
		b.WriteString(t.muted.Render(wrap(f.intro, w)) + "\n\n")
	}
	lw := 0
	for _, fd := range f.fields {
		lw = max(lw, len([]rune(fd.label)))
	}
	lw = min(lw+1, w/3)
	for i := range f.fields {
		fd := &f.fields[i]
		focused := i == f.focus
		mark, ls := "  ", t.label
		if focused {
			mark, ls = t.accent.Render("❯ "), t.accent
		}
		vw := w - lw - 3
		var val string
		switch fd.kind {
		case fText, fInt:
			val = fd.in.View(t, vw, focused)
		case fChoice:
			lbl := fd.labels[fd.idx]
			if focused {
				val = t.accent.Render("‹ ") + t.bold.Render(lbl) + t.accent.Render(" ›")
			} else {
				val = t.bold.Render(lbl)
			}
		case fToggle:
			val = checkbox(t, fd.on)
		}
		b.WriteString(mark + ls.Render(pad(fd.label, lw)) + " " + trunc(val, vw) + "\n")
		if focused && fd.hint != "" {
			b.WriteString(strings.Repeat(" ", lw+3) + t.faint.Render(trunc(fd.hint, vw)) + "\n")
		}
	}
	if f.err != "" {
		b.WriteString("\n" + t.err.Render(wrap(f.err, w)))
	}
	return strings.TrimRight(b.String(), "\n")
}

func textField(label, value, placeholder, hint string) formField {
	in := newInput(placeholder)
	in.SetValue(value)
	return formField{label: label, kind: fText, in: in, hint: hint}
}

func intField(label string, value int, hint string) formField {
	in := newInput("0")
	if value > 0 {
		in.SetValue(strconv.Itoa(value))
	}
	return formField{label: label, kind: fInt, in: in, hint: hint}
}

func choiceField(label string, values, labels []string, current, hint string) formField {
	f := formField{label: label, kind: fChoice, choices: values, labels: labels, hint: hint}
	for i, v := range values {
		if v == current {
			f.idx = i
		}
	}
	return f
}

// gpuChoices lists "" (auto) plus every GPU option from the state.
func gpuChoices(st *api.State, autoLabel string) (values, labels []string) {
	values, labels = []string{""}, []string{autoLabel}
	for _, g := range st.GPUs {
		values = append(values, g.Name)
		labels = append(labels, g.Name+" · "+humanMiB(g.VRAMMiB))
	}
	return values, labels
}

// ---- edit model ----

var kvCacheTypes = []string{"", "f16", "q8_0", "q4_0"}

func newEditForm(m *model, md *api.Model) *formModal {
	gv, gl := gpuChoices(m.st, "auto ("+orDefault(md.Recommended, "recommended")+")")
	kvLabels := []string{"engine default", "f16", "q8_0 (half memory)", "q4_0 (quarter memory)"}
	kvVals := kvCacheTypes
	if md.KVCacheType != "" && !containsStr(kvVals, md.KVCacheType) {
		kvVals = append(append([]string{}, kvVals...), md.KVCacheType)
		kvLabels = append(kvLabels, md.KVCacheType)
	}
	id := md.ID
	orig := *md
	f := &formModal{
		titleText: "Edit " + md.Name,
		w:         70,
		submitTxt: "save",
		fields: []formField{
			textField("Name", md.Name, md.ID, "display name (the served model id stays "+md.ID+")"),
			choiceField("GPU", gv, gl, md.GPU, "preferred accelerator for starts"),
			intField("Context", md.Context, "tokens; 0 = largest that fits the GPU"),
			choiceField("KV cache", kvVals, kvLabels, md.KVCacheType, "quantized KV cache allows longer contexts"),
			textField("Extra args", joinArgs(md.ExtraArgs), "e.g. --flash-attn on", "passed to "+orDefault(md.Engine, "the engine")+" verbatim (shell quoting)"),
		},
	}
	f.submit = func(m *model, f *formModal) tea.Cmd {
		var p api.ModelPatch
		changed := false
		if name := strings.TrimSpace(f.fields[0].in.Value()); name != "" && name != orig.Name {
			p.Name, changed = &name, true
		}
		if g := f.fields[1].choice(); g != orig.GPU {
			p.GPU, changed = &g, true
		}
		ctxN, err := f.fields[2].intValue()
		if err != nil {
			f.err = err.Error()
			return nil
		}
		if ctxN != orig.Context {
			p.Context, changed = &ctxN, true
		}
		if kv := f.fields[3].choice(); kv != orig.KVCacheType {
			p.KVCacheType, changed = &kv, true
		}
		args, err := splitArgs(f.fields[4].in.Value())
		if err != nil {
			f.err = "extra args: " + err.Error()
			return nil
		}
		if joinArgs(args) != joinArgs(orig.ExtraArgs) {
			if args == nil {
				args = []string{}
			}
			p.ExtraArgs, changed = &args, true
		}
		m.modal = nil
		if !changed {
			m.setStatus(stInfo, "no changes")
			return nil
		}
		note := ""
		if orig.Serving() {
			note = " — restart it to apply"
		}
		return m.op("saved "+orig.Name+note, func(ctx context.Context) error {
			_, err := m.c.UpdateModel(ctx, id, p)
			return err
		})
	}
	return f
}

func containsStr(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}

// ---- GPU picker ----

type gpuPicker struct {
	modelID string
	name    string
	sel     int
	highMem bool
}

func newGPUPicker(m *model, md *api.Model) *gpuPicker {
	p := &gpuPicker{modelID: md.ID, name: md.Name, highMem: m.st.Settings.HighMem}
	want := orDefault(md.GPU, orDefault(md.Recommended, m.st.Settings.DefaultGPU))
	for i, g := range m.st.GPUs {
		if g.Name == want {
			p.sel = i
		}
	}
	return p
}

func (p *gpuPicker) title() string              { return "Start " + p.name }
func (p *gpuPicker) width(_ *model, sw int) int { return min(78, sw-4) }
func (p *gpuPicker) paste(*model, string)       {}

func (p *gpuPicker) hints(*model) []key.Binding {
	return []key.Binding{kb("↑/↓", "GPU"), kb("h", "high-RAM"), kb("enter", "start"), kb("esc", "cancel")}
}

func (p *gpuPicker) key(m *model, k tea.KeyPressMsg) tea.Cmd {
	n := len(m.st.GPUs)
	switch k.String() {
	case "esc", "q":
		m.modal = nil
	case "up", "k":
		if n > 0 {
			p.sel = (p.sel + n - 1) % n
		}
	case "down", "j":
		if n > 0 {
			p.sel = (p.sel + 1) % n
		}
	case "h", "space":
		p.highMem = !p.highMem
	case "enter":
		if n == 0 {
			m.setStatus(stErr, "the daemon reported no GPU options")
			return nil
		}
		g := m.st.GPUs[min(p.sel, n-1)]
		hm := p.highMem
		id, name := p.modelID, p.name
		m.modal = nil
		m.lib.detailOff = 0
		return m.op(fmt.Sprintf("starting %s on %s — this takes a few minutes", name, g.Name), func(ctx context.Context) error {
			return m.c.StartModel(ctx, id, api.StartRequest{GPU: g.Name, HighMem: &hm})
		})
	}
	return nil
}

func (p *gpuPicker) view(m *model, w, _ int) string {
	t := m.th
	md := m.st.Model(p.modelID)
	var b strings.Builder
	if md != nil {
		b.WriteString(t.muted.Render(trunc(fmt.Sprintf("%s · %s · %s", md.Repo, humanBytes(md.SizeBytes), orDefault(md.Quant, md.Format)), w)) + "\n\n")
	}
	b.WriteString(t.faint.Render("   "+pad("GPU", 9)+pad("VRAM", 10)+pad("CU/h", 12)+"fit") + "\n")
	for i, g := range m.st.GPUs {
		mark := "  "
		name := pad(g.Name, 9)
		if i == p.sel {
			mark = t.accent.Render("❯ ")
			name = t.title.Render(name)
		}
		fit := t.faint.Render("?")
		if md != nil {
			for _, f := range md.Fits {
				if f.GPU != g.Name {
					continue
				}
				if f.Fits {
					fit = t.ok.Render("✓ " + humanContext(f.MaxContext) + " ctx")
				} else {
					fit = t.err.Render("✗ too small")
				}
				if f.Note != "" {
					fit += t.muted.Render(" " + f.Note)
				}
			}
			if g.Name == md.Recommended {
				fit += t.warn.Render(" ★ recommended")
			}
		}
		line := mark + " " + name + pad(humanMiB(g.VRAMMiB), 10) + pad(cuRate(g.CUPerHour, !g.CUObserved), 12) + fit
		b.WriteString(trunc(line, w) + "\n")
		if g.Unavailable != "" {
			b.WriteString("      " + t.warn.Render(trunc("⚠ "+g.Unavailable, w-6)) + "\n")
		}
	}
	if len(m.st.GPUs) == 0 {
		b.WriteString(t.err.Render("No GPU options reported by the daemon.") + "\n")
	}
	b.WriteString("\n" + checkbox(t, p.highMem) + " high-RAM machine " + t.faint.Render("(h)"))
	if md != nil && md.Drive != api.DrivePresent && m.st.Settings.Storage == api.StorageDrive {
		b.WriteString("\n" + t.muted.Render(wrap("Not in Drive yet: the first start downloads from Hugging Face and saves a copy in the background.", w)))
	}
	return b.String()
}

// ---- logs ----

type logsMsg struct {
	id   string
	text string
	err  error
}

type logsModal struct {
	id, name  string
	vp        viewport.Model
	loading   bool
	loaded    bool
	follow    bool
	lastFetch time.Time
	err       string
}

const logTail = 1000

func newLogsModal(m *model, md *api.Model) *logsModal {
	vp := viewport.New()
	vp.SoftWrap = true
	return &logsModal{id: md.ID, name: md.Name, vp: vp, follow: true}
}

func (l *logsModal) fetch(m *model) tea.Cmd {
	if l.loading {
		return nil
	}
	l.loading = true
	l.lastFetch = m.now
	id, c, ctx := l.id, m.c, m.ctx
	return func() tea.Msg {
		cctx, cancel := context.WithTimeout(ctx, 30*time.Second)
		defer cancel()
		text, err := c.Logs(cctx, id, logTail)
		return logsMsg{id: id, text: text, err: err}
	}
}

func (l *logsModal) onLogs(m *model, msg logsMsg) tea.Cmd {
	if msg.id != l.id {
		return nil
	}
	l.loading = false
	if msg.err != nil {
		l.err = errText(msg.err)
		return nil
	}
	l.err = ""
	l.loaded = true
	text := strings.TrimRight(msg.text, "\n")
	if text == "" {
		text = m.th.faint.Render("(no log output yet)")
	}
	l.vp.SetContent(text)
	if l.follow {
		l.vp.GotoBottom()
	}
	return nil
}

// autoRefresh re-fetches every few seconds while following.
func (l *logsModal) autoRefresh(m *model) tea.Cmd {
	if !l.follow || m.now.Sub(l.lastFetch) < 3*time.Second {
		return nil
	}
	return l.fetch(m)
}

func (l *logsModal) title() string              { return "Logs · " + l.name }
func (l *logsModal) width(_ *model, sw int) int { return sw - 6 }
func (l *logsModal) paste(*model, string)       {}

func (l *logsModal) hints(*model) []key.Binding {
	f := kb("f", "follow")
	if l.follow {
		f = kb("f", "stop following")
	}
	return []key.Binding{kb("↑/↓/pgup/pgdn", "scroll"), kb("g/G", "top/bottom"), f, kb("r", "refresh"), kb("y", "copy"), kb("esc", "close")}
}

func (l *logsModal) key(m *model, k tea.KeyPressMsg) tea.Cmd {
	switch k.String() {
	case "esc", "q", "l":
		m.modal = nil
		return nil
	case "r":
		return l.fetch(m)
	case "f":
		l.follow = !l.follow
		if l.follow {
			l.vp.GotoBottom()
			return l.fetch(m)
		}
		return nil
	case "g", "home":
		l.follow = false
		l.vp.GotoTop()
		return nil
	case "G", "end":
		l.vp.GotoBottom()
		return nil
	case "y":
		return m.copy("the log", l.vp.GetContent())
	}
	var cmd tea.Cmd
	l.vp, cmd = l.vp.Update(k)
	if !l.vp.AtBottom() {
		l.follow = false
	}
	return cmd
}

func (l *logsModal) view(m *model, w, maxH int) string {
	t := m.th
	h := max(3, maxH-1)
	if l.vp.Width() != w || l.vp.Height() != h {
		l.vp.SetWidth(w)
		l.vp.SetHeight(h)
		if l.follow {
			l.vp.GotoBottom()
		} else {
			l.vp.SetYOffset(l.vp.YOffset())
		}
	}
	status := ""
	switch {
	case l.err != "":
		status = t.err.Render("✗ " + l.err)
	case l.loading && !l.loaded:
		status = m.spin.View() + t.muted.Render(" loading…")
	default:
		status = t.faint.Render(fmt.Sprintf("last %d lines · fetched %s · %d%%", logTail, relTime(l.lastFetch, m.now), int(l.vp.ScrollPercent()*100)))
		if l.follow {
			status += t.ok.Render(" · following")
		}
	}
	return block(l.vp.View(), w, h) + "\n" + trunc(status, w)
}
