package tui

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"charm.land/bubbles/v2/key"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/satellitedown/collaborator/internal/api"
)

type libraryState struct {
	selID     string
	sel       int
	first     int
	detailOff int
}

func (l *libraryState) reconcile(m *model) {
	models := m.st.Models
	if len(models) == 0 {
		l.sel, l.selID, l.first = 0, "", 0
		return
	}
	if i := slices.IndexFunc(models, func(md api.Model) bool { return md.ID == l.selID }); i >= 0 {
		l.sel = i
	} else {
		l.sel = min(max(l.sel, 0), len(models)-1)
	}
	l.selID = models[l.sel].ID
}

func (l *libraryState) move(m *model, to int) {
	n := len(m.st.Models)
	if n == 0 {
		return
	}
	to = min(max(to, 0), n-1)
	if to != l.sel {
		l.detailOff = 0
	}
	l.sel = to
	l.selID = m.st.Models[to].ID
}

func (m *model) selectedModel() *api.Model {
	if m.st == nil || len(m.st.Models) == 0 {
		return nil
	}
	return m.st.Model(m.lib.selID)
}

func (m *model) libKey(k tea.KeyPressMsg) tea.Cmd {
	l := &m.lib
	md := m.selectedModel()
	switch k.String() {
	case "up", "k":
		l.move(m, l.sel-1)
	case "down", "j":
		l.move(m, l.sel+1)
	case "home", "g":
		l.move(m, 0)
	case "end", "G":
		l.move(m, len(m.st.Models)-1)
	case "pgdown", "ctrl+d", "J":
		l.detailOff += 5
	case "pgup", "ctrl+u", "K":
		l.detailOff = max(0, l.detailOff-5)
	case "enter":
		if md == nil {
			return m.switchTab(tabDiscover)
		}
		if md.Serving() {
			return m.confirmStop(md)
		}
		m.modal = newGPUPicker(m, md)
	case "s":
		if md != nil && md.Serving() {
			return m.confirmStop(md)
		}
	case "d":
		if md == nil {
			return nil
		}
		if dl := md.Download; dl.Active() {
			id := dl.ID
			m.modal = &confirmModal{
				titleText: "Cancel Drive download?",
				message:   fmt.Sprintf("Stop copying %s into Google Drive and release its runtime?", md.Name),
				yes:       "cancel download",
				danger:    true,
				onYes: func(m *model) tea.Cmd {
					return m.op("download canceled", func(ctx context.Context) error { return m.c.CancelRun(ctx, id) })
				},
			}
			return nil
		}
		if md.Drive == api.DrivePresent {
			m.setStatus(stInfo, "%s is already in your Drive library", md.Name)
			return nil
		}
		id, name := md.ID, md.Name
		return m.op("saving "+name+" to Google Drive (runs on a Colab runtime)", func(ctx context.Context) error {
			return m.c.DownloadModel(ctx, id)
		})
	case "e":
		if md != nil {
			m.modal = newEditForm(m, md)
		}
	case "x", "delete":
		if md == nil {
			return nil
		}
		id, name := md.ID, md.Name
		msg := fmt.Sprintf("Remove %s from your library? Files already in Google Drive are kept.", name)
		if md.Serving() {
			msg = fmt.Sprintf("%s is running — removing it stops its runtime first. Files in Google Drive are kept.", name)
		}
		m.modal = &confirmModal{
			titleText: "Remove model?",
			message:   msg,
			yes:       "remove",
			danger:    true,
			onYes: func(m *model) tea.Cmd {
				return m.op("removed "+name, func(ctx context.Context) error { return m.c.RemoveModel(ctx, id) })
			},
		}
	case "l":
		if md != nil {
			lm := newLogsModal(m, md)
			m.modal = lm
			return lm.fetch(m)
		}
	case "c":
		if md != nil {
			return m.copy("model id "+md.ID, md.ID)
		}
	case "C":
		if m.st.Endpoint.BaseURL != "" {
			return m.copy("the endpoint URL", m.st.Endpoint.BaseURL)
		}
	case "a":
		m.tab = tabDiscover
		m.modal = newAddByRepoForm()
		return m.discEnter()
	}
	return nil
}

func (m *model) confirmStop(md *api.Model) tea.Cmd {
	id, name := md.ID, md.Name
	verb := "Stop"
	if md.Run.Phase != api.PhaseReady {
		verb = "Cancel start of"
	}
	m.modal = &confirmModal{
		titleText: verb + " " + name + "?",
		message:   "This releases the Colab runtime and stops compute-unit usage. Requests to " + id + " will fail until it is started again.",
		yes:       "stop",
		danger:    true,
		onYes: func(m *model) tea.Cmd {
			return m.op("stopping "+name, func(ctx context.Context) error { return m.c.StopModel(ctx, id) })
		},
	}
	return nil
}

func (m *model) libHints() []key.Binding {
	md := m.selectedModel()
	if md == nil {
		return []key.Binding{kb("enter", "discover models"), kb("a", "add by repo id")}
	}
	start := kb("enter", "start")
	if md.Serving() {
		start = kb("enter", "stop")
	}
	dl := kb("d", "save to Drive")
	if md.Download.Active() {
		dl = kb("d", "cancel download")
	}
	return []key.Binding{start, dl, kb("e", "edit"), kb("l", "logs"), kb("c", "copy id"), kb("x", "remove")}
}

// ---- view ----

func (m *model) modelGlyph(md *api.Model) string {
	t := m.th
	switch {
	case md.Run.Active() && md.Run.Phase == api.PhaseReady:
		return t.ok.Render("●")
	case md.Run.Active() || md.Download.Active():
		return m.spin.View()
	case md.Run != nil && md.Run.Phase == api.PhaseFailed:
		return t.err.Render("✗")
	case md.Drive == api.DrivePresent:
		return t.accent2.Render("☁")
	}
	return t.muted.Render("○")
}

func runPercent(r *api.Run) string {
	if f := r.Progress.Fraction(); f >= 0 {
		return fmt.Sprintf(" %d%%", int(f*100))
	}
	return ""
}

func (m *model) modelSubtitle(md *api.Model) string {
	t := m.th
	if r := md.Run; r.Active() {
		if r.Phase == api.PhaseReady {
			s := "serving"
			if r.Context > 0 {
				s += " · " + humanContext(r.Context) + " ctx"
			}
			if r.InFlight > 0 {
				s += fmt.Sprintf(" · %d active", r.InFlight)
			}
			return t.ok.Render(s)
		}
		return t.accent.Render(r.Phase.Label() + runPercent(r))
	}
	if d := md.Download; d.Active() {
		return t.accent2.Render(d.Phase.Label() + runPercent(d))
	}
	parts := []string{humanBytes(md.SizeBytes)}
	if md.Quant != "" {
		parts = append(parts, md.Quant)
	} else if md.Format != "" {
		parts = append(parts, md.Format)
	}
	parts = append(parts, humanContext(md.Context)+" ctx")
	return t.muted.Render(strings.Join(parts, " · "))
}

func (m *model) modelGPU(md *api.Model) string {
	t := m.th
	if r := md.Run; r.Active() && r.GPU != "" {
		return t.bold.Render(r.GPU)
	}
	if md.GPU != "" {
		return t.muted.Render(md.GPU)
	}
	if md.Recommended != "" {
		return t.faint.Render(md.Recommended)
	}
	return t.err.Render("no fit")
}

func (m *model) libView(w, h int) string {
	t := m.th
	models := m.st.Models
	if len(models) == 0 {
		msg := t.bold.Render("Your library is empty") + "\n\n" +
			t.muted.Render(wrap("Find a model in Discover (press 2) — e.g. an abliterated Qwen or Llama GGUF — or press a to add one by its Hugging Face repo id.", min(w-4, 60)))
		return lipgloss.Place(w, h, lipgloss.Center, lipgloss.Center, msg)
	}
	var listW, listH, detW, detH int
	sideBySide := w >= 72
	if sideBySide {
		listW = min(max(30, w*2/5), 52)
		listH = h
		detW = w - listW - 3
		detH = h
	} else {
		listW = w
		listH = min(len(models)*2, max(4, h/3))
		detW = w
		detH = h - listH - 1
	}
	list := m.libList(listW, listH)
	md := m.selectedModel()
	detail := ""
	if md != nil {
		detail, m.lib.detailOff = scrollLines(m.modelDetail(md, detW), detH, m.lib.detailOff)
	}
	if sideBySide {
		sep := t.faint.Render(strings.TrimSuffix(strings.Repeat("│\n", h), "\n"))
		return lipgloss.JoinHorizontal(lipgloss.Top, block(list, listW, h), " ", sep, " ", block(detail, detW, h))
	}
	return block(list, w, listH) + "\n" + t.faint.Render(strings.Repeat("─", w)) + "\n" + block(detail, w, detH)
}

func (m *model) libList(w, h int) string {
	t := m.th
	l := &m.lib
	models := m.st.Models
	visible := max(1, h/2)
	l.first = window(l.sel, l.first, len(models), visible)
	var rows []string
	for i := l.first; i < min(len(models), l.first+visible); i++ {
		md := &models[i]
		mark, name := " ", t.bold.Render(md.Name)
		if i == l.sel {
			mark, name = t.accent.Render("▌"), t.title.Render(md.Name)
		}
		line1 := spread(mark+m.modelGlyph(md)+" "+name, m.modelGPU(md), w)
		line2 := mark + "  " + trunc(m.modelSubtitle(md), w-3)
		rows = append(rows, line1, line2)
	}
	if len(models) > visible {
		rows[len(rows)-1] = spread(rows[len(rows)-1], t.faint.Render(fmt.Sprintf("%d/%d", l.sel+1, len(models))), w)
	}
	return strings.Join(rows, "\n")
}

const detailLabelW = 10

// modelDetail renders the full detail pane for md (unclipped; the caller scrolls).
func (m *model) modelDetail(md *api.Model, w int) string {
	t := m.th
	st := m.st
	var b strings.Builder
	line := func(s string) { b.WriteString(trunc(s, w) + "\n") }
	row := func(label, value string) { line(kv(t, label, detailLabelW, value)) }
	section := func(name string) {
		b.WriteString("\n" + t.section.Render(name) + " " + t.faint.Render(strings.Repeat("─", max(0, w-lipgloss.Width(name)-1))) + "\n")
	}

	badge := t.muted.Render("○ stopped")
	switch {
	case md.Run.Active() && md.Run.Phase == api.PhaseReady:
		badge = t.ok.Render("● serving")
	case md.Run.Active():
		badge = m.spin.View() + " " + t.accent.Render(md.Run.Phase.Label())
	case md.Download.Active():
		badge = m.spin.View() + " " + t.accent2.Render(md.Download.Phase.Label())
	case md.Run != nil && md.Run.Phase == api.PhaseFailed:
		badge = t.err.Render("✗ failed")
	}
	line(spread(t.title.Render(md.Name), badge, w))
	repo := md.Repo
	if md.Revision != "" && md.Revision != "main" {
		rev := md.Revision
		if len(rev) > 10 {
			rev = rev[:10]
		}
		repo += "@" + rev
	}
	line(t.muted.Render(repo))
	provider := orDefault(st.OMP.Provider, orDefault(st.Settings.OMPProvider, "collaborator"))
	line(t.label.Render("model ") + t.accent2.Render(md.ID) + t.faint.Render("  ·  OMP ") + t.accent2.Render(provider+"/"+md.ID))

	section("Model")
	format := strings.ToUpper(orDefault(md.Format, "?"))
	if md.Engine != "" {
		format += " · " + md.Engine
	}
	if md.Quant != "" {
		format += " · " + md.Quant
	}
	row("Format", format)
	size := humanBytes(md.SizeBytes)
	if p := humanParams(md.Params); p != "" {
		size += " · " + p + " params"
	}
	if md.Arch != "" {
		size += " · " + md.Arch
	}
	row("Size", size)
	ctx := humanContext(md.Context) + " requested"
	if md.ContextTrain > 0 {
		ctx += " · " + humanContext(md.ContextTrain) + " native"
	}
	row("Context", ctx)
	var feats []string
	if md.Reasoning {
		feats = append(feats, "reasoning")
	}
	if md.Vision {
		feats = append(feats, "vision")
	}
	if md.ToolCalls {
		feats = append(feats, "tool calls")
	}
	if len(feats) > 0 {
		row("Features", t.accent.Render(strings.Join(feats, " · ")))
	}
	if md.KVCacheType != "" {
		row("KV cache", md.KVCacheType)
	}
	if len(md.ExtraArgs) > 0 {
		row("Args", t.muted.Render(joinArgs(md.ExtraArgs)))
	}
	switch md.Drive {
	case api.DrivePresent:
		row("Drive", t.accent2.Render("☁ in your Drive library")+t.faint.Render(" · checked "+relTime(md.DriveCheckedAt, m.now)))
	case api.DriveAbsent:
		row("Drive", t.muted.Render("not in Drive — press d to save a copy (faster starts)"))
	default:
		row("Drive", t.faint.Render("not checked yet"))
	}
	if md.MetaError != "" {
		row("Metadata", t.warn.Render(md.MetaError))
	}

	if r := md.Run; r != nil {
		section("Run")
		m.runDetail(&b, r, w)
	}
	if d := md.Download; d != nil && (d.Active() || d.Phase == api.PhaseFailed) {
		section("Drive download")
		m.runDetail(&b, d, w)
	}

	if len(md.Fits) > 0 {
		section("GPU fit")
		line(t.faint.Render("   " + pad("GPU", 9) + pad("VRAM", 10) + pad("max ctx", 9) + pad("CU/h", 8) + "note"))
		for _, f := range md.Fits {
			mark := t.err.Render("✗")
			if f.Fits {
				mark = t.ok.Render("✓")
			}
			name := pad(f.GPU, 9)
			if f.GPU == md.Recommended {
				mark = t.warn.Render("★")
				name = t.bold.Render(name)
			}
			mc := "—"
			if f.Fits {
				mc = humanContext(f.MaxContext)
			}
			line(" " + mark + " " + name + pad(humanMiB(f.VRAMMiB), 10) + pad(mc, 9) + pad(fmt.Sprintf("%.2f", f.CUPerHour), 8) + t.muted.Render(f.Note))
		}
		if md.Recommended == "" {
			line(t.err.Render("No available GPU fits this model."))
		}
	}
	return strings.TrimRight(b.String(), "\n")
}

// runDetail renders a run's phase, progress, timeline, tasks and telemetry.
func (m *model) runDetail(b *strings.Builder, r *api.Run, w int) {
	t := m.th
	line := func(s string) { b.WriteString(trunc(s, w) + "\n") }
	row := func(label, value string) { line(kv(t, label, detailLabelW, value)) }
	cont := func(value string) { line(strings.Repeat(" ", detailLabelW+1) + value) }

	gpu := r.GPU
	if gpu == "" {
		gpu = "CPU"
	}
	if r.HighMem {
		gpu += " high-RAM"
	}
	var phase string
	switch {
	case r.Phase == api.PhaseReady:
		phase = t.ok.Render("● ready") + t.muted.Render(" on "+gpu+" · since "+relTime(r.ReadyAt, m.now))
	case r.Active():
		phase = m.spin.View() + " " + t.accent.Render(r.Phase.Label()) + t.muted.Render(" on "+gpu+" · started "+relTime(r.CreatedAt, m.now))
	case r.Phase == api.PhaseFailed:
		phase = t.err.Render("✗ failed") + t.muted.Render(" "+relTime(r.EndedAt, m.now))
	default:
		phase = t.muted.Render(r.Phase.Label() + " " + relTime(r.EndedAt, m.now))
	}
	row("Status", phase)
	if r.Message != "" && r.Active() {
		cont(t.muted.Render(r.Message))
	}
	if p := r.Progress; p != nil && r.Active() {
		bw := min(30, max(10, w-detailLabelW-8))
		pct := ""
		if f := p.Fraction(); f >= 0 {
			pct = fmt.Sprintf(" %3d%%", int(f*100))
		}
		label := "Progress"
		if p.Label != "" {
			label = p.Label
		}
		row(trunc(label, detailLabelW), bar(t, bw, p.Fraction(), m.frame)+t.bold.Render(pct))
		cont(t.muted.Render(progressDetail(p)))
	}
	if len(r.Steps) > 0 {
		for i, s := range r.Steps {
			label := ""
			if i == 0 {
				label = "Timeline"
			}
			var mark, dur string
			switch {
			case !s.Ended.IsZero():
				mark = t.ok.Render("✓")
				if s.Phase == api.PhaseFailed {
					mark = t.err.Render("✗")
				}
				dur = humanDuration(s.Ended.Sub(s.Started))
			case r.Active():
				mark = m.spin.View()
				dur = humanDuration(m.now.Sub(s.Started))
			default:
				mark = t.muted.Render("·")
			}
			text := pad(s.Phase.Label(), 19) + t.faint.Render(pad(dur, 8))
			if s.Note != "" {
				text += t.muted.Render(s.Note)
			}
			row(label, mark+" "+text)
		}
	}
	for i, task := range r.Tasks {
		label := ""
		if i == 0 {
			label = "Tasks"
		}
		var mark string
		switch task.State {
		case "running":
			mark = m.spin.View()
		case "done":
			mark = t.ok.Render("✓")
		default:
			mark = t.err.Render("✗")
		}
		text := mark + " " + task.Label
		if task.Progress != nil && task.State == "running" {
			if f := task.Progress.Fraction(); f >= 0 {
				text += " " + bar(t, 12, f, m.frame) + fmt.Sprintf(" %d%%", int(f*100))
			}
			text += t.muted.Render(" " + progressDetail(task.Progress))
		}
		if task.Error != "" {
			text += " " + t.err.Render(task.Error)
		}
		row(label, text)
	}
	if r.Kind == api.RunServe && r.Phase == api.PhaseReady {
		ep := orDefault(r.Endpoint, m.st.Endpoint.BaseURL)
		row("Endpoint", t.accent2.Render(ep)+t.muted.Render("  model ")+t.accent2.Render(r.ModelID))
	}
	if g := r.GPUStats; g != nil && r.Active() {
		s := orDefault(g.Name, gpu) + "  " + meter(t, 10, float64(g.MemoryUsedMiB), float64(g.MemoryTotalMiB)) +
			fmt.Sprintf(" %s / %s", humanMiB(g.MemoryUsedMiB), humanMiB(g.MemoryTotalMiB)) +
			fmt.Sprintf(" · %.0f%% util", g.UtilizationPct)
		row("GPU", s)
	}
	if r.Active() {
		usage := []string{}
		if r.Kind == api.RunServe {
			usage = append(usage, plural(int(r.Requests), "request", "requests"))
			if r.InFlight > 0 {
				usage = append(usage, fmt.Sprintf("%d in flight", r.InFlight))
			}
		}
		if r.CUPerHour > 0 {
			usage = append(usage, cuRate(r.CUPerHour, r.CUApprox))
		}
		usage = append(usage, "up "+humanDuration(m.now.Sub(r.CreatedAt)))
		row("Usage", t.muted.Render(strings.Join(usage, " · ")))
		if !r.IdleStopAt.IsZero() {
			left := r.IdleStopAt.Sub(m.now)
			st := t.muted
			if left < 5*time.Minute {
				st = t.warn
			}
			if left > 0 {
				row("Idle stop", st.Render("in "+humanDuration(left)+" unless used"))
			} else {
				row("Idle stop", t.warn.Render("stopping (idle)"))
			}
		}
	}
	if r.Error != "" {
		for i, l := range strings.Split(wrap(r.Error, max(20, w-detailLabelW-1)), "\n") {
			if i == 0 {
				row("Error", t.err.Render(l))
			} else {
				cont(t.err.Render(l))
			}
		}
	}
}
