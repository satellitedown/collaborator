package tui

import (
	"context"
	"fmt"
	"strings"

	"time"

	"charm.land/bubbles/v2/key"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/satellitedown/collaborator/internal/api"
)

type activityState struct {
	sel int // selected Colab session
}

func (a *activityState) reconcile(m *model) {
	a.sel = min(max(a.sel, 0), max(0, len(m.st.Sessions)-1))
}

func (m *model) actKey(k tea.KeyPressMsg) tea.Cmd {
	a := &m.act
	n := len(m.st.Sessions)
	switch k.String() {
	case "up", "k":
		a.sel = max(0, a.sel-1)
	case "down", "j":
		a.sel = min(max(0, n-1), a.sel+1)
	case "s", "x", "delete":
		if n == 0 {
			return nil
		}
		s := m.st.Sessions[a.sel]
		msg := fmt.Sprintf("Stop Colab session %s (%s)? Any model served from it stops and compute-unit usage ends.", s.Name, orDefault(s.Hardware, "unknown hardware"))
		if !s.Ours {
			msg = fmt.Sprintf("Session %s was not started by collaborator (e.g. a notebook in your browser). Stopping it ends whatever runs there. Continue?", s.Name)
		}
		name := s.Name
		m.modal = &confirmModal{
			titleText: "Stop Colab session?",
			message:   msg,
			yes:       "stop session",
			danger:    true,
			onYes: func(m *model) tea.Cmd {
				return m.op("stopping session "+name, func(ctx context.Context) error { return m.c.StopSession(ctx, name) })
			},
		}
	case "r":
		return m.op("compute-unit balance refreshed", m.c.RefreshUsage)
	}
	return nil
}

func (m *model) actHints() []key.Binding {
	hs := []key.Binding{}
	if len(m.st.Sessions) > 0 {
		hs = append(hs, kb("↑/↓", "session"), kb("s", "stop session"))
	}
	return append(hs, kb("r", "refresh usage"))
}

func (m *model) actView(w, h int) string {
	t := m.th
	st := m.st
	var b strings.Builder
	section := func(name, right string) {
		left := t.section.Render(name)
		b.WriteString(spread(left+" "+t.faint.Render(strings.Repeat("─", max(0, w-lipgloss.Width(left)-lipgloss.Width(right)-2))), right, w) + "\n")
	}

	// Usage summary.
	u := st.Usage
	usage := t.bold.Render(fmt.Sprintf("%.1f CU", u.Balance)) + t.muted.Render(" balance")
	if u.RatePerHour > 0 {
		usage += t.faint.Render(" · ") + t.warn.Render(fmt.Sprintf("%.2f CU/h", u.RatePerHour)) + t.muted.Render(" now")
		if u.Balance > 0 {
			hours := u.Balance / u.RatePerHour
			usage += t.faint.Render(" · ") + t.muted.Render(fmt.Sprintf("≈%s left at this rate", humanDuration(time.Duration(hours*float64(time.Hour)))))
		}
	}
	if !u.UpdatedAt.IsZero() {
		usage += t.faint.Render(" · updated " + relTime(u.UpdatedAt, m.now))
	}
	if u.Error != "" {
		usage += " " + t.err.Render(u.Error)
	}
	b.WriteString(trunc(usage, w) + "\n")

	// Runs.
	runs := st.ActiveRuns()
	section("Active runs", t.muted.Render(fmt.Sprintf("%d", len(runs))))
	if len(runs) == 0 {
		b.WriteString(t.muted.Render("  No active runs — start a model from the Library (1).") + "\n")
	} else {
		wide := w >= 100
		fixed := 2 + 22 + 8 + 9 + 12 + 7
		if wide {
			fixed += 6 + 22
		}
		nameW := min(32, max(12, w-fixed))
		hdr := "  " + pad("MODEL", nameW) + pad("PHASE", 22) + pad("GPU", 8) + pad("UPTIME", 9) + pad("CU/H", 12) + pad("REQ", 7)
		if wide {
			hdr += pad("INFL", 6) + "VRAM"
		}
		b.WriteString(t.faint.Render(trunc(hdr, w)) + "\n")
		for i := range runs {
			r := &runs[i]
			name := r.ModelID
			if md := st.Model(r.ModelID); md != nil {
				name = md.Name
			}
			var phase string
			if r.Phase == api.PhaseReady {
				phase = t.ok.Render(pad("● ready", 22))
			} else {
				label := r.Phase.Label() + runPercent(r)
				if r.Kind == api.RunDownload && r.Phase != api.PhaseSaving {
					label = "↓ " + label
				}
				phase = m.spin.View() + " " + t.accent.Render(pad(label, 20))
			}
			line := "  " + t.bold.Render(pad(name, nameW)) + phase + pad(orDefault(r.GPU, "CPU"), 8) +
				pad(humanDuration(m.now.Sub(r.CreatedAt)), 9) + pad(cuRate(r.CUPerHour, r.CUApprox), 12) +
				pad(humanCount(r.Requests), 7)
			if wide {
				line += pad(fmt.Sprintf("%d", r.InFlight), 6)
				if g := r.GPUStats; g != nil {
					line += meter(t, 6, float64(g.MemoryUsedMiB), float64(g.MemoryTotalMiB)) + " " + humanMiB(g.MemoryUsedMiB) + "/" + humanMiB(g.MemoryTotalMiB)
				}
			}
			b.WriteString(trunc(line, w) + "\n")
		}
	}

	// Sessions.
	section("Colab sessions", t.muted.Render(fmt.Sprintf("%d", len(st.Sessions))))
	if len(st.Sessions) == 0 {
		b.WriteString(t.muted.Render("  No Colab runtimes are assigned to your account.") + "\n")
	} else {
		b.WriteString(t.faint.Render(trunc("  "+pad("NAME", 26)+pad("HARDWARE", 16)+pad("SHAPE", 12)+"OWNER", w)) + "\n")
		for i, s := range st.Sessions {
			mark, name := "  ", pad(s.Name, 26)
			if i == m.act.sel {
				mark, name = t.accent.Render("❯ "), t.title.Render(name)
			}
			owner := t.ok.Render("collaborator")
			if !s.Ours {
				owner = t.warn.Render("other (not ours)")
			}
			b.WriteString(trunc(mark+name+pad(orDefault(s.Hardware, "?"), 16)+pad(orDefault(s.Shape, "standard"), 12)+owner, w) + "\n")
		}
	}

	// Events fill the rest.
	section("Events", "")
	used := strings.Count(b.String(), "\n")
	room := h - used
	ev := st.Events
	if room <= 0 {
		return b.String()
	}
	if len(ev) == 0 {
		b.WriteString(t.muted.Render("  Nothing yet."))
		return b.String()
	}
	if len(ev) > room {
		ev = ev[len(ev)-room:]
	}
	for _, e := range ev {
		var lvl string
		switch e.Level {
		case "error":
			lvl = t.err.Render("✗")
		case "warn":
			lvl = t.warn.Render("!")
		default:
			lvl = t.muted.Render("•")
		}
		ts := e.Time.Local().Format("15:04:05")
		if m.now.Sub(e.Time) > 20*time.Hour {
			ts = e.Time.Local().Format("Jan 02")
		}
		text := e.Text
		if e.ModelID != "" {
			text = t.accent2.Render(e.ModelID) + " " + text
		}
		b.WriteString(trunc("  "+t.faint.Render(ts)+" "+lvl+" "+text, w) + "\n")
	}
	return strings.TrimRight(b.String(), "\n")
}
