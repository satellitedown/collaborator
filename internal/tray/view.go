package tray

import (
	"fmt"
	"strings"

	"github.com/satellitedown/collaborator/internal/api"
)

// Menu pool sizes: systray items cannot be reordered, so a fixed number of
// slots is created up front and shown/hidden as the state changes.
const (
	maxModels  = 12
	maxActions = 4
	maxName    = 40
)

// iconKind selects the tray icon variant.
type iconKind int

const (
	iconIdle   iconKind = iota // nothing running
	iconActive                 // at least one model serving
	iconBusy                   // a runtime is starting, stopping or copying
	iconCount
)

// modelRow is one library model in the menu.
type modelRow struct {
	ID    string
	Label string
	// Active rows hold a runtime and open a submenu (copy endpoint, stop);
	// inactive rows start the model when clicked.
	Active bool
	// Enabled is false while the model is busy with a non-serve run.
	Enabled bool
}

// actionRow is a pending user action.
type actionRow struct {
	ID    string
	Label string
	URL   string // opened on click; empty opens the Collaborator window
	// Continue shows "Continue — I approved access" (drive consent).
	Continue bool
}

// view is everything the menu shows for one daemon state.
type view struct {
	Header      string
	Placeholder string // shown instead of the model list when it is empty
	Models      []modelRow
	More        string // "… N more in Collaborator" when the list is capped
	Actions     []actionRow
	Icon        iconKind
	CanCopyKey  bool
	CanStopAll  bool
}

// unavailableView is shown while the daemon cannot be reached.
func unavailableView() view {
	return view{
		Header:      "Collaborator daemon unavailable",
		Placeholder: "Retrying…",
	}
}

func buildView(st *api.State) view {
	var v view
	running := 0
	busy, active := false, false
	for _, r := range st.Runs {
		if !r.Active() {
			continue
		}
		if r.Kind == api.RunServe {
			running++
		}
		if r.Kind == api.RunServe && r.Phase == api.PhaseReady {
			active = true
		} else {
			busy = true
		}
	}
	switch {
	case busy:
		v.Icon = iconBusy
	case active:
		v.Icon = iconActive
	}

	v.Header = fmt.Sprintf("Collaborator — %d running", running)
	if !st.Usage.UpdatedAt.IsZero() || st.Usage.Balance != 0 {
		v.Header += fmt.Sprintf(" · %.1f CU", st.Usage.Balance)
	}

	for i := range st.Models {
		m := &st.Models[i]
		if m.Serving() {
			v.CanStopAll = true
		}
		if len(v.Models) == maxModels {
			continue
		}
		v.Models = append(v.Models, modelRowFor(m))
	}
	if n := len(st.Models) - len(v.Models); n > 0 {
		v.More = fmt.Sprintf("… %d more in Collaborator", n)
	}
	if len(st.Models) == 0 {
		v.Placeholder = "No models yet — add one in Collaborator"
	}

	switch {
	case st.Setup.State == api.SetupInstalling:
		v.Actions = append(v.Actions, actionRow{Label: "◐ Installing the Colab tools…"})
	case st.Setup.State == api.SetupMissing || st.Setup.State == api.SetupError:
		v.Actions = append(v.Actions, actionRow{Label: "⚠ Finish setup in the Collaborator window"})
	case st.Auth.State == api.AuthSignedOut || st.Auth.State == api.AuthError:
		if !hasAction(st.Actions, api.ActionAuthCode) {
			v.Actions = append(v.Actions, actionRow{Label: "⚠ Sign in to Google from the Collaborator window"})
		}
	}
	for _, a := range st.Actions {
		if len(v.Actions) == maxActions {
			break
		}
		row := actionRow{ID: a.ID, Label: "⚠ " + a.Title, URL: a.URL}
		switch a.Kind {
		case api.ActionAuthCode:
			row.Label = "⚠ Sign in from the Collaborator window"
			row.URL = ""
		case api.ActionDriveConsent:
			row.Continue = true
		}
		if row.Label == "⚠ " {
			row.Label = "⚠ Action needed"
		}
		v.Actions = append(v.Actions, row)
	}

	v.CanCopyKey = st.Endpoint.APIKey != ""
	return v
}

func hasAction(actions []api.Action, kind string) bool {
	for _, a := range actions {
		if a.Kind == kind {
			return true
		}
	}
	return false
}

func modelRowFor(m *api.Model) modelRow {
	name := truncate(m.Name, maxName)
	if name == "" {
		name = truncate(m.ID, maxName)
	}
	row := modelRow{ID: m.ID, Enabled: true}
	switch r := m.Run; {
	case r.Active() && r.Phase == api.PhaseReady:
		row.Active = true
		row.Label = fmt.Sprintf("● %s — %s · ready", name, gpuLabel(r))
	case r.Active():
		row.Active = true
		row.Label = fmt.Sprintf("◐ %s — %s", name, phaseText(r))
	case m.Download.Active():
		row.Enabled = false
		row.Label = fmt.Sprintf("◐ %s — %s", name, phaseText(m.Download))
	case r != nil && r.Phase == api.PhaseFailed:
		row.Label = fmt.Sprintf("○ %s — failed", name)
	default:
		row.Label = "○ " + name
	}
	return row
}

// phaseText is the phase label with a percentage when progress is known.
func phaseText(r *api.Run) string {
	s := r.Phase.Label()
	if f := r.Progress.Fraction(); f >= 0 {
		s += fmt.Sprintf(" %d%%", int(f*100))
	}
	return s
}

func gpuLabel(r *api.Run) string {
	switch {
	case r.GPU == "":
		return "CPU"
	case r.GPU == "A100" && r.HighMem:
		return "A100-80"
	}
	return r.GPU
}

func truncate(s string, n int) string {
	s = strings.TrimSpace(s)
	rs := []rune(s)
	if len(rs) <= n {
		return s
	}
	return string(rs[:n-1]) + "…"
}
