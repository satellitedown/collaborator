package tui

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"charm.land/bubbles/v2/key"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/satellitedown/collaborator/internal/api"
)

type rowKind int

const (
	rkText rowKind = iota
	rkInt
	rkChoice
	rkToggle
	rkSecret
	rkAction
	rkInfo
)

// setRow is one line of the Settings tab.
type setRow struct {
	section string // section header drawn above the row
	label   string
	kind    rowKind
	hint    string
	value   func(m *model) string // display value
	edit    func(m *model) string // initial input value (text/int)
	choices func(m *model) (values, labels []string)
	current func(m *model) string                // current choice value
	on      func(s *api.Settings) bool           // toggle state
	patch   func(p *api.SettingsPatch, v string) // text/int/choice/secret
	flip    func(p *api.SettingsPatch, v bool)   // toggle
	action  func(m *model) tea.Cmd
}

type settingsState struct {
	sel     int
	off     int
	editing bool
	in      lineInput
	reveal  bool
}

func settingsRows() []setRow {
	return []setRow{
		{
			section: "Storage", label: "Model storage", kind: rkChoice,
			hint: "Drive keeps a copy of each model in Google Drive so starts skip the Hugging Face download",
			choices: func(*model) ([]string, []string) {
				return []string{api.StorageDrive, api.StorageNone}, []string{"Google Drive library", "none (download from HF each start)"}
			},
			current: func(m *model) string { return m.st.Settings.Storage },
			patch:   func(p *api.SettingsPatch, v string) { p.Storage = new(v) },
		},
		{
			label: "Drive folder", kind: rkText, hint: "folder under My Drive that holds the model library",
			value: func(m *model) string { return m.st.Settings.DriveFolder },
			edit:  func(m *model) string { return m.st.Settings.DriveFolder },
			patch: func(p *api.SettingsPatch, v string) { p.DriveFolder = new(v) },
		},
		{
			section: "Runtimes", label: "Default GPU", kind: rkChoice,
			hint:    "used when a model has no GPU preference; auto picks the cheapest GPU that fits",
			choices: func(m *model) ([]string, []string) { return gpuChoices(m.st, "auto (recommended per model)") },
			current: func(m *model) string { return m.st.Settings.DefaultGPU },
			patch:   func(p *api.SettingsPatch, v string) { p.DefaultGPU = new(v) },
		},
		{
			label: "High-RAM machine", kind: rkToggle, hint: "request the high-memory runtime shape by default",
			on:   func(s *api.Settings) bool { return s.HighMem },
			flip: func(p *api.SettingsPatch, v bool) { p.HighMem = &v },
		},
		{
			label: "Idle timeout", kind: rkInt, hint: "minutes without requests before a serving runtime is stopped (0 = never)",
			value: func(m *model) string { return minutes(m.st.Settings.IdleTimeoutMinutes) },
			edit:  func(m *model) string { return strconv.Itoa(m.st.Settings.IdleTimeoutMinutes) },
			patch: func(p *api.SettingsPatch, v string) { n, _ := strconv.Atoi(v); p.IdleTimeoutMinutes = new(n) },
		},
		{
			label: "Orphan timeout", kind: rkInt, hint: "minutes a runtime may live without this daemon (keep-alive cell) before it stops itself",
			value: func(m *model) string { return minutes(m.st.Settings.OrphanTimeoutMinutes) },
			edit:  func(m *model) string { return strconv.Itoa(m.st.Settings.OrphanTimeoutMinutes) },
			patch: func(p *api.SettingsPatch, v string) { n, _ := strconv.Atoi(v); p.OrphanTimeoutMinutes = new(n) },
		},
		{
			label: "Stop on failure", kind: rkToggle, hint: "release the runtime automatically when a start fails (saves compute units)",
			on:   func(s *api.Settings) bool { return s.AutoStopOnFailure },
			flip: func(p *api.SettingsPatch, v bool) { p.AutoStopOnFailure = &v },
		},
		{
			section: "Engines", label: "llama.cpp release", kind: rkText, hint: "release tag with CUDA builds; empty = newest",
			value: func(m *model) string { return orDefault(m.st.Settings.LlamaCppTag, "newest") },
			edit:  func(m *model) string { return m.st.Settings.LlamaCppTag },
			patch: func(p *api.SettingsPatch, v string) { p.LlamaCppTag = new(v) },
		},
		{
			label: "vLLM package", kind: rkText, hint: "pip requirement installed for safetensors models (e.g. vllm==0.11.0)",
			value: func(m *model) string { return orDefault(m.st.Settings.VLLMPackage, "vllm") },
			edit:  func(m *model) string { return m.st.Settings.VLLMPackage },
			patch: func(p *api.SettingsPatch, v string) { p.VLLMPackage = new(v) },
		},
		{
			section: "Local endpoint", label: "Base URL", kind: rkAction, hint: "OpenAI-compatible; enter copies it",
			value: func(m *model) string {
				e := m.st.Endpoint
				if !e.Listening {
					return m.th.err.Render(orDefault(e.Error, "not listening"))
				}
				return m.th.accent2.Render(e.BaseURL)
			},
			action: func(m *model) tea.Cmd { return m.copy("the endpoint URL", m.st.Endpoint.BaseURL) },
		},
		{
			label: "API key", kind: rkAction, hint: "send as Authorization: Bearer <key>; v reveals, enter copies",
			value: func(m *model) string {
				if m.set.reveal {
					return m.st.Endpoint.APIKey
				}
				return mask(m.st.Endpoint.APIKey)
			},
			action: func(m *model) tea.Cmd { return m.copy("the API key", m.st.Endpoint.APIKey) },
		},
		{
			label: "Port", kind: rkInt, hint: "local router port (restarts the router)",
			value: func(m *model) string { return strconv.Itoa(m.st.Settings.Port) },
			edit:  func(m *model) string { return strconv.Itoa(m.st.Settings.Port) },
			patch: func(p *api.SettingsPatch, v string) { n, _ := strconv.Atoi(v); p.Port = new(n) },
		},
		{
			section: "Hugging Face", label: "Access token", kind: rkSecret,
			hint: "for gated models; enter to replace, save an empty value to clear",
			value: func(m *model) string {
				if m.st.Settings.HFTokenSet {
					return m.th.ok.Render("✓ set")
				}
				return m.th.muted.Render("not set")
			},
			edit:  func(*model) string { return "" },
			patch: func(p *api.SettingsPatch, v string) { p.HFToken = new(v) },
		},
		{
			section: "oh-my-pi", label: "Integration", kind: rkToggle,
			hint: "keep a provider entry for your models in OMP's models.yml",
			on:   func(s *api.Settings) bool { return s.OMPEnabled },
			flip: func(p *api.SettingsPatch, v bool) { p.OMPEnabled = &v },
		},
		{
			label: "Provider name", kind: rkText, hint: "models appear in OMP as <provider>/<model id>",
			value: func(m *model) string { return m.st.Settings.OMPProvider },
			edit:  func(m *model) string { return m.st.Settings.OMPProvider },
			patch: func(p *api.SettingsPatch, v string) { p.OMPProvider = new(v) },
		},
		{
			label: "Status", kind: rkAction, hint: "enter rewrites the OMP provider entry now",
			value: func(m *model) string {
				o := m.st.OMP
				t := m.th
				switch {
				case o.Error != "":
					return t.err.Render("✗ " + o.Error)
				case !o.Enabled:
					return t.muted.Render("disabled")
				case !o.Detected:
					return t.warn.Render("OMP not detected")
				case o.SyncedAt.IsZero():
					return t.muted.Render("not synced yet · " + o.Path)
				}
				return t.ok.Render("✓ synced "+relTime(o.SyncedAt, m.now)) + t.muted.Render(" · "+o.Path) +
					t.faint.Render(fmt.Sprintf(" · %d models", len(o.ModelRefs)))
			},
			action: func(m *model) tea.Cmd { return m.op("oh-my-pi provider synced", m.c.SyncOMP) },
		},
		{
			section: "Account", label: "Google", kind: rkAction,
			hint: "enter signs out (or starts sign-in)",
			value: func(m *model) string {
				if m.st.Auth.State == api.AuthSignedIn {
					return m.th.ok.Render("● ") + orDefault(m.st.Auth.Account, "signed in")
				}
				return m.th.warn.Render("signed out")
			},
			action: func(m *model) tea.Cmd {
				if m.st.Auth.State != api.AuthSignedIn {
					return m.op("sign-in started", m.c.Login)
				}
				m.modal = &confirmModal{
					titleText: "Sign out of Google?",
					message:   "collaborator can't start or manage Colab runtimes until you sign in again. Running models keep running.",
					yes:       "sign out",
					danger:    true,
					onYes:     func(m *model) tea.Cmd { return m.op("signed out", m.c.Logout) },
				}
				return nil
			},
		},
		{
			section: "Advanced", label: "Colab CLI path", kind: rkText,
			hint: "use a specific colab executable; empty = the managed install",
			value: func(m *model) string {
				return orDefault(m.st.Settings.ColabCLIPath, "managed ("+orDefault(m.st.Setup.ColabPath, "not installed")+")")
			},
			edit:  func(m *model) string { return m.st.Settings.ColabCLIPath },
			patch: func(p *api.SettingsPatch, v string) { p.ColabCLIPath = new(v) },
		},
		{
			label: "Colab tools", kind: rkAction, hint: "enter reinstalls uv and the Colab CLI",
			value: func(m *model) string {
				s := m.st.Setup
				switch s.State {
				case api.SetupInstalling:
					return m.spin.View() + " " + orDefault(s.Step, "installing")
				case api.SetupError:
					return m.th.err.Render("✗ " + s.Error)
				case api.SetupReady:
					return m.th.ok.Render("✓ ") + "colab " + s.ColabVersion
				}
				return m.th.warn.Render("not installed")
			},
			action: func(m *model) tea.Cmd {
				return m.op("reinstalling Colab tools…", func(ctx context.Context) error { return m.c.Setup(ctx, true) })
			},
		},
	}
}

var setRows = settingsRows()

func minutes(n int) string {
	if n <= 0 {
		return "never"
	}
	return fmt.Sprintf("%d min", n)
}

func (m *model) settingsPaste(s string) {
	if m.set.editing {
		m.set.in.Insert(strings.TrimSpace(s))
	}
}

func (m *model) savePatch(okText string, p api.SettingsPatch) tea.Cmd {
	return m.op(okText, func(ctx context.Context) error {
		_, err := m.c.UpdateSettings(ctx, p)
		return err
	})
}

func (m *model) settingsKey(k tea.KeyPressMsg) tea.Cmd {
	s := &m.set
	row := &setRows[s.sel]
	ks := k.String()
	if s.editing {
		switch ks {
		case "esc":
			s.editing = false
			return nil
		case "enter":
			v := strings.TrimSpace(s.in.Value())
			if row.kind == rkInt {
				n, err := strconv.Atoi(v)
				if err != nil || n < 0 || (row.label == "Port" && (n < 1 || n > 65535)) {
					m.setStatus(stErr, "%s: enter a valid number", strings.ToLower(row.label))
					return nil
				}
			}
			s.editing = false
			var p api.SettingsPatch
			row.patch(&p, v)
			okText := strings.ToLower(row.label) + " saved"
			if row.kind == rkSecret && v == "" {
				okText = "Hugging Face token cleared"
			}
			return m.savePatch(okText, p)
		}
		if row.kind == rkInt && k.Text != "" && (k.Text < "0" || k.Text > "9") {
			return nil
		}
		s.in.HandleKey(k)
		return nil
	}
	switch ks {
	case "up", "k":
		s.sel = max(0, s.sel-1)
	case "down", "j":
		s.sel = min(len(setRows)-1, s.sel+1)
	case "home", "g":
		s.sel = 0
	case "end", "G":
		s.sel = len(setRows) - 1
	case "v":
		s.reveal = !s.reveal
	case "c":
		if m.st.Endpoint.APIKey != "" {
			return m.copy("the API key", m.st.Endpoint.APIKey)
		}
	case "o":
		return m.op("oh-my-pi provider synced", m.c.SyncOMP)
	case "left", "h", "right", "l", "enter", "space":
		back := ks == "left" || ks == "h"
		switch row.kind {
		case rkChoice:
			vals, labels := row.choices(m)
			cur := row.current(m)
			i := 0
			for j, v := range vals {
				if v == cur {
					i = j
				}
			}
			if back {
				i = (i + len(vals) - 1) % len(vals)
			} else {
				i = (i + 1) % len(vals)
			}
			var p api.SettingsPatch
			row.patch(&p, vals[i])
			return m.savePatch(strings.ToLower(row.label)+": "+labels[i], p)
		case rkToggle:
			v := !row.on(&m.st.Settings)
			var p api.SettingsPatch
			row.flip(&p, v)
			state := "off"
			if v {
				state = "on"
			}
			return m.savePatch(strings.ToLower(row.label)+" "+state, p)
		case rkText, rkInt, rkSecret:
			if ks != "enter" {
				return nil
			}
			s.editing = true
			s.in = newInput(row.hint)
			s.in.secret = row.kind == rkSecret
			s.in.SetValue(row.edit(m))
		case rkAction:
			if ks == "enter" {
				return row.action(m)
			}
		}
	}
	return nil
}

func (m *model) settingsHints() []key.Binding {
	if m.set.editing {
		return []key.Binding{kb("enter", "save"), kb("esc", "cancel")}
	}
	row := &setRows[m.set.sel]
	hs := []key.Binding{kb("↑/↓", "select")}
	switch row.kind {
	case rkChoice:
		hs = append(hs, kb("←/→", "change"))
	case rkToggle:
		hs = append(hs, kb("space", "toggle"))
	case rkText, rkInt, rkSecret:
		hs = append(hs, kb("enter", "edit"))
	case rkAction:
		hs = append(hs, kb("enter", "run"))
	}
	return append(hs, kb("v", "reveal key"), kb("o", "sync OMP"))
}

func (m *model) settingsView(w, h int) string {
	t := m.th
	s := &m.set
	labelW := 20
	var lines []string
	selLine := 0
	for i := range setRows {
		row := &setRows[i]
		if row.section != "" {
			if len(lines) > 0 {
				lines = append(lines, "")
			}
			lines = append(lines, t.section.Render(row.section))
		}
		mark, label := "  ", t.label.Render(pad(row.label, labelW))
		if i == s.sel {
			mark, label = t.accent.Render("❯ "), t.accent.Render(pad(row.label, labelW))
			selLine = len(lines)
		}
		vw := w - labelW - 3
		var val string
		switch {
		case i == s.sel && s.editing:
			val = s.in.View(t, vw, true)
		case row.kind == rkChoice:
			vals, labels := row.choices(m)
			cur := row.current(m)
			val = cur
			for j, v := range vals {
				if v == cur {
					val = labels[j]
				}
			}
			val = t.bold.Render(val)
			if i == s.sel {
				val = t.accent.Render("‹ ") + val + t.accent.Render(" ›")
			}
		case row.kind == rkToggle:
			on := row.on(&m.st.Settings)
			val = checkbox(t, on)
			if on {
				val += t.ok.Render(" on")
			} else {
				val += t.muted.Render(" off")
			}
		default:
			val = row.value(m)
			if row.kind == rkText || row.kind == rkInt {
				val = t.bold.Render(val)
			}
		}
		lines = append(lines, trunc(mark+label+" "+val, w))
	}
	hint := t.muted.Render(trunc(setRows[s.sel].hint, w-2))
	listH := max(1, h-2)
	s.off = window(selLine, s.off, len(lines), listH)
	list := strings.Join(lines[s.off:min(len(lines), s.off+listH)], "\n")
	return block(list, w, listH) + "\n" + t.faint.Render(strings.Repeat("─", w)) + "\n" + lipgloss.NewStyle().PaddingLeft(2).Render(hint)
}
