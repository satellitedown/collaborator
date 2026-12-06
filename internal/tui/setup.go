package tui

import (
	"context"
	"fmt"
	"strings"

	"charm.land/bubbles/v2/key"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/satellitedown/collaborator/internal/api"
)

const (
	stepTools = iota
	stepSignIn
	stepHF
	stepOMP
	stepContinue
	stepCount
)

type setupState struct {
	focus int
	hf    lineInput
}

// firstOpen is the first step that still needs the user.
func (s *setupState) firstOpen(m *model) int {
	switch {
	case m.st.Setup.State != api.SetupReady:
		return stepTools
	case m.st.Auth.State != api.AuthSignedIn:
		return stepSignIn
	case !m.st.Settings.HFTokenSet:
		return stepHF
	}
	return stepContinue
}

// setupAuthAction is the sign-in action shown inline in the setup view.
func (m *model) setupAuthAction() *api.Action {
	if a := m.pendingAction(); a != nil && a.Kind == api.ActionAuthCode {
		return a
	}
	return nil
}

func (m *model) setupPaste(s string) {
	if m.setupAuthAction() != nil {
		m.actInput.Insert(strings.TrimSpace(s))
		return
	}
	if m.setup.focus == stepHF {
		m.setup.hf.Insert(strings.TrimSpace(s))
	}
}

func (m *model) setupKey(k tea.KeyPressMsg) tea.Cmd {
	st := m.st
	if a := m.setupAuthAction(); a != nil {
		m.setup.focus = stepSignIn
		return m.actionKey(a, k)
	}
	ks := k.String()
	switch ks {
	case "up", "shift+tab":
		m.setup.focus = (m.setup.focus + stepCount - 1) % stepCount
		return nil
	case "down", "tab":
		m.setup.focus = (m.setup.focus + 1) % stepCount
		return nil
	case "esc":
		return m.leaveSetup()
	}
	if m.setup.focus == stepHF {
		if ks == "enter" {
			tok := strings.TrimSpace(m.setup.hf.Value())
			if tok == "" {
				m.setup.focus++
				return nil
			}
			m.setup.hf.Reset()
			return m.opThen("Hugging Face token saved", func(ctx context.Context) error {
				_, err := m.c.UpdateSettings(ctx, api.SettingsPatch{HFToken: &tok})
				return err
			}, func(m *model, err error) tea.Cmd {
				if err == nil && m.setup.focus == stepHF {
					m.setup.focus++
				}
				return nil
			})
		}
		if m.setup.hf.HandleKey(k) {
			return nil
		}
	}
	switch ks {
	case "q":
		return tea.Quit
	case "?":
		m.showHelp = true
		return nil
	case "j":
		m.setup.focus = (m.setup.focus + 1) % stepCount
		return nil
	case "k":
		m.setup.focus = (m.setup.focus + stepCount - 1) % stepCount
		return nil
	case "space":
		if m.setup.focus == stepOMP {
			return m.toggleOMP()
		}
	case "enter":
		switch m.setup.focus {
		case stepTools:
			switch st.Setup.State {
			case api.SetupInstalling:
				m.setStatus(stInfo, "installation in progress…")
			case api.SetupReady:
				m.setup.focus = m.setup.firstOpen(m)
			default:
				force := st.Setup.State == api.SetupError
				return m.op("installing Colab tools…", func(ctx context.Context) error { return m.c.Setup(ctx, force) })
			}
		case stepSignIn:
			switch {
			case st.Setup.State != api.SetupReady:
				m.setStatus(stWarn, "install the Colab tools first (step 1)")
			case st.Auth.State == api.AuthSignedIn:
				m.setup.focus = m.setup.firstOpen(m)
			case st.Auth.State == api.AuthSigningIn:
				m.setStatus(stInfo, "waiting for Google sign-in…")
			default:
				return m.op("sign-in started", m.c.Login)
			}
		case stepOMP:
			return m.toggleOMP()
		case stepContinue:
			return m.leaveSetup()
		}
	}
	return nil
}

func (m *model) leaveSetup() tea.Cmd {
	if needsSetup(m.st) {
		m.setStatus(stWarn, "finish installing the Colab tools and signing in first")
		return nil
	}
	m.inSetup = false
	m.setStatus(stOK, "all set — pick a model in Discover (2) or start one from your Library")
	if len(m.st.Models) == 0 {
		return m.switchTab(tabDiscover)
	}
	return nil
}

func (m *model) toggleOMP() tea.Cmd {
	on := !m.st.Settings.OMPEnabled
	text := "oh-my-pi integration disabled"
	if on {
		text = "oh-my-pi integration enabled"
	}
	return m.op(text, func(ctx context.Context) error {
		_, err := m.c.UpdateSettings(ctx, api.SettingsPatch{OMPEnabled: &on})
		return err
	})
}

func (m *model) setupHints() []key.Binding {
	if a := m.setupAuthAction(); a != nil {
		return m.actionHints(a)
	}
	hints := []key.Binding{kb("↑/↓", "step")}
	switch m.setup.focus {
	case stepTools:
		if m.st.Setup.State != api.SetupReady && m.st.Setup.State != api.SetupInstalling {
			hints = append(hints, kb("enter", "install"))
		}
	case stepSignIn:
		if m.st.Auth.State != api.AuthSignedIn {
			hints = append(hints, kb("enter", "sign in"))
		}
	case stepHF:
		hints = append(hints, kb("enter", "save / skip"))
	case stepOMP:
		hints = append(hints, kb("space", "toggle"))
	case stepContinue:
		hints = append(hints, kb("enter", "continue"))
	}
	if !needsSetup(m.st) {
		hints = append(hints, kb("esc", "skip to app"))
	}
	if m.setup.focus != stepHF {
		hints = append(hints, kb("q", "quit"))
	}
	return hints
}

func (m *model) setupView(w, h int) string {
	t := m.th
	st := m.st
	cw := min(w-4, 84)
	inner := cw - 5
	var b strings.Builder
	b.WriteString(t.title.Render("Welcome to collaborator") + "\n")
	b.WriteString(t.muted.Render(wrap("Run Hugging Face models on Google Colab GPUs and use them locally from OMP and other coding tools.", cw)) + "\n\n")

	step := func(i int, title, state string, body string) {
		marker, ts := "  ", t.bold
		if m.setup.focus == i {
			marker, ts = t.accent.Render("❯ "), t.title
		}
		num := t.muted.Render(fmt.Sprintf("%d ", i+1))
		head := marker + num + ts.Render(title)
		b.WriteString(spread(head, state, cw) + "\n")
		if body != "" {
			for _, l := range strings.Split(body, "\n") {
				b.WriteString("     " + l + "\n")
			}
		}
		b.WriteString("\n")
	}

	// 1. tools
	var toolState, toolBody string
	switch st.Setup.State {
	case api.SetupReady:
		toolState = t.ok.Render("✓ ready")
		ver := st.Setup.ColabVersion
		if ver == "" {
			ver = "installed"
		}
		toolBody = t.muted.Render(trunc("colab "+ver+"  "+st.Setup.ColabPath, inner))
	case api.SetupInstalling:
		toolState = m.spin.View() + " " + t.accent.Render("installing")
		lines := []string{t.bold.Render(trunc(orDefault(st.Setup.Step, "working…"), inner))}
		if p := st.Setup.Progress; p != nil {
			lines = append(lines, bar(t, min(inner, 40), p.Fraction(), m.frame)+" "+t.muted.Render(progressDetail(p)))
		}
		logN := max(1, min(6, h-22))
		logs := st.Setup.Log
		if len(logs) > logN {
			logs = logs[len(logs)-logN:]
		}
		for _, l := range logs {
			lines = append(lines, t.faint.Render(trunc(l, inner)))
		}
		toolBody = strings.Join(lines, "\n")
	case api.SetupError:
		toolState = t.err.Render("✗ failed")
		toolBody = t.err.Render(wrap(st.Setup.Error, inner)) + "\n" + t.muted.Render("press enter to retry")
	default:
		toolState = t.warn.Render("○ not installed")
		if m.setup.focus == stepTools {
			toolBody = t.muted.Render(wrap("Installs uv and Google's Colab CLI into collaborator's own folder — nothing system-wide. Press enter to install.", inner))
		}
	}
	step(stepTools, "Install Colab tools", toolState, toolBody)

	// 2. sign in
	var authState, authBody string
	switch st.Auth.State {
	case api.AuthSignedIn:
		authState = t.ok.Render("✓ " + orDefault(st.Auth.Account, "signed in"))
	case api.AuthSigningIn:
		authState = m.spin.View() + " " + t.accent.Render("signing in")
		if a := m.setupAuthAction(); a != nil {
			authBody = m.actionBody(a, inner)
		} else {
			authBody = t.muted.Render("waiting for Google…")
		}
	case api.AuthError:
		authState = t.err.Render("✗ error")
		authBody = t.err.Render(wrap(st.Auth.Error, inner)) + "\n" + t.muted.Render("press enter to try again")
	default:
		authState = t.warn.Render("○ signed out")
		if a := m.setupAuthAction(); a != nil {
			authBody = m.actionBody(a, inner)
		} else if m.setup.focus == stepSignIn {
			authBody = t.muted.Render(wrap("Opens Google's sign-in page for your Google AI plan account; you paste the code it shows back here.", inner))
		}
	}
	step(stepSignIn, "Sign in with Google", authState, authBody)

	// 3. HF token
	hfState := t.muted.Render("optional")
	if st.Settings.HFTokenSet {
		hfState = t.ok.Render("✓ saved")
	}
	var hfBody string
	if m.setup.focus == stepHF {
		hfBody = t.muted.Render(wrap("Needed only for gated models (Llama, Gemma…). Create one at huggingface.co/settings/tokens.", inner)) + "\n" +
			t.accent.Render("❯ ") + m.setup.hf.View(t, inner-2, true)
	}
	step(stepHF, "Hugging Face token", hfState, hfBody)

	// 4. OMP
	ompState := checkbox(t, st.Settings.OMPEnabled)
	if st.Settings.OMPEnabled {
		ompState += t.ok.Render(" on")
	} else {
		ompState += t.muted.Render(" off")
	}
	step(stepOMP, "oh-my-pi integration", ompState, ompDescription(m, inner))

	// continue
	cont := " Continue → "
	if needsSetup(st) {
		cont = t.chip.Render(cont)
	} else if m.setup.focus == stepContinue {
		cont = t.chipActive.Render(cont)
	} else {
		cont = t.chip.Foreground(t.cAccent).Render(cont)
	}
	marker := "  "
	if m.setup.focus == stepContinue {
		marker = t.accent.Render("❯ ")
	}
	b.WriteString(marker + cont)

	content := strings.TrimRight(b.String(), "\n")
	// Keep the focused step visible on short terminals.
	lines := strings.Split(content, "\n")
	if len(lines) > h-1 {
		focusLine := 0
		for i, l := range lines {
			if strings.Contains(l, "❯") {
				focusLine = i
				break
			}
		}
		content, _ = scrollLines(content, h-1, focusLine-(h-1)/3)
	}
	card := block(content, cw, lipgloss.Height(content))
	return lipgloss.PlaceHorizontal(w, lipgloss.Center, "\n"+card)
}

func ompDescription(m *model, w int) string {
	t := m.th
	o := m.st.OMP
	var lines []string
	provider := orDefault(o.Provider, orDefault(m.st.Settings.OMPProvider, "collaborator"))
	if o.Path != "" {
		lines = append(lines, t.muted.Render(trunc(fmt.Sprintf("writes provider %q to %s", provider, o.Path), w)))
	} else {
		lines = append(lines, t.muted.Render(trunc(fmt.Sprintf("writes provider %q to OMP's models.yml", provider), w)))
	}
	if !o.Detected {
		lines = append(lines, t.warn.Render(trunc("OMP not detected yet — the entry is written once it is installed", w)))
	}
	if o.Error != "" {
		lines = append(lines, t.err.Render(trunc(o.Error, w)))
	}
	return strings.Join(lines, "\n")
}

func orDefault(s, d string) string {
	if s == "" {
		return d
	}
	return s
}
