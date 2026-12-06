package tui

import (
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"

	"github.com/satellitedown/collaborator/internal/api"
)

var sizes = []struct{ w, h int }{{80, 24}, {140, 40}}

func TestMainScreensRender(t *testing.T) {
	for _, sz := range sizes {
		m, fd := newTestModel(t, fixtureState(), sz.w, sz.h)
		fd.search = []api.HFModel{
			{ID: "huihui-ai/Qwen3-14B-abliterated-GGUF", Downloads: 120_400, Likes: 310, LastModified: ago(72 * time.Hour), Formats: []string{"gguf"}},
			{ID: "meta-llama/Llama-3.1-8B-Instruct", Downloads: 5_200_000, Likes: 4100, Gated: true, Formats: []string{"safetensors"}},
		}

		s := screen(t, m)
		wantContains(t, s, "collaborator", "ada@example.com", "187.4 CU", "1 running", "Library", "Discover",
			"Qwen3 8B abliterated", "Llama 3.3 70B", "Gemma 3 12B", "serving")
		if sz.w >= 140 {
			wantContains(t, s, "v0.9.0", "http://127.0.0.1:7745/v1", "collaborator/qwen3-8b-abl", "Timeline", "GPU fit", "Idle stop", "in 23m")
		}

		press(t, m, "down")
		s = screen(t, m)
		wantContains(t, s, "fetching model", "Llama 3.3 70B")
		if sz.w >= 140 {
			wantContains(t, s, "12.0 GB / 40.0 GB", "120 MB/s", "3m 53s left")
		}

		press(t, m, "2")
		s = screen(t, m)
		wantContains(t, s, "Abliterated", "Uncensored", "huihui-ai/Qwen3-14B-abliterated-GGUF", "↓120k", "gated")

		press(t, m, "3")
		s = screen(t, m)
		wantContains(t, s, "Active runs", "Colab sessions", "browser-notebook", "other (not ours)", "Events")

		press(t, m, "4")
		s = screen(t, m)
		wantContains(t, s, "Model storage", "Google Drive library", "Idle timeout", "30 min")
		if strings.Contains(s, "sk-collab-0123456789abcdef") {
			t.Error("API key shown unmasked before reveal")
		}

		press(t, m, "?")
		s = screen(t, m)
		wantContains(t, s, "Keyboard shortcuts", "switch tab")
		press(t, m, "esc")
		if m.showHelp {
			t.Error("help overlay did not close")
		}
	}
}

func TestSetupScreensRender(t *testing.T) {
	for _, sz := range sizes {
		st := setupFixture()
		m, _ := newTestModel(t, st, sz.w, sz.h)
		if !m.inSetup {
			t.Fatal("setup view not shown for a fresh install")
		}
		s := screen(t, m)
		wantContains(t, s, "Welcome to collaborator", "Install Colab tools", "installing Google Colab CLI", "Sign in with Google")

		st.Setup = api.SetupStatus{State: api.SetupReady, ColabVersion: "0.4.1"}
		st.Auth.State = api.AuthSigningIn
		st.Actions = []api.Action{{ID: "a1", Kind: api.ActionAuthCode, Title: "Sign in to Google", Message: "Approve access, then paste the code.",
			URL: "https://accounts.google.com/o/oauth2/auth?client_id=1234&scope=colab", NeedsInput: true}}
		st.Version++
		m.applyState(&st)
		s = screen(t, m)
		wantContains(t, s, "accounts.google.com", "Code", "paste the code")
		if m.setup.focus != stepSignIn {
			t.Errorf("focus = %d, want sign-in step after tools became ready", m.setup.focus)
		}
	}
}

func TestOverlaysRender(t *testing.T) {
	for _, sz := range sizes {
		m, fd := newTestModel(t, fixtureState(), sz.w, sz.h)
		fd.logs = "llama-server: loaded model\nsrv: listening on 127.0.0.1:8080\n"

		press(t, m, "down", "down", "enter")
		if _, ok := m.modal.(*gpuPicker); !ok {
			t.Fatalf("enter on a stopped model opened %T, want GPU picker", m.modal)
		}
		s := screen(t, m)
		wantContains(t, s, "Start Gemma 3 12B uncensored", "T4", "L4", "A100", "no A100 available right now", "recommended")
		press(t, m, "esc")

		press(t, m, "l")
		s = screen(t, m)
		wantContains(t, s, "Logs · Gemma 3 12B uncensored", "listening on 127.0.0.1:8080")
		press(t, m, "esc")

		press(t, m, "e")
		s = screen(t, m)
		wantContains(t, s, "Edit Gemma 3 12B uncensored", "Context", "KV cache", "Extra args")
		press(t, m, "esc")

		st := fixtureState()
		st.Version++
		st.Actions = []api.Action{{ID: "dc1", Kind: api.ActionDriveConsent, Title: "Allow Google Drive access",
			Message: "Colab needs permission to mount your Drive.", URL: "https://colab.research.google.com/drive-consent"}}
		m.applyState(&st)
		s = screen(t, m)
		wantContains(t, s, "Allow Google Drive access", "colab.research.google.com/drive-consent", "I approved")
	}
}

func TestConnectingScreen(t *testing.T) {
	m := newModel(t.Context(), api.NewClient("/nonexistent.sock"), Options{Version: "v1"})
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 24})
	s := screen(t, m)
	wantContains(t, s, "Connecting to the collaborator daemon")
	m.Update(pollErrMsg{err: &api.Error{Status: 500, Message: "boom"}})
	s = screen(t, m)
	wantContains(t, s, "Cannot reach the collaborator daemon", "boom")
}

func TestTabSwitching(t *testing.T) {
	m, fd := newTestModel(t, fixtureState(), 100, 30)
	steps := []struct {
		key  string
		want tabID
	}{
		{"2", tabDiscover}, {"3", tabActivity}, {"4", tabSettings}, {"tab", tabLibrary},
		{"shift+tab", tabSettings}, {"1", tabLibrary},
	}
	for _, s := range steps {
		press(t, m, s.key)
		if m.tab != s.want {
			t.Fatalf("after %q tab = %v, want %v", s.key, m.tab, s.want)
		}
	}
	// Entering Discover for the first time runs a search for the first shelf.
	var req api.SearchRequest
	fd.onlyCall(t, "POST", "/v1/search", &req)
	if req.Category != api.Categories[0].Key || !req.GGUFOnly {
		t.Errorf("initial search = %+v, want category %q gguf-only", req, api.Categories[0].Key)
	}
}

func TestStartModelThroughGPUPicker(t *testing.T) {
	m, fd := newTestModel(t, fixtureState(), 100, 30)
	press(t, m, "down", "down") // Gemma: stopped, recommended L4, no preference
	press(t, m, "enter")
	p, ok := m.modal.(*gpuPicker)
	if !ok {
		t.Fatalf("modal = %T, want GPU picker", m.modal)
	}
	if got := m.st.GPUs[p.sel].Name; got != "L4" {
		t.Fatalf("picker preselected %s, want the recommended L4", got)
	}
	press(t, m, "down", "h", "enter")
	if m.modal != nil {
		t.Fatal("picker still open after enter")
	}
	var req api.StartRequest
	fd.onlyCall(t, "POST", "/v1/models/gemma-12b/start", &req)
	if req.GPU != "A100" || req.HighMem == nil || !*req.HighMem {
		t.Errorf("start request = %+v (high_mem %v), want A100 with high-mem", req, req.HighMem)
	}
}

func TestStopServingModelNeedsConfirmation(t *testing.T) {
	m, fd := newTestModel(t, fixtureState(), 100, 30)
	press(t, m, "enter") // first model is serving
	if _, ok := m.modal.(*confirmModal); !ok {
		t.Fatalf("modal = %T, want stop confirmation", m.modal)
	}
	press(t, m, "n")
	if len(fd.callsTo("POST", "/v1/models/qwen3-8b-abl/stop")) != 0 {
		t.Fatal("declining the confirmation still stopped the model")
	}
	press(t, m, "enter", "y")
	fd.onlyCall(t, "POST", "/v1/models/qwen3-8b-abl/stop", nil)
}

func TestActionOverlayResolve(t *testing.T) {
	st := fixtureState()
	st.Actions = []api.Action{
		{ID: "dc1", Kind: api.ActionDriveConsent, Title: "Allow Google Drive access", URL: "https://example.com/consent"},
		{ID: "dc2", Kind: api.ActionDriveConsent, Title: "Allow Drive again", URL: "https://example.com/consent2"},
	}
	m, fd := newTestModel(t, st, 100, 30)
	var opened []string
	m.openURL = func(u string) error { opened = append(opened, u); return nil }

	// The overlay owns the keyboard: tab switching is blocked.
	press(t, m, "o", "2")
	if len(opened) != 1 || opened[0] != "https://example.com/consent" {
		t.Errorf("opened %v, want the consent URL", opened)
	}
	if m.tab != tabLibrary {
		t.Error("key leaked through the action overlay")
	}
	press(t, m, "enter")
	var r api.ResolveRequest
	fd.onlyCall(t, "POST", "/v1/actions/dc1", &r)
	if r.Cancel || r.Input != "" {
		t.Errorf("approve sent %+v, want empty resolve", r)
	}
	// The resolved action is hidden while the daemon catches up; the next shows.
	if a := m.overlayAction(); a == nil || a.ID != "dc2" {
		t.Fatalf("overlay action = %+v, want dc2", a)
	}
	press(t, m, "esc")
	fd.onlyCall(t, "POST", "/v1/actions/dc2", &r)
	if !r.Cancel {
		t.Errorf("esc sent %+v, want cancel", r)
	}
	if m.overlayAction() != nil {
		t.Error("overlay still shown after resolving every action")
	}
}

func TestSetupAuthCodeSubmit(t *testing.T) {
	st := setupFixture()
	st.Setup = api.SetupStatus{State: api.SetupReady}
	st.Auth.State = api.AuthSigningIn
	st.Actions = []api.Action{{ID: "auth1", Kind: api.ActionAuthCode, Title: "Sign in", URL: "https://accounts.google.com/x", NeedsInput: true}}
	m, fd := newTestModel(t, st, 80, 24)
	var opened int
	m.openURL = func(string) error { opened++; return nil }

	press(t, m, "o") // empty input: opens the browser
	if opened != 1 {
		t.Fatalf("o with an empty code opened %d times, want 1", opened)
	}
	press(t, m, "enter") // nothing typed yet: must not resolve
	if len(fd.callsTo("POST", "/v1/actions/auth1")) != 0 {
		t.Fatal("submitted an empty auth code")
	}
	typeText(t, m, "4/0Abc-oq") // 'o' and 'q' are part of the code now
	m.Update(tea.PasteMsg{Content: "XY\n"})
	press(t, m, "enter")
	var r api.ResolveRequest
	fd.onlyCall(t, "POST", "/v1/actions/auth1", &r)
	if r.Input != "4/0Abc-oqXY" {
		t.Errorf("code = %q, want 4/0Abc-oqXY", r.Input)
	}
	if opened != 1 {
		t.Errorf("typing 'o' inside the code opened the browser")
	}
}

func TestSetupStepsAndSkip(t *testing.T) {
	st := setupFixture()
	st.Setup = api.SetupStatus{State: api.SetupMissing}
	m, fd := newTestModel(t, st, 80, 24)
	press(t, m, "enter")
	var body map[string]bool
	fd.onlyCall(t, "POST", "/v1/setup", &body)
	if body["force"] {
		t.Error("first install sent force=true")
	}
	press(t, m, "esc")
	if !m.inSetup {
		t.Fatal("esc left setup before tools were installed and the user signed in")
	}

	st.Setup.State, st.Auth = api.SetupReady, api.AuthStatus{State: api.AuthSignedIn, Account: "ada@example.com"}
	st.Version++
	m.applyState(&st)
	if m.setup.focus != stepHF {
		t.Fatalf("focus = %d, want HF token step once ready", m.setup.focus)
	}
	typeText(t, m, "hf_secret")
	press(t, m, "enter")
	var p api.SettingsPatch
	fd.onlyCall(t, "POST", "/v1/settings", &p)
	if p.HFToken == nil || *p.HFToken != "hf_secret" {
		t.Errorf("settings patch = %+v, want hf token", p)
	}
	if strings.Contains(screen(t, m), "hf_secret") {
		t.Error("HF token echoed on screen")
	}
	press(t, m, "esc")
	if m.inSetup {
		t.Error("esc did not leave a completed setup")
	}
	if m.tab != tabDiscover {
		t.Errorf("empty library should land on Discover, got tab %v", m.tab)
	}
}

func TestDiscoverAddFlow(t *testing.T) {
	m, fd := newTestModel(t, fixtureState(), 120, 36)
	fd.search = []api.HFModel{{ID: "huihui-ai/Qwen3-14B-abliterated-GGUF", Downloads: 1000, Formats: []string{"gguf"}}}
	fd.repos["huihui-ai/Qwen3-14B-abliterated-GGUF"] = &api.RepoDetails{
		ID: "huihui-ai/Qwen3-14B-abliterated-GGUF", Revision: "abc123",
		Variants: []api.Variant{
			{Key: "Q8_0", Format: api.FormatGGUF, SizeBytes: 15e9, Fits: []api.GPUFit{{GPU: "T4"}, {GPU: "L4", Fits: true, MaxContext: 8192}}},
			{Key: "Q4_K_M", Format: api.FormatGGUF, SizeBytes: 9e9, Recommended: true, Fits: []api.GPUFit{{GPU: "T4", Fits: true, MaxContext: 4096}, {GPU: "L4", Fits: true, MaxContext: 32768}}},
		},
		Warnings: []string{"chat template missing tool-call support"},
	}
	press(t, m, "2", "enter")
	vm, ok := m.modal.(*variantModal)
	if !ok {
		t.Fatalf("modal = %T, want variant picker", m.modal)
	}
	if vm.sel != 1 {
		t.Errorf("variant picker selected %d, want the recommended Q4_K_M", vm.sel)
	}
	s := screen(t, m)
	wantContains(t, s, "Q4_K_M", "★", "T4 ✓ 4K", "L4 ✓ 32K", "chat template missing tool-call support")

	press(t, m, "enter")
	if _, ok := m.modal.(*formModal); !ok {
		t.Fatalf("modal = %T, want add confirmation", m.modal)
	}
	typeText(t, m, "Qwen14")
	press(t, m, "down", "down", "space", "enter") // turn "save to Drive" off
	var req api.AddModelRequest
	fd.onlyCall(t, "POST", "/v1/models", &req)
	want := api.AddModelRequest{Repo: "huihui-ai/Qwen3-14B-abliterated-GGUF", Revision: "abc123", Variant: "Q4_K_M", Name: "Qwen14"}
	if req != want {
		t.Errorf("add request = %+v, want %+v", req, want)
	}
	if m.tab != tabLibrary || m.lib.selID != "qwen14" {
		t.Errorf("after add: tab %v sel %q, want library with the new model selected", m.tab, m.lib.selID)
	}
}

func TestAddByRepoIDValidates(t *testing.T) {
	m, fd := newTestModel(t, fixtureState(), 100, 30)
	press(t, m, "2", "a")
	typeText(t, m, "not a repo")
	press(t, m, "enter")
	f, ok := m.modal.(*formModal)
	if !ok || f.err == "" {
		t.Fatalf("invalid repo id accepted (modal %T)", m.modal)
	}
	press(t, m, "ctrl+u")
	m.Update(tea.PasteMsg{Content: "https://huggingface.co/org/model/tree/v2"})
	press(t, m, "enter")
	cs := fd.callsTo("GET", "/v1/repo")
	if len(cs) != 1 {
		t.Fatalf("repo lookups = %d, want 1", len(cs))
	}
	// The fake has no such repo: the error lands in the status line.
	if m.status.kind != stErr || !strings.Contains(m.status.text, "repository not found") {
		t.Errorf("status = %+v, want repo-not-found error", m.status)
	}
}

func TestSettingsEdits(t *testing.T) {
	m, fd := newTestModel(t, fixtureState(), 100, 30)
	press(t, m, "4")
	idle := -1
	for i, r := range setRows {
		if r.label == "Idle timeout" {
			idle = i
		}
	}
	for range idle {
		press(t, m, "down")
	}
	press(t, m, "enter", "ctrl+u")
	typeText(t, m, "4x5") // non-digits are ignored in number fields
	press(t, m, "enter")
	var p api.SettingsPatch
	fd.onlyCall(t, "POST", "/v1/settings", &p)
	if p.IdleTimeoutMinutes == nil || *p.IdleTimeoutMinutes != 45 || p.Port != nil {
		t.Errorf("patch = %+v, want only idle_timeout_minutes=45", p)
	}

	press(t, m, "up") // High-RAM toggle sits right above the idle timeout
	if setRows[m.set.sel].label != "High-RAM machine" {
		t.Fatalf("selected %q, want High-RAM machine", setRows[m.set.sel].label)
	}
	press(t, m, "space")
	cs := fd.callsTo("POST", "/v1/settings")
	if len(cs) != 2 || !strings.Contains(cs[1].Body, `"high_mem":true`) {
		t.Errorf("toggle patch = %+v", cs)
	}

	press(t, m, "v")
	wantContains(t, screen(t, m), "sk-collab-0123456789abcdef")
}

func TestStopForeignSession(t *testing.T) {
	m, fd := newTestModel(t, fixtureState(), 100, 30)
	press(t, m, "3", "down", "s")
	c, ok := m.modal.(*confirmModal)
	if !ok || !strings.Contains(c.message, "not started by collaborator") {
		t.Fatalf("modal = %#v, want foreign-session warning", m.modal)
	}
	press(t, m, "y")
	fd.onlyCall(t, "POST", "/v1/sessions/browser-notebook/stop", nil)
}

func TestEditModelSendsOnlyChanges(t *testing.T) {
	m, fd := newTestModel(t, fixtureState(), 100, 30)
	press(t, m, "e", "down", "down") // context field of the serving Qwen model
	press(t, m, "ctrl+u")
	typeText(t, m, "16384")
	press(t, m, "down", "right", "down")
	typeText(t, m, `--temp 0.6 --system-prompt "be terse"`)
	press(t, m, "enter")
	var p api.ModelPatch
	fd.onlyCall(t, "PATCH", "/v1/models/qwen3-8b-abl", &p)
	if p.Name != nil || p.GPU != nil {
		t.Errorf("unchanged fields sent: %+v", p)
	}
	if p.Context == nil || *p.Context != 16384 {
		t.Errorf("context = %v, want 16384", p.Context)
	}
	if p.KVCacheType == nil || *p.KVCacheType != "f16" {
		t.Errorf("kv cache = %v, want f16", p.KVCacheType)
	}
	if p.ExtraArgs == nil || strings.Join(*p.ExtraArgs, "|") != "--temp|0.6|--system-prompt|be terse" {
		t.Errorf("extra args = %v", p.ExtraArgs)
	}
	if !strings.Contains(m.status.text, "restart") {
		t.Errorf("status %q should tell the user to restart the running model", m.status.text)
	}
}

func TestQuitKeepsModelsRunning(t *testing.T) {
	m, _ := newTestModel(t, fixtureState(), 80, 24)
	_, cmd := m.Update(keyMsg("q"))
	if cmd == nil {
		t.Fatal("q did not quit")
	}
	if _, ok := cmd().(tea.QuitMsg); !ok {
		t.Fatal("q did not quit")
	}
	msg := m.exitMessage()
	if !strings.Contains(msg, "Qwen3 8B abliterated") || !strings.Contains(msg, "still running") {
		t.Errorf("exit message %q should list running models", msg)
	}
}

func TestSmallTerminalsKeepGeometry(t *testing.T) {
	for _, sz := range []struct{ w, h int }{{40, 12}, {60, 18}, {79, 23}, {200, 60}} {
		m, fd := newTestModel(t, fixtureState(), sz.w, sz.h)
		fd.search = []api.HFModel{{ID: "org/a-very-long-repository-name-that-will-not-fit-GGUF", Downloads: 1, Formats: []string{"gguf"}}}
		fd.logs = strings.Repeat("a long log line that needs soft wrapping in narrow terminals ", 4)
		for _, keys := range [][]string{
			{"1"}, {"down"}, {"enter"}, {"esc", "l"}, {"esc", "e"}, {"esc", "2"}, {"/"}, {"esc", "a"},
			{"esc", "3"}, {"4"}, {"enter"}, {"esc", "?"}, {"esc"},
		} {
			press(t, m, keys...)
			screen(t, m)
		}
	}
	m, _ := newTestModel(t, fixtureState(), 30, 8)
	wantContains(t, screen(t, m), "Terminal too small")
}
