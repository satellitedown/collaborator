package tray

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
)

func run(phase api.Phase, gpu string) *api.Run {
	return &api.Run{Kind: api.RunServe, Phase: phase, GPU: gpu}
}

func baseState() *api.State {
	return &api.State{
		Setup:    api.SetupStatus{State: api.SetupReady},
		Auth:     api.AuthStatus{State: api.AuthSignedIn},
		Usage:    api.Usage{Balance: 123.44, UpdatedAt: time.Now()},
		Endpoint: api.Endpoint{BaseURL: "http://127.0.0.1:7745/v1", APIKey: "ck"},
	}
}

func TestBuildViewModels(t *testing.T) {
	st := baseState()
	loading := run(api.PhaseLoading, "L4")
	loading.Progress = &api.Progress{Done: 45, Total: 100}
	a100 := run(api.PhaseReady, "A100")
	a100.HighMem = true
	download := &api.Run{Kind: api.RunDownload, Phase: api.PhaseSaving}
	st.Models = []api.Model{
		{ID: "a", Name: "Alpha", Run: run(api.PhaseReady, "L4")},
		{ID: "b", Name: "Beta", Run: loading},
		{ID: "c", Name: "Gamma", Run: run(api.PhaseStopped, "L4")},
		{ID: "d", Name: "Delta", Run: run(api.PhaseFailed, "T4")},
		{ID: "e", Name: "", Download: download},
		{ID: "f", Name: "Big", Run: a100},
	}
	st.Runs = []api.Run{*st.Models[0].Run, *loading, *download, *a100, *st.Models[2].Run}

	v := buildView(st)
	if v.Header != "Collaborator — 3 running · 123.4 CU" {
		t.Errorf("header = %q", v.Header)
	}
	want := []modelRow{
		{ID: "a", Label: "● Alpha — L4 · ready", Active: true, Enabled: true},
		{ID: "b", Label: "◐ Beta — loading model 45%", Active: true, Enabled: true},
		{ID: "c", Label: "○ Gamma", Enabled: true},
		{ID: "d", Label: "○ Delta — failed", Enabled: true},
		{ID: "e", Label: "◐ e — saving to Drive", Enabled: false},
		{ID: "f", Label: "● Big — A100-80 · ready", Active: true, Enabled: true},
	}
	if len(v.Models) != len(want) {
		t.Fatalf("models = %+v", v.Models)
	}
	for i, w := range want {
		if v.Models[i] != w {
			t.Errorf("row %d = %+v, want %+v", i, v.Models[i], w)
		}
	}
	if v.Icon != iconBusy {
		t.Errorf("icon = %v, want busy while a model loads", v.Icon)
	}
	if !v.CanStopAll || !v.CanCopyKey {
		t.Errorf("CanStopAll=%v CanCopyKey=%v", v.CanStopAll, v.CanCopyKey)
	}
}

func TestBuildViewIcon(t *testing.T) {
	st := baseState()
	if v := buildView(st); v.Icon != iconIdle || v.CanStopAll {
		t.Errorf("idle state: icon=%v stopAll=%v", v.Icon, v.CanStopAll)
	}
	st.Models = []api.Model{{ID: "a", Run: run(api.PhaseReady, "L4")}}
	st.Runs = []api.Run{*st.Models[0].Run}
	if v := buildView(st); v.Icon != iconActive {
		t.Errorf("serving state: icon=%v, want active", v.Icon)
	}
}

func TestBuildViewCapsModels(t *testing.T) {
	st := baseState()
	for i := range maxModels + 3 {
		st.Models = append(st.Models, api.Model{ID: fmt.Sprint(i), Name: strings.Repeat("x", 60)})
	}
	v := buildView(st)
	if len(v.Models) != maxModels || v.More != "… 3 more in Collaborator" {
		t.Fatalf("models=%d more=%q", len(v.Models), v.More)
	}
	if n := len([]rune(v.Models[0].Label)); n != len([]rune("○ "))+maxName {
		t.Errorf("long name not truncated: %q (%d runes)", v.Models[0].Label, n)
	}
}

func TestBuildViewActions(t *testing.T) {
	st := baseState()
	st.Actions = []api.Action{
		{ID: "1", Kind: api.ActionDriveConsent, Title: "Allow Google Drive access", URL: "https://consent"},
		{ID: "2", Kind: api.ActionAuthCode, Title: "Sign in", URL: "https://accounts"},
	}
	v := buildView(st)
	if len(v.Actions) != 2 {
		t.Fatalf("actions = %+v", v.Actions)
	}
	if a := v.Actions[0]; a.Label != "⚠ Allow Google Drive access" || a.URL != "https://consent" || !a.Continue {
		t.Errorf("drive consent row = %+v", a)
	}
	// The auth code must be pasted into the TUI, so the row opens it.
	if a := v.Actions[1]; a.Label != "⚠ Sign in from the Collaborator window" || a.URL != "" || a.Continue {
		t.Errorf("auth row = %+v", a)
	}

	st.Actions = nil
	st.Auth.State = api.AuthSignedOut
	if v := buildView(st); len(v.Actions) != 1 || v.Actions[0].URL != "" {
		t.Errorf("signed-out prompt = %+v", v.Actions)
	}
}

func TestBuildViewWithoutUsageOrModels(t *testing.T) {
	st := baseState()
	st.Usage = api.Usage{}
	v := buildView(st)
	if v.Header != "Collaborator — 0 running" {
		t.Errorf("header = %q", v.Header)
	}
	if v.Placeholder == "" {
		t.Error("empty library needs a placeholder row")
	}
}
