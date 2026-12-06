package colab

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseUsage(t *testing.T) {
	out := "Current balance: 1,249.57 compute units\nUsage rate: 8.90/hr\nActive assignments: 2\n"
	u, err := ParseUsage(out)
	if err != nil {
		t.Fatal(err)
	}
	if u.Balance != 1249.57 || u.RatePerHour != 8.90 || u.Assignments != 2 {
		t.Fatalf("got %+v", u)
	}
	if _, err := ParseUsage("[colab] Warning: failed to fetch compute-unit info: 500"); err == nil {
		t.Fatal("expected an error for unexpected output")
	}
}

func TestParseSessionsSkipsNoise(t *testing.T) {
	out := strings.Join([]string{
		"[colab] Pruned 1 stale local session(s).",
		"[cb-qwen3-8b-1a2b] m-s-abc123 | Hardware: L4 | Shape: Standard | Variant: GPU",
		"[?] m-s-zzz | Hardware: CPU | Shape: High-RAM | Variant: DEFAULT | Status: IDLE",
		"",
		"[colab] A new version of Colab CLI is available: 0.9.0 (current: 0.8.0)",
	}, "\n")
	ss := ParseSessions(out)
	if len(ss) != 2 {
		t.Fatalf("got %d sessions: %+v", len(ss), ss)
	}
	if ss[0] != (Session{Name: "cb-qwen3-8b-1a2b", Endpoint: "m-s-abc123", Hardware: "L4", Shape: "Standard", Variant: "GPU"}) {
		t.Fatalf("first session %+v", ss[0])
	}
	if ss[1].Name != "?" || ss[1].Shape != "High-RAM" || ss[1].Variant != "DEFAULT" {
		t.Fatalf("second session %+v", ss[1])
	}
	if got := ParseSessions("[colab] No active sessions found on server.\n"); len(got) != 0 {
		t.Fatalf("expected none, got %+v", got)
	}
}

func TestExplainPrefersColabMessageAndDropsBanner(t *testing.T) {
	r := result{
		stdout: "[colab] Creating session 'x'...\n\n[colab] A new version of Colab CLI is available: 0.9.0 (current: 0.8.0)\n[colab] Run 'uv tool install -U google-colab-cli' to update.\n",
		stderr: "Traceback (most recent call last):\n  File \"x\"\ncolab_cli.client.ColabRequestError: 403 Forbidden\n",
	}
	if got := explain(r); got != "colab_cli.client.ColabRequestError: 403 Forbidden" {
		t.Fatalf("explain = %q", got)
	}
	r = result{stderr: "[colab] Allocation refused (precondition failed). This can mean too many active sessions"}
	if got := explain(r); !strings.HasPrefix(got, "Allocation refused") {
		t.Fatalf("explain = %q", got)
	}
}

// fakeCLI writes a shell script standing in for `colab` and returns a CLI.
func fakeCLI(t *testing.T, script string) *CLI {
	t.Helper()
	p := filepath.Join(t.TempDir(), "colab")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"+script), 0o755); err != nil {
		t.Fatal(err)
	}
	return &CLI{Path: p, Config: filepath.Join(t.TempDir(), "sessions.json")}
}

func TestNewMapsRefusals(t *testing.T) {
	c := fakeCLI(t, `echo "[colab] Creating session 'a'..."
echo "[colab] Allocation refused (precondition failed). This can mean too many active sessions." >&2
exit 1
`)
	var ae *AllocError
	if err := c.New(context.Background(), "a", "L4", false); !errors.As(err, &ae) || ae.Kind != AllocCapacity {
		t.Fatalf("want capacity AllocError, got %v", err)
	}
	c = fakeCLI(t, `echo "[colab] Backend rejected accelerator 'H100'. You may not have quota or entitlement for this accelerator on your account." >&2
exit 1
`)
	if err := c.New(context.Background(), "a", "H100", false); !errors.As(err, &ae) || ae.Kind != AllocEntitlement {
		t.Fatalf("want entitlement AllocError, got %v", err)
	}
	c = fakeCLI(t, `printf '[colab] Creating session %s...\n[colab] Session READY.\n' "$5"`)
	if err := c.New(context.Background(), "a", "", false); err != nil {
		t.Fatalf("READY run: %v", err)
	}
}

func TestSignInPromptIsReportedNotHung(t *testing.T) {
	// The real CLI prints the URL on stderr and blocks on input(); with stdin
	// closed it fails, which must surface as ErrAuthRequired.
	c := fakeCLI(t, `printf '\nTo authorize colab-cli, visit this URL in any browser:\n\n  https://accounts.google.com/x\n\n' >&2
printf 'Enter the authorization code: '
read code || { echo "EOFError" >&2; exit 1; }
`)
	if _, err := c.Usage(context.Background()); !errors.Is(err, ErrAuthRequired) {
		t.Fatalf("want ErrAuthRequired, got %v", err)
	}
}

func TestLoginRelaysURLAndCode(t *testing.T) {
	c := fakeCLI(t, `printf '\nTo authorize colab-cli, visit this URL in any browser:\n\n  https://accounts.google.com/o/oauth2/auth?x=1\n\n' >&2
printf 'Enter the authorization code: '
read code
[ "$code" = "4/abc" ] || { echo "invalid_grant" >&2; exit 1; }
echo "Current balance: 200.00 compute units"
echo "Usage rate: 0.00/hr"
echo "Active assignments: 0"
`)
	codes := make(chan string, 1)
	var gotURL string
	u, err := c.Login(context.Background(), func(url string) { gotURL = url; codes <- " 4/abc " }, codes)
	if err != nil {
		t.Fatal(err)
	}
	if gotURL != "https://accounts.google.com/o/oauth2/auth?x=1" || u.Balance != 200 {
		t.Fatalf("url %q usage %+v", gotURL, u)
	}

	codes = make(chan string, 1)
	_, err = c.Login(context.Background(), func(string) { codes <- "wrong" }, codes)
	if err == nil || !strings.Contains(err.Error(), "rejected the code") {
		t.Fatalf("want rejected-code error, got %v", err)
	}
}

func TestDriveMountWaitsForConsent(t *testing.T) {
	c := fakeCLI(t, `printf '\n[colab] REQUIRED: Google Drive Authorization needed.\nPlease visit:\n\nhttps://accounts.google.com/drive?c=1\n\n'
printf 'Press Enter after you have granted access... '
read line
echo "[colab] Credentials propagated. Resuming mount..."
echo "Mounted at /content/drive"
`)
	confirm := make(chan bool, 1)
	var consent string
	err := c.DriveMount(context.Background(), "s", func(u string) { consent = u; confirm <- true }, confirm)
	if err != nil || consent != "https://accounts.google.com/drive?c=1" {
		t.Fatalf("err %v consent %q", err, consent)
	}

	confirm = make(chan bool, 1)
	err = c.DriveMount(context.Background(), "s", func(string) { confirm <- false }, confirm)
	if err == nil {
		t.Fatal("declined consent must fail")
	}
}
