package tui

import (
	"slices"
	"testing"
	"time"
)

func TestParseRepoRef(t *testing.T) {
	cases := []struct {
		in, repo, rev string
		bad           bool
	}{
		{in: "org/name", repo: "org/name"},
		{in: "  org/name@v1.0 ", repo: "org/name", rev: "v1.0"},
		{in: "https://huggingface.co/org/name", repo: "org/name"},
		{in: "https://huggingface.co/org/name/tree/main/sub", repo: "org/name", rev: "main"},
		{in: "huggingface.co/org/name/blob/abc123/model.gguf", repo: "org/name", rev: "abc123"},
		{in: "https://hf.co/org/name?library=gguf#files", repo: "org/name"},
		{in: "", bad: true},
		{in: "justaname", bad: true},
		{in: "https://huggingface.co/org", bad: true},
		{in: "a/b/c", bad: true},
		{in: "org /name", bad: true},
	}
	for _, c := range cases {
		repo, rev, err := parseRepoRef(c.in)
		if c.bad {
			if err == nil {
				t.Errorf("parseRepoRef(%q) = %q, %q; want error", c.in, repo, rev)
			}
			continue
		}
		if err != nil || repo != c.repo || rev != c.rev {
			t.Errorf("parseRepoRef(%q) = %q, %q, %v; want %q, %q", c.in, repo, rev, err, c.repo, c.rev)
		}
	}
}

func TestSplitArgsRoundTrip(t *testing.T) {
	cases := map[string][]string{
		`--a 1 --b "two words"`:      {"--a", "1", "--b", "two words"},
		`--x 'it''s' --y=\"q\"`:      {"--x", "its", `--y="q"`},
		`  --empty "" --tab	x  `:     {"--empty", "", "--tab", "x"},
		`--path 'C:\dir with space'`: {"--path", `C:\dir with space`},
	}
	for in, want := range cases {
		got, err := splitArgs(in)
		if err != nil || !slices.Equal(got, want) {
			t.Errorf("splitArgs(%q) = %q, %v; want %q", in, got, err, want)
			continue
		}
		back, err := splitArgs(joinArgs(got))
		if err != nil || !slices.Equal(back, want) {
			t.Errorf("round trip of %q via %q = %q, %v", in, joinArgs(got), back, err)
		}
	}
	for _, bad := range []string{`--a "open`, `--b 'open`, `trailing\`} {
		if _, err := splitArgs(bad); err == nil {
			t.Errorf("splitArgs(%q) accepted unbalanced input", bad)
		}
	}
}

func TestHumanFormats(t *testing.T) {
	now := time.Date(2026, 12, 1, 12, 0, 0, 0, time.UTC)
	checks := []struct{ got, want string }{
		{humanBytes(999), "999 B"},
		{humanBytes(5_030_000_000), "5.0 GB"},
		{humanBytes(142_000_000_000), "142 GB"},
		{humanContext(32768), "32K"},
		{humanContext(131072), "128K"},
		{humanContext(100000), "98K"},
		{humanContext(1 << 20), "1M"},
		{humanContext(0), "auto"},
		{humanMiB(23034), "22.5 GB"},
		{humanMiB(40960), "40 GB"},
		{humanCount(5_200_000), "5.2M"},
		{humanCount(120_400), "120k"},
		{humanCount(1_000), "1k"},
		{humanDuration(3*time.Minute + 53*time.Second), "3m 53s"},
		{humanDuration(26 * time.Hour), "1d 02h"},
		{relTime(now.Add(-90*time.Second), now), "1m ago"},
		{relTime(now.Add(23*time.Minute), now), "in 23m"},
		{relTime(now.Add(-3*24*time.Hour), now), "3d ago"},
		{relTime(time.Time{}, now), "never"},
		{mask("sk-collab-0123456789abcdef"), "••••••••••••cdef"},
		{cuRate(1.714, true), "~1.71 CU/h"},
	}
	for i, c := range checks {
		if c.got != c.want {
			t.Errorf("case %d: got %q, want %q", i, c.got, c.want)
		}
	}
}

func TestLineInputEditing(t *testing.T) {
	in := newInput("")
	in.Insert("hello world")
	in.HandleKey(keyMsg("left"))
	in.HandleKey(keyMsg("backspace"))
	if got := in.Value(); got != "hello word" {
		t.Fatalf("after backspace: %q", got)
	}
	in.Insert("\x1b[31mX\n")
	if got := in.Value(); got != "hello wor[31mXd" {
		t.Fatalf("control characters were not stripped: %q", got)
	}
	in.HandleKey(keyMsg("ctrl+u"))
	if got := in.Value(); got != "d" {
		t.Fatalf("ctrl+u should delete to line start, got %q", got)
	}
}
