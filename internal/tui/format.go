package tui

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
)

// humanBytes formats a byte count with decimal units (as Hugging Face does).
func humanBytes(n int64) string {
	if n < 0 {
		n = 0
	}
	const unit = 1000
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	units := []string{"kB", "MB", "GB", "TB", "PB"}
	v := float64(n)
	i := -1
	for v >= unit && i < len(units)-1 {
		v /= unit
		i++
	}
	if v >= 100 {
		return fmt.Sprintf("%.0f %s", v, units[i])
	}
	return fmt.Sprintf("%.1f %s", v, units[i])
}

// humanMiB formats a MiB amount (VRAM) as GB with at most one decimal.
func humanMiB(mib int) string {
	if mib <= 0 {
		return "—"
	}
	gb := float64(mib) / 1024
	return trimZero(fmt.Sprintf("%.1f", gb)) + " GB"
}

// humanCount abbreviates large counters (1.2M, 34.5k).
func humanCount(n int64) string {
	switch {
	case n >= 1_000_000_000:
		return trimZero(fmt.Sprintf("%.1f", float64(n)/1e9)) + "B"
	case n >= 1_000_000:
		return trimZero(fmt.Sprintf("%.1f", float64(n)/1e6)) + "M"
	case n >= 10_000:
		return fmt.Sprintf("%.0fk", float64(n)/1e3)
	case n >= 1_000:
		return trimZero(fmt.Sprintf("%.1f", float64(n)/1e3)) + "k"
	}
	return strconv.FormatInt(n, 10)
}

// humanParams formats a parameter count (7.6B, 494M).
func humanParams(n int64) string {
	if n <= 0 {
		return ""
	}
	return humanCount(n)
}

func trimZero(s string) string {
	if strings.Contains(s, ".") {
		s = strings.TrimRight(s, "0")
		s = strings.TrimSuffix(s, ".")
	}
	return s
}

// humanContext formats a token count the way model cards do (32K, 128K).
func humanContext(n int) string {
	if n <= 0 {
		return "auto"
	}
	if n < 1024 {
		return strconv.Itoa(n)
	}
	k := float64(n) / 1024
	if k >= 1024 && math.Mod(k, 1024) == 0 {
		return fmt.Sprintf("%.0fM", k/1024)
	}
	return fmt.Sprintf("%.0fK", math.Round(k))
}

// humanDuration renders a short duration such as "1h 02m", "3m 12s", "45s".
func humanDuration(d time.Duration) string {
	if d < 0 {
		d = -d
	}
	d = d.Round(time.Second)
	h := int(d / time.Hour)
	mn := int(d%time.Hour) / int(time.Minute)
	s := int(d%time.Minute) / int(time.Second)
	switch {
	case h >= 24:
		return fmt.Sprintf("%dd %02dh", h/24, h%24)
	case h > 0:
		return fmt.Sprintf("%dh %02dm", h, mn)
	case mn > 0:
		return fmt.Sprintf("%dm %02ds", mn, s)
	}
	return fmt.Sprintf("%ds", s)
}

// relTime renders t relative to now ("3m ago", "in 5m", "just now").
func relTime(t, now time.Time) string {
	if t.IsZero() {
		return "never"
	}
	d := now.Sub(t)
	future := d < 0
	if future {
		d = -d
	}
	var s string
	switch {
	case d < 5*time.Second:
		return "just now"
	case d < time.Minute:
		s = fmt.Sprintf("%ds", int(d/time.Second))
	case d < time.Hour:
		s = fmt.Sprintf("%dm", int(d/time.Minute))
	case d < 48*time.Hour:
		s = fmt.Sprintf("%dh", int(d/time.Hour))
	case d < 60*24*time.Hour:
		s = fmt.Sprintf("%dd", int(d/(24*time.Hour)))
	default:
		if t.Year() == now.Year() {
			return t.Local().Format("Jan 2")
		}
		return t.Local().Format("Jan 2006")
	}
	if future {
		return "in " + s
	}
	return s + " ago"
}

// humanRate formats a progress rate in the progress unit.
func humanRate(p *api.Progress) string {
	if p == nil || p.Rate <= 0 {
		return ""
	}
	if isBytes(p) {
		return humanBytes(int64(p.Rate)) + "/s"
	}
	return trimZero(fmt.Sprintf("%.1f", p.Rate)) + "/s"
}

func isBytes(p *api.Progress) bool { return p.Unit == "" || p.Unit == "bytes" }

// progressAmount renders "1.2 GB / 7.8 GB" (or unitless "3 / 10").
func progressAmount(p *api.Progress) string {
	if p == nil {
		return ""
	}
	if isBytes(p) {
		if p.Total > 0 {
			return humanBytes(p.Done) + " / " + humanBytes(p.Total)
		}
		return humanBytes(p.Done)
	}
	if p.Total > 0 {
		return fmt.Sprintf("%d / %d %s", p.Done, p.Total, p.Unit)
	}
	return fmt.Sprintf("%d %s", p.Done, p.Unit)
}

// progressDetail is "1.2 GB / 7.8 GB · 42 MB/s · 2m 10s left".
func progressDetail(p *api.Progress) string {
	if p == nil {
		return ""
	}
	parts := []string{progressAmount(p)}
	if r := humanRate(p); r != "" {
		parts = append(parts, r)
	}
	if eta := p.ETA(); eta > 0 {
		parts = append(parts, humanDuration(eta)+" left")
	}
	return strings.Join(parts, " · ")
}

// cuRate renders a compute-unit rate, marking approximations with "~".
func cuRate(rate float64, approx bool) string {
	if rate <= 0 {
		return "?"
	}
	s := fmt.Sprintf("%.2f CU/h", rate)
	if approx {
		return "~" + s
	}
	return s
}

func plural(n int, one, many string) string {
	if n == 1 {
		return fmt.Sprintf("%d %s", n, one)
	}
	return fmt.Sprintf("%d %s", n, many)
}

// mask hides a secret, keeping a short recognizable suffix.
func mask(s string) string {
	if s == "" {
		return ""
	}
	r := []rune(s)
	if len(r) <= 8 {
		return strings.Repeat("•", len(r))
	}
	return strings.Repeat("•", 12) + string(r[len(r)-4:])
}

// splitArgs splits a command line into arguments, honoring single and double
// quotes and backslash escapes outside single quotes.
func splitArgs(s string) ([]string, error) {
	var (
		args  []string
		cur   strings.Builder
		inArg bool
		quote rune
		esc   bool
	)
	for _, r := range s {
		switch {
		case esc:
			cur.WriteRune(r)
			esc = false
		case r == '\\' && quote != '\'':
			esc = true
			inArg = true
		case quote != 0:
			if r == quote {
				quote = 0
			} else {
				cur.WriteRune(r)
			}
		case r == '"' || r == '\'':
			quote = r
			inArg = true
		case r == ' ' || r == '\t' || r == '\n':
			if inArg {
				args = append(args, cur.String())
				cur.Reset()
				inArg = false
			}
		default:
			cur.WriteRune(r)
			inArg = true
		}
	}
	if quote != 0 {
		return nil, fmt.Errorf("unterminated %c quote", quote)
	}
	if esc {
		return nil, fmt.Errorf("trailing backslash")
	}
	if inArg {
		args = append(args, cur.String())
	}
	return args, nil
}

// joinArgs is the inverse of splitArgs for display/editing.
func joinArgs(args []string) string {
	out := make([]string, len(args))
	for i, a := range args {
		if a == "" || strings.ContainsAny(a, " \t\"'\\") {
			out[i] = "'" + strings.ReplaceAll(a, "'", `'\''`) + "'"
		} else {
			out[i] = a
		}
	}
	return strings.Join(out, " ")
}

// parseRepoRef accepts "org/name", "org/name@rev" or a huggingface.co URL
// (optionally with /tree/<rev> or /blob/<rev>/...) and returns repo, revision.
func parseRepoRef(s string) (repo, rev string, err error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return "", "", fmt.Errorf("enter a repo id like org/name or a huggingface.co URL")
	}
	for _, p := range []string{"https://", "http://"} {
		s = strings.TrimPrefix(s, p)
	}
	s = strings.TrimPrefix(s, "www.")
	if rest, ok := strings.CutPrefix(s, "huggingface.co/"); ok {
		s = rest
	} else if rest, ok := strings.CutPrefix(s, "hf.co/"); ok {
		s = rest
	}
	if i := strings.IndexAny(s, "?#"); i >= 0 {
		s = s[:i]
	}
	s = strings.Trim(s, "/")
	parts := strings.Split(s, "/")
	if len(parts) >= 4 && (parts[2] == "tree" || parts[2] == "blob" || parts[2] == "resolve") {
		rev = parts[3]
		parts = parts[:2]
	}
	if len(parts) != 2 {
		return "", "", fmt.Errorf("%q is not a Hugging Face repo (expected org/name)", s)
	}
	name := parts[1]
	if at := strings.LastIndex(name, "@"); at > 0 && rev == "" {
		rev = name[at+1:]
		name = name[:at]
	}
	if parts[0] == "" || name == "" || strings.ContainsAny(parts[0]+name, " \t") {
		return "", "", fmt.Errorf("%q is not a Hugging Face repo (expected org/name)", s)
	}
	return parts[0] + "/" + name, rev, nil
}
