package tui

import (
	"strings"
	"unicode"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

// lineInput is a single-line text editor with a block cursor and horizontal
// scrolling.
type lineInput struct {
	value       []rune
	pos         int
	placeholder string
	secret      bool
}

func newInput(placeholder string) lineInput { return lineInput{placeholder: placeholder} }

func (in *lineInput) Value() string { return string(in.value) }

func (in *lineInput) SetValue(s string) {
	in.value = []rune(s)
	in.pos = len(in.value)
}

func (in *lineInput) Reset() { in.value, in.pos = nil, 0 }

// Insert adds text at the cursor; newlines and control characters are dropped
// so pasted codes and URLs stay on one line.
func (in *lineInput) Insert(s string) {
	var add []rune
	for _, r := range s {
		if r == '\t' {
			r = ' '
		}
		if unicode.IsControl(r) {
			continue
		}
		add = append(add, r)
	}
	v := make([]rune, 0, len(in.value)+len(add))
	v = append(v, in.value[:in.pos]...)
	v = append(v, add...)
	v = append(v, in.value[in.pos:]...)
	in.value = v
	in.pos += len(add)
}

// HandleKey applies an editing key and reports whether it was consumed.
func (in *lineInput) HandleKey(k tea.KeyPressMsg) bool {
	switch k.String() {
	case "left", "ctrl+b":
		in.pos = max(0, in.pos-1)
	case "right", "ctrl+f":
		in.pos = min(len(in.value), in.pos+1)
	case "home", "ctrl+a":
		in.pos = 0
	case "end", "ctrl+e":
		in.pos = len(in.value)
	case "backspace", "ctrl+h":
		if in.pos > 0 {
			in.value = append(in.value[:in.pos-1], in.value[in.pos:]...)
			in.pos--
		}
	case "delete", "ctrl+d":
		if in.pos < len(in.value) {
			in.value = append(in.value[:in.pos], in.value[in.pos+1:]...)
		}
	case "ctrl+u":
		in.value = in.value[in.pos:]
		in.pos = 0
	case "ctrl+k":
		in.value = in.value[:in.pos]
	case "ctrl+w", "alt+backspace":
		i := in.pos
		for i > 0 && in.value[i-1] == ' ' {
			i--
		}
		for i > 0 && in.value[i-1] != ' ' {
			i--
		}
		in.value = append(in.value[:i], in.value[in.pos:]...)
		in.pos = i
	case "alt+left", "alt+b":
		for in.pos > 0 && in.value[in.pos-1] == ' ' {
			in.pos--
		}
		for in.pos > 0 && in.value[in.pos-1] != ' ' {
			in.pos--
		}
	case "alt+right", "alt+f":
		for in.pos < len(in.value) && in.value[in.pos] == ' ' {
			in.pos++
		}
		for in.pos < len(in.value) && in.value[in.pos] != ' ' {
			in.pos++
		}
	default:
		if k.Text == "" || k.Mod.Contains(tea.ModCtrl) || k.Mod.Contains(tea.ModAlt) {
			return false
		}
		in.Insert(k.Text)
	}
	return true
}

// View renders the input in width cells. Unfocused inputs show no cursor.
func (in *lineInput) View(t theme, width int, focused bool) string {
	width = max(width, 4)
	if len(in.value) == 0 {
		ph := in.placeholder
		if focused {
			first, rest := " ", ""
			if ph != "" {
				r := []rune(ph)
				first, rest = string(r[0]), string(r[1:])
			}
			return t.cursor.Render(first) + t.faint.Render(ansi.Truncate(rest, width-1, "…"))
		}
		return t.faint.Render(ansi.Truncate(ph, width, "…"))
	}
	shown := in.value
	if in.secret {
		shown = []rune(strings.Repeat("•", len(in.value)))
	}
	// Keep the cursor inside the window.
	avail := width - 1
	start := 0
	if in.pos > avail {
		start = in.pos - avail
	}
	end := min(len(shown), start+avail+1)
	var b strings.Builder
	for i := start; i < end; i++ {
		ch := string(shown[i])
		if focused && i == in.pos {
			b.WriteString(t.cursor.Render(ch))
		} else {
			b.WriteString(t.bold.Render(ch))
		}
	}
	if focused && in.pos >= end {
		b.WriteString(t.cursor.Render(" "))
	}
	return b.String()
}

// bar renders a gradient progress bar of width cells for fraction f in [0,1].
// Negative f renders an indeterminate sweep driven by frame.
func bar(t theme, width int, f float64, frame int) string {
	if width < 3 {
		return ""
	}
	var b strings.Builder
	if f < 0 {
		seg := max(3, width/6)
		span := width + seg
		pos := frame%span - seg
		for i := range width {
			if i >= pos && i < pos+seg {
				b.WriteString(t.accent.Render("━"))
			} else {
				b.WriteString(t.faint.Render("━"))
			}
		}
		return b.String()
	}
	f = min(max(f, 0), 1)
	filled := int(f*float64(width) + 0.5)
	if filled > 0 {
		colors := lipgloss.Blend1D(max(filled, 2), t.cAccent, t.cAccent2)
		for i := range filled {
			b.WriteString(lipgloss.NewStyle().Foreground(colors[i]).Render("━"))
		}
	}
	if filled < width {
		b.WriteString(t.faint.Render(strings.Repeat("━", width-filled)))
	}
	return b.String()
}

// meter renders a small usage bar like "▰▰▰▱▱" for a used/total ratio.
func meter(t theme, width int, used, total float64) string {
	if total <= 0 || width <= 0 {
		return ""
	}
	f := min(max(used/total, 0), 1)
	n := int(f*float64(width) + 0.5)
	st := t.ok
	switch {
	case f > 0.92:
		st = t.err
	case f > 0.75:
		st = t.warn
	}
	return st.Render(strings.Repeat("▰", n)) + t.faint.Render(strings.Repeat("▱", width-n))
}

// trunc cuts a (possibly styled) string to width cells.
func trunc(s string, width int) string {
	if width <= 0 {
		return ""
	}
	return ansi.Truncate(s, width, "…")
}

// pad right-pads a (possibly styled) string to width cells, truncating if needed.
func pad(s string, width int) string {
	w := lipgloss.Width(s)
	if w > width {
		return trunc(s, width)
	}
	return s + strings.Repeat(" ", width-w)
}

// padLeft right-aligns s in width cells.
func padLeft(s string, width int) string {
	w := lipgloss.Width(s)
	if w >= width {
		return trunc(s, width)
	}
	return strings.Repeat(" ", width-w) + s
}

// spread puts left and right on one line of width cells, truncating left.
func spread(left, right string, width int) string {
	rw := lipgloss.Width(right)
	if rw >= width {
		return trunc(right, width)
	}
	lw := width - rw - 1
	return pad(left, lw) + " " + right
}

// block forces s to exactly width×height cells (lines truncated or padded).
func block(s string, width, height int) string {
	if height <= 0 {
		return ""
	}
	lines := strings.Split(s, "\n")
	if len(lines) > height {
		lines = lines[:height]
	}
	for i, l := range lines {
		lines[i] = pad(l, width)
	}
	for len(lines) < height {
		lines = append(lines, strings.Repeat(" ", width))
	}
	return strings.Join(lines, "\n")
}

// scrollLines returns the height-line window of s starting at offset (clamped),
// and the clamped offset.
func scrollLines(s string, height, offset int) (string, int) {
	lines := strings.Split(s, "\n")
	maxOff := max(0, len(lines)-height)
	offset = min(max(offset, 0), maxOff)
	end := min(len(lines), offset+height)
	return strings.Join(lines[offset:end], "\n"), offset
}

// window returns the first visible index so that sel stays within a list
// viewport of size visible, given the previous first index.
func window(sel, first, n, visible int) int {
	if visible <= 0 || n <= visible {
		return 0
	}
	if sel < first {
		first = sel
	}
	if sel >= first+visible {
		first = sel - visible + 1
	}
	return min(max(first, 0), n-visible)
}

// wrap word-wraps plain text to width.
func wrap(s string, width int) string {
	if width < 8 {
		return s
	}
	return lipgloss.Wrap(s, width, " ")
}

// overlay composites box centered on top of base (width×height).
func overlay(base, box string, width, height int) string {
	bw, bh := lipgloss.Width(box), lipgloss.Height(box)
	if bw > width {
		box = block(box, width, bh)
		bw = width
	}
	if bh > height {
		box = block(box, bw, height)
		bh = height
	}
	x, y := max(0, (width-bw)/2), max(0, (height-bh)/2)
	return lipgloss.NewCompositor(
		lipgloss.NewLayer(base),
		lipgloss.NewLayer(box).X(x).Y(y).Z(1),
	).Render()
}

// kv renders "label  value" with an aligned label column.
func kv(t theme, label string, labelW int, value string) string {
	return t.label.Render(pad(label, labelW)) + " " + value
}

// checkbox renders a toggle.
func checkbox(t theme, on bool) string {
	if on {
		return t.ok.Render("[✓]")
	}
	return t.muted.Render("[ ]")
}
