package tui

import (
	"image/color"

	"charm.land/bubbles/v2/help"
	"charm.land/lipgloss/v2"
)

// theme is the color palette and derived styles. It is rebuilt when the
// terminal reports its background color.
type theme struct {
	dark bool

	cAccent, cAccent2, cOK, cWarn, cErr, cText, cMuted, cFaint, cSelBg, cChipBg color.Color

	bold, muted, faint, accent, accent2, ok, warn, err lipgloss.Style
	title, brand, label, key                           lipgloss.Style
	tab, tabActive, chip, chipActive                   lipgloss.Style
	box, boxTitle, section, url, cursor                lipgloss.Style
}

func newTheme(dark bool) theme {
	ld := lipgloss.LightDark(dark)
	c := lipgloss.Color
	t := theme{
		dark:     dark,
		cAccent:  ld(c("#6D28D9"), c("#A78BFA")),
		cAccent2: ld(c("#0E7490"), c("#67E8F9")),
		cOK:      ld(c("#15803D"), c("#4ADE80")),
		cWarn:    ld(c("#B45309"), c("#FBBF24")),
		cErr:     ld(c("#B91C1C"), c("#F87171")),
		cText:    ld(c("#1F2937"), c("#E5E7EB")),
		cMuted:   ld(c("#6B7280"), c("#9CA3AF")),
		cFaint:   ld(c("#D1D5DB"), c("#4B5563")),
		cSelBg:   ld(c("#EDE9FE"), c("#2E2A4F")),
		cChipBg:  ld(c("#F3F4F6"), c("#1F2937")),
	}
	s := lipgloss.NewStyle
	t.bold = s().Bold(true).Foreground(t.cText)
	t.muted = s().Foreground(t.cMuted)
	t.faint = s().Foreground(t.cFaint)
	t.accent = s().Foreground(t.cAccent)
	t.accent2 = s().Foreground(t.cAccent2)
	t.ok = s().Foreground(t.cOK)
	t.warn = s().Foreground(t.cWarn)
	t.err = s().Foreground(t.cErr)
	t.title = s().Bold(true).Foreground(t.cAccent)
	t.brand = s().Bold(true).Foreground(ld(c("#FFFFFF"), c("#1E1B4B"))).Background(t.cAccent).Padding(0, 1)
	t.label = s().Foreground(t.cMuted)
	t.key = s().Bold(true).Foreground(t.cAccent2)
	t.tab = s().Foreground(t.cMuted).Padding(0, 1)
	t.tabActive = s().Bold(true).Foreground(t.cAccent).Background(t.cSelBg).Padding(0, 1)
	t.chip = s().Foreground(t.cMuted).Background(t.cChipBg).Padding(0, 1)
	t.chipActive = s().Bold(true).Foreground(ld(c("#FFFFFF"), c("#1E1B4B"))).Background(t.cAccent).Padding(0, 1)
	t.box = s().Border(lipgloss.RoundedBorder()).BorderForeground(t.cAccent).Padding(0, 1)
	t.boxTitle = s().Bold(true).Foreground(t.cAccent)
	t.section = s().Bold(true).Foreground(t.cAccent2)
	t.url = s().Underline(true).Foreground(t.cAccent2)
	t.cursor = s().Reverse(true)
	return t
}

func (t theme) helpStyles() help.Styles {
	h := help.DefaultStyles(t.dark)
	h.ShortKey = t.key
	h.ShortDesc = t.muted
	h.ShortSeparator = t.faint
	h.FullKey = t.key
	h.FullDesc = t.muted
	h.FullSeparator = t.faint
	h.Ellipsis = t.faint
	return h
}
