package tui

import (
	"context"
	"fmt"
	"strings"
	"time"

	"charm.land/bubbles/v2/key"
	tea "charm.land/bubbletea/v2"

	"github.com/satellitedown/collaborator/internal/api"
)

const (
	debounceDelay = 350 * time.Millisecond
	searchLimit   = 60
)

var sortModes = []string{"downloads", "likes", "trending", "updated"}

type discFocus int

const (
	discFocusList discFocus = iota
	discFocusSearch
)

type discoverState struct {
	cat         int
	sort        int
	search      lineInput
	focus       discFocus
	visited     bool
	typed       int // debounce generation
	seq         int // search generation
	loading     bool
	results     []api.HFModel
	err         string
	sel, first  int
	repoLoading string
}

type (
	searchMsg struct {
		seq     int
		results []api.HFModel
		err     error
	}
	repoMsg struct {
		repo    string
		details *api.RepoDetails
		err     error
	}
	debounceMsg struct{ gen int }
)

func newDiscoverState() discoverState {
	return discoverState{search: newInput("search Hugging Face (e.g. qwen3 coder)")}
}

func (d *discoverState) reconcile(*model) {
	d.sel = min(max(d.sel, 0), max(0, len(d.results)-1))
}

func (m *model) discEnter() tea.Cmd {
	if m.disc.visited {
		return nil
	}
	m.disc.visited = true
	return m.search()
}

func (m *model) search() tea.Cmd {
	d := &m.disc
	d.seq++
	d.loading = true
	d.err = ""
	cat := api.Categories[d.cat]
	req := api.SearchRequest{
		Query:    strings.TrimSpace(d.search.Value()),
		Category: cat.Key,
		GGUFOnly: cat.GGUFOnly,
		Sort:     sortModes[d.sort],
		Limit:    searchLimit,
	}
	seq, c, ctx := d.seq, m.c, m.ctx
	return tea.Batch(m.startSpinner(), func() tea.Msg {
		cctx, cancel := context.WithTimeout(ctx, time.Minute)
		defer cancel()
		res, err := c.Search(cctx, req)
		return searchMsg{seq: seq, results: res, err: err}
	})
}

func (m *model) onSearch(msg searchMsg) tea.Cmd {
	d := &m.disc
	if msg.seq != d.seq {
		return nil
	}
	d.loading = false
	if msg.err != nil {
		d.err = errText(msg.err)
		return nil
	}
	d.results = msg.results
	d.sel, d.first = 0, 0
	return nil
}

func (m *model) onDebounce(msg debounceMsg) tea.Cmd {
	if msg.gen != m.disc.typed {
		return nil
	}
	return m.search()
}

func (m *model) inspect(repo, rev string) tea.Cmd {
	m.disc.repoLoading = repo
	m.setStatus(stInfo, "inspecting %s…", repo)
	c, ctx := m.c, m.ctx
	return tea.Batch(m.startSpinner(), func() tea.Msg {
		cctx, cancel := context.WithTimeout(ctx, time.Minute)
		defer cancel()
		d, err := c.Repo(cctx, repo, rev)
		return repoMsg{repo: repo, details: d, err: err}
	})
}

func (m *model) onRepo(msg repoMsg) tea.Cmd {
	if msg.repo != m.disc.repoLoading {
		return nil
	}
	m.disc.repoLoading = ""
	if msg.err != nil {
		m.setStatus(stErr, "%s: %s", msg.repo, errText(msg.err))
		return nil
	}
	m.status = status{}
	m.modal = newVariantModal(msg.details)
	return nil
}

func (m *model) discPaste(s string) {
	if m.disc.focus != discFocusSearch {
		m.disc.focus = discFocusSearch
	}
	m.disc.search.Insert(strings.TrimSpace(s))
	m.disc.typed++
}

func (m *model) discKey(k tea.KeyPressMsg) tea.Cmd {
	d := &m.disc
	ks := k.String()
	if d.focus == discFocusSearch {
		switch ks {
		case "esc":
			d.focus = discFocusList
			return nil
		case "enter":
			d.focus = discFocusList
			d.typed++
			return m.search()
		case "down", "up", "tab":
			d.focus = discFocusList
			return nil
		}
		before := d.search.Value()
		d.search.HandleKey(k)
		if d.search.Value() != before {
			d.typed++
			gen := d.typed
			return tea.Tick(debounceDelay, func(time.Time) tea.Msg { return debounceMsg{gen} })
		}
		return nil
	}
	n := len(d.results)
	switch ks {
	case "/":
		d.focus = discFocusSearch
	case "esc":
		if d.search.Value() != "" {
			d.search.Reset()
			return m.search()
		}
	case "left", "h", "[":
		d.cat = (d.cat + len(api.Categories) - 1) % len(api.Categories)
		return m.search()
	case "right", "l", "]":
		d.cat = (d.cat + 1) % len(api.Categories)
		return m.search()
	case "s":
		d.sort = (d.sort + 1) % len(sortModes)
		return m.search()
	case "r":
		return m.search()
	case "up", "k":
		d.sel = max(0, d.sel-1)
	case "down", "j":
		d.sel = min(max(0, n-1), d.sel+1)
	case "pgup":
		d.sel = max(0, d.sel-10)
	case "pgdown":
		d.sel = min(max(0, n-1), d.sel+10)
	case "home", "g":
		d.sel = 0
	case "end", "G":
		d.sel = max(0, n-1)
	case "a":
		m.modal = newAddByRepoForm()
	case "enter":
		if n > 0 {
			return m.inspect(d.results[d.sel].ID, "")
		}
	case "o":
		if n > 0 {
			return m.open("https://huggingface.co/" + d.results[d.sel].ID)
		}
	}
	return nil
}

func (m *model) discHints() []key.Binding {
	if m.disc.focus == discFocusSearch {
		return []key.Binding{kb("enter", "search"), kb("esc", "done"), kb("ctrl+u", "clear")}
	}
	return []key.Binding{kb("/", "search"), kb("←/→", "category"), kb("s", "sort"), kb("enter", "inspect"), kb("a", "add by id"), kb("o", "open on HF")}
}

func (m *model) inLibrary(repo string) bool {
	for i := range m.st.Models {
		if strings.EqualFold(m.st.Models[i].Repo, repo) {
			return true
		}
	}
	return false
}

func (m *model) discView(w, h int) string {
	t := m.th
	d := &m.disc
	var chips []string
	for i, c := range api.Categories {
		if i == d.cat {
			chips = append(chips, t.chipActive.Render(c.Label))
		} else {
			chips = append(chips, t.chip.Render(c.Label))
		}
	}
	chipLine := trunc(strings.Join(chips, " "), w)
	cat := api.Categories[d.cat]
	info := t.muted.Render(cat.Hint)
	sortInfo := t.faint.Render("sort ") + t.accent2.Render(sortModes[d.sort])
	infoLine := spread(info, sortInfo, w)

	icon := t.muted.Render("⌕ ")
	if d.focus == discFocusSearch {
		icon = t.accent.Render("⌕ ")
	}
	searchLine := icon + d.search.View(t, w-4, d.focus == discFocusSearch)
	if d.focus != discFocusSearch && d.search.Value() == "" {
		searchLine = icon + t.faint.Render("press / to search · a to add by repo id or URL")
	}

	head := chipLine + "\n" + infoLine + "\n" + searchLine + "\n" + t.faint.Render(strings.Repeat("─", w))
	listH := h - 4
	var body string
	switch {
	case d.err != "":
		body = t.err.Render("✗ search failed: ") + wrap(d.err, w-20) + "\n" + t.muted.Render("press r to retry")
	case d.loading && len(d.results) == 0:
		body = m.spin.View() + t.muted.Render(" searching Hugging Face…")
	case len(d.results) == 0 && d.visited:
		body = t.muted.Render("No models found. Try another category or search term.")
	default:
		body = m.discList(w, listH)
	}
	if d.repoLoading != "" {
		body = m.spin.View() + " " + t.accent.Render("inspecting "+d.repoLoading+"…") + "\n" + body
	} else if d.loading && len(d.results) > 0 {
		body = m.spin.View() + t.muted.Render(" updating…") + "\n" + body
	}
	return head + "\n" + block(body, w, listH)
}

func (m *model) discList(w, h int) string {
	t := m.th
	d := &m.disc
	d.first = window(d.sel, d.first, len(d.results), h)
	wide := w >= 96
	var rows []string
	for i := d.first; i < min(len(d.results), d.first+h); i++ {
		r := &d.results[i]
		mark := " "
		id := t.bold.Render(r.ID)
		if i == d.sel {
			mark = t.accent.Render("▌")
			id = t.title.Render(r.ID)
		}
		// "♥" is drawn two cells wide by Nerd Fonts and emoji fallbacks, so it
		// must be followed by a space or it overlaps the count.
		right := padLeft(t.muted.Render("↓"+humanCount(r.Downloads)), 7) + " " +
			padLeft(t.muted.Render("♥ "+humanCount(r.Likes)), 7)
		if wide {
			right += " " + padLeft(t.faint.Render(relTime(r.LastModified, m.now)), 9)
			right += " " + pad(t.accent2.Render(formatsLabel(r.Formats)), 8)
		}
		flags := ""
		if r.Gated {
			flags += t.warn.Render(" gated")
		}
		if r.InLibrary || m.inLibrary(r.ID) {
			flags += t.ok.Render(" ✓ added")
		}
		right += pad(flags, 15)
		rows = append(rows, spread(mark+" "+id, right, w))
	}
	return strings.Join(rows, "\n")
}

func formatsLabel(f []string) string {
	var out []string
	for _, s := range f {
		switch s {
		case api.FormatGGUF:
			out = append(out, "gguf")
		case api.FormatSafetensors:
			out = append(out, "st")
		default:
			out = append(out, s)
		}
	}
	return strings.Join(out, "+")
}

// fitSummary renders "T4 ✗ · L4 ✓ 32K · A100 ✓ 128K".
func fitSummary(t theme, fits []api.GPUFit) string {
	var parts []string
	for _, f := range fits {
		if f.Fits {
			parts = append(parts, t.bold.Render(f.GPU)+" "+t.ok.Render("✓ "+humanContext(f.MaxContext)))
		} else {
			parts = append(parts, t.muted.Render(f.GPU)+" "+t.err.Render("✗"))
		}
	}
	return strings.Join(parts, t.faint.Render(" · "))
}

// ---- add by repo id ----

func newAddByRepoForm() *formModal {
	f := &formModal{
		titleText: "Add a model by repo id",
		intro:     "Paste a Hugging Face repo id (org/name) or a huggingface.co URL. Revisions work as org/name@rev or …/tree/<rev>.",
		w:         70,
		submitTxt: "inspect",
		fields:    []formField{textField("Repo", "", "e.g. huihui-ai/Qwen3-8B-abliterated", "")},
	}
	f.submit = func(m *model, f *formModal) tea.Cmd {
		repo, rev, err := parseRepoRef(f.fields[0].in.Value())
		if err != nil {
			f.err = err.Error()
			return nil
		}
		m.modal = nil
		m.tab = tabDiscover
		m.disc.visited = true
		return m.inspect(repo, rev)
	}
	return f
}

// ---- variant picker ----

type variantModal struct {
	d          *api.RepoDetails
	sel, first int
}

func newVariantModal(d *api.RepoDetails) *variantModal {
	v := &variantModal{d: d}
	for i, vr := range d.Variants {
		if vr.Recommended {
			v.sel = i
		}
	}
	return v
}

func (v *variantModal) rows() int { return len(v.d.Variants) + len(v.d.Quantizations) }

func (v *variantModal) title() string              { return v.d.ID }
func (v *variantModal) width(_ *model, sw int) int { return min(100, sw-4) }
func (v *variantModal) paste(*model, string)       {}

func (v *variantModal) hints(*model) []key.Binding {
	enter := kb("enter", "add")
	if v.sel >= len(v.d.Variants) {
		enter = kb("enter", "open quantization")
	}
	return []key.Binding{kb("↑/↓", "select"), enter, kb("o", "open on HF"), kb("esc", "back")}
}

func (v *variantModal) key(m *model, k tea.KeyPressMsg) tea.Cmd {
	n := v.rows()
	switch k.String() {
	case "esc", "q":
		m.modal = nil
	case "up", "k":
		v.sel = max(0, v.sel-1)
	case "down", "j":
		v.sel = min(max(0, n-1), v.sel+1)
	case "home", "g":
		v.sel = 0
	case "end", "G":
		v.sel = max(0, n-1)
	case "o":
		return m.open("https://huggingface.co/" + v.d.ID)
	case "enter":
		if n == 0 {
			return nil
		}
		if v.sel < len(v.d.Variants) {
			m.modal = newAddForm(m, v, &v.d.Variants[v.sel])
			return nil
		}
		q := v.d.Quantizations[v.sel-len(v.d.Variants)]
		return m.inspect(q.ID, "")
	}
	return nil
}

func (v *variantModal) view(m *model, w, maxH int) string {
	t := m.th
	d := v.d
	var head []string
	var facts []string
	if d.Arch != "" {
		facts = append(facts, d.Arch)
	}
	if p := humanParams(d.Params); p != "" {
		facts = append(facts, p+" params")
	}
	if d.ContextTrain > 0 {
		facts = append(facts, humanContext(d.ContextTrain)+" native ctx")
	}
	if d.License != "" {
		facts = append(facts, d.License)
	}
	if d.Reasoning {
		facts = append(facts, t.accent.Render("reasoning"))
	}
	if d.Vision {
		facts = append(facts, t.accent.Render("vision"))
	}
	if d.ToolCalls {
		facts = append(facts, t.accent.Render("tool calls"))
	}
	if d.Gated {
		facts = append(facts, t.warn.Render("gated (needs HF token + accepted license)"))
	}
	if len(facts) > 0 {
		head = append(head, trunc(strings.Join(facts, t.faint.Render(" · ")), w))
	}
	if len(d.BaseModels) > 0 {
		head = append(head, t.muted.Render(trunc("based on "+strings.Join(d.BaseModels, ", "), w)))
	}
	if len(d.MMProj) > 0 {
		head = append(head, t.accent2.Render(trunc("◈ vision projector included: "+d.MMProj[0], w)))
	}
	for _, warn := range d.Warnings {
		for _, l := range strings.Split(wrap("⚠ "+warn, w), "\n") {
			head = append(head, t.warn.Render(l))
		}
	}

	// Selectable rows.
	var rows []string
	selLine := 0
	if len(d.Variants) > 0 {
		rows = append(rows, t.section.Render("Variants"))
	}
	keyW := 6
	for _, vr := range d.Variants {
		keyW = max(keyW, len(vr.Key)+1)
	}
	keyW = min(keyW, 20)
	for i := range d.Variants {
		vr := &d.Variants[i]
		mark, name := "  ", t.bold.Render(pad(vr.Key, keyW))
		if i == v.sel {
			mark, name = t.accent.Render("❯ "), t.title.Render(pad(vr.Key, keyW))
			selLine = len(rows)
		}
		rec := "  "
		if vr.Recommended {
			rec = t.warn.Render("★ ")
		}
		rows = append(rows, trunc(mark+rec+name+pad(humanBytes(vr.SizeBytes), 9)+fitSummary(t, vr.Fits), w))
	}
	if len(d.Variants) == 0 {
		rows = append(rows, t.warn.Render("No runnable files found in this repo."))
	}
	if len(d.Quantizations) > 0 {
		label := "GGUF quantizations of this model"
		if len(d.Variants) > 0 {
			label = "Other GGUF quantizations"
		}
		rows = append(rows, "", t.section.Render(label))
		for i := range d.Quantizations {
			q := &d.Quantizations[i]
			idx := len(d.Variants) + i
			mark, name := "  ", t.bold.Render(q.ID)
			if idx == v.sel {
				mark, name = t.accent.Render("❯ "), t.title.Render(q.ID)
				selLine = len(rows)
			}
			rows = append(rows, spread(mark+name, t.muted.Render("↓"+humanCount(q.Downloads)+"  ♥ "+humanCount(q.Likes)), w))
		}
	}

	// Footer: details of the selected variant.
	var foot []string
	if v.sel < len(d.Variants) {
		vr := &d.Variants[v.sel]
		foot = append(foot, t.muted.Render(trunc(fmt.Sprintf("%s · %s · %s", strings.ToUpper(vr.Format), orDefault(vr.Engine, "?"), plural(len(vr.Files), "file", "files")), w)))
		for _, f := range vr.Fits {
			if f.Note != "" {
				foot = append(foot, t.faint.Render(trunc(f.GPU+": "+f.Note, w)))
			}
		}
	}

	listH := max(3, maxH-len(head)-len(foot)-2)
	v.first = window(selLine, v.first, len(rows), listH)
	end := min(len(rows), v.first+listH)
	out := strings.Join(head, "\n")
	if out != "" {
		out += "\n\n"
	}
	out += strings.Join(rows[v.first:end], "\n")
	if len(foot) > 0 {
		out += "\n\n" + strings.Join(foot, "\n")
	}
	return out
}

// ---- add confirm ----

func newAddForm(m *model, v *variantModal, vr *api.Variant) *formModal {
	d := v.d
	defName := d.ID[strings.LastIndex(d.ID, "/")+1:]
	gv, gl := gpuChoices(m.st, "auto (recommended)")
	drive := m.st.Settings.Storage == api.StorageDrive
	fields := []formField{
		textField("Name", "", defName, "display name; the served id is derived from the repo"),
		choiceField("GPU", gv, gl, "", "preferred accelerator (change later with e)"),
		{label: "Save to Drive now", kind: fToggle, on: drive, hint: "copy into your Drive library now so starts skip the HF download"},
	}
	repo, rev, key := d.ID, d.Revision, vr.Key
	f := &formModal{
		titleText: "Add " + defName,
		intro:     fmt.Sprintf("%s · %s · %s", vr.Key, humanBytes(vr.SizeBytes), orDefault(vr.Engine, vr.Format)),
		w:         70,
		submitTxt: "add to library",
		fields:    fields,
	}
	f.submit = func(m *model, f *formModal) tea.Cmd {
		req := api.AddModelRequest{
			Repo:        repo,
			Revision:    rev,
			Variant:     key,
			Name:        strings.TrimSpace(f.fields[0].in.Value()),
			GPU:         f.fields[1].choice(),
			DownloadNow: f.fields[2].on,
		}
		m.modal = nil
		var added *api.Model
		return m.opThen("", func(ctx context.Context) error {
			var err error
			added, err = m.c.AddModel(ctx, req)
			return err
		}, func(m *model, err error) tea.Cmd {
			if err != nil {
				return nil
			}
			m.tab = tabLibrary
			m.lib.selID = added.ID
			m.lib.detailOff = 0
			msg := "added " + added.Name + " — press enter to start it"
			if req.DownloadNow {
				msg = "added " + added.Name + " — saving it to Google Drive in the background"
			}
			m.setStatus(stOK, "%s", msg)
			return nil
		})
	}
	return f
}
