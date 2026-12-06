package daemon

import (
	"context"
	"crypto/rand"
	"fmt"
	"net/url"
	"regexp"
	"runtime"
	"sort"
	"strings"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/catalog"
	"github.com/satellitedown/collaborator/internal/config"
	"github.com/satellitedown/collaborator/internal/hf"
)

var (
	randRead = rand.Read
	isDarwin = runtime.GOOS == "darwin"
)

// ---- GPU options ----

// gpuOpt is an accelerator choice; "CPU" means a CPU-only runtime.
type gpuOpt struct {
	ID, CLI, Label string
	HighMem        bool
	VRAMMiB        int
	Approx         float64
}

func gpuOptions() []gpuOpt {
	out := make([]gpuOpt, 0, len(catalog.GPUs)+1)
	for _, g := range catalog.GPUs {
		out = append(out, gpuOpt{ID: g.ID, CLI: g.CLI, Label: g.Label, HighMem: g.HighMem, VRAMMiB: g.VRAMMiB, Approx: g.ApproxCUPerHour})
	}
	return append(out, gpuOpt{ID: "CPU", Label: "CPU only (slow; tiny models)"})
}

func gpuOption(id string) (gpuOpt, bool) {
	for _, g := range gpuOptions() {
		if strings.EqualFold(g.ID, id) {
			return g, true
		}
	}
	return gpuOpt{}, false
}

func knownGPU(id string) bool {
	_, ok := gpuOption(id)
	return ok
}

func canonicalGPU(id string) string {
	if g, ok := gpuOption(id); ok {
		return g.ID
	}
	return id
}

const unavailableTTL = 6 * time.Hour

func (d *Daemon) rateLocked(id string) float64 {
	if o, ok := d.persist.GPU[id]; ok && o.CUPerHour > 0 {
		return o.CUPerHour
	}
	g, _ := gpuOption(id)
	return g.Approx
}

func (d *Daemon) rateObservedLocked(id string) bool {
	return d.persist.GPU[id].CUPerHour > 0
}

func (d *Daemon) unavailableLocked(id string) string {
	o := d.persist.GPU[id]
	if o.Unavailable != "" && time.Since(o.UnavailableAt) < unavailableTTL {
		return o.Unavailable
	}
	return ""
}

func (d *Daemon) markUnavailable(id, reason string) {
	d.mu.Lock()
	o := d.persist.GPU[id]
	o.Unavailable, o.UnavailableAt = reason, time.Now()
	d.persist.GPU[id] = o
	d.savePersistedLocked()
	d.changedLocked()
	d.mu.Unlock()
}

func (d *Daemon) clearUnavailable(id string) {
	d.mu.Lock()
	if o, ok := d.persist.GPU[id]; ok && o.Unavailable != "" {
		o.Unavailable = ""
		d.persist.GPU[id] = o
		d.savePersistedLocked()
		d.changedLocked()
	}
	d.mu.Unlock()
}

func (d *Daemon) gpuInfosLocked() []api.GPUInfo {
	var out []api.GPUInfo
	for _, g := range gpuOptions() {
		vram := g.VRAMMiB
		if o := d.persist.GPU[g.ID]; o.VRAMMiB > 0 {
			vram = o.VRAMMiB
		}
		out = append(out, api.GPUInfo{
			Name: g.ID, Label: g.Label, VRAMMiB: vram,
			CUPerHour: d.rateLocked(g.ID), CUObserved: d.rateObservedLocked(g.ID),
			Unavailable: d.unavailableLocked(g.ID),
		})
	}
	return out
}

// catalogGPUsLocked returns the GPU table with observed VRAM applied.
func (d *Daemon) evalMapsLocked() (rates map[string]float64, vram map[string]int) {
	rates, vram = map[string]float64{}, map[string]int{}
	for id, o := range d.persist.GPU {
		if o.CUPerHour > 0 {
			rates[id] = o.CUPerHour
		}
		if o.VRAMMiB > 0 {
			vram[id] = o.VRAMMiB
		}
	}
	return rates, vram
}

func (d *Daemon) fitsForProfileLocked(p catalog.Profile) []api.GPUFit {
	rates, vram := d.evalMapsLocked()
	var out []api.GPUFit
	for _, f := range catalog.Evaluate(p, catalog.GPUs, rates, vram) {
		out = append(out, api.GPUFit{GPU: f.GPU, VRAMMiB: f.VRAMMiB, Fits: f.Fits, MaxContext: f.MaxContext, CUPerHour: f.CUPerHour, Note: f.Note})
	}
	return out
}

func (d *Daemon) unavailableSetLocked() map[string]bool {
	u := map[string]bool{}
	for id := range d.persist.GPU {
		if d.unavailableLocked(id) != "" {
			u[id] = true
		}
	}
	return u
}

func modelProfile(m *config.Model) catalog.Profile {
	var extra int64
	if m.MMProj != nil {
		extra = m.MMProj.Size
	}
	return catalog.Profile{
		Engine:          m.Engine,
		WeightsBytes:    m.WeightsBytes(),
		ExtraBytes:      extra,
		KVBytesPerToken: m.KVBytesPerToken(),
		MaxContext:      m.ContextTrain,
	}
}

func toCatalogFits(fs []api.GPUFit) []catalog.Fit {
	out := make([]catalog.Fit, 0, len(fs))
	for _, f := range fs {
		out = append(out, catalog.Fit{GPU: f.GPU, VRAMMiB: f.VRAMMiB, Fits: f.Fits, MaxContext: f.MaxContext, CUPerHour: f.CUPerHour, Note: f.Note})
	}
	return out
}

// chooseGPULocked picks the accelerator and fallback candidates for a start.
func (d *Daemon) chooseGPULocked(m *config.Model, requested string) (gpu string, explicit bool, candidates []string, err error) {
	gpu = canonicalGPU(requested)
	explicit = gpu != ""
	if gpu == "" && m.GPU != "" {
		gpu, explicit = canonicalGPU(m.GPU), true
	}
	if gpu == "" {
		gpu = canonicalGPU(d.settings.Colab.DefaultGPU)
	}
	fits := d.fitsForProfileLocked(modelProfile(m))
	unavailable := d.unavailableSetLocked()
	if gpu == "" {
		gpu = catalog.Recommend(toCatalogFits(fits), unavailable)
		if gpu == "" {
			// Everything that fits was recently refused; try anyway.
			gpu = catalog.Recommend(toCatalogFits(fits), nil)
		}
	}
	if gpu == "" {
		return "", false, nil, errConflict(fmt.Sprintf("%s does not fit on any Colab GPU; pick a smaller quantization", m.Name))
	}
	if !knownGPU(gpu) {
		return "", false, nil, errBadRequest(fmt.Sprintf("unknown GPU %q (choose from %s)", gpu, strings.Join(gpuIDs(), ", ")))
	}
	candidates = []string{gpu}
	if !explicit && gpu != "CPU" {
		// Fall back to other GPUs that fit, cheapest first, but never
		// silently to one costing more than 4× the first choice (pick a GPU
		// explicitly for that). Unknown rates are not fallback targets.
		limit := 4 * d.rateLocked(gpu)
		type cand struct {
			id   string
			rate float64
		}
		var cs []cand
		for _, f := range fits {
			if f.Fits && f.GPU != gpu && f.CUPerHour > 0 && (limit == 0 || f.CUPerHour <= limit) {
				cs = append(cs, cand{f.GPU, f.CUPerHour})
			}
		}
		sort.SliceStable(cs, func(i, j int) bool { return cs[i].rate < cs[j].rate })
		for _, c := range cs {
			candidates = append(candidates, c.id)
		}
	}
	return gpu, explicit, candidates, nil
}

func gpuIDs() []string {
	var ids []string
	for _, g := range gpuOptions() {
		ids = append(ids, g.ID)
	}
	return ids
}

// ---- library views ----

func (d *Daemon) modelLocked(id string) *config.Model {
	for i := range d.library {
		if d.library[i].ID == id {
			return &d.library[i]
		}
	}
	return nil
}

func (d *Daemon) modelViewLocked(m *config.Model) api.Model {
	files := make([]string, 0, len(m.Files))
	for _, f := range m.Files {
		files = append(files, f.Path)
	}
	v := api.Model{
		ID: m.ID, Name: m.Name, Repo: m.Repo, Revision: m.Revision, Format: m.Format, Quant: m.Quant,
		Files: files, SizeBytes: m.SizeBytes(), Engine: m.Engine, GPU: m.GPU, Context: m.Context,
		KVCacheType: m.EffectiveKVType(), ExtraArgs: m.ExtraArgs, Arch: m.Arch, ContextTrain: m.ContextTrain,
		Params: m.Params, Reasoning: m.Reasoning, ThinkingFormat: m.ThinkingFormat, Vision: m.Vision,
		ToolCalls: m.ToolCalls, MetaError: m.MetaError, AddedAt: m.AddedAt, Drive: api.DriveUnknown,
	}
	if m.MMProj != nil {
		v.MMProj = m.MMProj.Path
	}
	if o, ok := d.persist.Drive[m.ID]; ok {
		v.Drive, v.DriveCheckedAt = o.State, o.CheckedAt
	}
	v.Fits = d.fitsForProfileLocked(modelProfile(m))
	v.Recommended = catalog.Recommend(toCatalogFits(v.Fits), d.unavailableSetLocked())
	return v
}

// ompContextLocked is the context window advertised to OMP.
func (d *Daemon) ompContextLocked(m *config.Model) int {
	if m.Context > 0 {
		return m.Context
	}
	if c := d.persist.Context[m.ID]; c > 0 {
		return c
	}
	fits := d.fitsForProfileLocked(modelProfile(m))
	if rec := catalog.Recommend(toCatalogFits(fits), d.unavailableSetLocked()); rec != "" {
		for _, f := range fits {
			if f.GPU == rec && f.MaxContext > 0 {
				return f.MaxContext
			}
		}
	}
	if m.ContextTrain > 0 {
		return min(m.ContextTrain, 32768)
	}
	return 32768
}

// ---- Hugging Face ----

type repoMemo struct {
	at time.Time
	a  *repoAnalysis
}

type repoAnalysis struct {
	info     *hf.RepoInfo
	variants []hf.Variant
	meta     *hf.GGUFMeta
	cfg      *hf.ModelConfig
	template string
	mmproj   []hf.File
	details  api.RepoDetails
}

var hfURLRe = regexp.MustCompile(`^https?://(?:www\.)?(?:huggingface\.co|hf\.co)/(?:models/)?([^/?#]+/[^/?#]+)`)

// normalizeRepo accepts "org/name", "hf.co/org/name" or a full URL.
func normalizeRepo(s string) string {
	s = strings.TrimSpace(s)
	if m := hfURLRe.FindStringSubmatch(s); m != nil {
		return m[1]
	}
	s = strings.TrimPrefix(s, "hf.co/")
	s = strings.TrimPrefix(s, "huggingface.co/")
	if u, err := url.Parse(s); err == nil && u.Scheme == "" {
		s = u.Path
	}
	return strings.Trim(s, "/")
}

// analyzeRepo inspects a repo (memoized for 10 minutes).
func (d *Daemon) analyzeRepo(ctx context.Context, repo, revision string) (*repoAnalysis, error) {
	repo = normalizeRepo(repo)
	if revision == "" {
		revision = "main"
	}
	key := repo + "@" + revision
	d.mu.Lock()
	if m, ok := d.repoMemo[key]; ok && time.Since(m.at) < 10*time.Minute {
		d.mu.Unlock()
		return m.a, nil
	}
	client := d.hf
	d.mu.Unlock()

	info, err := client.Repo(ctx, repo, revision)
	if err != nil {
		return nil, err
	}
	a := &repoAnalysis{info: info, variants: hf.Variants(info), mmproj: hf.MMProjFiles(info)}
	if len(a.variants) == 0 {
		return nil, errBadRequest(fmt.Sprintf("%s has no GGUF or safetensors weights collaborator can serve", info.ID))
	}
	pin := revision
	if info.SHA != "" {
		pin = info.SHA
	}
	var warnings []string
	var gguf, safet []hf.Variant
	for _, v := range a.variants {
		if v.Format == api.FormatGGUF {
			gguf = append(gguf, v)
		} else {
			safet = append(safet, v)
		}
	}
	if len(gguf) > 0 {
		smallest := gguf[0]
		for _, v := range gguf {
			if v.Size < smallest.Size {
				smallest = v
			}
		}
		meta, err := client.GGUFMetadata(ctx, info.ID, pin, smallest.ModelFile)
		if err != nil {
			warnings = append(warnings, "could not read GGUF metadata ("+err.Error()+"); GPU fit estimates are rough")
		} else {
			a.meta = meta
			a.template = meta.ChatTemplate
		}
		if a.template == "" && info.GGUF != nil {
			a.template = info.GGUF.ChatTemplate
		}
	}
	if len(safet) > 0 {
		cfg, err := client.Config(ctx, info.ID, pin)
		if err != nil {
			warnings = append(warnings, "could not read config.json ("+err.Error()+")")
		} else {
			a.cfg = cfg
		}
		if a.template == "" {
			a.template, _ = client.ChatTemplate(ctx, info.ID, pin)
		}
	}
	reasoning, _ := catalog.DetectReasoning(a.template)
	det := api.RepoDetails{
		ID: info.ID, Revision: pin, Gated: info.Gated, License: info.License, BaseModels: info.BaseModels,
		Params: info.Params, Reasoning: reasoning, Vision: catalog.DetectVision(info, a.cfg),
		ToolCalls: catalog.DetectToolCalls(a.template),
	}
	if a.meta != nil {
		det.Arch, det.ContextTrain = a.meta.Architecture, a.meta.ContextLength
	} else if a.cfg != nil {
		det.Arch, det.ContextTrain = a.cfg.ModelType, a.cfg.MaxPositionEmbeddings
	}
	for _, f := range a.mmproj {
		det.MMProj = append(det.MMProj, f.Path)
	}
	rec := catalog.RecommendVariant(a.variants)
	d.mu.Lock()
	for i, v := range a.variants {
		m := a.modelFor(v, "", "", "")
		det.Variants = append(det.Variants, api.Variant{
			Key: v.Key, Format: v.Format, Quant: v.Quant, Files: v.Files, SizeBytes: m.SizeBytes(),
			Engine: m.Engine, Recommended: i == rec, Fits: d.fitsForProfileLocked(modelProfile(&m)),
		})
	}
	d.mu.Unlock()
	if info.Gated {
		d.mu.Lock()
		hasToken := d.settings.HF.Token != ""
		d.mu.Unlock()
		if !hasToken {
			warnings = append(warnings, "this repo is gated: accept its license on huggingface.co and add a Hugging Face token in Settings")
		}
	}
	if !det.ToolCalls && a.template != "" {
		warnings = append(warnings, "the chat template has no tool-calling support; coding agents that rely on tools may not work well")
	}
	if len(gguf) == 0 {
		qs, err := client.Quantizations(ctx, info.ID, 12)
		if err == nil {
			for _, q := range qs {
				det.Quantizations = append(det.Quantizations, d.hfModel(q))
			}
		}
		if len(qs) > 0 {
			warnings = append(warnings, "safetensors run on vLLM at full size; a GGUF quantization (listed below) is usually much cheaper to run")
		}
	}
	det.Warnings = warnings
	a.details = det

	d.mu.Lock()
	d.repoMemo[key] = repoMemo{at: time.Now(), a: a}
	d.mu.Unlock()
	return a, nil
}

// modelFor builds a library entry for one variant of the analyzed repo.
func (a *repoAnalysis) modelFor(v hf.Variant, id, name, engine string) config.Model {
	sizes := map[string]hf.File{}
	for _, f := range a.info.Files {
		sizes[f.Path] = f
	}
	m := config.Model{
		ID: id, Name: name, Repo: a.info.ID, Revision: a.info.SHA, Format: v.Format, Quant: v.Quant,
		ModelFile: v.ModelFile, AddedAt: time.Now(),
	}
	if m.Revision == "" {
		m.Revision = "main"
	}
	for _, p := range v.Files {
		f := sizes[p]
		m.Files = append(m.Files, config.File{Path: p, Size: f.Size, SHA256: f.SHA256})
	}
	m.Engine = engine
	if m.Engine == "" {
		m.Engine = api.EngineLlamaCpp
		if v.Format == api.FormatSafetensors {
			m.Engine = api.EngineVLLM
		}
	}
	if v.Format == api.FormatGGUF && len(a.mmproj) > 0 {
		f := a.mmproj[0]
		m.MMProj = &config.File{Path: f.Path, Size: f.Size, SHA256: f.SHA256}
	}
	m.Reasoning, m.ThinkingFormat = catalog.DetectReasoning(a.template)
	m.ToolCalls = catalog.DetectToolCalls(a.template)
	m.Vision = catalog.DetectVision(a.info, a.cfg) && (v.Format != api.FormatGGUF || m.MMProj != nil)
	m.Params = a.info.Params
	switch {
	case v.Format == api.FormatGGUF && a.meta != nil:
		m.Arch, m.ContextTrain = a.meta.Architecture, a.meta.ContextLength
		m.KVElemsPerToken = a.meta.KVBytesPerToken(1)
	case a.cfg != nil:
		m.Arch, m.ContextTrain = a.cfg.ModelType, a.cfg.MaxPositionEmbeddings
		m.KVElemsPerToken = a.cfg.KVBytesPerToken(1)
	default:
		m.MetaError = "model metadata unavailable; context will be sized conservatively"
	}
	if v.Format == api.FormatSafetensors && a.cfg != nil {
		m.ToolParser, m.ReasoningParser = catalog.VLLMParsers(a.cfg, a.template)
	}
	return m
}

var idRe = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,63}$`)

// addModel resolves a repo variant and appends it to the library.
func (d *Daemon) addModel(ctx context.Context, req api.AddModelRequest) (api.Model, error) {
	if strings.TrimSpace(req.Repo) == "" {
		return api.Model{}, errBadRequest("repo is required")
	}
	a, err := d.analyzeRepo(ctx, req.Repo, req.Revision)
	if err != nil {
		return api.Model{}, err
	}
	idx := catalog.RecommendVariant(a.variants)
	if req.Variant != "" {
		idx = -1
		for i, v := range a.variants {
			if strings.EqualFold(v.Key, req.Variant) {
				idx = i
			}
		}
		if idx < 0 {
			var keys []string
			for _, v := range a.variants {
				keys = append(keys, v.Key)
			}
			return api.Model{}, errBadRequest(fmt.Sprintf("variant %q not found (available: %s)", req.Variant, strings.Join(keys, ", ")))
		}
	}
	if idx < 0 || idx >= len(a.variants) {
		idx = 0
	}
	v := a.variants[idx]
	switch req.Engine {
	case "", api.EngineLlamaCpp, api.EngineVLLM:
	default:
		return api.Model{}, errBadRequest("engine must be llama.cpp or vllm")
	}
	if req.Engine == api.EngineVLLM && v.Format == api.FormatGGUF || req.Engine == api.EngineLlamaCpp && v.Format == api.FormatSafetensors {
		return api.Model{}, errBadRequest(fmt.Sprintf("%s weights need the %s engine", v.Format, map[string]string{api.FormatGGUF: "llama.cpp", api.FormatSafetensors: "vllm"}[v.Format]))
	}
	if req.GPU != "" && !knownGPU(req.GPU) {
		return api.Model{}, errBadRequest(fmt.Sprintf("unknown GPU %q", req.GPU))
	}
	name := strings.TrimSpace(req.Name)
	if name == "" {
		name = catalog.DisplayName(a.info.ID, v.Quant)
	}
	m := a.modelFor(v, "", name, req.Engine)
	m.GPU = canonicalGPU(req.GPU)
	m.Context = max(req.Context, 0)

	d.mu.Lock()
	id := strings.ToLower(strings.TrimSpace(req.ID))
	if id == "" {
		id = catalog.Slug(a.info.ID, v.Quant)
		base := id
		for n := 2; d.modelLocked(id) != nil; n++ {
			id = fmt.Sprintf("%s-%d", base, n)
		}
	} else if d.modelLocked(id) != nil {
		d.mu.Unlock()
		return api.Model{}, errConflict(fmt.Sprintf("a model with id %q already exists", id))
	}
	if !idRe.MatchString(id) {
		d.mu.Unlock()
		return api.Model{}, errBadRequest(fmt.Sprintf("model id %q must be lowercase letters, digits, '.', '_' or '-'", id))
	}
	m.ID = id
	d.library = append(d.library, m)
	if err := config.SaveLibrary(libraryPath(), d.library); err != nil {
		d.library = d.library[:len(d.library)-1]
		d.mu.Unlock()
		return api.Model{}, err
	}
	view := d.modelViewLocked(&d.library[len(d.library)-1])
	d.changedLocked()
	d.mu.Unlock()

	d.event("info", m.ID, "Added %s (%s, %s) to the library", m.Name, m.Repo, humanBytes(m.SizeBytes()))
	d.syncOMP()
	if req.DownloadNow {
		if _, err := d.queueDownload(m.ID); err != nil {
			d.event("warn", m.ID, "Could not queue the Drive download: %v", err)
		}
	}
	return view, nil
}

// removeModel deletes a library entry (files in Drive are kept).
func (d *Daemon) removeModel(id string) error {
	d.mu.Lock()
	if d.modelLocked(id) == nil {
		d.mu.Unlock()
		return errNotFound("model")
	}
	if r := d.activeServeRun(id); r != nil {
		d.mu.Unlock()
		return errConflict("stop the model before removing it")
	}
	var dl []*run
	for _, r := range d.runs {
		if r.pub.Kind == api.RunDownload && r.pub.ModelID == id && r.pub.Active() {
			dl = append(dl, r)
		}
	}
	for i := range d.library {
		if d.library[i].ID == id {
			d.library = append(d.library[:i], d.library[i+1:]...)
			break
		}
	}
	err := config.SaveLibrary(libraryPath(), d.library)
	d.changedLocked()
	d.mu.Unlock()
	for _, r := range dl {
		d.cancelRun(r)
	}
	if err != nil {
		return err
	}
	d.event("info", "", "Removed %s from the library", id)
	d.syncOMP()
	return nil
}

// patchModel edits per-model settings.
func (d *Daemon) patchModel(id string, p api.ModelPatch) (api.Model, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	m := d.modelLocked(id)
	if m == nil {
		return api.Model{}, errNotFound("model")
	}
	next := *m
	if p.Name != nil {
		if strings.TrimSpace(*p.Name) == "" {
			return api.Model{}, errBadRequest("name cannot be empty")
		}
		next.Name = strings.TrimSpace(*p.Name)
	}
	if p.GPU != nil {
		g := strings.TrimSpace(*p.GPU)
		if g != "" && !knownGPU(g) {
			return api.Model{}, errBadRequest(fmt.Sprintf("unknown GPU %q", g))
		}
		next.GPU = canonicalGPU(g)
	}
	if p.Context != nil {
		if *p.Context < 0 {
			return api.Model{}, errBadRequest("context must be ≥ 0 (0 = automatic)")
		}
		next.Context = *p.Context
	}
	if p.Engine != nil {
		e := *p.Engine
		if (e == api.EngineVLLM && next.Format != api.FormatSafetensors) || (e == api.EngineLlamaCpp && next.Format != api.FormatGGUF) || (e != api.EngineVLLM && e != api.EngineLlamaCpp) {
			return api.Model{}, errBadRequest(fmt.Sprintf("%s weights cannot use engine %q", next.Format, e))
		}
		next.Engine = e
	}
	if p.KVCacheType != nil {
		k := strings.ToLower(strings.TrimSpace(*p.KVCacheType))
		switch k {
		case "", "f16", "q8_0", "q4_0":
		default:
			return api.Model{}, errBadRequest("kv cache type must be f16, q8_0 or q4_0")
		}
		next.KVCacheType = k
	}
	if p.ExtraArgs != nil {
		next.ExtraArgs = *p.ExtraArgs
	}
	*m = next
	if err := config.SaveLibrary(libraryPath(), d.library); err != nil {
		return api.Model{}, err
	}
	d.changedLocked()
	view := d.modelViewLocked(m)
	go d.syncOMP()
	return view, nil
}

func (d *Daemon) hfModel(s hf.ModelSummary) api.HFModel {
	in := false
	d.mu.Lock()
	for i := range d.library {
		if strings.EqualFold(d.library[i].Repo, s.ID) {
			in = true
		}
	}
	d.mu.Unlock()
	return api.HFModel{
		ID: s.ID, Downloads: s.Downloads, Likes: s.Likes, LastModified: s.LastModified,
		Gated: s.Gated, Formats: s.Formats, PipelineTag: s.PipelineTag, InLibrary: in,
	}
}

// search queries Hugging Face for the Discover view.
func (d *Daemon) search(ctx context.Context, req api.SearchRequest) ([]api.HFModel, error) {
	q, gguf := strings.TrimSpace(req.Query), req.GGUFOnly
	for _, c := range api.Categories {
		if c.Key == req.Category {
			q = strings.TrimSpace(c.Query + " " + q)
			gguf = gguf || c.GGUFOnly
		}
	}
	d.mu.Lock()
	client := d.hf
	d.mu.Unlock()
	res, err := client.Search(ctx, hf.SearchOptions{Query: q, GGUFOnly: gguf, Sort: req.Sort, Limit: req.Limit})
	if err != nil {
		return nil, err
	}
	out := make([]api.HFModel, 0, len(res))
	for _, s := range res {
		out = append(out, d.hfModel(s))
	}
	return out, nil
}

// scanDrive refreshes which library models are complete in Drive.
func (d *Daemon) scanDrive(ctx context.Context, rt *runtimeConn) {
	rt.mu.Lock()
	agent := rt.agent
	rt.mu.Unlock()
	if agent == nil {
		return
	}
	d.mu.Lock()
	folder := d.settings.Colab.DriveFolder
	d.mu.Unlock()
	l, err := agent.DriveModels(ctx, folder+"/models")
	if err != nil || !l.Mounted {
		return
	}
	present := map[string]bool{}
	for _, m := range l.Models {
		if m.Complete {
			present[m.Dir] = true
		}
	}
	d.mu.Lock()
	now := time.Now()
	for _, m := range d.library {
		st := api.DriveAbsent
		if present[m.ID] {
			st = api.DrivePresent
		}
		d.persist.Drive[m.ID] = driveObs{State: st, CheckedAt: now}
	}
	d.savePersistedLocked()
	d.changedLocked()
	d.mu.Unlock()
}

func humanBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for m := n / unit; m >= unit; m /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(n)/float64(div), "KMGTPE"[exp])
}
