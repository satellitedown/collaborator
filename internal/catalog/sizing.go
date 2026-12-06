// Package catalog knows the Colab accelerators and decides which models fit
// where: KV-cache sizing, context limits, GPU recommendation, variant choice
// and capability detection from chat templates and configs.
package catalog

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/hf"
)

// GPU is a Colab accelerator option.
type GPU struct {
	ID              string // option id: T4, L4, A100, A100-80, H100, G4
	CLI             string // value for `colab new --gpu`
	HighMem         bool   // also pass --high-mem
	Label           string
	VRAMMiB         int
	ComputeCap      string
	ApproxCUPerHour float64 // 0 = unknown
}

// GPUs lists the accelerators, cheapest first. Rates are approximate
// (user reports, Mar–Nov 2026); the daemon overrides them with observed rates.
var GPUs = []GPU{
	{ID: "T4", CLI: "T4", Label: "NVIDIA T4 · 16 GB", VRAMMiB: 15360, ComputeCap: "7.5", ApproxCUPerHour: 1.19},
	{ID: "L4", CLI: "L4", Label: "NVIDIA L4 · 24 GB", VRAMMiB: 23034, ComputeCap: "8.9", ApproxCUPerHour: 1.71},
	{ID: "A100", CLI: "A100", Label: "NVIDIA A100 · 40 GB", VRAMMiB: 40960, ComputeCap: "8.0", ApproxCUPerHour: 5.40},
	{ID: "A100-80", CLI: "A100", HighMem: true, Label: "NVIDIA A100 · 80 GB", VRAMMiB: 81920, ComputeCap: "8.0", ApproxCUPerHour: 7.52},
	{ID: "H100", CLI: "H100", Label: "NVIDIA H100 · 80 GB", VRAMMiB: 81559, ComputeCap: "9.0"},
	{ID: "G4", CLI: "G4", Label: "NVIDIA RTX PRO 6000 Blackwell · 96 GB", VRAMMiB: 97887, ComputeCap: "12.0", ApproxCUPerHour: 8.9},
}

// GPUByID finds a GPU by option id, case-insensitively.
func GPUByID(id string) (GPU, bool) {
	for _, g := range GPUs {
		if strings.EqualFold(g.ID, id) {
			return g, true
		}
	}
	return GPU{}, false
}

// Profile is what sizing needs to know about a model variant.
type Profile struct {
	Engine          string // api.EngineLlamaCpp | api.EngineVLLM
	WeightsBytes    int64
	ExtraBytes      int64 // e.g. the mmproj file
	KVBytesPerToken int64
	MaxContext      int // trained context length (0 = unknown)
}

// kvBytesPerElem maps llama.cpp cache types (-ctk/-ctv) to bytes per element.
var kvBytesPerElem = map[string]float64{
	"f32":    4,
	"f16":    2,
	"bf16":   2,
	"q8_0":   1.0625,
	"q5_1":   0.75,
	"q5_0":   0.6875,
	"q4_1":   0.625,
	"q4_0":   0.5625,
	"iq4_nl": 0.5625,
}

// GGUFProfile sizes a GGUF variant served by llama.cpp with the given KV
// cache type ("q8_0", "f16", …; unknown/empty means llama.cpp's f16 default).
func GGUFProfile(meta *hf.GGUFMeta, v hf.Variant, mmprojBytes int64, kvCacheType string) Profile {
	bpe, ok := kvBytesPerElem[strings.ToLower(kvCacheType)]
	if !ok {
		bpe = 2
	}
	p := Profile{Engine: api.EngineLlamaCpp, WeightsBytes: v.Size, ExtraBytes: mmprojBytes}
	if meta != nil {
		p.KVBytesPerToken = meta.KVBytesPerToken(bpe)
		p.MaxContext = meta.ContextLength
	}
	return p
}

// SafetensorsProfile sizes a safetensors variant served by vLLM (KV cache in
// bf16/fp16).
func SafetensorsProfile(cfg *hf.ModelConfig, v hf.Variant) Profile {
	p := Profile{Engine: api.EngineVLLM, WeightsBytes: v.Size}
	if cfg != nil {
		p.KVBytesPerToken = cfg.KVBytesPerToken(2)
		p.MaxContext = cfg.MaxPositionEmbeddings
	}
	return p
}

const (
	mib = 1 << 20
	gib = 1 << 30
)

// budget returns the bytes left for the KV cache on a GPU with vramMiB.
// This must match the VM agent's context sizing rule.
func budget(p Profile, vramMiB int) float64 {
	frac, reserve := 0.92, 1.5*gib
	if p.Engine == api.EngineVLLM {
		frac, reserve = 0.90, 2.0*gib
	}
	return float64(vramMiB)*mib*frac - float64(p.WeightsBytes) - float64(p.ExtraBytes) - reserve
}

// MaxContext returns the largest context (multiple of 1024, capped at the
// model's trained context) whose KV cache fits next to the weights; 0 if
// nothing fits.
func MaxContext(p Profile, vramMiB int) int {
	b := budget(p, vramMiB)
	if b <= 0 {
		return 0
	}
	if p.KVBytesPerToken <= 0 {
		if p.MaxContext > 0 {
			return min(p.MaxContext, 8192)
		}
		return 8192
	}
	ctx := math.Floor(b/float64(p.KVBytesPerToken)/1024) * 1024
	if p.MaxContext > 0 && ctx > float64(p.MaxContext) {
		return p.MaxContext
	}
	return int(min(ctx, math.MaxInt32))
}

// MinContext is the smallest context worth serving: 16384, or the model's
// whole context when it is shorter.
func MinContext(p Profile) int {
	if p.MaxContext > 0 && p.MaxContext < 16384 {
		return p.MaxContext
	}
	return 16384
}

// Fit is the verdict for one GPU.
type Fit struct {
	GPU        string
	VRAMMiB    int
	Fits       bool
	MaxContext int
	CUPerHour  float64
	Note       string
}

// Evaluate sizes p on every GPU. rates and vram hold observed values by GPU
// id that override the built-in approximations.
func Evaluate(p Profile, gpus []GPU, rates map[string]float64, vram map[string]int) []Fit {
	minCtx := MinContext(p)
	out := make([]Fit, 0, len(gpus))
	for _, g := range gpus {
		f := Fit{GPU: g.ID, VRAMMiB: g.VRAMMiB, CUPerHour: g.ApproxCUPerHour}
		if v := vram[g.ID]; v > 0 {
			f.VRAMMiB = v
		}
		if r := rates[g.ID]; r > 0 {
			f.CUPerHour = r
		}
		f.MaxContext = MaxContext(p, f.VRAMMiB)
		f.Fits = f.MaxContext > 0 && f.MaxContext >= minCtx
		var notes []string
		switch {
		case !f.Fits:
			need := -budget(p, f.VRAMMiB) + float64(p.KVBytesPerToken)*float64(minCtx)
			notes = append(notes, fmt.Sprintf("needs ~%s GiB more VRAM for a %s context", gibString(need), ctxString(minCtx)))
		case p.MaxContext > 0 && f.MaxContext < p.MaxContext:
			notes = append(notes, fmt.Sprintf("context limited to %s of %s by VRAM", ctxString(f.MaxContext), ctxString(p.MaxContext)))
		}
		if p.Engine == api.EngineVLLM && computeCap(g.ComputeCap) < 8.0 {
			notes = append(notes, g.ID+" has no bf16; vLLM uses fp16")
		}
		f.Note = strings.Join(notes, "; ")
		out = append(out, f)
	}
	return out
}

func computeCap(s string) float64 {
	var v float64
	if _, err := fmt.Sscanf(s, "%g", &v); err != nil {
		return 0
	}
	return v
}

func gibString(b float64) string {
	g := math.Ceil(b/gib*10) / 10
	if g < 0.1 {
		g = 0.1
	}
	if g >= 10 {
		return fmt.Sprintf("%.0f", math.Ceil(g))
	}
	return fmt.Sprintf("%.1f", g)
}

func ctxString(n int) string {
	if n >= 1024 && n%1024 == 0 {
		return fmt.Sprintf("%dK", n/1024)
	}
	return fmt.Sprintf("%d", n)
}

// Recommend picks the cheapest fitting, available GPU by CU/h; GPUs with an
// unknown rate sort last. It returns "" when none fits.
func Recommend(fits []Fit, unavailable map[string]bool) string {
	var cands []Fit
	for _, f := range fits {
		if f.Fits && !unavailable[f.GPU] {
			cands = append(cands, f)
		}
	}
	if len(cands) == 0 {
		return ""
	}
	sort.SliceStable(cands, func(i, j int) bool {
		a, b := cands[i].CUPerHour, cands[j].CUPerHour
		if (a > 0) != (b > 0) {
			return a > 0
		}
		if a != b {
			return a < b
		}
		return cands[i].VRAMMiB < cands[j].VRAMMiB
	})
	return cands[0].GPU
}
