package hf

import (
	"path"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// Variant is one runnable artifact of a repository: a GGUF quantization
// (possibly split into several files) or the safetensors set.
type Variant struct {
	Key       string // unique within the repo: "Q4_K_M", "UD-Q4_K_XL", "safetensors"
	Format    string // "gguf" | "safetensors"
	Quant     string // canonical quant, e.g. "Q4_K_M", "UD-Q4_K_XL", "i1-IQ4_XS"; "" for safetensors
	Files     []string
	Size      int64
	ModelFile string // gguf: the file to load (first split)
}

// quantRe matches a GGUF quantization token, optionally prefixed by the
// Unsloth "UD-" or imatrix "i1-" markers. Group 1 is the prefix, group 2 the
// quant. Tokens must sit between separators.
var quantRe = regexp.MustCompile(`(?i)(?:^|[-._/ ])((?:ud|i1)-)?([a-z]*q[1-8](?:_[a-z0-9]+)*|b?f16|f32|fp16|fp8|mxfp4(?:_moe)?)(?:$|[-._ ])`)

var splitRe = regexp.MustCompile(`(?i)-(\d{5})-of-(\d{5})$`)

// parseQuant finds the last quant token in s. It returns the canonical quant
// and the byte offset where it (including any prefix) starts, or -1.
func parseQuant(s string) (quant string, start, end int) {
	start = -1
	// Matches consume one leading/trailing separator, so overlapping tokens
	// like "IQ3_S-mtp" are found by rescanning after each match start.
	for off := 0; off < len(s); {
		loc := quantRe.FindStringSubmatchIndex(s[off:])
		if loc == nil {
			break
		}
		pfx := ""
		qs := off + loc[4]
		if loc[2] >= 0 {
			pfx = s[off+loc[2] : off+loc[3]]
			qs = off + loc[2]
		}
		tok := s[off+loc[4] : off+loc[5]]
		switch strings.ToLower(pfx) {
		case "ud-":
			pfx = "UD-"
		case "i1-":
			pfx = "i1-"
		}
		quant, start, end = pfx+strings.ToUpper(tok), qs, off+loc[5]
		off = off + loc[5]
	}
	return quant, start, end
}

func isGGUF(p string) bool { return strings.HasSuffix(strings.ToLower(p), ".gguf") }

func isAuxGGUF(p string) bool {
	b := strings.ToLower(path.Base(p))
	return strings.Contains(b, "mmproj") || strings.Contains(b, "imatrix")
}

type ggufGroup struct {
	dir, stem string
	name      string // string the label is derived from (stem, or dir when the quant is only there)
	quant     string
	qStart    int
	qEnd      int
	files     []File
	splits    map[string]int // file path → split number (0 when unsplit)
}

// Variants groups a repository's files into runnable variants: one per GGUF
// quantization (split-aware, subfolders allowed; mmproj/imatrix excluded),
// ordered by size ascending, then a single "safetensors" variant if present.
func Variants(info *RepoInfo) []Variant {
	if info == nil {
		return nil
	}
	out := ggufVariants(info.Files)
	if v, ok := safetensorsVariant(info.Files); ok {
		out = append(out, v)
	}
	return out
}

func ggufVariants(files []File) []Variant {
	groups := map[string]*ggufGroup{}
	var order []*ggufGroup
	for _, f := range files {
		if !isGGUF(f.Path) || isAuxGGUF(f.Path) {
			continue
		}
		dir, base := path.Split(f.Path)
		dir = strings.TrimSuffix(dir, "/")
		stem := base[:len(base)-len(".gguf")]
		split := 0
		if m := splitRe.FindStringSubmatchIndex(stem); m != nil {
			split, _ = strconv.Atoi(stem[m[2]:m[3]])
			stem = stem[:m[0]]
		}
		id := dir + "\x00" + stem
		g := groups[id]
		if g == nil {
			g = &ggufGroup{dir: dir, stem: stem, name: stem, splits: map[string]int{}}
			g.quant, g.qStart, g.qEnd = parseQuant(stem)
			if g.quant == "" && dir != "" {
				if q, s, e := parseQuant(path.Base(dir)); q != "" {
					g.name, g.quant, g.qStart, g.qEnd = path.Base(dir), q, s, e
				}
			}
			groups[id] = g
			order = append(order, g)
		}
		g.files = append(g.files, f)
		g.splits[f.Path] = split
	}
	// Files without a recognizable quant (stray shards, patches) are only
	// offered when nothing in the repo has one.
	var kept []*ggufGroup
	for _, g := range order {
		if g.quant != "" {
			kept = append(kept, g)
		}
	}
	if len(kept) == 0 {
		kept = order
		for _, g := range kept {
			g.qStart, g.qEnd = len(g.name), len(g.name)
		}
	}
	if len(kept) == 0 {
		return nil
	}
	prefix := commonLabelPrefix(kept)
	out := make([]Variant, 0, len(kept))
	seen := map[string]bool{}
	for _, g := range kept {
		sort.SliceStable(g.files, func(i, j int) bool { return g.splits[g.files[i].Path] < g.splits[g.files[j].Path] })
		v := Variant{Format: "gguf", Quant: g.quant, Key: g.label(prefix), ModelFile: g.files[0].Path}
		for _, f := range g.files {
			v.Files = append(v.Files, f.Path)
			v.Size += f.Size
		}
		if seen[v.Key] && g.dir != "" {
			v.Key = g.dir + "/" + v.Key
		}
		for base, n := v.Key, 2; seen[v.Key]; n++ {
			v.Key = base + "-" + strconv.Itoa(n)
		}
		seen[v.Key] = true
		out = append(out, v)
	}
	sort.SliceStable(out, func(i, j int) bool {
		if out[i].Size != out[j].Size {
			return out[i].Size < out[j].Size
		}
		return out[i].Key < out[j].Key
	})
	return out
}

// commonLabelPrefix returns the shared leading part of all group names, cut
// at a separator and never reaching into any quant token.
func commonLabelPrefix(gs []*ggufGroup) int {
	p := gs[0].name[:gs[0].qStart]
	for _, g := range gs[1:] {
		n := g.name[:g.qStart]
		i := 0
		for i < len(p) && i < len(n) && strings.EqualFold(p[i:i+1], n[i:i+1]) {
			i++
		}
		p = p[:i]
	}
	if len(gs) == 1 && gs[0].quant == "" {
		// A single unlabeled file keeps its full name.
		return 0
	}
	cut := strings.LastIndexAny(p, "-._/ ")
	return cut + 1
}

// label is the group's key: its name minus the shared prefix, with the quant
// token in canonical form. Unlabeled groups keep their full name.
func (g *ggufGroup) label(prefix int) string {
	var l string
	if g.quant == "" {
		l = g.name[min(prefix, len(g.name)):]
	} else {
		l = g.name[prefix:g.qStart] + g.quant + g.name[g.qEnd:]
	}
	if l = strings.Trim(l, "-._ "); l == "" {
		return g.name
	}
	return l
}

// safetensorsVariant collects what vLLM needs to load a safetensors repo:
// weights, JSON configs and tokenizer/template files at the repo root.
func safetensorsVariant(files []File) (Variant, bool) {
	// Mistral repos ship consolidated.safetensors next to the HF-format
	// shards; it is only the weights when nothing else is.
	hasHFWeights := false
	for _, f := range files {
		if !strings.Contains(f.Path, "/") && strings.HasSuffix(f.Path, ".safetensors") && !strings.HasPrefix(f.Path, "consolidated") {
			hasHFWeights = true
			break
		}
	}
	v := Variant{Key: "safetensors", Format: "safetensors"}
	weights := false
	for _, f := range files {
		p := f.Path
		if strings.Contains(p, "/") { // original/, onnx/, gguf/ … are other formats or duplicates
			continue
		}
		lp := strings.ToLower(p)
		ext := path.Ext(lp)
		switch {
		case ext == ".safetensors":
			if hasHFWeights && strings.HasPrefix(lp, "consolidated") {
				continue
			}
			weights = true
		case ext == ".json", ext == ".jinja", ext == ".tiktoken", ext == ".model", ext == ".txt", ext == ".py":
		default:
			continue
		}
		v.Files = append(v.Files, p)
		v.Size += f.Size
	}
	if !weights {
		return Variant{}, false
	}
	sort.Strings(v.Files)
	return v, true
}

// MMProjFiles returns the repo's multimodal projector GGUFs, preferred first
// (f16 > bf16 > q8_0 > others).
func MMProjFiles(info *RepoInfo) []File {
	if info == nil {
		return nil
	}
	var out []File
	for _, f := range info.Files {
		if isGGUF(f.Path) && strings.Contains(strings.ToLower(path.Base(f.Path)), "mmproj") {
			out = append(out, f)
		}
	}
	rank := func(f File) int {
		q, _, _ := parseQuant(strings.TrimSuffix(path.Base(f.Path), path.Ext(f.Path)))
		switch q {
		case "F16", "FP16":
			return 0
		case "BF16":
			return 1
		case "Q8_0":
			return 2
		}
		return 3
	}
	sort.SliceStable(out, func(i, j int) bool {
		ri, rj := rank(out[i]), rank(out[j])
		if ri != rj {
			return ri < rj
		}
		di, dj := strings.Count(out[i].Path, "/"), strings.Count(out[j].Path, "/")
		if di != dj {
			return di < dj
		}
		return out[i].Path < out[j].Path
	})
	return out
}
