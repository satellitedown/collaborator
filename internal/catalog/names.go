package catalog

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/satellitedown/collaborator/internal/hf"
)

// variantPreference is the default quant pick order: the usual quality/size
// sweet spot first.
var variantPreference = []string{"Q4_K_M", "UD-Q4_K_XL", "IQ4_XS", "Q4_K_S", "Q5_K_M", "Q8_0"}

var quantBitsRe = regexp.MustCompile(`^[A-Z]*Q(\d)`)

// quantBits estimates bits per weight of a quant name; 0 when unknown.
func quantBits(q string) int {
	q = strings.TrimPrefix(strings.TrimPrefix(strings.ToUpper(q), "UD-"), "I1-")
	switch {
	case q == "F32":
		return 32
	case q == "F16" || q == "BF16" || q == "FP16":
		return 16
	case q == "FP8":
		return 8
	case strings.HasPrefix(q, "MXFP4"):
		return 4
	}
	if m := quantBitsRe.FindStringSubmatch(q); m != nil {
		n, _ := strconv.Atoi(m[1])
		return n
	}
	return 0
}

// RecommendVariant returns the index of the default variant, or -1 for none.
// GGUF quants follow variantPreference (imatrix "i1-" versions count as the
// plain quant, plain names beat flavoured ones like "UD-DW-Q4_K_M"), then
// the smallest variant of at least 4 bits; safetensors only without GGUF.
func RecommendVariant(vs []hf.Variant) int {
	var ggufIdx []int
	stIdx := -1
	for i, v := range vs {
		switch v.Format {
		case "gguf":
			ggufIdx = append(ggufIdx, i)
		case "safetensors":
			if stIdx < 0 {
				stIdx = i
			}
		}
	}
	if len(ggufIdx) == 0 {
		return stIdx
	}
	for _, pref := range variantPreference {
		best := -1
		for _, i := range ggufIdx {
			if !strings.EqualFold(strings.TrimPrefix(vs[i].Quant, "i1-"), pref) {
				continue
			}
			if best < 0 || betterNamed(vs[i], vs[best]) {
				best = i
			}
		}
		if best >= 0 {
			return best
		}
	}
	best, fallback := -1, -1
	for _, i := range ggufIdx {
		bits := quantBits(vs[i].Quant)
		if bits == 0 || bits >= 4 {
			if best < 0 || vs[i].Size < vs[best].Size {
				best = i
			}
		} else if fallback < 0 || vs[i].Size > vs[fallback].Size {
			// Everything is below 4 bits: take the highest-precision one.
			fallback = i
		}
	}
	if best >= 0 {
		return best
	}
	return fallback
}

// betterNamed prefers a variant keyed exactly by its quant, then the
// shorter key, then the smaller file.
func betterNamed(a, b hf.Variant) bool {
	ap, bp := a.Key == a.Quant, b.Key == b.Quant
	if ap != bp {
		return ap
	}
	if len(a.Key) != len(b.Key) {
		return len(a.Key) < len(b.Key)
	}
	return a.Size < b.Size
}

const maxSlugLen = 64

var ggufSuffixRe = regexp.MustCompile(`(?i)[-_.]gguf$`)

// repoName returns the repo name without owner and without a GGUF suffix.
func repoName(repo string) string {
	name := repo[strings.LastIndex(repo, "/")+1:]
	return ggufSuffixRe.ReplaceAllString(name, "")
}

func slugPart(s string) string {
	var b strings.Builder
	dash := false
	for _, r := range strings.ToLower(s) {
		ok := r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-'
		if !ok {
			r = '-'
		}
		if r == '-' {
			if dash {
				continue
			}
			dash = true
		} else {
			dash = false
		}
		b.WriteRune(r)
	}
	return strings.Trim(b.String(), "-._")
}

// Slug returns the served model id: the lowercased repo name (no owner,
// no -gguf suffix), plus "-<quant>" when quant is set; only [a-z0-9._-],
// at most 64 characters.
func Slug(repo, quant string) string {
	name := slugPart(repoName(repo))
	q := slugPart(quant)
	// mradermacher "…-i1-GGUF" repos already carry the i1 marker.
	if strings.HasPrefix(q, "i1-") && strings.HasSuffix(name, "-i1") {
		name = strings.TrimSuffix(name, "-i1")
	}
	if q == "" {
		if len(name) > maxSlugLen {
			name = strings.TrimRight(name[:maxSlugLen], "-._")
		}
		return name
	}
	if len(q) > maxSlugLen/2 {
		q = strings.TrimRight(q[:maxSlugLen/2], "-._")
	}
	if room := maxSlugLen - len(q) - 1; len(name) > room {
		name = strings.TrimRight(name[:room], "-._")
	}
	if name == "" {
		return q
	}
	return name + "-" + q
}

// knownCasing fixes words that plain capitalization gets wrong.
var knownCasing = map[string]string{
	"gpt": "GPT", "oss": "OSS", "moe": "MoE", "it": "IT", "vl": "VL", "ud": "UD",
	"awq": "AWQ", "gptq": "GPTQ", "fp8": "FP8", "fp16": "FP16", "bf16": "BF16",
	"qwq": "QwQ", "deepseek": "DeepSeek", "glm": "GLM", "llm": "LLM", "mtp": "MTP",
	"smollm": "SmolLM", "smollm2": "SmolLM2", "smollm3": "SmolLM3", "olmo": "OLMo",
	"internlm": "InternLM", "minicpm": "MiniCPM", "exaone": "EXAONE", "lfm2": "LFM2",
	"hf": "HF", "dpo": "DPO", "sft": "SFT", "rl": "RL",
}

var sizeWordRe = regexp.MustCompile(`^[a-z]?\d+(?:\.\d+)?[bmkt]$|^\d+x\d+(?:\.\d+)?[bm]$`)

// DisplayName turns a repo into a readable name, e.g.
// ("huihui-ai/Qwen3-8B-abliterated-GGUF", "Q4_K_M") → "Qwen3 8B Abliterated · Q4_K_M".
func DisplayName(repo, quant string) string {
	words := strings.FieldsFunc(repoName(repo), func(r rune) bool { return r == '-' || r == '_' || r == ' ' })
	for i, w := range words {
		lw := strings.ToLower(w)
		switch {
		case knownCasing[lw] != "":
			words[i] = knownCasing[lw]
		case w != lw:
			// Already has capitals: keep the author's casing.
		case sizeWordRe.MatchString(lw):
			words[i] = strings.ToUpper(lw)
		case lw[0] >= 'a' && lw[0] <= 'z' && !hasDigitPrefixVersion(lw):
			words[i] = strings.ToUpper(lw[:1]) + lw[1:]
		}
	}
	name := strings.Join(words, " ")
	if quant != "" {
		name += " · " + quant
	}
	return name
}

// hasDigitPrefixVersion keeps version-like words such as "v2" or "i1" lowercase.
func hasDigitPrefixVersion(w string) bool {
	return len(w) >= 2 && (w[0] == 'v' || w[0] == 'i') && w[1] >= '0' && w[1] <= '9'
}
