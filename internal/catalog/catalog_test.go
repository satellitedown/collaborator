package catalog

import (
	"strings"
	"testing"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/hf"
)

func TestGPUTable(t *testing.T) {
	var ids []string
	for _, g := range GPUs {
		ids = append(ids, g.ID)
	}
	if got := strings.Join(ids, ","); got != "T4,L4,A100,A100-80,H100,G4" {
		t.Fatalf("GPU order = %s", got)
	}
	g, ok := GPUByID("a100-80")
	if !ok || g.CLI != "A100" || !g.HighMem || g.VRAMMiB != 81920 {
		t.Fatalf("A100-80 = %+v, %v", g, ok)
	}
	if _, ok := GPUByID("V100"); ok {
		t.Fatal("unknown GPU found")
	}
}

// llama31Q4 is Llama 3.1 8B Instruct Q4_K_M with a q8_0 KV cache.
func llama31Q4() Profile {
	meta := &hf.GGUFMeta{Architecture: "llama", ContextLength: 131072, BlockCount: 32,
		EmbeddingLength: 4096, HeadCount: 32, HeadCountKV: []int{8}}
	return GGUFProfile(meta, hf.Variant{Format: "gguf", Size: 4920739232}, 0, "q8_0")
}

func TestGGUFSizing(t *testing.T) {
	p := llama31Q4()
	// 32 layers · 8 KV heads · (128+128) · 1.0625 bytes.
	if p.KVBytesPerToken != 69632 || p.Engine != api.EngineLlamaCpp || p.MaxContext != 131072 {
		t.Fatalf("profile = %+v", p)
	}
	if f16 := GGUFProfile(&hf.GGUFMeta{BlockCount: 32, EmbeddingLength: 4096, HeadCount: 32, HeadCountKV: []int{8}}, hf.Variant{}, 0, "f16"); f16.KVBytesPerToken != 131072 {
		t.Fatalf("f16 KV = %d", f16.KVBytesPerToken)
	}
	// T4: 15360 MiB·0.92 − weights − 1.5 GiB = 8286285203 B → 118784 tokens.
	if got := MaxContext(p, 15360); got != 118784 {
		t.Fatalf("T4 context = %d", got)
	}
	// L4 has room for more than the trained context: clamp.
	if got := MaxContext(p, 23034); got != 131072 {
		t.Fatalf("L4 context = %d", got)
	}
	// An mmproj eats into the same budget.
	withProj := p
	withProj.ExtraBytes = 4 << 30
	if got := MaxContext(withProj, 15360); got >= 118784 || got <= 0 {
		t.Fatalf("mmproj not counted: %d", got)
	}
	if got := MaxContext(Profile{Engine: api.EngineLlamaCpp, WeightsBytes: 20 << 30, KVBytesPerToken: 1000}, 15360); got != 0 {
		t.Fatalf("oversized model context = %d", got)
	}
	// Recurrent model without KV: fixed 8K (or the trained context if shorter).
	if got := MaxContext(Profile{Engine: api.EngineLlamaCpp, WeightsBytes: 1 << 30, MaxContext: 1 << 20}, 15360); got != 8192 {
		t.Fatalf("no-KV context = %d", got)
	}
	if got := MaxContext(Profile{Engine: api.EngineLlamaCpp, WeightsBytes: 1 << 30, MaxContext: 4096}, 15360); got != 4096 {
		t.Fatalf("no-KV short context = %d", got)
	}
}

func TestEvaluateVLLM(t *testing.T) {
	// Qwen3-8B bf16 on vLLM: 36 layers · 8 KV heads · 128 · 2 (K+V) · 2 bytes.
	cfg := &hf.ModelConfig{ModelType: "qwen3", NumLayers: 36, NumHeads: 32, NumKVHeads: 8, HeadDim: 128,
		HiddenSize: 4096, MaxPositionEmbeddings: 40960}
	p := SafetensorsProfile(cfg, hf.Variant{Format: "safetensors", Size: 16381470720})
	if p.KVBytesPerToken != 147456 || p.Engine != api.EngineVLLM {
		t.Fatalf("profile = %+v", p)
	}
	fits := Evaluate(p, GPUs[:3], map[string]float64{"L4": 1.8}, map[string]int{"A100": 40000})
	byID := map[string]Fit{}
	for _, f := range fits {
		byID[f.GPU] = f
	}
	t4, l4, a100 := byID["T4"], byID["L4"], byID["A100"]
	if t4.Fits || t4.MaxContext != 0 || !strings.Contains(t4.Note, "needs ~6.1 GiB more") || !strings.Contains(t4.Note, "no bf16") {
		t.Fatalf("T4 = %+v", t4)
	}
	// L4: (23034 MiB·0.90 − weights − 2 GiB) / 147456 → 21504 ≥ 16384.
	if !l4.Fits || l4.MaxContext != 21504 || l4.CUPerHour != 1.8 || !strings.Contains(l4.Note, "21K of 40K") {
		t.Fatalf("L4 = %+v", l4)
	}
	if !a100.Fits || a100.VRAMMiB != 40000 || a100.MaxContext != 40960 || a100.Note != "" || a100.CUPerHour != 5.40 {
		t.Fatalf("A100 = %+v", a100)
	}
	if got := Recommend(fits, nil); got != "L4" {
		t.Fatalf("recommend = %s", got)
	}
}

func TestMinContext(t *testing.T) {
	if MinContext(Profile{MaxContext: 8192}) != 8192 || MinContext(Profile{MaxContext: 131072}) != 16384 || MinContext(Profile{}) != 16384 {
		t.Fatal("MinContext wrong")
	}
	// A model whose whole trained context is short fits at that context.
	p := Profile{Engine: api.EngineLlamaCpp, WeightsBytes: 1 << 30, KVBytesPerToken: 100000, MaxContext: 4096}
	if f := Evaluate(p, GPUs[:1], nil, nil)[0]; !f.Fits || f.MaxContext != 4096 {
		t.Fatalf("short-context fit = %+v", f)
	}
}

func TestRecommendOrdering(t *testing.T) {
	fits := []Fit{
		{GPU: "H100", Fits: true, CUPerHour: 0, VRAMMiB: 81559},
		{GPU: "A100-80", Fits: true, CUPerHour: 7.52, VRAMMiB: 81920},
		{GPU: "T4", Fits: false, CUPerHour: 1.19},
		{GPU: "A100", Fits: true, CUPerHour: 5.40, VRAMMiB: 40960},
		{GPU: "G4", Fits: true, CUPerHour: 0, VRAMMiB: 97887},
	}
	cases := []struct {
		unavailable map[string]bool
		want        string
	}{
		{nil, "A100"},
		{map[string]bool{"A100": true}, "A100-80"},
		// Only unknown-rate GPUs left: the smaller one.
		{map[string]bool{"A100": true, "A100-80": true}, "H100"},
		{map[string]bool{"A100": true, "A100-80": true, "H100": true, "G4": true}, ""},
	}
	for _, c := range cases {
		if got := Recommend(fits, c.unavailable); got != c.want {
			t.Errorf("unavailable %v: got %q, want %q", c.unavailable, got, c.want)
		}
	}
}

func TestRecommendVariant(t *testing.T) {
	v := func(key, quant string, size int64) hf.Variant {
		return hf.Variant{Key: key, Format: "gguf", Quant: quant, Size: size}
	}
	st := hf.Variant{Key: "safetensors", Format: "safetensors", Size: 100}
	cases := []struct {
		vs   []hf.Variant
		want int
	}{
		{[]hf.Variant{v("Q3_K_M", "Q3_K_M", 3), v("UD-DW-Q4_K_M", "Q4_K_M", 6), v("Q4_K_M", "Q4_K_M", 5), v("UD-Q4_K_XL", "UD-Q4_K_XL", 5), st}, 2},
		{[]hf.Variant{v("IQ4_XS", "IQ4_XS", 4), v("UD-Q4_K_XL", "UD-Q4_K_XL", 5), v("Q8_0", "Q8_0", 9)}, 1},
		{[]hf.Variant{v("i1-IQ4_XS", "i1-IQ4_XS", 4), v("i1-Q4_K_M", "i1-Q4_K_M", 5)}, 1},
		// No preferred quant: smallest ≥4-bit.
		{[]hf.Variant{v("Q2_K", "Q2_K", 2), v("Q6_K", "Q6_K", 7), v("Q4_0", "Q4_0", 4), v("BF16", "BF16", 16)}, 2},
		// Everything below 4 bits: the highest precision available.
		{[]hf.Variant{v("IQ1_S", "IQ1_S", 1), v("Q3_K_L", "Q3_K_L", 3), v("Q2_K", "Q2_K", 2)}, 1},
		{[]hf.Variant{st}, 0},
		{nil, -1},
	}
	for i, c := range cases {
		if got := RecommendVariant(c.vs); got != c.want {
			t.Errorf("case %d: got %d, want %d", i, got, c.want)
		}
	}
}

func TestSlugAndDisplayName(t *testing.T) {
	slugs := []struct{ repo, quant, want string }{
		{"huihui-ai/Huihui-Qwen3-8B-abliterated-GGUF", "Q4_K_M", "huihui-qwen3-8b-abliterated-q4_k_m"},
		{"mradermacher/Huihui-Qwen3-8B-abliterated-v2-i1-GGUF", "i1-Q4_K_M", "huihui-qwen3-8b-abliterated-v2-i1-q4_k_m"},
		{"Qwen/Qwen3-8B", "", "qwen3-8b"},
		{"org/Weird Name+Plus_GGUF", "UD-Q4_K_XL", "weird-name-plus-ud-q4_k_xl"},
		{"org/" + strings.Repeat("very-long-model-name-", 6) + "GGUF", "UD-Q4_K_XL", "very-long-model-name-very-long-model-name-very-long-m-ud-q4_k_xl"},
	}
	for _, s := range slugs {
		got := Slug(s.repo, s.quant)
		if got != s.want || len(got) > 64 {
			t.Errorf("Slug(%q,%q) = %q, want %q", s.repo, s.quant, got, s.want)
		}
	}
	names := []struct{ repo, quant, want string }{
		{"huihui-ai/Qwen3-8B-abliterated-GGUF", "Q4_K_M", "Qwen3 8B Abliterated · Q4_K_M"},
		{"unsloth/gpt-oss-20b-GGUF", "MXFP4", "GPT OSS 20B · MXFP4"},
		{"Qwen/Qwen3-30B-A3B-Instruct-2507", "", "Qwen3 30B A3B Instruct 2507"},
		{"mradermacher/Huihui-Qwen3-8B-abliterated-v2-i1-GGUF", "i1-Q4_K_M", "Huihui Qwen3 8B Abliterated v2 i1 · i1-Q4_K_M"},
		{"bartowski/Qwen_QwQ-32B-GGUF", "", "Qwen QwQ 32B"},
	}
	for _, n := range names {
		if got := DisplayName(n.repo, n.quant); got != n.want {
			t.Errorf("DisplayName(%q,%q) = %q, want %q", n.repo, n.quant, got, n.want)
		}
	}
}

const (
	qwen3Tpl   = `{%- if tools %}<tools>{% for tool in tools %}{{ tool | tojson }}{% endfor %}</tools>{% endif %}<tool_call>{%- if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>{% endif %}`
	coderTpl   = `{% if tools %}<tools>{% endif %}<tool_call>\n<function={{ tool_call.name }}>`
	llama3Tpl  = `<|start_header_id|>system<|end_header_id|>{% if tools is not none %}Environment: ipython{% endif %}<|python_tag|><|eot_id|>`
	r1Tpl      = `{% for message in messages %}{{ message.content }}{% endfor %}<｜Assistant｜><think>\n`
	plainTpl   = `{% for message in messages %}<|user|>{{ message.content }}{% endfor %}`
	phi4Tpl    = `{% if message.tools %}<|tool|>{{ message.tools }}<|/tool|>{% endif %}`
	granite4   = `{%- if tools %}<|start_of_role|>available_tools<|end_of_role|>{% endif %}<tool_call>`
	gptOSSTpl  = `<|start|>assistant<|channel|>analysis<|message|>{{ message.thinking }}`
	mistralTpl = `[AVAILABLE_TOOLS]{{ tools|tojson }}[/AVAILABLE_TOOLS][TOOL_CALLS]`
)

func TestDetectTemplates(t *testing.T) {
	if r, f := DetectReasoning(qwen3Tpl); !r || f != "qwen-chat-template" {
		t.Errorf("qwen3: %v %q", r, f)
	}
	if r, f := DetectReasoning(r1Tpl); !r || f != "" {
		t.Errorf("r1: %v %q", r, f)
	}
	if r, _ := DetectReasoning(plainTpl); r {
		t.Error("plain template detected as reasoning")
	}
	for name, tpl := range map[string]string{"qwen3": qwen3Tpl, "llama3": llama3Tpl, "mistral": mistralTpl, "phi4": phi4Tpl} {
		if !DetectToolCalls(tpl) {
			t.Errorf("%s: tool calls not detected", name)
		}
	}
	if DetectToolCalls(plainTpl) || DetectToolCalls(r1Tpl) {
		t.Error("tool calls detected in a template without tools")
	}
}

func TestDetectVision(t *testing.T) {
	gguf := &hf.RepoInfo{PipelineTag: "image-text-to-text", Files: []hf.File{{Path: "m-Q4_K_M.gguf"}}}
	if DetectVision(gguf, nil) {
		t.Error("GGUF repo without mmproj reported as vision")
	}
	gguf.Files = append(gguf.Files, hf.File{Path: "mmproj-F16.gguf"})
	if !DetectVision(gguf, nil) {
		t.Error("mmproj not detected")
	}
	st := &hf.RepoInfo{PipelineTag: "image-text-to-text", Files: []hf.File{{Path: "model.safetensors"}}}
	if !DetectVision(st, nil) {
		t.Error("image-text-to-text safetensors repo not vision")
	}
	if !DetectVision(&hf.RepoInfo{}, &hf.ModelConfig{Vision: true}) || DetectVision(nil, nil) {
		t.Error("config vision flag ignored")
	}
}

func TestVLLMParsers(t *testing.T) {
	cases := []struct {
		modelType, tpl, tool, reasoning string
	}{
		{"qwen3", qwen3Tpl, "hermes", "qwen3"},
		{"qwen3_moe", coderTpl, "qwen3_coder", ""},
		{"qwen2", plainTpl + "<tool_call>", "hermes", ""},
		{"llama", llama3Tpl, "llama3_json", ""},
		{"llama", "<tool_call>", "hermes", ""},
		{"llama4", llama3Tpl, "llama4_pythonic", ""},
		{"mistral", mistralTpl, "mistral", ""},
		{"mixtral", mistralTpl, "mistral", ""},
		{"gpt_oss", gptOSSTpl, "openai", "openai_gptoss"},
		{"glm4_moe", "", "glm45", "glm45"},
		{"deepseek_v3", r1Tpl, "deepseek_v3", "deepseek_r1"},
		{"deepseek_v3", plainTpl, "deepseek_v3", ""},
		{"granite", plainTpl, "granite", ""},
		{"granitemoehybrid", granite4, "hermes", ""},
		{"phi3", phi4Tpl, "phi4_mini_json", ""},
		{"cohere2", plainTpl, "", ""},
		{"exaone4", plainTpl + "<tool_call>", "hermes", ""},
	}
	for _, c := range cases {
		tool, reasoning := VLLMParsers(&hf.ModelConfig{ModelType: c.modelType}, c.tpl)
		if tool != c.tool || reasoning != c.reasoning {
			t.Errorf("%s: got (%q,%q), want (%q,%q)", c.modelType, tool, reasoning, c.tool, c.reasoning)
		}
	}
	if tool, _ := VLLMParsers(nil, ""); tool != "" {
		t.Errorf("nil config: %q", tool)
	}
}
