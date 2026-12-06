package hf

import (
	"slices"
	"testing"
)

func files(spec map[string]int64) []File {
	out := make([]File, 0, len(spec))
	for p, s := range spec {
		out = append(out, File{Path: p, Size: s})
	}
	slices.SortFunc(out, func(a, b File) int {
		if a.Path < b.Path {
			return -1
		}
		return 1
	})
	return out
}

type wantVariant struct {
	key, quant, model string
	files             int
	size              int64
}

func checkVariants(t *testing.T, got []Variant, want []wantVariant) {
	t.Helper()
	if len(got) != len(want) {
		var keys []string
		for _, v := range got {
			keys = append(keys, v.Key)
		}
		t.Fatalf("got %d variants %v, want %d", len(got), keys, len(want))
	}
	for i, w := range want {
		g := got[i]
		if g.Key != w.key || g.Quant != w.quant || g.ModelFile != w.model || len(g.Files) != w.files || g.Size != w.size {
			t.Errorf("variant %d = {key %q quant %q model %q files %d size %d}, want %+v", i, g.Key, g.Quant, g.ModelFile, len(g.Files), g.Size, w)
		}
	}
}

func TestVariantsUnslothSplitSubfolders(t *testing.T) {
	info := &RepoInfo{Files: files(map[string]int64{
		".gitattributes": 1,
		"README.md":      1,
		"BF16/Qwen3-30B-A3B-Instruct-2507-BF16-00002-of-00002.gguf":             11,
		"BF16/Qwen3-30B-A3B-Instruct-2507-BF16-00001-of-00002.gguf":             49,
		"Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf":                               18,
		"Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf":                           17,
		"Qwen3-30B-A3B-Instruct-2507-IQ4_XS.gguf":                               16,
		"UD-Q8_K_XL/Qwen3-30B-A3B-Instruct-2507-UD-Q8_K_XL-00001-of-00002.gguf": 20,
		"UD-Q8_K_XL/Qwen3-30B-A3B-Instruct-2507-UD-Q8_K_XL-00002-of-00002.gguf": 16,
		"mmproj-F16.gguf":      1,
		"mmproj-BF16.gguf":     1,
		"imatrix_unsloth.dat":  1,
		"imatrix_unsloth.gguf": 1,
	})}
	checkVariants(t, Variants(info), []wantVariant{
		{"IQ4_XS", "IQ4_XS", "Qwen3-30B-A3B-Instruct-2507-IQ4_XS.gguf", 1, 16},
		{"UD-Q4_K_XL", "UD-Q4_K_XL", "Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf", 1, 17},
		{"Q4_K_M", "Q4_K_M", "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 1, 18},
		{"UD-Q8_K_XL", "UD-Q8_K_XL", "UD-Q8_K_XL/Qwen3-30B-A3B-Instruct-2507-UD-Q8_K_XL-00001-of-00002.gguf", 2, 36},
		{"BF16", "BF16", "BF16/Qwen3-30B-A3B-Instruct-2507-BF16-00001-of-00002.gguf", 2, 60},
	})
	mm := MMProjFiles(info)
	if len(mm) != 2 || mm[0].Path != "mmproj-F16.gguf" || mm[1].Path != "mmproj-BF16.gguf" {
		t.Fatalf("mmproj order = %v", mm)
	}
}

func TestVariantsSplitOrderAndQuantOnlyInFolder(t *testing.T) {
	// Splits listed out of order, three parts; the folder alone names the quant.
	info := &RepoInfo{Files: files(map[string]int64{
		"Q4_K_M/model-00003-of-00003.gguf": 3,
		"Q4_K_M/model-00001-of-00003.gguf": 1,
		"Q4_K_M/model-00002-of-00003.gguf": 2,
		"Q8_0/model-00001-of-00002.gguf":   10,
		"Q8_0/model-00002-of-00002.gguf":   10,
	})}
	vs := Variants(info)
	checkVariants(t, vs, []wantVariant{
		{"Q4_K_M", "Q4_K_M", "Q4_K_M/model-00001-of-00003.gguf", 3, 6},
		{"Q8_0", "Q8_0", "Q8_0/model-00001-of-00002.gguf", 2, 20},
	})
	if want := []string{"Q4_K_M/model-00001-of-00003.gguf", "Q4_K_M/model-00002-of-00003.gguf", "Q4_K_M/model-00003-of-00003.gguf"}; !slices.Equal(vs[0].Files, want) {
		t.Fatalf("files = %v", vs[0].Files)
	}
}

func TestVariantsMradermacherImatrix(t *testing.T) {
	info := &RepoInfo{Files: files(map[string]int64{
		"Huihui-Qwen3-8B-abliterated-v2.i1-IQ4_XS.gguf": 45,
		"Huihui-Qwen3-8B-abliterated-v2.i1-Q4_K_M.gguf": 50,
		"Huihui-Qwen3-8B-abliterated-v2.i1-Q6_K.gguf":   67,
		"Huihui-Qwen3-8B-abliterated-v2.imatrix.gguf":   1,
		"imatrix.dat": 1,
	})}
	checkVariants(t, Variants(info), []wantVariant{
		{"i1-IQ4_XS", "i1-IQ4_XS", "Huihui-Qwen3-8B-abliterated-v2.i1-IQ4_XS.gguf", 1, 45},
		{"i1-Q4_K_M", "i1-Q4_K_M", "Huihui-Qwen3-8B-abliterated-v2.i1-Q4_K_M.gguf", 1, 50},
		{"i1-Q6_K", "i1-Q6_K", "Huihui-Qwen3-8B-abliterated-v2.i1-Q6_K.gguf", 1, 67},
	})
}

func TestVariantsDisambiguatesSameQuant(t *testing.T) {
	// Same quant in several flavours must yield distinct keys; lowercase
	// quant names are canonicalized; stray non-quant shards are dropped.
	info := &RepoInfo{Files: files(map[string]int64{
		"Model-27B-abliterated-GSQ-RCO-IQ3_S.gguf":     11,
		"Model-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf": 12,
		"Model-27B-abliterated-UD-DW-IQ3_S.gguf":       13,
		"Model-27B-abliterated-UD-IQ3_S.gguf":          14,
		"Model-27B-abliterated-q4_k_m.gguf":            16,
		"Model-27B-abliterated-bf16.gguf":              54,
		"patch/Model-27B-abliterated-patch-all-0.gguf": 5,
	})}
	checkVariants(t, Variants(info), []wantVariant{
		{"GSQ-RCO-IQ3_S", "IQ3_S", "Model-27B-abliterated-GSQ-RCO-IQ3_S.gguf", 1, 11},
		{"GSQ-RCO-IQ3_S-mtp", "IQ3_S", "Model-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf", 1, 12},
		{"UD-DW-IQ3_S", "IQ3_S", "Model-27B-abliterated-UD-DW-IQ3_S.gguf", 1, 13},
		{"UD-IQ3_S", "UD-IQ3_S", "Model-27B-abliterated-UD-IQ3_S.gguf", 1, 14},
		{"Q4_K_M", "Q4_K_M", "Model-27B-abliterated-q4_k_m.gguf", 1, 16},
		{"BF16", "BF16", "Model-27B-abliterated-bf16.gguf", 1, 54},
	})
}

func TestVariantsSingleAndUnlabeled(t *testing.T) {
	checkVariants(t, Variants(&RepoInfo{Files: files(map[string]int64{"gpt-oss-20b-MXFP4.gguf": 12})}), []wantVariant{
		{"MXFP4", "MXFP4", "gpt-oss-20b-MXFP4.gguf", 1, 12},
	})
	checkVariants(t, Variants(&RepoInfo{Files: files(map[string]int64{"model.gguf": 7, "mmproj.gguf": 1})}), []wantVariant{
		{"model", "", "model.gguf", 1, 7},
	})
}

func TestVariantsSafetensors(t *testing.T) {
	info := &RepoInfo{Files: files(map[string]int64{
		"config.json":                      1,
		"generation_config.json":           1,
		"model-00001-of-00002.safetensors": 100,
		"model-00002-of-00002.safetensors": 50,
		"model.safetensors.index.json":     1,
		"tokenizer.json":                   2,
		"tokenizer_config.json":            1,
		"tokenizer.model":                  1,
		"chat_template.jinja":              1,
		"merges.txt":                       1,
		"consolidated.safetensors":         150,
		"params.json":                      1,
		"original/consolidated.00.pth":     150,
		"original/params.json":             1,
		"pytorch_model.bin":                150,
		"assets/banner.png":                1,
		"README.md":                        1,
		"onnx/model.onnx":                  10,
		"Model-Q4_K_M.gguf":                40,
	})}
	vs := Variants(info)
	if len(vs) != 2 || vs[0].Key != "Q4_K_M" || vs[1].Key != "safetensors" {
		t.Fatalf("variants = %+v", vs)
	}
	st := vs[1]
	want := []string{
		"chat_template.jinja", "config.json", "generation_config.json", "merges.txt",
		"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json",
		"params.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
	}
	if !slices.Equal(st.Files, want) {
		t.Fatalf("safetensors files = %v\nwant %v", st.Files, want)
	}
	if st.Size != 160 || st.Format != "safetensors" || st.ModelFile != "" {
		t.Fatalf("safetensors variant = %+v", st)
	}
	// A Mistral-format-only repo keeps consolidated.safetensors.
	only := Variants(&RepoInfo{Files: files(map[string]int64{"consolidated.safetensors": 9, "params.json": 1, "tekken.json": 1})})
	if len(only) != 1 || only[0].Size != 11 {
		t.Fatalf("mistral-only variants = %+v", only)
	}
}

func TestParseQuant(t *testing.T) {
	cases := map[string]string{
		"Llama-3.3-70B-Instruct-Q4_0_4_4":          "Q4_0_4_4",
		"qwen2.5-coder-7b-instruct-q4_k_m":         "Q4_K_M",
		"Model-UD-TQ1_0":                           "UD-TQ1_0",
		"Qwen3-30B-A3B-Instruct-2507":              "",
		"QwQ-32B":                                  "",
		"Model.F16":                                "F16",
		"Model-IQ2_XXS-mtp":                        "IQ2_XXS",
		"gpt-oss-120b-mxfp4_moe":                   "MXFP4_MOE",
		"DeepSeek-R1-0528-Qwen3-8B-Q8_0":           "Q8_0",
		"Huihui-Qwen3-8B-abliterated-v2.i1-Q4_K_S": "i1-Q4_K_S",
	}
	for in, want := range cases {
		if got, _, _ := parseQuant(in); got != want {
			t.Errorf("parseQuant(%q) = %q, want %q", in, got, want)
		}
	}
}
