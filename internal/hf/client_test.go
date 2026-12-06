package hf

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func testClient(t *testing.T, h http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(h)
	t.Cleanup(srv.Close)
	c := New("")
	c.Endpoint = srv.URL
	return c
}

func TestRepoFollowsTreePagination(t *testing.T) {
	var treeCalls int
	c := testClient(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/api/models/org/model-GGUF/revision/main":
			fmt.Fprint(w, `{"id":"org/model-GGUF","sha":"abc123","gated":"manual","private":false,
				"tags":["gguf","license:mit","base_model:org/base","base_model:quantized:org/base"],
				"pipeline_tag":"text-generation","cardData":{"license":"apache-2.0"},
				"gguf":{"total":8000,"architecture":"qwen3","context_length":40960,"chat_template":"tpl"}}`)
		case r.URL.Path == "/api/models/org/model-GGUF/tree/abc123":
			treeCalls++
			if r.URL.Query().Get("recursive") != "true" {
				t.Errorf("tree not recursive: %s", r.URL)
			}
			if r.URL.Query().Get("cursor") == "" {
				w.Header().Set("Link", `<`+"/api/models/org/model-GGUF/tree/abc123?recursive=true&cursor=p2"+`>; rel="next"`)
				fmt.Fprint(w, `[{"type":"directory","path":"Q8_0","size":0},
					{"type":"file","path":"m-Q4_K_M.gguf","size":135,"lfs":{"oid":"deadbeef","size":5000}}]`)
				return
			}
			fmt.Fprint(w, `[{"type":"file","path":"Q8_0/m-Q8_0-00001-of-00002.gguf","size":4000},
				{"type":"file","path":"Q8_0/m-Q8_0-00002-of-00002.gguf","size":4000}]`)
		default:
			http.NotFound(w, r)
		}
	})
	info, err := c.Repo(context.Background(), "org/model-GGUF", "")
	if err != nil {
		t.Fatal(err)
	}
	if treeCalls != 2 || len(info.Files) != 3 {
		t.Fatalf("tree calls %d, files %+v", treeCalls, info.Files)
	}
	if f := info.Files[0]; f.Size != 5000 || f.SHA256 != "deadbeef" {
		t.Fatalf("LFS file = %+v", f)
	}
	if !info.Gated || info.SHA != "abc123" || info.License != "apache-2.0" || info.Params != 8000 ||
		len(info.BaseModels) != 1 || info.BaseModels[0] != "org/base" || info.GGUF == nil || info.GGUF.ContextLength != 40960 {
		t.Fatalf("info = %+v", info)
	}
	vs := Variants(info)
	if len(vs) != 2 || vs[1].Key != "Q8_0" || vs[1].Size != 8000 {
		t.Fatalf("variants = %+v", vs)
	}
}

func TestErrorsMapping(t *testing.T) {
	c := testClient(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/models/org/gated/revision/main":
			w.Header().Set("X-Error-Code", "GatedRepo")
			w.WriteHeader(http.StatusUnauthorized)
		case "/api/models/org/private/revision/main":
			w.WriteHeader(http.StatusUnauthorized)
			fmt.Fprint(w, `{"error":"Invalid username or password."}`)
		case "/api/models/org/badrev/revision/v9":
			w.Header().Set("X-Error-Code", "RevisionNotFound")
			w.WriteHeader(http.StatusNotFound)
		default:
			w.Header().Set("X-Error-Code", "RepoNotFound")
			w.WriteHeader(http.StatusNotFound)
		}
	})
	ctx := context.Background()
	_, err := c.Repo(ctx, "org/gated", "")
	if !errors.Is(err, ErrUnauthorized) || !strings.Contains(err.Error(), "Hugging Face token") {
		t.Errorf("gated: %v", err)
	}
	_, err = c.Repo(ctx, "org/private", "")
	if !errors.Is(err, ErrUnauthorized) || !strings.Contains(err.Error(), "Hugging Face token") {
		t.Errorf("private: %v", err)
	}
	_, err = c.Repo(ctx, "org/missing", "")
	if !errors.Is(err, ErrNotFound) || !strings.Contains(err.Error(), "repository not found") {
		t.Errorf("missing: %v", err)
	}
	_, err = c.Repo(ctx, "org/badrev", "v9")
	if !errors.Is(err, ErrNotFound) || !strings.Contains(err.Error(), "revision not found") {
		t.Errorf("bad revision: %v", err)
	}
	if _, err := c.Repo(ctx, "../etc/passwd", ""); err == nil || !strings.Contains(err.Error(), "invalid") {
		t.Errorf("path traversal accepted: %v", err)
	}
}

func TestSearchQuery(t *testing.T) {
	c := testClient(t, func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		if q.Get("search") != "abliterated" || q.Get("sort") != "trendingScore" || q.Get("limit") != "100" ||
			q.Get("filter") != "gguf" || q.Get("direction") != "-1" {
			t.Errorf("query = %v", q)
		}
		fmt.Fprint(w, `[{"id":"a/b-GGUF","downloads":10,"likes":2,"lastModified":"2026-11-15T22:14:39.000Z",
			"tags":["gguf","safetensors"],"pipeline_tag":"text-generation","gated":false,"library_name":"transformers"},
			{"id":"c/d","gated":"auto","library_name":"gguf"}]`)
	})
	got, err := c.Search(context.Background(), SearchOptions{Query: " abliterated ", GGUFOnly: true, Sort: "trending", Limit: 500})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Downloads != 10 || got[0].LastModified.Year() != 2026 ||
		strings.Join(got[0].Formats, ",") != "gguf,safetensors" || !got[1].Gated || strings.Join(got[1].Formats, ",") != "gguf" {
		t.Fatalf("results = %+v", got)
	}
	if _, err := c.Search(context.Background(), SearchOptions{Sort: "random"}); err == nil {
		t.Fatal("unknown sort accepted")
	}
}

func TestChatTemplateFallbacks(t *testing.T) {
	c := testClient(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/org/list/resolve/main/tokenizer_config.json":
			fmt.Fprint(w, `{"chat_template":[{"name":"tool_use","template":"T"},{"name":"default","template":"D"}]}`)
		case "/org/jinja/resolve/main/chat_template.jinja":
			fmt.Fprint(w, "J")
		case "/org/none/resolve/main/tokenizer_config.json":
			fmt.Fprint(w, `{"model_max_length":1}`)
		default:
			w.Header().Set("X-Error-Code", "EntryNotFound")
			w.WriteHeader(http.StatusNotFound)
		}
	})
	for repo, want := range map[string]string{"org/list": "D", "org/jinja": "J", "org/none": ""} {
		got, err := c.ChatTemplate(context.Background(), repo, "")
		if err != nil || got != want {
			t.Errorf("%s: %q, %v; want %q", repo, got, err, want)
		}
	}
}

func TestResolveURL(t *testing.T) {
	got := ResolveURL("", "org/m", "refs/pr/1", "UD Q4/m#1.gguf")
	if want := "https://huggingface.co/org/m/resolve/refs%2Fpr%2F1/UD%20Q4/m%231.gguf"; got != want {
		t.Fatalf("got %s\nwant %s", got, want)
	}
}

func TestConfigMultimodalAndHybrid(t *testing.T) {
	// Gemma 3 style: text fields nested under text_config.
	cfg, err := parseConfig([]byte(`{"model_type":"gemma3","architectures":["Gemma3ForConditionalGeneration"],
		"vision_config":{"hidden_size":1152},"torch_dtype":"bfloat16",
		"text_config":{"model_type":"gemma3_text","num_hidden_layers":62,"num_attention_heads":32,
		"num_key_value_heads":16,"head_dim":128,"hidden_size":5376,"max_position_embeddings":131072,"sliding_window":1024}}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "gemma3" || !cfg.Vision || cfg.NumLayers != 62 || cfg.NumKVHeads != 16 ||
		cfg.MaxPositionEmbeddings != 131072 || cfg.SlidingWindow != 1024 || cfg.TorchDtype != "bfloat16" {
		t.Fatalf("gemma3 = %+v", cfg)
	}
	if got := cfg.KVBytesPerToken(2); got != 62*16*128*2*2 {
		t.Fatalf("gemma3 KV = %d", got)
	}

	// Qwen3.5 style hybrid: only full_attention layers keep a KV cache.
	cfg, err = parseConfig([]byte(`{"model_type":"qwen3_5","text_config":{"num_hidden_layers":8,
		"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"hidden_size":2048,
		"layer_types":["linear_attention","linear_attention","linear_attention","full_attention",
		"linear_attention","linear_attention","linear_attention","full_attention"]},
		"quantization_config":{"quant_method":"fp8"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := cfg.KVBytesPerToken(2); got != 2*2*256*2*2 {
		t.Fatalf("hybrid KV = %d", got)
	}
	if cfg.QuantMethod != "fp8" || cfg.Vision {
		t.Fatalf("hybrid = %+v", cfg)
	}

	// Qwen3-Next: full_attention_interval instead of layer_types.
	cfg, _ = parseConfig([]byte(`{"model_type":"qwen3_next","num_hidden_layers":48,"num_attention_heads":16,
		"num_key_value_heads":2,"head_dim":256,"full_attention_interval":4}`))
	if got := cfg.KVBytesPerToken(2); got != 12*2*256*2*2 {
		t.Fatalf("qwen3-next KV = %d", got)
	}

	// DeepSeek V3 MLA: one latent of kv_lora_rank+rope dims per layer.
	cfg, _ = parseConfig([]byte(`{"model_type":"deepseek_v3","num_hidden_layers":61,"num_attention_heads":128,
		"num_key_value_heads":128,"hidden_size":7168,"kv_lora_rank":512,"qk_rope_head_dim":64}`))
	if got := cfg.KVBytesPerToken(2); got != 61*576*2 {
		t.Fatalf("MLA KV = %d", got)
	}

	// Llama 3.1 8B: head_dim from hidden/heads.
	cfg, _ = parseConfig([]byte(`{"model_type":"llama","num_hidden_layers":32,"num_attention_heads":32,
		"num_key_value_heads":8,"hidden_size":4096,"max_position_embeddings":131072}`))
	if got := cfg.KVBytesPerToken(2); got != 131072 {
		t.Fatalf("llama KV = %d", got)
	}
}
