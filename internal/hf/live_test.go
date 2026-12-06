package hf

import (
	"context"
	"io"
	"net/http"
	"os"
	"sync/atomic"
	"testing"
	"time"
)

// Live tests hit huggingface.co; run with COLLAB_LIVE_HF=1.
func liveClient(t *testing.T) (*Client, *atomic.Int64) {
	t.Helper()
	if os.Getenv("COLLAB_LIVE_HF") != "1" {
		t.Skip("set COLLAB_LIVE_HF=1 to run live Hugging Face tests")
	}
	c := New(os.Getenv("HF_TOKEN"))
	var n atomic.Int64
	c.HTTP.Transport = countingTransport{base: c.HTTP.Transport, n: &n}
	return c, &n
}

type countingTransport struct {
	base http.RoundTripper
	n    *atomic.Int64
}

func (t countingTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := t.base.RoundTrip(r)
	if err == nil {
		resp.Body = countingBody{ReadCloser: resp.Body, n: t.n}
	}
	return resp, err
}

type countingBody struct {
	io.ReadCloser
	n *atomic.Int64
}

func (b countingBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	b.n.Add(int64(n))
	return n, err
}

func TestLiveAbliteratedGGUF(t *testing.T) {
	c, read := liveClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	hits, err := c.Search(ctx, SearchOptions{Query: "abliterated", GGUFOnly: true, Limit: 10})
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) == 0 {
		t.Fatal("search returned no abliterated GGUF repos")
	}
	var info *RepoInfo
	for _, h := range hits {
		if h.Gated {
			continue
		}
		t.Logf("hit %s downloads=%d formats=%v", h.ID, h.Downloads, h.Formats)
		info, err = c.Repo(ctx, h.ID, "")
		if err != nil {
			t.Fatal(err)
		}
		break
	}
	if info == nil {
		t.Fatal("all hits are gated")
	}
	vs := Variants(info)
	var smallest *Variant
	for i := range vs {
		t.Logf("variant %-28s quant=%-14s files=%d size=%.2f GiB model=%s", vs[i].Key, vs[i].Quant, len(vs[i].Files), float64(vs[i].Size)/(1<<30), vs[i].ModelFile)
		if vs[i].Format == "gguf" && smallest == nil {
			smallest = &vs[i]
		}
	}
	for _, f := range MMProjFiles(info) {
		t.Logf("mmproj %s", f.Path)
	}
	if smallest == nil {
		t.Fatalf("%s: no GGUF variants among %d files", info.ID, len(info.Files))
	}
	before := read.Load()
	meta, err := c.GGUFMetadata(ctx, info.ID, info.SHA, smallest.ModelFile)
	if err != nil {
		t.Fatal(err)
	}
	got := read.Load() - before
	t.Logf("%s: arch=%s name=%q blocks=%d ctx=%d emb=%d heads=%d kv=%v k=%d v=%d swa=%d experts=%d template=%d bytes, read %.1f MiB",
		smallest.ModelFile, meta.Architecture, meta.Name, meta.BlockCount, meta.ContextLength, meta.EmbeddingLength,
		meta.HeadCount, meta.HeadCountKV, meta.KeyLength, meta.ValueLength, meta.SlidingWindow, meta.ExpertCount,
		len(meta.ChatTemplate), float64(got)/(1<<20))
	if meta.Architecture == "" || meta.BlockCount == 0 || meta.ContextLength == 0 || meta.ChatTemplate == "" {
		t.Fatalf("incomplete metadata: %+v", meta)
	}
	if got > 48<<20 {
		t.Fatalf("read %d bytes for the header; expected a few MB", got)
	}
	if kv := meta.KVBytesPerToken(2); kv <= 0 {
		t.Fatalf("KV bytes/token = %d", kv)
	}
}

func TestLiveSafetensorsConfig(t *testing.T) {
	c, _ := liveClient(t)
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()

	cfg, err := c.Config(ctx, "Qwen/Qwen3-0.6B", "")
	if err != nil {
		t.Fatal(err)
	}
	// Qwen3-0.6B: 28 layers, 8 KV heads, head_dim 128.
	if cfg.ModelType != "qwen3" || cfg.NumLayers != 28 || cfg.NumKVHeads != 8 || cfg.HeadDim != 128 {
		t.Fatalf("unexpected config: %+v", cfg)
	}
	if got := cfg.KVBytesPerToken(2); got != 28*8*128*2*2 {
		t.Fatalf("KV bytes/token = %d", got)
	}
	tpl, err := c.ChatTemplate(ctx, "Qwen/Qwen3-0.6B", "")
	if err != nil {
		t.Fatal(err)
	}
	if tpl == "" {
		t.Fatal("no chat template")
	}
	info, err := c.Repo(ctx, "Qwen/Qwen3-0.6B", "")
	if err != nil {
		t.Fatal(err)
	}
	vs := Variants(info)
	if len(vs) != 1 || vs[0].Key != "safetensors" {
		t.Fatalf("variants = %+v", vs)
	}
	t.Logf("safetensors files: %v (%.2f GiB), params=%d, license=%s bases=%v", vs[0].Files, float64(vs[0].Size)/(1<<30), info.Params, info.License, info.BaseModels)

	qs, err := c.Quantizations(ctx, "Qwen/Qwen3-8B", 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(qs) == 0 {
		t.Fatal("no GGUF quantizations of Qwen/Qwen3-8B")
	}
	for _, q := range qs {
		t.Logf("quantization %s (%d downloads)", q.ID, q.Downloads)
	}

	if _, err := c.Repo(ctx, "nonexistent-org-xyz/definitely-missing-model", ""); err == nil {
		t.Fatal("missing repo: no error")
	} else {
		t.Logf("missing repo error: %v", err)
	}
}
