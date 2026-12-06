package daemon

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/satellitedown/collaborator/internal/api"
	"github.com/satellitedown/collaborator/internal/omp"
	"github.com/satellitedown/collaborator/internal/remote"
)

// ---- OMP (oh-my-pi) ----

var ompMu sync.Mutex

// syncOMP writes the collaborator provider into OMP's models.yml.
func (d *Daemon) syncOMP() {
	ompMu.Lock()
	defer ompMu.Unlock()
	d.mu.Lock()
	s := d.settings
	prov := omp.Provider{
		Name:    s.OMP.Provider,
		BaseURL: fmt.Sprintf("http://127.0.0.1:%d/v1", s.Server.Port),
		APIKey:  s.Server.APIKey,
	}
	var refs []string
	for i := range d.library {
		m := &d.library[i]
		ctx := d.ompContextLocked(m)
		prov.Models = append(prov.Models, omp.Model{
			ID:             m.ID,
			Name:           m.Name + " · Colab",
			ContextWindow:  ctx,
			MaxTokens:      max(4096, min(32768, ctx/2)),
			Reasoning:      m.Reasoning,
			ThinkingFormat: m.ThinkingFormat,
			Vision:         m.Vision,
		})
		refs = append(refs, s.OMP.Provider+"/"+m.ID)
	}
	d.mu.Unlock()

	dir, exists := omp.AgentDir()
	st := api.OMPStatus{Enabled: s.OMP.Enabled, Detected: exists, Provider: s.OMP.Provider}
	if s.OMP.Enabled && exists {
		path := omp.ConfigPath(dir)
		st.Path = path
		changed, err := omp.Sync(path, prov)
		if err != nil {
			st.Error = err.Error()
			d.event("error", "", "Could not update OMP models (%s): %v", path, err)
		} else {
			st.SyncedAt = time.Now()
			st.ModelRefs = refs
			if changed {
				d.event("info", "", "Updated OMP provider %q in %s (%d models)", s.OMP.Provider, path, len(refs))
			}
		}
	} else if s.OMP.Enabled {
		st.Error = "OMP config directory not found (" + dir + "); install OMP, then sync again"
	}
	d.mu.Lock()
	d.omp = st
	d.changedLocked()
	d.mu.Unlock()
}

// removeOMP deletes a provider entry from OMP's models.yml.
func (d *Daemon) removeOMP(provider string) {
	ompMu.Lock()
	defer ompMu.Unlock()
	dir, exists := omp.AgentDir()
	if !exists {
		return
	}
	path := omp.ConfigPath(dir)
	if changed, err := omp.Remove(path, provider); err != nil {
		d.event("warn", "", "Could not remove OMP provider %q from %s: %v", provider, path, err)
	} else if changed {
		d.event("info", "", "Removed OMP provider %q from %s", provider, path)
	}
}

// ---- llama.cpp releases ----

// defaultLlamaTag is used when GitHub cannot be reached.
const defaultLlamaTag = "b12900"

type llamaResolver struct{ mu sync.Mutex }

// resolve returns download URLs for a llama.cpp release (newest with Linux
// CUDA builds, cached for 6 hours, unless pinned).
func (l *llamaResolver) resolve(ctx context.Context, d *Daemon, pinned string) (remote.LlamaCpp, error) {
	if pinned != "" {
		return llamaSpec(pinned), nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	d.mu.Lock()
	tag, at := d.persist.LlamaTag, d.persist.LlamaAt
	d.mu.Unlock()
	if tag != "" && time.Since(at) < 6*time.Hour {
		return llamaSpec(tag), nil
	}
	latest, err := latestLlamaTag(ctx)
	if err != nil {
		if tag == "" {
			tag = defaultLlamaTag
		}
		d.log.Warn("llama.cpp release lookup failed; using fallback", "tag", tag, "err", err)
		return llamaSpec(tag), nil
	}
	d.mu.Lock()
	d.persist.LlamaTag, d.persist.LlamaAt = latest, time.Now()
	d.savePersistedLocked()
	d.mu.Unlock()
	return llamaSpec(latest), nil
}

func llamaSpec(tag string) remote.LlamaCpp {
	base := "https://github.com/ggml-org/llama.cpp/releases/download/" + tag + "/"
	cuda := func(v string) remote.LlamaBuild {
		return remote.LlamaBuild{
			CUDA:      v,
			URL:       base + "llama-" + tag + "-bin-ubuntu-cuda-" + v + "-x64.tar.gz",
			CudartURL: base + "cudart-llama-" + tag + "-bin-ubuntu-cuda-" + v + "-x64.tar.gz",
		}
	}
	return remote.LlamaCpp{
		Tag: tag,
		Builds: map[string]remote.LlamaBuild{
			"cuda-12.8": cuda("12.8"),
			"cuda-13.5": cuda("13.5"),
			"cpu":       {URL: base + "llama-" + tag + "-bin-ubuntu-x64.tar.gz"},
		},
		SourceURL: "https://github.com/ggml-org/llama.cpp/archive/refs/tags/" + tag + ".tar.gz",
	}
}

// latestLlamaTag finds the newest release that ships the Linux builds we use.
func latestLlamaTag(ctx context.Context) (string, error) {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15", nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("User-Agent", "collaborator")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("GitHub releases: %s", resp.Status)
	}
	var rels []struct {
		Tag    string `json:"tag_name"`
		Draft  bool   `json:"draft"`
		Assets []struct {
			Name string `json:"name"`
		} `json:"assets"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&rels); err != nil {
		return "", err
	}
	for _, r := range rels {
		if r.Draft {
			continue
		}
		have := map[string]bool{}
		for _, a := range r.Assets {
			have[a.Name] = true
		}
		need := []string{
			"llama-" + r.Tag + "-bin-ubuntu-cuda-12.8-x64.tar.gz",
			"cudart-llama-" + r.Tag + "-bin-ubuntu-cuda-12.8-x64.tar.gz",
			"llama-" + r.Tag + "-bin-ubuntu-x64.tar.gz",
		}
		ok := true
		for _, n := range need {
			ok = ok && have[n]
		}
		if ok {
			return r.Tag, nil
		}
	}
	return "", fmt.Errorf("no recent llama.cpp release has Linux CUDA builds")
}
