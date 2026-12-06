package omp

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

const userFile = `# my OMP models
providers:
   # local llama
   local:
      baseUrl: http://127.0.0.1:8080/v1
      auth: none
      api: openai-completions
      models:
         - id: qwen # inline note
           input: [text, image]
           contextWindow: 32768
           maxTokens: 4096
   zeta:
      apiKey: ZETA_KEY
providerIcons:
   local: cpu
`

func testProvider() Provider {
	return Provider{
		Name:    "collaborator",
		BaseURL: "http://127.0.0.1:7745/v1",
		APIKey:  "ck-123",
		Models: []Model{
			{ID: "qwen3-8b", Name: "Qwen3 8B: abliterated", ContextWindow: 32768, MaxTokens: 8192, Reasoning: true, ThinkingFormat: "qwen-chat-template"},
			{ID: "gemma", Name: "yes", ContextWindow: 8192, MaxTokens: 2048, Vision: true},
		},
	}
}

func writeFile(t *testing.T, path, content string, mode os.FileMode) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), mode); err != nil {
		t.Fatal(err)
	}
}

func readFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

type modelsFile struct {
	Providers map[string]struct {
		BaseURL string `yaml:"baseUrl"`
		APIKey  string `yaml:"apiKey"`
		API     string `yaml:"api"`
		Models  []struct {
			ID            string         `yaml:"id"`
			Name          string         `yaml:"name"`
			ContextWindow int            `yaml:"contextWindow"`
			MaxTokens     int            `yaml:"maxTokens"`
			Reasoning     bool           `yaml:"reasoning"`
			Input         []string       `yaml:"input"`
			Cost          map[string]int `yaml:"cost"`
			Compat        map[string]any `yaml:"compat"`
		} `yaml:"models"`
	} `yaml:"providers"`
}

func decode(t *testing.T, path string) modelsFile {
	t.Helper()
	var f modelsFile
	if err := yaml.Unmarshal([]byte(readFile(t, path)), &f); err != nil {
		t.Fatalf("output is not valid YAML: %v", err)
	}
	return f
}

func TestSyncPreservesForeignContent(t *testing.T) {
	path := filepath.Join(t.TempDir(), "models.yml")
	writeFile(t, path, userFile, 0o640)

	changed, err := Sync(path, testProvider())
	if err != nil || !changed {
		t.Fatalf("Sync = %v, %v; want true, nil", changed, err)
	}
	out := readFile(t, path)
	// Everything the user wrote stays byte-for-byte, including indentation
	// and comments; our entry is added inside providers.
	before, after, ok := strings.Cut(userFile, "providerIcons:")
	if !ok || !strings.HasPrefix(out, before) || !strings.HasSuffix(out, "providerIcons:"+after) {
		t.Fatalf("user content not preserved:\n%s", out)
	}
	if !strings.Contains(out, "\n   collaborator:\n      baseUrl: http://127.0.0.1:7745/v1\n") {
		t.Fatalf("entry not written with the file's 3-space indent:\n%s", out)
	}
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o640 {
		t.Fatalf("mode = %v, want 0640", fi.Mode().Perm())
	}

	f := decode(t, path)
	if len(f.Providers) != 3 {
		t.Fatalf("providers = %d, want 3", len(f.Providers))
	}
	c := f.Providers["collaborator"]
	if c.APIKey != "ck-123" || c.API != "openai-completions" || len(c.Models) != 2 {
		t.Fatalf("collaborator entry = %+v", c)
	}
	q, g := c.Models[0], c.Models[1]
	if q.Name != "Qwen3 8B: abliterated" || q.ContextWindow != 32768 || q.MaxTokens != 8192 || !q.Reasoning {
		t.Fatalf("model 0 = %+v", q)
	}
	if q.Compat["thinkingFormat"] != "qwen-chat-template" || q.Compat["reasoningContentField"] != "reasoning_content" {
		t.Fatalf("reasoning compat missing: %v", q.Compat)
	}
	if strings.Join(q.Input, ",") != "text" || strings.Join(g.Input, ",") != "text,image" {
		t.Fatalf("inputs = %v / %v", q.Input, g.Input)
	}
	// A name that looks like a YAML bool must stay a string.
	if g.Name != "yes" {
		t.Fatalf("name = %q, want yes", g.Name)
	}
	if _, ok := g.Compat["thinkingFormat"]; ok {
		t.Fatalf("thinkingFormat set for a model without one: %v", g.Compat)
	}
	if _, ok := g.Compat["reasoningContentField"]; ok {
		t.Fatalf("reasoningContentField set for a non-reasoning model: %v", g.Compat)
	}
}

func TestSyncIdempotentAndBackupOnce(t *testing.T) {
	path := filepath.Join(t.TempDir(), "models.yml")
	writeFile(t, path, userFile, 0o600)
	backup := path + BackupSuffix

	p := testProvider()
	if changed, err := Sync(path, p); err != nil || !changed {
		t.Fatalf("first Sync = %v, %v", changed, err)
	}
	if got := readFile(t, backup); got != userFile {
		t.Fatalf("backup does not hold the original file:\n%s", got)
	}
	first := readFile(t, path)

	if changed, err := Sync(path, p); err != nil || changed {
		t.Fatalf("repeat Sync = %v, %v; want false, nil", changed, err)
	}
	if readFile(t, path) != first {
		t.Fatal("repeat Sync rewrote the file")
	}

	p.Models = p.Models[:1]
	p.APIKey = "ck-456"
	if changed, err := Sync(path, p); err != nil || !changed {
		t.Fatalf("Sync after change = %v, %v", changed, err)
	}
	if got := readFile(t, backup); got != userFile {
		t.Fatal("backup was overwritten by a later modification")
	}
	c := decode(t, path).Providers["collaborator"]
	if c.APIKey != "ck-456" || len(c.Models) != 1 {
		t.Fatalf("entry not updated: %+v", c)
	}
	if n := strings.Count(readFile(t, path), "\n   collaborator:\n"); n != 1 {
		t.Fatalf("provider key appears %d times", n)
	}
}

func TestSyncCreatesFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "agent", "models.yml")
	if changed, err := Sync(path, testProvider()); err != nil || !changed {
		t.Fatalf("Sync = %v, %v", changed, err)
	}
	if _, err := os.Stat(path + BackupSuffix); !os.IsNotExist(err) {
		t.Fatal("backup created for a file that did not exist")
	}
	fi, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o600 {
		t.Fatalf("new file mode = %v, want 0600 (it holds an API key)", fi.Mode().Perm())
	}
	if c := decode(t, path).Providers["collaborator"]; c.BaseURL != "http://127.0.0.1:7745/v1" || len(c.Models) != 2 {
		t.Fatalf("entry = %+v", c)
	}
	entries, _ := os.ReadDir(filepath.Dir(path))
	if len(entries) != 1 {
		t.Fatalf("leftover files: %v", entries)
	}
}

func TestSyncEmptyAndNullProviders(t *testing.T) {
	for name, content := range map[string]string{
		"empty":    "",
		"comments": "# nothing yet\n",
		"null":     "providers:\n",
	} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "models.yml")
			writeFile(t, path, content, 0o600)
			if _, err := Sync(path, testProvider()); err != nil {
				t.Fatal(err)
			}
			if c := decode(t, path).Providers["collaborator"]; len(c.Models) != 2 {
				t.Fatalf("entry missing:\n%s", readFile(t, path))
			}
		})
	}
}

func TestSyncRejectsInvalidFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "models.yml")
	bad := "providers: [a, b\n"
	writeFile(t, path, bad, 0o600)
	if _, err := Sync(path, testProvider()); err == nil {
		t.Fatal("Sync accepted invalid YAML")
	}
	if readFile(t, path) != bad {
		t.Fatal("invalid file was modified")
	}
}

func TestSyncFollowsSymlink(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "dotfiles-models.yml")
	writeFile(t, target, userFile, 0o600)
	link := filepath.Join(dir, "models.yml")
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	if _, err := Sync(link, testProvider()); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Lstat(link); err != nil || fi.Mode()&os.ModeSymlink == 0 {
		t.Fatal("symlink was replaced by a regular file")
	}
	if !strings.Contains(readFile(t, target), "collaborator:") {
		t.Fatal("symlink target not updated")
	}
}

func TestRemove(t *testing.T) {
	path := filepath.Join(t.TempDir(), "models.yml")
	writeFile(t, path, userFile, 0o600)
	if _, err := Sync(path, testProvider()); err != nil {
		t.Fatal(err)
	}
	if changed, err := Remove(path, "collaborator"); err != nil || !changed {
		t.Fatalf("Remove = %v, %v", changed, err)
	}
	if got := readFile(t, path); got != userFile {
		t.Fatalf("Remove did not restore the original content:\n%s", got)
	}
	if changed, err := Remove(path, "collaborator"); err != nil || changed {
		t.Fatalf("second Remove = %v, %v; want false, nil", changed, err)
	}
	if changed, err := Remove(filepath.Join(t.TempDir(), "models.yml"), "collaborator"); err != nil || changed {
		t.Fatalf("Remove on missing file = %v, %v", changed, err)
	}
}

func TestConfigPathAndAgentDir(t *testing.T) {
	dir := t.TempDir()
	if got := ConfigPath(dir); got != filepath.Join(dir, "models.yml") {
		t.Fatalf("no file: %s", got)
	}
	writeFile(t, filepath.Join(dir, "models.yaml"), "", 0o600)
	if got := ConfigPath(dir); got != filepath.Join(dir, "models.yaml") {
		t.Fatalf("only .yaml: %s", got)
	}
	writeFile(t, filepath.Join(dir, "models.yml"), "", 0o600)
	if got := ConfigPath(dir); got != filepath.Join(dir, "models.yml") {
		t.Fatalf("both: %s", got)
	}

	t.Setenv("PI_CODING_AGENT_DIR", dir)
	if got, ok := AgentDir(); got != dir || !ok {
		t.Fatalf("AgentDir = %s, %v", got, ok)
	}
	missing := filepath.Join(dir, "nope")
	t.Setenv("PI_CODING_AGENT_DIR", missing)
	if got, ok := AgentDir(); got != missing || ok {
		t.Fatalf("AgentDir = %s, %v; want %s, false", got, ok, missing)
	}
}
