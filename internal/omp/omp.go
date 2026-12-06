// Package omp keeps a provider entry for collaborator in the oh-my-pi (OMP)
// coding agent's models.yml. Only providers.<name> is touched: every other
// provider, key order and comment in the user's file is preserved.
package omp

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"

	"gopkg.in/yaml.v3"
)

// Model is one model advertised to OMP.
type Model struct {
	ID, Name                 string
	ContextWindow, MaxTokens int
	Reasoning                bool
	ThinkingFormat           string // e.g. "qwen-chat-template"; empty leaves OMP's default
	Vision                   bool
}

// Provider is the models.yml provider entry collaborator owns.
type Provider struct {
	Name, BaseURL, APIKey string
	Models                []Model
}

// BackupSuffix is appended to the config path for the one-time copy of the
// user's file taken before collaborator first modifies it.
const BackupSuffix = ".before-collaborator"

// managedComment is attached to a newly inserted provider key.
const managedComment = "# Managed by collaborator: this entry is rewritten automatically."

// streamIdleTimeoutMs keeps OMP's stream watchdog from aborting while a
// Colab runtime is still prefilling a long prompt.
const streamIdleTimeoutMs = 600000

// AgentDir returns OMP's agent directory: $PI_CODING_AGENT_DIR when set,
// otherwise ~/.omp/agent. exists reports whether it is an existing directory.
func AgentDir() (dir string, exists bool) {
	dir = os.Getenv("PI_CODING_AGENT_DIR")
	if dir == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", false
		}
		dir = filepath.Join(home, ".omp", "agent")
	}
	fi, err := os.Stat(dir)
	return dir, err == nil && fi.IsDir()
}

// ConfigPath returns the models config OMP reads in agentDir: an existing
// models.yml, else an existing models.yaml, else models.yml.
func ConfigPath(agentDir string) string {
	yml := filepath.Join(agentDir, "models.yml")
	if _, err := os.Stat(yml); err == nil {
		return yml
	}
	alt := filepath.Join(agentDir, "models.yaml")
	if _, err := os.Stat(alt); err == nil {
		return alt
	}
	return yml
}

// Sync upserts providers.<p.Name> in the models config at path, creating the
// file (and its directory) when missing. changed is false when the entry was
// already up to date, in which case nothing is written.
func Sync(path string, p Provider) (changed bool, err error) {
	if p.Name == "" {
		return false, errors.New("omp: provider name is empty")
	}
	if p.BaseURL == "" {
		return false, errors.New("omp: provider base URL is empty")
	}
	if p.APIKey == "" {
		return false, errors.New("omp: provider API key is empty")
	}
	for i, m := range p.Models {
		if m.ID == "" {
			return false, fmt.Errorf("omp: model %d has an empty id", i)
		}
		if m.ContextWindow <= 0 || m.MaxTokens <= 0 {
			return false, fmt.Errorf("omp: model %q needs a positive context window and max tokens", m.ID)
		}
	}

	f, err := load(path)
	if err != nil {
		return false, err
	}
	providers, err := f.providers(true)
	if err != nil {
		return false, err
	}
	entry := providerNode(p)
	if i := findKey(providers, p.Name); i >= 0 {
		old := providers.Content[i+1]
		if equalNodes(old, entry) {
			return false, nil
		}
		entry.HeadComment, entry.LineComment, entry.FootComment = old.HeadComment, old.LineComment, old.FootComment
		providers.Content[i+1] = entry
	} else {
		key := str(p.Name)
		key.HeadComment = managedComment
		providers.Content = append(providers.Content, key, entry)
	}
	return f.save()
}

// Remove deletes providers.<provider> from the models config at path. A
// missing file or entry is not an error (changed is false).
func Remove(path, provider string) (changed bool, err error) {
	if _, err := os.Stat(path); errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	f, err := load(path)
	if err != nil {
		return false, err
	}
	providers, err := f.providers(false)
	if err != nil || providers == nil {
		return false, err
	}
	i := findKey(providers, provider)
	if i < 0 {
		return false, nil
	}
	providers.Content = append(providers.Content[:i], providers.Content[i+2:]...)
	return f.save()
}

// file is a parsed models config.
type file struct {
	path   string // resolved target (symlinks followed)
	orig   []byte
	mode   fs.FileMode
	exists bool
	doc    *yaml.Node
	indent int
}

func load(path string) (*file, error) {
	f := &file{path: path, mode: 0o600, indent: 2}
	if real, err := filepath.EvalSymlinks(path); err == nil {
		f.path = real
	}
	data, err := os.ReadFile(f.path)
	switch {
	case errors.Is(err, fs.ErrNotExist):
	case err != nil:
		return nil, fmt.Errorf("read %s: %w", path, err)
	default:
		fi, err := os.Stat(f.path)
		if err != nil {
			return nil, err
		}
		f.exists, f.orig, f.mode = true, data, fi.Mode().Perm()
	}

	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("%s is not valid YAML (fix or move it, then retry): %w", path, err)
	}
	if doc.Kind == 0 {
		doc = yaml.Node{Kind: yaml.DocumentNode}
	}
	if len(doc.Content) == 0 {
		doc.Content = []*yaml.Node{{Kind: yaml.MappingNode, Tag: "!!map"}}
	}
	root := doc.Content[0]
	if root.Kind == yaml.ScalarNode && root.Tag == "!!null" {
		*root = yaml.Node{Kind: yaml.MappingNode, Tag: "!!map", HeadComment: root.HeadComment}
	}
	if root.Kind != yaml.MappingNode {
		return nil, fmt.Errorf("%s: top level must be a mapping with a providers key", path)
	}
	f.doc = &doc
	f.indent = detectIndent(root)
	return f, nil
}

// providers returns the providers mapping, creating it when create is set.
// It returns nil without error when absent and create is false.
func (f *file) providers(create bool) (*yaml.Node, error) {
	root := f.doc.Content[0]
	i := findKey(root, "providers")
	if i < 0 {
		if !create {
			return nil, nil
		}
		m := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
		root.Content = append(root.Content, str("providers"), m)
		return m, nil
	}
	v := root.Content[i+1]
	if v.Kind == yaml.ScalarNode && v.Tag == "!!null" {
		if !create {
			return nil, nil
		}
		*v = yaml.Node{Kind: yaml.MappingNode, Tag: "!!map", LineComment: v.LineComment}
	}
	if v.Kind != yaml.MappingNode {
		return nil, fmt.Errorf("%s: providers must be a mapping", f.path)
	}
	return v, nil
}

// save writes the document atomically, backing up the original file once.
// It reports false when the encoded bytes equal the file's current content.
func (f *file) save() (bool, error) {
	var buf bytes.Buffer
	enc := yaml.NewEncoder(&buf)
	enc.SetIndent(f.indent)
	if err := enc.Encode(f.doc); err != nil {
		return false, fmt.Errorf("encode %s: %w", f.path, err)
	}
	if err := enc.Close(); err != nil {
		return false, fmt.Errorf("encode %s: %w", f.path, err)
	}
	out := buf.Bytes()
	if f.exists && bytes.Equal(out, f.orig) {
		return false, nil
	}

	dir := filepath.Dir(f.path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return false, fmt.Errorf("create %s: %w", dir, err)
	}
	if f.exists {
		backup := f.path + BackupSuffix
		if _, err := os.Lstat(backup); errors.Is(err, fs.ErrNotExist) {
			if err := writeAtomic(backup, f.orig, f.mode); err != nil {
				return false, fmt.Errorf("back up %s: %w", f.path, err)
			}
		}
	}
	if err := writeAtomic(f.path, out, f.mode); err != nil {
		return false, fmt.Errorf("write %s: %w", f.path, err)
	}
	return true, nil
}

func writeAtomic(path string, data []byte, mode fs.FileMode) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer os.Remove(name) // no-op after a successful rename
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(mode); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(name, path)
}

// detectIndent returns the indentation step used by the file (the column of
// the first nested mapping key), so rewriting keeps the user's style.
func detectIndent(root *yaml.Node) int {
	for i := 1; i < len(root.Content); i += 2 {
		v := root.Content[i]
		if v.Kind == yaml.MappingNode && v.Style&yaml.FlowStyle == 0 && len(v.Content) > 0 && v.Line > root.Content[i-1].Line {
			if n := v.Content[0].Column - root.Content[i-1].Column; n >= 2 && n <= 9 {
				return n
			}
		}
	}
	return 2
}

func findKey(m *yaml.Node, key string) int {
	for i := 0; i+1 < len(m.Content); i += 2 {
		if m.Content[i].Value == key {
			return i
		}
	}
	return -1
}

// equalNodes compares structure and values, ignoring style, comments and
// positions.
func equalNodes(a, b *yaml.Node) bool {
	if a.Kind == yaml.AliasNode {
		a = a.Alias
	}
	if a.Kind != b.Kind || len(a.Content) != len(b.Content) {
		return false
	}
	if a.Kind == yaml.ScalarNode && (a.Value != b.Value || a.ShortTag() != b.ShortTag()) {
		return false
	}
	for i := range a.Content {
		if !equalNodes(a.Content[i], b.Content[i]) {
			return false
		}
	}
	return true
}

func providerNode(p Provider) *yaml.Node {
	models := &yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq"}
	for _, m := range p.Models {
		models.Content = append(models.Content, modelNode(m))
	}
	return mapping(
		"baseUrl", str(p.BaseURL),
		"apiKey", str(p.APIKey),
		"api", str("openai-completions"),
		"models", models,
	)
}

func modelNode(m Model) *yaml.Node {
	name := m.Name
	if name == "" {
		name = m.ID
	}
	input := flow(&yaml.Node{Kind: yaml.SequenceNode, Tag: "!!seq", Content: []*yaml.Node{str("text")}})
	if m.Vision {
		input.Content = append(input.Content, str("image"))
	}
	compat := mapping(
		"supportsDeveloperRole", boolean(false),
		"supportsStore", boolean(false),
		"supportsStrictMode", boolean(false),
		"supportsToolChoice", boolean(false),
		"maxTokensField", str("max_tokens"),
		"streamIdleTimeoutMs", integer(streamIdleTimeoutMs),
	)
	if m.Reasoning {
		compat.Content = append(compat.Content, str("reasoningContentField"), str("reasoning_content"))
	}
	if m.ThinkingFormat != "" {
		compat.Content = append(compat.Content, str("thinkingFormat"), str(m.ThinkingFormat))
	}
	return mapping(
		"id", str(m.ID),
		"name", str(name),
		"contextWindow", integer(m.ContextWindow),
		"maxTokens", integer(m.MaxTokens),
		"reasoning", boolean(m.Reasoning),
		"input", input,
		"cost", flow(mapping("input", integer(0), "output", integer(0), "cacheRead", integer(0), "cacheWrite", integer(0))),
		"compat", compat,
	)
}

func mapping(kv ...any) *yaml.Node {
	n := &yaml.Node{Kind: yaml.MappingNode, Tag: "!!map"}
	for i := 0; i < len(kv); i += 2 {
		n.Content = append(n.Content, str(kv[i].(string)), kv[i+1].(*yaml.Node))
	}
	return n
}

func flow(n *yaml.Node) *yaml.Node {
	n.Style = yaml.FlowStyle
	return n
}

func str(s string) *yaml.Node {
	n := &yaml.Node{}
	n.SetString(s)
	return n
}

func integer(v int) *yaml.Node {
	return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!int", Value: strconv.Itoa(v)}
}

func boolean(v bool) *yaml.Node {
	return &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!bool", Value: strconv.FormatBool(v)}
}
