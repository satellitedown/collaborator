// Package config persists user settings (config.toml) and the model library
// (library.json). Only the daemon writes these files.
package config

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/BurntSushi/toml"

	"github.com/satellitedown/collaborator/internal/api"
)

// Settings is config.toml.
type Settings struct {
	Colab   ColabSettings  `toml:"colab"`
	Server  ServerSettings `toml:"server"`
	HF      HFSettings     `toml:"huggingface"`
	OMP     OMPSettings    `toml:"omp"`
	Engines EngineSettings `toml:"engines"`
}

// ColabSettings control runtimes and storage.
type ColabSettings struct {
	CLIPath              string `toml:"cli_path"` // override the managed Colab CLI (tests/dev)
	Storage              string `toml:"storage"`  // drive | none
	DriveFolder          string `toml:"drive_folder"`
	IdleTimeoutMinutes   int    `toml:"idle_timeout_minutes"`
	OrphanTimeoutMinutes int    `toml:"orphan_timeout_minutes"`
	DefaultGPU           string `toml:"default_gpu"`
	HighMem              bool   `toml:"high_mem"`
	AutoStopOnFailure    bool   `toml:"auto_stop_on_failure"`
}

// ServerSettings control the local OpenAI-compatible router.
type ServerSettings struct {
	Port   int    `toml:"port"`
	APIKey string `toml:"api_key"`
}

// HFSettings hold the optional Hugging Face token (gated models).
type HFSettings struct {
	Token string `toml:"token"`
}

// OMPSettings control the oh-my-pi integration.
type OMPSettings struct {
	Enabled  bool   `toml:"enabled"`
	Provider string `toml:"provider"`
}

// EngineSettings pin inference engine versions.
type EngineSettings struct {
	LlamaCppTag string `toml:"llama_cpp_tag"`
	VLLMPackage string `toml:"vllm_package"`
}

// File is one repo file of a library model.
type File struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256,omitempty"`
}

// Model is a library entry (library.json).
type Model struct {
	ID          string   `json:"id"`
	Name        string   `json:"name"`
	Repo        string   `json:"repo"`
	Revision    string   `json:"revision"`
	Format      string   `json:"format"`
	Quant       string   `json:"quant,omitempty"`
	Files       []File   `json:"files"`
	ModelFile   string   `json:"model_file,omitempty"` // gguf: first split
	MMProj      *File    `json:"mmproj,omitempty"`
	Engine      string   `json:"engine"`
	GPU         string   `json:"gpu,omitempty"`
	Context     int      `json:"context,omitempty"`
	KVCacheType string   `json:"kv_cache_type,omitempty"`
	ExtraArgs   []string `json:"extra_args,omitempty"`

	Arch            string `json:"arch,omitempty"`
	ContextTrain    int    `json:"context_train,omitempty"`
	Params          int64  `json:"params,omitempty"`
	KVElemsPerToken int64  `json:"kv_elems_per_token,omitempty"` // K+V elements per token over all layers
	Reasoning       bool   `json:"reasoning"`
	ThinkingFormat  string `json:"thinking_format,omitempty"`
	Vision          bool   `json:"vision"`
	ToolCalls       bool   `json:"tool_calls"`
	ToolParser      string `json:"tool_parser,omitempty"`      // vLLM
	ReasoningParser string `json:"reasoning_parser,omitempty"` // vLLM
	MetaError       string `json:"meta_error,omitempty"`

	AddedAt time.Time `json:"added_at"`
}

// WeightsBytes is the size of the weight files (excluding the projector).
func (m *Model) WeightsBytes() int64 {
	var n int64
	for _, f := range m.Files {
		n += f.Size
	}
	return n
}

// AllFiles returns weights plus the projector.
func (m *Model) AllFiles() []File {
	out := append([]File(nil), m.Files...)
	if m.MMProj != nil {
		out = append(out, *m.MMProj)
	}
	return out
}

// SizeBytes is the total download size.
func (m *Model) SizeBytes() int64 {
	n := m.WeightsBytes()
	if m.MMProj != nil {
		n += m.MMProj.Size
	}
	return n
}

// KVBytesPerElem returns bytes per cached element for the KV cache type.
func KVBytesPerElem(engine, kvType string) float64 {
	if engine == api.EngineVLLM {
		return 2
	}
	switch strings.ToLower(kvType) {
	case "q8_0":
		return 1.0625
	case "q4_0":
		return 0.5625
	case "f32":
		return 4
	default:
		return 2
	}
}

// EffectiveKVType is the KV cache type the engine will use.
func (m *Model) EffectiveKVType() string {
	if m.Engine == api.EngineVLLM {
		return ""
	}
	if m.KVCacheType == "" {
		return "q8_0"
	}
	return m.KVCacheType
}

// KVBytesPerToken is the KV cache cost of one token of context.
func (m *Model) KVBytesPerToken() int64 {
	return int64(float64(m.KVElemsPerToken) * KVBytesPerElem(m.Engine, m.EffectiveKVType()))
}

// Defaults returns fresh settings with a new API key.
func Defaults() Settings {
	return Settings{
		Colab: ColabSettings{
			Storage:              api.StorageDrive,
			DriveFolder:          "Collaborator",
			IdleTimeoutMinutes:   30,
			OrphanTimeoutMinutes: 20,
			AutoStopOnFailure:    true,
		},
		Server:  ServerSettings{Port: 7745, APIKey: NewAPIKey()},
		OMP:     OMPSettings{Enabled: true, Provider: "collaborator"},
		Engines: EngineSettings{VLLMPackage: "vllm"},
	}
}

// NewAPIKey returns a random local API key.
func NewAPIKey() string {
	b := make([]byte, 20)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return "cb-" + hex.EncodeToString(b)
}

// LoadSettings reads path, creating it with defaults when missing.
func LoadSettings(path string) (Settings, error) {
	s := Defaults()
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return s, SaveSettings(path, s)
	}
	if err != nil {
		return s, err
	}
	if _, err := toml.Decode(string(raw), &s); err != nil {
		return s, fmt.Errorf("%s: %w", path, err)
	}
	changed := false
	if s.Server.APIKey == "" {
		s.Server.APIKey = NewAPIKey()
		changed = true
	}
	if s.Server.Port == 0 {
		s.Server.Port = 7745
		changed = true
	}
	if s.OMP.Provider == "" {
		s.OMP.Provider = "collaborator"
		changed = true
	}
	if s.Colab.Storage == "" {
		s.Colab.Storage = api.StorageDrive
		changed = true
	}
	if s.Colab.DriveFolder == "" {
		s.Colab.DriveFolder = "Collaborator"
		changed = true
	}
	if s.Engines.VLLMPackage == "" {
		s.Engines.VLLMPackage = "vllm"
		changed = true
	}
	if err := s.Validate(); err != nil {
		return s, fmt.Errorf("%s: %w", path, err)
	}
	if changed {
		return s, SaveSettings(path, s)
	}
	return s, nil
}

// Validate checks value ranges.
func (s *Settings) Validate() error {
	if s.Server.Port < 1 || s.Server.Port > 65535 {
		return fmt.Errorf("server.port %d out of range", s.Server.Port)
	}
	if s.Colab.Storage != api.StorageDrive && s.Colab.Storage != api.StorageNone {
		return fmt.Errorf("colab.storage must be %q or %q", api.StorageDrive, api.StorageNone)
	}
	f := s.Colab.DriveFolder
	if f == "" || strings.HasPrefix(f, "/") || strings.Contains(f, "..") {
		return fmt.Errorf("colab.drive_folder %q must be a relative folder inside My Drive", f)
	}
	if s.Colab.IdleTimeoutMinutes < 0 || s.Colab.OrphanTimeoutMinutes < 0 {
		return errors.New("timeouts must be ≥ 0")
	}
	if strings.ContainsAny(s.OMP.Provider, " \t\n:/") || s.OMP.Provider == "" {
		return fmt.Errorf("omp.provider %q must be a simple identifier", s.OMP.Provider)
	}
	return nil
}

// SaveSettings writes settings atomically with owner-only permissions.
func SaveSettings(path string, s Settings) error {
	var b strings.Builder
	b.WriteString("# collaborator settings — edited by the app; safe to edit by hand while it is stopped.\n")
	if err := toml.NewEncoder(&b).Encode(s); err != nil {
		return err
	}
	return WriteFileAtomic(path, []byte(b.String()), 0o600)
}

// LoadLibrary reads library.json (missing → empty).
func LoadLibrary(path string) ([]Model, error) {
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var doc struct {
		Models []Model `json:"models"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return doc.Models, nil
}

// SaveLibrary writes library.json atomically.
func SaveLibrary(path string, models []Model) error {
	raw, err := json.MarshalIndent(struct {
		Models []Model `json:"models"`
	}{Models: models}, "", "  ")
	if err != nil {
		return err
	}
	return WriteFileAtomic(path, append(raw, '\n'), 0o600)
}

// WriteFileAtomic writes data to path via a temp file + rename.
func WriteFileAtomic(path string, data []byte, perm os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}
