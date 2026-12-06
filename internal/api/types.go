// Package api defines the contract between the collaborator daemon and its
// clients (TUI, tray, CLI subcommands). The daemon serves HTTP+JSON on a unix
// socket; see client.go for the client and the route list.
package api

import "time"

// Phase is the lifecycle phase of a Run. Serve runs walk
// queued → allocating → connecting → deploying → [mounting_drive] → fetching →
// installing → loading → ready → stopping → stopped. Download runs walk
// queued → allocating → connecting → deploying → mounting_drive → fetching →
// saving → done. Any phase may end in failed or canceled.
type Phase string

const (
	PhaseQueued     Phase = "queued"
	PhaseAllocating Phase = "allocating"     // colab new (reserving a runtime)
	PhaseConnecting Phase = "connecting"     // SSH transport to the runtime
	PhaseDeploying  Phase = "deploying"      // uploading/starting the VM agent
	PhaseMounting   Phase = "mounting_drive" // colab drivemount (may need user consent)
	PhaseFetching   Phase = "fetching"       // model files → VM (HF download or Drive copy)
	PhaseSaving     Phase = "saving"         // VM → Google Drive copy (download runs)
	PhaseInstalling Phase = "installing"     // inference engine install
	PhaseLoading    Phase = "loading"        // server process loading weights
	PhaseReady      Phase = "ready"          // serving; endpoint usable
	PhaseStopping   Phase = "stopping"
	PhaseStopped    Phase = "stopped"
	PhaseDone       Phase = "done" // download finished
	PhaseFailed     Phase = "failed"
	PhaseCanceled   Phase = "canceled"
)

// Terminal reports whether no further transitions happen.
func (p Phase) Terminal() bool {
	switch p {
	case PhaseStopped, PhaseDone, PhaseFailed, PhaseCanceled:
		return true
	}
	return false
}

// Label is a short human label for the phase.
func (p Phase) Label() string {
	switch p {
	case PhaseQueued:
		return "queued"
	case PhaseAllocating:
		return "reserving runtime"
	case PhaseConnecting:
		return "connecting"
	case PhaseDeploying:
		return "preparing runtime"
	case PhaseMounting:
		return "mounting Drive"
	case PhaseFetching:
		return "fetching model"
	case PhaseSaving:
		return "saving to Drive"
	case PhaseInstalling:
		return "installing engine"
	case PhaseLoading:
		return "loading model"
	case PhaseReady:
		return "ready"
	case PhaseStopping:
		return "stopping"
	case PhaseStopped:
		return "stopped"
	case PhaseDone:
		return "done"
	case PhaseFailed:
		return "failed"
	case PhaseCanceled:
		return "canceled"
	}
	return string(p)
}

// Run kinds.
const (
	RunServe    = "serve"    // GPU runtime serving a model
	RunDownload = "download" // runtime copying a model into Google Drive
)

// Engines.
const (
	EngineLlamaCpp = "llama.cpp"
	EngineVLLM     = "vllm"
)

// Formats.
const (
	FormatGGUF        = "gguf"
	FormatSafetensors = "safetensors"
)

// Storage modes.
const (
	StorageDrive = "drive" // model library lives in Google Drive
	StorageNone  = "none"  // download from Hugging Face on every start
)

// Drive presence of a model in the library folder.
const (
	DriveUnknown = "unknown"
	DrivePresent = "present"
	DriveAbsent  = "absent"
)

// Progress is a byte (or unit) counter for the current step.
type Progress struct {
	Label string  `json:"label,omitempty"`
	Done  int64   `json:"done"`
	Total int64   `json:"total"`          // 0 = indeterminate
	Rate  float64 `json:"rate,omitempty"` // units per second
	Unit  string  `json:"unit,omitempty"` // "bytes" (default) or "" for unitless
}

// Fraction returns Done/Total in [0,1], or -1 when indeterminate.
func (p *Progress) Fraction() float64 {
	if p == nil || p.Total <= 0 {
		return -1
	}
	f := float64(p.Done) / float64(p.Total)
	if f > 1 {
		f = 1
	}
	if f < 0 {
		f = 0
	}
	return f
}

// ETA returns the remaining time estimate, or 0 if unknown.
func (p *Progress) ETA() time.Duration {
	if p == nil || p.Total <= 0 || p.Rate <= 0 || p.Done >= p.Total {
		return 0
	}
	return time.Duration(float64(p.Total-p.Done) / p.Rate * float64(time.Second))
}

// Step is one entry of a run's timeline.
type Step struct {
	Phase   Phase     `json:"phase"`
	Started time.Time `json:"started"`
	Ended   time.Time `json:"ended,omitzero"`
	Note    string    `json:"note,omitempty"`
}

// Task is background work attached to a run (e.g. saving to Drive while the
// model is already serving).
type Task struct {
	Label    string    `json:"label"`
	State    string    `json:"state"` // running | done | failed
	Progress *Progress `json:"progress,omitempty"`
	Error    string    `json:"error,omitempty"`
}

// GPUStats is live accelerator telemetry from the runtime.
type GPUStats struct {
	Name           string  `json:"name"`
	MemoryUsedMiB  int     `json:"memory_used_mib"`
	MemoryTotalMiB int     `json:"memory_total_mib"`
	UtilizationPct float64 `json:"utilization_pct"`
}

// Run is one runtime-backed operation for one model.
type Run struct {
	ID       string    `json:"id"`
	Kind     string    `json:"kind"` // RunServe | RunDownload
	ModelID  string    `json:"model_id"`
	Session  string    `json:"session"`  // Colab CLI session name
	GPU      string    `json:"gpu"`      // "T4","L4","A100","H100","G4" or "" for CPU
	HighMem  bool      `json:"high_mem"` // high-RAM machine shape requested
	Phase    Phase     `json:"phase"`    //
	Message  string    `json:"message"`  // human-readable current step detail
	Progress *Progress `json:"progress,omitempty"`
	Steps    []Step    `json:"steps,omitempty"`
	Tasks    []Task    `json:"tasks,omitempty"`
	Error    string    `json:"error,omitempty"`

	CreatedAt time.Time `json:"created_at"`
	ReadyAt   time.Time `json:"ready_at,omitzero"`
	EndedAt   time.Time `json:"ended_at,omitzero"`

	Engine     string    `json:"engine,omitempty"`
	Context    int       `json:"context,omitempty"`     // effective context length once known
	Endpoint   string    `json:"endpoint,omitempty"`    // local base URL (…/v1) when ready
	LastActive time.Time `json:"last_active,omitzero"`  // last proxied request activity
	IdleStopAt time.Time `json:"idle_stop_at,omitzero"` // when the idle timeout will stop it
	Requests   int64     `json:"requests"`              // proxied requests served
	InFlight   int       `json:"in_flight"`             // proxied requests in progress
	GPUStats   *GPUStats `json:"gpu_stats,omitempty"`
	// CUPerHour is the observed (or approximate, see CUApprox) compute-unit rate.
	CUPerHour float64 `json:"cu_per_hour,omitempty"`
	CUApprox  bool    `json:"cu_approx,omitempty"`
}

// Active reports whether the run still holds (or is acquiring) a runtime.
func (r *Run) Active() bool { return r != nil && !r.Phase.Terminal() }

// GPUFit describes whether a model fits on an accelerator.
type GPUFit struct {
	GPU        string  `json:"gpu"`
	VRAMMiB    int     `json:"vram_mib"`
	Fits       bool    `json:"fits"`
	MaxContext int     `json:"max_context"` // largest context that fits (0 if not)
	CUPerHour  float64 `json:"cu_per_hour"` // observed if known, else approximate
	Note       string  `json:"note,omitempty"`
}

// Model is a library entry plus its live status.
type Model struct {
	ID        string   `json:"id"`   // served model id (slug), used by clients/OMP
	Name      string   `json:"name"` // display name
	Repo      string   `json:"repo"` // Hugging Face repo id
	Revision  string   `json:"revision"`
	Format    string   `json:"format"` // FormatGGUF | FormatSafetensors
	Quant     string   `json:"quant,omitempty"`
	Files     []string `json:"files"`            // repo paths to fetch (weights + needed configs)
	MMProj    string   `json:"mmproj,omitempty"` // vision projector file (GGUF)
	SizeBytes int64    `json:"size_bytes"`

	Engine      string   `json:"engine"`            // EngineLlamaCpp | EngineVLLM
	GPU         string   `json:"gpu,omitempty"`     // preferred accelerator ("" = auto)
	Context     int      `json:"context,omitempty"` // requested context (0 = auto)
	KVCacheType string   `json:"kv_cache_type,omitempty"`
	ExtraArgs   []string `json:"extra_args,omitempty"`

	Arch           string    `json:"arch,omitempty"`
	ContextTrain   int       `json:"context_train,omitempty"` // model's native max context
	Params         int64     `json:"params,omitempty"`
	Reasoning      bool      `json:"reasoning"`
	ThinkingFormat string    `json:"thinking_format,omitempty"` // e.g. "qwen-chat-template"
	Vision         bool      `json:"vision"`
	ToolCalls      bool      `json:"tool_calls"`
	MetaError      string    `json:"meta_error,omitempty"`
	AddedAt        time.Time `json:"added_at"`

	Drive          string    `json:"drive"` // DriveUnknown | DrivePresent | DriveAbsent
	DriveCheckedAt time.Time `json:"drive_checked_at,omitzero"`
	Fits           []GPUFit  `json:"fits,omitempty"`
	Recommended    string    `json:"recommended,omitempty"` // recommended GPU ("" if none fits)

	Run      *Run `json:"run,omitempty"`      // latest serve run (active or last ended)
	Download *Run `json:"download,omitempty"` // latest download run
}

// Serving reports whether the model has an active serve run.
func (m *Model) Serving() bool { return m.Run.Active() }

// GPUInfo describes an accelerator option.
type GPUInfo struct {
	Name        string  `json:"name"`  // CLI value: T4, L4, A100, H100, G4
	Label       string  `json:"label"` // "NVIDIA L4 · 24 GB"
	VRAMMiB     int     `json:"vram_mib"`
	CUPerHour   float64 `json:"cu_per_hour"` // observed if CUObserved, else approximate
	CUObserved  bool    `json:"cu_observed"`
	Unavailable string  `json:"unavailable,omitempty"` // last allocation refusal reason
}

// Action is something the user must do (open a URL, paste a code, confirm).
type Action struct {
	ID         string    `json:"id"`
	Kind       string    `json:"kind"` // ActionAuthCode | ActionDriveConsent
	Title      string    `json:"title"`
	Message    string    `json:"message"`
	URL        string    `json:"url,omitempty"`
	NeedsInput bool      `json:"needs_input"` // true: Resolve with Input (e.g. auth code)
	RunID      string    `json:"run_id,omitempty"`
	CreatedAt  time.Time `json:"created_at"`
}

// Action kinds.
const (
	ActionAuthCode     = "auth_code"     // open URL, paste the code Google shows
	ActionDriveConsent = "drive_consent" // open URL, approve, then resolve (no input)
)

// Setup states.
const (
	SetupMissing    = "missing"
	SetupInstalling = "installing"
	SetupReady      = "ready"
	SetupError      = "error"
)

// SetupStatus is the managed toolchain (uv + Google Colab CLI).
type SetupStatus struct {
	State        string    `json:"state"`
	Step         string    `json:"step,omitempty"`
	Progress     *Progress `json:"progress,omitempty"`
	Log          []string  `json:"log,omitempty"` // recent install output
	ColabVersion string    `json:"colab_version,omitempty"`
	ColabPath    string    `json:"colab_path,omitempty"`
	Error        string    `json:"error,omitempty"`
}

// Auth states.
const (
	AuthUnknown   = "unknown"
	AuthSignedOut = "signed_out"
	AuthSigningIn = "signing_in"
	AuthSignedIn  = "signed_in"
	AuthError     = "error"
)

// AuthStatus is the Google sign-in state of the Colab CLI.
type AuthStatus struct {
	State   string    `json:"state"`
	Account string    `json:"account,omitempty"`
	Error   string    `json:"error,omitempty"`
	Checked time.Time `json:"checked,omitzero"`
}

// Usage is the account compute-unit picture from `colab usage`.
type Usage struct {
	Balance     float64   `json:"balance"`
	RatePerHour float64   `json:"rate_per_hour"`
	Assignments int       `json:"assignments"`
	UpdatedAt   time.Time `json:"updated_at,omitzero"`
	Error       string    `json:"error,omitempty"`
}

// Endpoint is the local OpenAI-compatible router.
type Endpoint struct {
	BaseURL   string `json:"base_url"` // http://127.0.0.1:7745/v1
	APIKey    string `json:"api_key"`
	Port      int    `json:"port"`
	Listening bool   `json:"listening"`
	Error     string `json:"error,omitempty"`
}

// OMPStatus reports the oh-my-pi integration.
type OMPStatus struct {
	Enabled   bool      `json:"enabled"`
	Detected  bool      `json:"detected"` // OMP config dir found
	Path      string    `json:"path,omitempty"`
	Provider  string    `json:"provider"`
	SyncedAt  time.Time `json:"synced_at,omitzero"`
	Error     string    `json:"error,omitempty"`
	ModelRefs []string  `json:"model_refs,omitempty"` // "collaborator/<id>" selectors
}

// RemoteSession is a runtime assignment reported by `colab sessions`.
type RemoteSession struct {
	Name     string `json:"name"`
	Endpoint string `json:"endpoint"`
	Hardware string `json:"hardware"`
	Shape    string `json:"shape"`
	Ours     bool   `json:"ours"` // created by collaborator
}

// Event is a timestamped notice for the activity log.
type Event struct {
	Time    time.Time `json:"time"`
	Level   string    `json:"level"` // info | warn | error
	ModelID string    `json:"model_id,omitempty"`
	Text    string    `json:"text"`
}

// Settings are user preferences (config.toml). The HF token is write-only.
type Settings struct {
	Storage              string `json:"storage"`      // StorageDrive | StorageNone
	DriveFolder          string `json:"drive_folder"` // folder under MyDrive
	IdleTimeoutMinutes   int    `json:"idle_timeout_minutes"`
	OrphanTimeoutMinutes int    `json:"orphan_timeout_minutes"`
	DefaultGPU           string `json:"default_gpu"`
	HighMem              bool   `json:"high_mem"`
	Port                 int    `json:"port"`
	HFTokenSet           bool   `json:"hf_token_set"`
	OMPEnabled           bool   `json:"omp_enabled"`
	OMPProvider          string `json:"omp_provider"`
	AutoStopOnFailure    bool   `json:"auto_stop_on_failure"`
	LlamaCppTag          string `json:"llama_cpp_tag"` // "" = newest release with CUDA builds
	VLLMPackage          string `json:"vllm_package"`  // pip requirement, default "vllm"
	ColabCLIPath         string `json:"colab_cli_path"`
}

// SettingsPatch updates settings; nil fields are unchanged.
type SettingsPatch struct {
	Storage              *string `json:"storage,omitempty"`
	DriveFolder          *string `json:"drive_folder,omitempty"`
	IdleTimeoutMinutes   *int    `json:"idle_timeout_minutes,omitempty"`
	OrphanTimeoutMinutes *int    `json:"orphan_timeout_minutes,omitempty"`
	DefaultGPU           *string `json:"default_gpu,omitempty"`
	HighMem              *bool   `json:"high_mem,omitempty"`
	Port                 *int    `json:"port,omitempty"`
	HFToken              *string `json:"hf_token,omitempty"` // "" clears
	OMPEnabled           *bool   `json:"omp_enabled,omitempty"`
	OMPProvider          *string `json:"omp_provider,omitempty"`
	AutoStopOnFailure    *bool   `json:"auto_stop_on_failure,omitempty"`
	LlamaCppTag          *string `json:"llama_cpp_tag,omitempty"`
	VLLMPackage          *string `json:"vllm_package,omitempty"`
	ColabCLIPath         *string `json:"colab_cli_path,omitempty"`
}

// State is the full daemon snapshot. Version increases on every change; use
// Client.State with since/wait to long-poll.
type State struct {
	Version       uint64          `json:"version"`
	DaemonVersion string          `json:"daemon_version"`
	StartedAt     time.Time       `json:"started_at"`
	Setup         SetupStatus     `json:"setup"`
	Auth          AuthStatus      `json:"auth"`
	Usage         Usage           `json:"usage"`
	Models        []Model         `json:"models"`
	Runs          []Run           `json:"runs"` // active runs first, then recent ended ones
	Actions       []Action        `json:"actions"`
	Endpoint      Endpoint        `json:"endpoint"`
	OMP           OMPStatus       `json:"omp"`
	Settings      Settings        `json:"settings"`
	GPUs          []GPUInfo       `json:"gpus"`
	Sessions      []RemoteSession `json:"sessions"`
	Events        []Event         `json:"events"` // newest last, bounded
}

// Model returns the library model with id, or nil.
func (s *State) Model(id string) *Model {
	for i := range s.Models {
		if s.Models[i].ID == id {
			return &s.Models[i]
		}
	}
	return nil
}

// ActiveRuns returns runs that still hold or acquire a runtime.
func (s *State) ActiveRuns() []Run {
	var out []Run
	for _, r := range s.Runs {
		if r.Active() {
			out = append(out, r)
		}
	}
	return out
}

// ---- requests ----

// AddModelRequest adds a Hugging Face model to the library. Variant is a key
// from RepoDetails.Variants (e.g. "Q4_K_M" or "safetensors"); empty picks the
// recommended variant.
type AddModelRequest struct {
	Repo        string `json:"repo"`
	Revision    string `json:"revision,omitempty"`
	Variant     string `json:"variant,omitempty"`
	ID          string `json:"id,omitempty"`   // override served id
	Name        string `json:"name,omitempty"` // override display name
	Engine      string `json:"engine,omitempty"`
	GPU         string `json:"gpu,omitempty"`
	Context     int    `json:"context,omitempty"`
	DownloadNow bool   `json:"download_now,omitempty"` // queue a Drive download right away
}

// ModelPatch edits per-model settings; nil fields are unchanged.
type ModelPatch struct {
	Name        *string   `json:"name,omitempty"`
	GPU         *string   `json:"gpu,omitempty"`
	Context     *int      `json:"context,omitempty"`
	Engine      *string   `json:"engine,omitempty"`
	KVCacheType *string   `json:"kv_cache_type,omitempty"`
	ExtraArgs   *[]string `json:"extra_args,omitempty"`
}

// StartRequest starts serving a model. Empty GPU uses the model's preference,
// then the recommendation.
type StartRequest struct {
	GPU     string `json:"gpu,omitempty"`
	HighMem *bool  `json:"high_mem,omitempty"`
}

// ResolveRequest completes an Action. Input carries the auth code for
// ActionAuthCode; Cancel aborts the waiting operation instead.
type ResolveRequest struct {
	Input  string `json:"input,omitempty"`
	Cancel bool   `json:"cancel,omitempty"`
}

// SearchRequest searches Hugging Face.
type SearchRequest struct {
	Query    string `json:"query,omitempty"`
	Category string `json:"category,omitempty"` // Category.Key; combined with Query
	GGUFOnly bool   `json:"gguf_only,omitempty"`
	Sort     string `json:"sort,omitempty"` // downloads (default) | likes | trending | updated
	Limit    int    `json:"limit,omitempty"`
}

// HFModel is a search hit.
type HFModel struct {
	ID           string    `json:"id"`
	Downloads    int64     `json:"downloads"`
	Likes        int64     `json:"likes"`
	LastModified time.Time `json:"last_modified,omitzero"`
	Gated        bool      `json:"gated"`
	Formats      []string  `json:"formats,omitempty"` // gguf, safetensors
	PipelineTag  string    `json:"pipeline_tag,omitempty"`
	InLibrary    bool      `json:"in_library"`
}

// Variant is one runnable artifact of a repo (a GGUF quant or the safetensors set).
type Variant struct {
	Key         string   `json:"key"` // "Q4_K_M", "UD-Q4_K_XL", "safetensors"
	Format      string   `json:"format"`
	Quant       string   `json:"quant,omitempty"`
	Files       []string `json:"files"`
	SizeBytes   int64    `json:"size_bytes"`
	Engine      string   `json:"engine"`
	Recommended bool     `json:"recommended"`
	Fits        []GPUFit `json:"fits"`
}

// RepoDetails describes a repo for the add-model flow.
type RepoDetails struct {
	ID            string    `json:"id"`
	Revision      string    `json:"revision"`
	Gated         bool      `json:"gated"`
	License       string    `json:"license,omitempty"`
	BaseModels    []string  `json:"base_models,omitempty"`
	Arch          string    `json:"arch,omitempty"`
	ContextTrain  int       `json:"context_train,omitempty"`
	Params        int64     `json:"params,omitempty"`
	Reasoning     bool      `json:"reasoning"`
	Vision        bool      `json:"vision"`
	ToolCalls     bool      `json:"tool_calls"`
	MMProj        []string  `json:"mmproj,omitempty"`
	Variants      []Variant `json:"variants"`
	Quantizations []HFModel `json:"quantizations,omitempty"` // GGUF repos derived from this one
	Warnings      []string  `json:"warnings,omitempty"`
}

// Category is a curated Discover shelf; Query is sent to the HF search.
type Category struct {
	Key      string `json:"key"`
	Label    string `json:"label"`
	Query    string `json:"query"`
	GGUFOnly bool   `json:"gguf_only"`
	Hint     string `json:"hint"`
}

// Categories are the Discover shelves shown by clients.
var Categories = []Category{
	{Key: "abliterated", Label: "Abliterated", Query: "abliterated", GGUFOnly: true, Hint: "refusal direction removed"},
	{Key: "uncensored", Label: "Uncensored", Query: "uncensored", GGUFOnly: true, Hint: "fine-tuned to comply"},
	{Key: "coding", Label: "Coding", Query: "coder", GGUFOnly: true, Hint: "code-specialized models"},
	{Key: "reasoning", Label: "Reasoning", Query: "thinking", GGUFOnly: true, Hint: "chain-of-thought models"},
	{Key: "vision", Label: "Vision", Query: "VL", GGUFOnly: true, Hint: "image + text input"},
	{Key: "all", Label: "All GGUF", Query: "", GGUFOnly: true, Hint: "everything quantized for llama.cpp"},
}

// ErrorBody is the JSON error envelope for non-2xx responses.
type ErrorBody struct {
	Error string `json:"error"`
}
