# Collaborator

Run Hugging Face models — abliterated, coding, reasoning, vision — on the Google Colab
GPUs that come with your Google AI plan (or Colab Pro), and use them from your own
machine through one OpenAI-compatible endpoint. OMP (oh-my-pi) is wired up automatically.

- **Terminal app** to browse Hugging Face (curated shelves like *Abliterated*), pick a
  quantization with a per-GPU fit estimate, and start/stop models.
- **Google Drive model library**: models are copied into `My Drive/Collaborator` with live
  progress, so later starts load from Drive instead of Hugging Face.
- **Automatic runtime sizing**: picks the cheapest Colab GPU that fits the model and a
  useful context window, falls back when Colab refuses one, and sizes the context to the
  real GPU memory.
- **Local endpoint** `http://127.0.0.1:7745/v1` with an API key, routed by `model` to the
  right runtime over an SSH tunnel — nothing is exposed publicly.
- **Status everywhere**: tray / menu-bar icon, `collaborator status`, idle auto-stop,
  compute-unit balance and burn rate.
- **Self-contained**: the first run installs everything it needs (uv, a private Python and
  Google's official Colab CLI) under its own data directory.

## Requirements

- Linux or macOS.
- A Google account with Colab compute units: a Google AI plan (Plus/Pro/Ultra) or Colab
  Pro/Pro+/Pay As You Go. SSH access to runtimes — which Collaborator relies on — requires
  a paid plan with a positive compute-unit balance. Which GPUs you can get depends on your
  plan (for example, Google AI Pro accounts have reported T4, L4, A100 and G4 but not H100).

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/satellitedown/collaborator/main/scripts/install.sh | sh
```

This installs a single binary to `~/.local/bin/collaborator` (override with
`COLLABORATOR_BIN_DIR`). Or build from source with Go 1.27+:
`go build -o ~/.local/bin/collaborator ./cmd/collaborator`.

## First run

```sh
collaborator
```

1. It installs the Google Colab tools (about 10 seconds).
2. **Sign in to Google**: open the link, choose the account that has your plan, and paste
   the code Google shows. The token is kept in your OS keyring.
3. Optionally add a Hugging Face token (Settings) for gated models.
4. **Discover** → pick a model → pick a quantization → it is added to your library.
5. **Library** → `enter` → choose a GPU (the recommended one is preselected) → start.

The first time a runtime mounts Google Drive, Colab asks you to approve Drive access in the
browser; Collaborator shows the link and waits for you to confirm.

From the command line:

```sh
collaborator add huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF   # lists variants, adds the recommended one
collaborator start huihui-qwen3.8-27b-abliterated-q4_k_m          # follows progress until ready
collaborator status
collaborator stop huihui-qwen3.8-27b-abliterated-q4_k_m
```

## Using the models

### OMP

When OMP is installed (`~/.omp/agent`), Collaborator keeps a `collaborator` provider in
`~/.omp/agent/models.yml` (other providers and comments are left untouched; the original
file is backed up once to `models.yml.before-collaborator`). Every library model appears as
`collaborator/<model-id>`:

```sh
omp --model collaborator/huihui-qwen3.8-27b-abliterated-q4_k_m
```

or pick it with `/model`. Context windows are updated to what the runtime actually serves.
Turn this off or rename the provider in Settings; `collaborator omp status` shows the details.

### Anything OpenAI-compatible

```sh
collaborator endpoint
# OPENAI_BASE_URL=http://127.0.0.1:7745/v1
# OPENAI_API_KEY=cb-…
```

Requests are routed by their `model` field. A model that is not running answers `503` with a
hint to start it. `/v1/*` is forwarded as-is, so llama.cpp's other endpoints (completions,
embeddings, Anthropic-style messages) work too.

## How it works

```mermaid
flowchart LR
  TUI[Terminal app] --> D[collaborator daemon]
  Tray[Tray icon] --> D
  OMP[OMP / any client] -->|127.0.0.1:7745/v1| D
  D -->|colab new / drivemount / exec / stop| CLI[Google Colab CLI]
  D -->|SSH over colab ssh --proxy-mode| VM[Colab runtime]
  VM --- Agent[runtime agent]
  Agent --> Engine[llama.cpp or vLLM]
  Agent <-->|models| Drive[(Google Drive)]
  Agent <-->|download| HF[(Hugging Face)]
```

- The daemon drives Google's official Colab CLI to reserve a runtime with the chosen GPU,
  then opens one SSH connection through the CLI's authenticated WebSocket bridge.
- A small agent on the runtime fetches the model (from your Drive library, or from Hugging
  Face — then saves it to Drive in the background), installs the engine and starts it on the
  runtime's localhost:
  - **GGUF** models run on **llama.cpp** using its prebuilt CUDA builds (chosen to match the
    runtime's driver), with `--jinja` tool calling and a q8_0 KV cache.
  - **safetensors** models run on **vLLM** with tool-call and reasoning parsers chosen from
    the model's architecture.
- A notebook cell keeps the kernel busy while a model is served, which Colab counts as
  activity.
- The local endpoint forwards requests over the SSH connection. Closing the terminal app
  does not stop anything; the daemon keeps running, and if it restarts it re-attaches.

## Costs and safety nets

Runtimes bill from reservation until they are released, whether or not you send requests.

| GPU (`--gpu`) | VRAM | Typical compute units / hour |
| --- | --- | --- |
| `T4` | 15 GB | ~1.2 |
| `L4` | 22.5 GB | ~1.7 |
| `A100` | 40 GB | ~5.4 |
| `A100-80` (A100 high-RAM) | 80 GB | ~7.5 |
| `G4` (RTX PRO 6000) | 96 GB | ~9–10 |
| `H100` | 80 GB | not published |

Rates are user-reported and change; Collaborator records the real rate from `colab usage`
the first time you run each GPU and shows it from then on.

- **Idle stop**: a model with no requests for 30 minutes is stopped (Settings).
- **Orphan watchdog**: if the daemon is gone for 20 minutes (laptop closed), the runtime
  stops serving and frees the kernel so Colab can reclaim the VM.
- **GPU fallback** only moves to GPUs costing at most 4× the first choice; pick a GPU
  explicitly to go beyond that.
- A failed start releases its runtime (Settings → auto-stop on failure).

## Tray and autostart

```sh
collaborator tray                 # menu-bar / system-tray icon
collaborator autostart enable     # daemon + tray at login (systemd user units or launchd)
```

The tray lists your models (click to start or stop, copy the endpoint), pending prompts such
as Drive approval, and opens the terminal app. On Linux it needs a StatusNotifierItem host
(Waybar, KDE, GNOME with the AppIndicator extension).

## Files

| Path | Contents |
| --- | --- |
| `~/.config/collaborator/config.toml` | settings (API key, port, timeouts, HF token) |
| `~/.config/collaborator/library.json` | your model library |
| `~/.local/share/collaborator/tools` | uv, Python, Google Colab CLI |
| `~/.local/state/collaborator/logs` | daemon and per-model logs (`collaborator logs <id>`) |
| `My Drive/Collaborator/models/<id>` | model files + `collaborator.json` manifest |

XDG variables are honored on both platforms.

## Colab terms

Collaborator is for your own interactive use: the endpoint listens on 127.0.0.1 only and is
reached through Colab's own SSH channel. Colab's FAQ forbids offering web services from a
runtime and sharing access with third parties, and allows SSH only with a paid plan and a
positive compute-unit balance. Read the
[Colab FAQ](https://research.google.com/colaboratory/faq.html) before relying on it.

## Troubleshooting

- **"Colab refused the allocation"** — too many active sessions or no capacity for that GPU
  right now; stop other sessions (Activity tab) or try another GPU.
- **"Colab rejected T4/…"** — your plan may not include that GPU.
- **Signed out on every command (Linux without a keyring)** — the bundled CLI falls back to
  a file keyring (`keyrings.alt`); check `collaborator logs <id>` for keyring warnings.
- **`colab new` fails with HTTP 411 behind a proxy** — the Colab CLI's allocation request
  does not survive some HTTP proxies; use a direct connection.
- **Something failed on the runtime** — `collaborator logs <id>` shows the runtime agent,
  engine install and server logs.

## Development

```sh
go vet ./... && go test ./...
python3 -m unittest discover -s internal/remote -p 'agent_test.py'
```

`tools/fakecolab` emulates the Colab CLI locally (sessions are directories, `ssh
--proxy-mode` is an in-process SSH server), so the whole pipeline — allocation, SSH, the
runtime agent, real llama.cpp, Drive copies, the router and OMP — can run on one machine:

```sh
go build -o /tmp/fakecolab ./tools/fakecolab
# COLLAB_FORCE_CPU=1 makes the fake runtime ignore a local NVIDIA GPU
export COLLABORATOR_HOME=/tmp/cb-dev FAKECOLAB_HOME=/tmp/cb-dev/fake PI_CODING_AGENT_DIR=/tmp/cb-dev/omp COLLAB_FORCE_CPU=1
collaborator status   # starts a daemon with isolated state
curl --unix-socket /tmp/cb-dev/state/daemon.sock -X POST http://x/v1/settings \
  -d '{"colab_cli_path":"/tmp/fakecolab","port":17745}'
printf 'any-code\n' | collaborator login
collaborator add bartowski/SmolLM2-135M-Instruct-GGUF
collaborator start smollm2-135m-instruct-q4_k_m --gpu CPU
```

The runtime agent protocol is documented in [docs/agent-protocol.md](docs/agent-protocol.md).
