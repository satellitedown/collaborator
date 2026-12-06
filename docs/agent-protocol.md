# Runtime agent protocol (v1)

The daemon drives each Colab runtime through a small Python agent
(`internal/remote/agent.py`, embedded in the Go binary). The agent is a single
file, **Python ≥ 3.10 standard library only**, and runs as root on the VM.
The daemon reaches it through the SSH connection (`colab ssh --proxy-mode`
transport, `direct-tcpip` to `127.0.0.1:<port>`); nothing listens publicly.

## Paths

`ROOT` is `$COLLAB_ROOT` if set, else `/content` (the fake Colab used in tests
sets `COLLAB_ROOT`). The agent takes `--root ROOT` explicitly.

| Path | Purpose |
| --- | --- |
| `ROOT/collaborator/agent.py` | uploaded agent source |
| `ROOT/collaborator/agent.json` | `{"version":"1","pid":N,"port":N,"started_at":unix,"root":ROOT}` written atomically (tmp + rename) after the HTTP socket is bound |
| `ROOT/collaborator/logs/{agent,server,install}.log` | logs (append) |
| `ROOT/collaborator/models/<model_id>/` | local weights used by the server |
| `ROOT/collaborator/staging/<model_id>/` | download staging for Drive fetch tasks |
| `ROOT/collaborator/engines/` | engine installs |
| `ROOT/drive/MyDrive/<drive-relative dir>` | Google Drive (mounted by `colab drivemount`) |

A model directory in Drive is complete only when it contains
`collaborator.json` (written last):

```json
{"version":1,"model_id":"…","repo":"org/name","revision":"main",
 "files":[{"path":"x.gguf","size":123,"sha256":"…"}],
 "completed_at":"2026-12-01T12:00:00Z","meta":{}}
```

## Bootstrap (daemon side, over SSH exec)

1. `mkdir -p "$ROOT/collaborator/logs"`
2. `cat > "$ROOT/collaborator/agent.py"` with the agent source on stdin
3. `cd "$ROOT/collaborator" && setsid nohup python3 agent.py --root "$ROOT" >> logs/agent.out 2>&1 < /dev/null &`
4. poll `cat "$ROOT/collaborator/agent.json"` until `pid` is alive, then connect.

`python3 agent.py --root ROOT` binds `127.0.0.1:<free port>` (`--port N` to
force one). If `agent.json` names a live pid whose `/v1/status` answers, the new
process exits 0 immediately (idempotent start). `python3 agent.py --version`
prints `1`.

## HTTP API

JSON in and out. Errors: non-2xx with `{"error": "human readable"}`. Every
request except `POST /v1/hold` counts as daemon contact for the watchdog.

### `GET /v1/status` → status

```json
{
  "version": "1", "pid": 123, "started_at": 1733000000.0, "now": 1733000100.0,
  "root": "/content",
  "system": {
    "gpu": {"name": "NVIDIA L4", "count": 1, "memory_total_mib": 23034,
            "memory_used_mib": 100, "utilization_pct": 0.0,
            "driver": "580.82.07", "cuda": "13.0", "compute_cap": "8.9"},
    "cpu_count": 12, "mem_total_mib": 54000, "mem_available_mib": 50000,
    "disk_free_bytes": 100000000000, "disk_total_bytes": 200000000000
  },
  "drive": {"mounted": true, "path": "/content/drive/MyDrive"},
  "tasks": [ { "id": "dl-1", "kind": "fetch|save_to_drive", "model_id": "m",
               "state": "queued|running|done|failed|canceled",
               "phase": "download|copy_to_drive|download_direct|verify",
               "message": "…", "progress": {"done": 1, "total": 2, "rate": 3.0},
               "error": "", "started_at": 0.0, "finished_at": 0.0 } ],
  "server": {
    "state": "idle|fetching|installing|loading|ready|failed|exited|stopping",
    "message": "Copying from Google Drive (3/5 files)",
    "progress": {"done": 1, "total": 2, "rate": 3.0} ,
    "model_id": "m", "served_name": "m", "engine": "llama.cpp",
    "port": 41234, "pid": 456, "context": 32768,
    "source": "drive|hf|local",
    "started_at": 0.0, "ready_at": 0.0, "error": "", "exit_code": null,
    "log_tail": ["last", "20", "lines of server.log"]
  },
  "hold": {"active_id": "h-1", "last_seen": 1733000090.0, "released": false},
  "watchdog": {"last_contact": 1733000099.0, "orphan_timeout": 1200, "fired_at": null}
}
```

`gpu` is `null` on CPU runtimes. `progress` is `null` when not applicable;
`total` 0 means indeterminate. Rates are bytes/second.

### `POST /v1/heartbeat` `{"orphan_timeout": 1200}` → status
Records contact and sets the watchdog timeout (seconds, `0` disables).

### `POST /v1/fetch` → `{"task_id": "…"}`
Library download into Drive (used on a CPU runtime):

```json
{"task_id": "dl-1", "model_id": "m", "repo": "org/name", "revision": "main",
 "files": [{"path": "a.gguf", "size": 123, "sha256": null}],
 "hf_token": "", "drive_dir": "Collaborator/models/m", "meta": {}}
```

Ensures every file exists in `MyDrive/<drive_dir>` with the exact size, then
writes `collaborator.json`. Files already there with the right size are
skipped. Downloads go to `staging/<model_id>` then copy to Drive (phases
`download`, `copy_to_drive`); when local free disk < remaining bytes + 2 GiB it
writes straight into Drive (`download_direct`). Staging is removed after
success. Fetch tasks run one at a time (FIFO). Fails fast with a clear error if
Drive is not mounted.

### `POST /v1/serve` → status
Starts the serve pipeline; 409 if a server is already active for another model
(same model + already ready → returns status unchanged).

```json
{
  "model_id": "m", "served_name": "m", "engine": "llama.cpp",
  "repo": "org/name", "revision": "main",
  "files": [{"path": "x.gguf", "size": 123, "sha256": null}],
  "hf_token": "",
  "drive_dir": "Collaborator/models/m",
  "save_to_drive": true,
  "model_file": "x.gguf", "mmproj_file": "",
  "context": 0,
  "sizing": {"weights_bytes": 5000000000, "kv_bytes_per_token": 73728,
             "max_context": 40960, "min_context": 4096},
  "kv_cache_type": "q8_0",
  "extra_args": [],
  "llama_cpp": {
    "tag": "b12900",
    "builds": {
      "cuda-12.8": {"cuda": "12.8", "url": "…llama-b12900-bin-ubuntu-cuda-12.8-x64.tar.gz",
                    "cudart_url": "…cudart-llama-b12900-bin-ubuntu-cuda-12.8-x64.tar.gz"},
      "cuda-13.5": {"cuda": "13.5", "url": "…", "cudart_url": "…"},
      "cpu": {"url": "…llama-b12900-bin-ubuntu-x64.tar.gz"}
    },
    "source_url": "https://github.com/ggml-org/llama.cpp/archive/refs/tags/b12900.tar.gz"
  },
  "vllm": {"package": "vllm", "tool_parser": "hermes", "reasoning_parser": "qwen3",
           "trust_remote_code": false},
  "cache_dir": "Collaborator/cache"
}
```

Pipeline (each step updates `server.state/message/progress`):

1. **fetching** — target `ROOT/collaborator/models/<model_id>/`. Files already
   present locally with the right size are kept. If `drive_dir` is set, Drive is
   mounted and its `collaborator.json` lists every file with matching sizes:
   copy Drive → local (`source: "drive"`). Otherwise download from Hugging Face
   (`source: "hf"`). Check free disk first (need remaining bytes + 2 GiB).
2. **installing** — engine (below).
3. **loading** — launch the server on `127.0.0.1:<free port>` with logs to
   `logs/server.log`; poll `GET /health` every 2 s until 200 (vLLM: also
   `GET /v1/models`). If the process exits first → `failed` with the last
   log lines in `error`. No load timeout other than process death, but report
   the last log line as `message`.
4. **ready** — then, if `source == "hf"` and `save_to_drive` and Drive is
   mounted, start a `save_to_drive` task copying the local files into
   `drive_dir` (+ manifest last).

If the server process dies after ready: `state: "exited"`, `exit_code`, and
`error` with the log tail.

#### Context sizing (`context == 0`)
GPU: `budget = memory_total_mib·MiB·0.92 − weights_bytes − mmproj size −
1.5 GiB`; `ctx = floor(budget / kv_bytes_per_token / 1024)·1024`, clamped to
`[min_context, max_context]`. If `ctx < min_context` → fail
`"model does not fit on this GPU (needs ~X GiB, has Y GiB)"`. CPU: same with
available RAM and a cap of 16384. When `kv_bytes_per_token` is 0, use
`min(max_context, 8192)`. The chosen value is `server.context`. For llama.cpp
with `kv_cache_type` `q8_0` the daemon already halved `kv_bytes_per_token`.

#### llama.cpp
Build choice: no GPU → `cpu`. GPU → read the driver's CUDA version from
`nvidia-smi` ("CUDA Version: 13.0"); choose the highest build whose `cuda` ≤
driver CUDA. Install into `engines/llama.cpp-<tag>-<build>/` by extracting both
tarballs (flatten one top-level directory) and verify with
`llama-server --version` (env `LD_LIBRARY_PATH=<install dir>`). On GPU also run
`llama-server --list-devices`; if no CUDA device is listed, or no build is
compatible, build from `source_url` with
`cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<cc without dot> -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release`
and `cmake --build build -j<nproc> --target llama-server` (progress: parse
`[ NN%]`), then copy the result to `MyDrive/<cache_dir>/llama.cpp/<tag>-sm<cc>/`
when Drive is mounted; a later run reuses that cache first.

Command:

```
llama-server -m <model_file> [--mmproj <mmproj_file>] --host 127.0.0.1 --port <p>
  -c <ctx> --alias <served_name> --jinja --metrics
  GPU: -ngl 999 -fa on -ctk <kv> -ctv <kv>     CPU: -ngl 0 -t <nproc>
  <extra_args…>
```

#### vLLM
Install with `uv pip install --system <package>` (fall back to
`python3 -m pip install <package>` when `uv` is missing), skipped when
`import vllm` already succeeds and `package` is unpinned. Then best-effort
`vllm download-kernels` with `MAX_JOBS=1` (ignore failure). Command:

```
vllm serve <model dir> --served-model-name <served_name> --host 127.0.0.1 --port <p>
  --max-model-len <ctx> --gpu-memory-utilization 0.90
  [--enable-auto-tool-choice --tool-call-parser <tool_parser>]
  [--reasoning-parser <reasoning_parser>] [--trust-remote-code]
  [--dtype half   when compute capability < 8.0]
  <extra_args…>
```
with env `MAX_JOBS=1`. Use `python3 -m vllm.entrypoints.openai.api_server --model <dir> …`
when no `vllm` executable is on PATH.

### `POST /v1/stop` → status
SIGTERM the server (process group), SIGKILL after 15 s; state → `idle`.
Cancels the serve pipeline if still running.

### `POST /v1/cancel` `{"task_id": "…"}` → status

### `POST /v1/hold` `{"id": "h-…"}` → `{"continue": bool}`
Called every 30 s by the keep-alive notebook cell. Rules: released → false;
no active hold → adopt id, true; same id → true; another id active and seen
< 120 s ago → false; otherwise adopt, true.

### `POST /v1/release-hold` / `POST /v1/resume-hold`
Release makes every hold answer `false` (so the cell finishes and the kernel
is free, e.g. for `colab drivemount`); resume clears the flag.

### `GET /v1/logs?name=server|agent|install&tail=200` → `text/plain`

### `GET /v1/drive/models?dir=Collaborator/models`
`{"mounted": bool, "models": [{"dir": "m", "complete": true, "size": N, "manifest": {…}}]}`

### `POST /v1/shutdown` → `{"ok": true}`
Stop server, cancel tasks, release hold, delete `agent.json`, exit.

## Watchdog
When no daemon contact for `orphan_timeout` seconds (default 1200): log it,
stop the server, cancel tasks, release the hold and set `watchdog.fired_at`.
The agent itself keeps running so a reconnecting daemon can see why.

## Keep-alive cell (daemon side)
Run with `colab exec -s NAME --timeout 0`; it keeps the kernel busy, which the
Colab backend treats as activity:

```python
import json, os, time, urllib.request, uuid
root = os.environ.get("COLLAB_ROOT", "/content")
hid, fails = "h-" + uuid.uuid4().hex[:8], 0
while True:
    try:
        port = json.load(open(root + "/collaborator/agent.json"))["port"]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/hold",
              data=json.dumps({"id": hid}).encode(), method="POST",
              headers={"Content-Type": "application/json"})
        if not json.load(urllib.request.urlopen(req, timeout=10)).get("continue"):
            break
        fails = 0
    except Exception:
        fails += 1
        if fails >= 10:
            break
    time.sleep(30)
print("collaborator keep-alive released")
```
