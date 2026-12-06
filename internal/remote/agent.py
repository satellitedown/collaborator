#!/usr/bin/env python3
"""Collaborator runtime agent (protocol v1).

Runs as root on a Colab VM, listens on 127.0.0.1 only and is driven by the
Collaborator daemon through an SSH tunnel. It downloads model weights
(Hugging Face -> VM, Google Drive <-> VM), installs llama.cpp or vLLM and
serves an OpenAI-compatible API on VM localhost. See docs/agent-protocol.md.

Python >= 3.10, standard library only.
"""

from __future__ import annotations

import argparse
import collections
import errno
import hashlib
import http.client
import http.server
import json
import logging
import os
import queue
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

VERSION = "1"

MiB = 1 << 20
GiB = 1 << 30
DISK_HEADROOM = 2 * GiB
PARALLEL_THRESHOLD = 256 * MiB
CHUNK_SIZE = 64 * MiB
DOWNLOAD_WORKERS = 8
IO_BLOCK = 1 * MiB
COPY_BLOCK = 8 * MiB
HOLD_STALE_SECONDS = 120
DEFAULT_ORPHAN_TIMEOUT = 1200
STOP_GRACE_SECONDS = 15
HEALTH_INTERVAL = 2.0
# Prebuilt llama.cpp ships PTX (not SASS) for T4/A100/H100, so the driver JIT-compiles
# kernels on first use; a warmup request moves that cost before "ready".
WARMUP_TIMEOUT = 900
WARMUP_PROMPT = "The quick brown fox jumps over the lazy dog. " * 60
GPU_REFRESH_SECONDS = 2.0
LOG_TAIL_LINES = 20
ERROR_TAIL_LINES = 15
MAX_FINISHED_TASKS = 50
USER_AGENT = "collaborator-agent/" + VERSION
MANIFEST_NAME = "collaborator.json"
INSTALL_MARKER = ".collaborator-installed"

ACCESS_DENIED = (
    "access denied: this repo is gated or private — accept its license on "
    "huggingface.co and set a Hugging Face token in Collaborator settings"
)

SERVER_STATES = ("idle", "fetching", "installing", "loading", "ready", "failed", "exited", "stopping")
ACTIVE_STATES = ("fetching", "installing", "loading", "ready", "stopping")
RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}

log = logging.getLogger("collaborator.agent")


class AgentError(Exception):
    """A failure whose message is shown to the user as-is."""


class Canceled(Exception):
    """The operation was canceled (stop, cancel, watchdog or shutdown)."""


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------------------
# small helpers


def fmt_gib(n):
    return f"{n / GiB:.1f}"


def utc_now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def safe_rel(value, what, allow_empty=False):
    """Validates a relative path (no absolute paths, no '..') and normalizes it."""
    if value is None or value == "":
        if allow_empty:
            return ""
        raise ApiError(400, f"{what} is required")
    if not isinstance(value, str):
        raise ApiError(400, f"{what} must be a string")
    parts = [p for p in value.replace("\\", "/").split("/") if p not in ("", ".")]
    if value.startswith("/") or not parts or any(p == ".." for p in parts) or "\x00" in value:
        raise ApiError(400, f"{what} must be a relative path inside the target directory: {value!r}")
    return "/".join(parts)


def safe_name(value, what):
    rel = safe_rel(value, what)
    if "/" in rel:
        raise ApiError(400, f"{what} must not contain '/': {value!r}")
    return rel


def atomic_write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def remove_quietly(path):
    try:
        os.remove(path)
    except OSError:
        pass


def tail_lines(path, n, start=0):
    """Returns the last n non-empty lines of path, ignoring bytes before offset start."""
    if n <= 0:
        return []
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            end = f.tell()
            start = min(max(0, start), end)
            pos, data = end, b""
            while pos > start and data.count(b"\n") <= n:
                step = min(65536, pos - start)
                pos -= step
                f.seek(pos)
                data = f.read(step) + data
    except OSError:
        return []
    lines = [ln.rstrip() for ln in data.decode("utf-8", "replace").splitlines()]
    return [ln for ln in lines if ln.strip()][-n:]


def existing_ancestor(path):
    path = os.path.abspath(path)
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return path


def free_disk(path):
    return shutil.disk_usage(existing_ancestor(path)).free


def meminfo():
    """Returns (total_mib, available_mib)."""
    try:
        values = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                values[key] = int(rest.split()[0])
        total = values["MemTotal"] // 1024
        return total, values.get("MemAvailable", values.get("MemFree", 0)) // 1024
    except (OSError, KeyError, ValueError, IndexError):
        try:
            page = os.sysconf("SC_PAGE_SIZE")
            total = os.sysconf("SC_PHYS_PAGES") * page // MiB
            try:
                avail = os.sysconf("SC_AVPHYS_PAGES") * page // MiB
            except (ValueError, OSError):
                avail = total
            return total, avail
        except (ValueError, OSError):
            return 0, 0


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def describe_exit(code):
    if code is None:
        return "still running"
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        hint = " — likely out of memory" if -code == signal.SIGKILL else ""
        return f"killed by {name}{hint}"
    return f"exit code {code}"


def terminate_group(proc, grace=STOP_GRACE_SECONDS):
    """SIGTERMs the process group of proc, SIGKILLs it after grace seconds, reaps proc."""
    if proc is None:
        return None
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    # Kill stragglers (worker processes) even when the leader exited cleanly.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        log.error("process %d did not exit after SIGKILL", proc.pid)
    return proc.returncode


_local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def local_http_ok(port, path, timeout=5.0):
    try:
        with _local_opener.open(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
            r.read()
            return r.status == 200
    except urllib.error.HTTPError as e:
        e.close()
        return False
    except (OSError, http.client.HTTPException, ValueError):
        return False


def warmup_server(port, model, timeout):
    """One small completion so GPU kernels are compiled before clients arrive."""
    body = json.dumps({"model": model, "prompt": WARMUP_PROMPT, "max_tokens": 8, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with _local_opener.open(req, timeout=timeout) as r:
        r.read()


# --------------------------------------------------------------------------
# progress


class Progress:
    """Thread-safe byte counter with a moving-average rate over the last ~10 s."""

    WINDOW = 10.0

    def __init__(self, total=0, clock=time.monotonic):
        self._lock = threading.Lock()
        self._clock = clock
        self.done = 0
        self.total = int(total or 0)
        self._samples = collections.deque([(clock(), 0)])

    def _sample(self, t):
        s = self._samples
        if t - s[-1][0] >= 0.5:
            s.append((t, self.done))
        while len(s) > 1 and t - s[0][0] > self.WINDOW:
            s.popleft()

    def add(self, n):
        with self._lock:
            self.done += n
            self._sample(self._clock())

    def set(self, done, total=None):
        with self._lock:
            self.done = done
            if total is not None:
                self.total = total
            self._sample(self._clock())

    def snapshot(self):
        with self._lock:
            t = self._clock()
            self._sample(t)
            s = self._samples
            first_t, first_done = s[0]
            rate = 0.0
            if t - first_t > 0 and len(s) > 1:
                rate = max(0.0, (self.done - first_done) / (t - first_t))
            return {"done": self.done, "total": self.total, "rate": round(rate, 1)}


# --------------------------------------------------------------------------
# downloads and copies


class _StripAuthRedirect(urllib.request.HTTPRedirectHandler):
    """Follows redirects but never forwards the HF token to another host (CDN/S3)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_host = urllib.parse.urlsplit(req.full_url).netloc
            if urllib.parse.urlsplit(newurl).netloc != old_host:
                new.remove_header("Authorization")
        return new


def http_error_message(code, label, url, hf):
    where = urllib.parse.urlsplit(url)._replace(query="", fragment="").geturl()
    if code in (401, 403):
        return ACCESS_DENIED if hf else f"{label}: access denied (HTTP {code}) at {where}"
    if code == 404:
        hint = " — check the repo, revision and file name" if hf else ""
        return f"{label}: not found (HTTP 404) at {where}{hint}"
    if code == 416:
        return f"{label}: the server rejected the byte range (HTTP 416); the file changed upstream"
    return f"{label}: download failed with HTTP {code} from {where}"


class Downloader:
    """HTTP downloader: parallel Range workers for big files, resumable single streams otherwise."""

    def __init__(self, endpoint=None, workers=DOWNLOAD_WORKERS, chunk_size=CHUNK_SIZE,
                 parallel_threshold=PARALLEL_THRESHOLD, retries=6, backoff=1.0, timeout=60.0):
        self.endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
        self.workers = workers
        self.chunk_size = chunk_size
        self.parallel_threshold = parallel_threshold
        self.retries = retries
        self.backoff = backoff
        self.timeout = timeout
        self._opener = urllib.request.build_opener(_StripAuthRedirect)

    def hf_url(self, repo, revision, path):
        return (f"{self.endpoint}/{urllib.parse.quote(repo, safe='/')}/resolve/"
                f"{urllib.parse.quote(revision or 'main', safe='')}/{urllib.parse.quote(path, safe='/')}")

    def _open(self, url, token, start=None, end=None):
        headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if start is not None:
            headers["Range"] = f"bytes={start}-{'' if end is None else end}"
        return self._opener.open(urllib.request.Request(url, headers=headers), timeout=self.timeout)

    def _retry(self, cancel, label, url, fn, position):
        """Runs fn with retries and exponential backoff; attempts reset when position() advances."""
        attempt = 0
        last_pos = position()
        while True:
            if cancel.is_set():
                raise Canceled()
            try:
                return fn()
            except (Canceled, AgentError):
                raise
            except urllib.error.HTTPError as e:
                e.close()
                if e.code not in RETRYABLE_HTTP:
                    raise AgentError(http_error_message(e.code, label, url, url.startswith(self.endpoint + "/"))) \
                        from None
                err = f"HTTP {e.code}"
            except OSError as e:
                if e.errno in (errno.ENOSPC, errno.EDQUOT):
                    raise AgentError(f"{label}: no space left on device") from None
                err = str(getattr(e, "reason", None) or e) or type(e).__name__
            except http.client.HTTPException as e:
                err = f"{type(e).__name__}: {e}"
            pos = position()
            if pos > last_pos:
                attempt, last_pos = 0, pos
            attempt += 1
            if attempt > self.retries:
                raise AgentError(f"{label}: download failed after {attempt} attempts: {err}")
            delay = min(30.0, self.backoff * (2 ** (attempt - 1)))
            log.warning("%s: %s; retrying in %.0fs (attempt %d/%d)", label, err, delay, attempt, self.retries)
            if cancel.wait(delay):
                raise Canceled()

    def probe(self, url, token, cancel, label):
        """Returns (size or None, supports_range)."""

        def fn():
            with self._open(url, token, 0, 0) as r:
                if r.status == 206:
                    m = re.match(r"bytes\s+\d+-\d+/(\d+)", r.headers.get("Content-Range", ""))
                    return (int(m.group(1)) if m else None), True
                length = r.headers.get("Content-Length")
                return (int(length) if length and length.isdigit() else None), False

        return self._retry(cancel, label, url, fn, lambda: 0)

    def download(self, url, dest, size, token, progress, cancel, label, workers=None):
        """Downloads url to dest (via dest.part); verifies size when known."""
        parent = os.path.dirname(dest)
        if parent:
            os.makedirs(parent, exist_ok=True)
        part = dest + ".part"
        ranged = True
        if size is None:
            size, ranged = self.probe(url, token, cancel, label)
            if size is not None and progress.total == 0:
                progress.set(progress.done, size)
        if size == 0:
            open(part, "wb").close()
        else:
            workers = self.workers if workers is None else workers
            if ranged and size is not None and size > self.parallel_threshold and workers > 1:
                self._parallel(url, part, size, token, progress, cancel, label, workers)
            else:
                self._single(url, part, size, token, progress, cancel, label)
        actual = os.path.getsize(part)
        if size is not None and actual != size:
            remove_quietly(part)
            raise AgentError(f"{label}: size mismatch after download ({actual} bytes, expected {size})")
        os.replace(part, dest)

    def _single(self, url, part, size, token, progress, cancel, label):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if size is not None and have > size:
            have = 0
        if have:
            progress.add(have)
        state = {"off": have}

        def fn():
            off = state["off"]
            if size is not None and off >= size:
                return
            with self._open(url, token, off if off else None) as r:
                if off and r.status != 206:
                    progress.add(-off)
                    off = state["off"] = 0
                with open(part, "r+b" if os.path.exists(part) else "w+b") as f:
                    f.seek(off)
                    f.truncate()
                    buf = bytearray(IO_BLOCK)
                    view = memoryview(buf)
                    while True:
                        if cancel.is_set():
                            raise Canceled()
                        n = r.readinto(buf)
                        if not n:
                            break
                        f.write(view[:n])
                        off += n
                        state["off"] = off
                        progress.add(n)
            if size is not None and off < size:
                raise ConnectionError(f"connection closed early ({off} of {size} bytes)")

        self._retry(cancel, label, url, fn, lambda: state["off"])

    def _parallel(self, url, part, size, token, progress, cancel, label, workers):
        chunk = self.chunk_size
        chunks = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
        sidecar = part + ".chunks"
        done = set()
        if os.path.exists(part) and os.path.getsize(part) == size:
            st = read_json(sidecar)
            if isinstance(st, dict) and st.get("size") == size and st.get("chunk") == chunk:
                done = {i for i in st.get("done", []) if isinstance(i, int) and 0 <= i < len(chunks)}
        fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            os.ftruncate(fd, size)
            if done:
                progress.add(sum(chunks[i][1] - chunks[i][0] + 1 for i in done))
            todo = queue.Queue()
            for i in range(len(chunks)):
                if i not in done:
                    todo.put(i)
            lock = threading.Lock()
            errors = []

            def save_sidecar():
                atomic_write_json(sidecar, {"size": size, "chunk": chunk, "done": sorted(done)})

            def fetch_chunk(i):
                first, last = chunks[i]
                st = {"off": first}

                def fn():
                    off = st["off"]
                    if off > last:
                        return
                    with self._open(url, token, off, last) as r:
                        if r.status != 206:
                            raise AgentError(f"{label}: the server ignored the byte range request")
                        buf = bytearray(IO_BLOCK)
                        view = memoryview(buf)
                        while off <= last:
                            if cancel.is_set() or errors:
                                raise Canceled()
                            n = r.readinto(view[:min(IO_BLOCK, last - off + 1)])
                            if not n:
                                break
                            written = 0
                            while written < n:
                                written += os.pwrite(fd, view[written:n], off + written)
                            off += n
                            st["off"] = off
                            progress.add(n)
                    if off <= last:
                        raise ConnectionError(f"connection closed early ({off - first} of {last - first + 1} bytes)")

                self._retry(cancel, label, url, fn, lambda: st["off"])

            def worker():
                while not errors and not cancel.is_set():
                    try:
                        i = todo.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        fetch_chunk(i)
                    except BaseException as e:  # noqa: BLE001 - propagated to the caller below
                        with lock:
                            errors.append(e)
                        return
                    with lock:
                        done.add(i)
                        try:
                            save_sidecar()
                        except OSError as e:
                            log.warning("%s: could not record download progress: %s", label, e)

            threads = [threading.Thread(target=worker, name="dl-worker", daemon=True)
                       for _ in range(max(1, min(workers, todo.qsize())))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            if cancel.is_set():
                raise Canceled()
            real = [e for e in errors if not isinstance(e, Canceled)]
            if real:
                raise real[0]
            if errors:
                raise Canceled()
            if len(done) != len(chunks):
                raise AgentError(f"{label}: download incomplete ({len(done)} of {len(chunks)} chunks)")
            os.fsync(fd)
        finally:
            os.close(fd)
        remove_quietly(sidecar)


def copy_file(src, dst, progress, cancel, label, attempts=3, backoff=2.0):
    """Copies src to dst via dst.partial with retries (Google Drive FUSE can be flaky)."""
    tmp = dst + ".partial"
    size = os.path.getsize(src)
    buf = bytearray(COPY_BLOCK)
    view = memoryview(buf)
    for attempt in range(1, attempts + 1):
        copied = 0
        try:
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            with open(src, "rb") as fi, open(tmp, "wb") as fo:
                while True:
                    if cancel.is_set():
                        raise Canceled()
                    n = fi.readinto(buf)
                    if not n:
                        break
                    fo.write(view[:n])
                    copied += n
                    progress.add(n)
                fo.flush()
                try:
                    os.fsync(fo.fileno())
                except OSError:
                    pass
            got = os.path.getsize(tmp)
            if got != size:
                raise OSError(f"size mismatch after copy ({got} of {size} bytes)")
            os.replace(tmp, dst)
            return
        except Canceled:
            remove_quietly(tmp)
            raise
        except OSError as e:
            progress.add(-copied)
            remove_quietly(tmp)
            if attempt == attempts:
                raise AgentError(f"copying {label} failed after {attempts} attempts: {e}") from None
            log.warning("copying %s failed (attempt %d/%d): %s", label, attempt, attempts, e)
            if cancel.wait(backoff * attempt):
                raise Canceled() from None


def sha256_file(path, cancel):
    h = hashlib.sha256()
    buf = bytearray(COPY_BLOCK)
    view = memoryview(buf)
    with open(path, "rb") as f:
        while True:
            if cancel.is_set():
                raise Canceled()
            n = f.readinto(buf)
            if not n:
                break
            h.update(view[:n])
    return h.hexdigest()


def extract_flat(archive, dest):
    """Extracts a tarball into dest, flattening a single top-level directory."""
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(archive, "r:*") as tf:
        members = tf.getmembers()

        def norm(name):
            return "/".join(p for p in name.split("/") if p not in ("", "."))

        names = [norm(m.name) for m in members]
        for m, n in zip(members, names):
            if any(p == ".." for p in n.split("/")):
                raise AgentError(f"refusing unsafe path {m.name!r} in {os.path.basename(archive)}")
        tops = {n.split("/", 1)[0] for n in names if n}
        strip = len(tops) == 1 and all(
            ("/" in n) or (m.isdir() and n) for n, m in zip(names, members) if n)
        prefix = (next(iter(tops)) + "/") if strip else ""
        keep = []
        for m, n in zip(members, names):
            if strip:
                if not n.startswith(prefix):
                    continue  # the top-level directory itself
                n = n[len(prefix):]
            if not n:
                continue
            m.name = n
            if m.islnk():
                target = norm(m.linkname)
                if strip and target.startswith(prefix):
                    target = target[len(prefix):]
                m.linkname = target
            keep.append(m)
        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest, members=keep, filter="data")
        else:
            for m in keep:
                if m.issym() and (os.path.isabs(m.linkname) or ".." in m.linkname.split("/")):
                    raise AgentError(f"refusing unsafe link {m.name!r} in {os.path.basename(archive)}")
            tf.extractall(dest, members=keep)


# --------------------------------------------------------------------------
# GPU detection


GPU_QUERY = ["nvidia-smi",
             "--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version,compute_cap",
             "--format=csv,noheader,nounits"]
GPU_DYNAMIC_QUERY = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"]


def _to_int(s):
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return 0


def _to_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def parse_gpu_query(text):
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.rsplit(",", 5)]
        if len(parts) != 6 or not parts[0]:
            continue
        name, total, used, util, driver, cc = parts
        rows.append({"name": name, "memory_total_mib": _to_int(total), "memory_used_mib": _to_int(used),
                     "utilization_pct": _to_float(util), "driver": driver, "compute_cap": cc})
    return rows


def parse_cuda_version(text):
    # Drivers ≤ 580 print "CUDA Version: 13.0"; newer ones "CUDA UMD Version: 13.4".
    m = re.search(r"CUDA(?:\s+UMD)?\s+Version\s*:\s*([0-9]+(?:\.[0-9]+)*)", text)
    return m.group(1) if m else ""


def _run_capture(argv, timeout=20):
    r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                       timeout=timeout, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{argv[0]} exited with {r.returncode}: {r.stdout.decode(errors='replace')[-300:]}")
    return r.stdout.decode("utf-8", "replace")


class GPUProbe:
    """nvidia-smi wrapper: static fields cached, used/utilization refreshed at most every 2 s."""

    def __init__(self, runner=None, force_cpu=None, clock=time.monotonic):
        self._run = runner or _run_capture
        self.force_cpu = os.environ.get("COLLAB_FORCE_CPU") == "1" if force_cpu is None else force_cpu
        self._clock = clock
        self._lock = threading.Lock()
        self._static = None  # list of rows, or False when there is no usable GPU
        self._static_retry_at = 0.0
        self._cuda = ""
        self._dyn_at = 0.0

    def info(self):
        if self.force_cpu:
            return None
        with self._lock:
            t = self._clock()
            if self._static is None or (self._static is False and t >= self._static_retry_at):
                self._load_static(t)
            if not self._static:
                return None
            if t - self._dyn_at >= GPU_REFRESH_SECONDS:
                self._dyn_at = t
                try:
                    for row, (used, util) in zip(self._static, self._dynamic()):
                        row["memory_used_mib"], row["utilization_pct"] = used, util
                except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                    log.debug("nvidia-smi refresh failed: %s", e)
            first = self._static[0]
            return {"name": first["name"], "count": len(self._static),
                    "memory_total_mib": first["memory_total_mib"], "memory_used_mib": first["memory_used_mib"],
                    "utilization_pct": first["utilization_pct"], "driver": first["driver"],
                    "cuda": self._cuda, "compute_cap": first["compute_cap"]}

    def _dynamic(self):
        out = []
        for line in self._run(GPU_DYNAMIC_QUERY).splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                out.append((_to_int(parts[0]), _to_float(parts[1])))
        return out

    def _load_static(self, t):
        try:
            rows = parse_gpu_query(self._run(GPU_QUERY))
        except FileNotFoundError:
            self._static = False
            self._static_retry_at = float("inf")
            return
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            log.warning("nvidia-smi failed: %s", e)
            rows = []
        if not rows:
            self._static = False
            self._static_retry_at = t + 15.0
            return
        try:
            self._cuda = parse_cuda_version(self._run(["nvidia-smi"]))
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            log.warning("could not read the CUDA version from nvidia-smi: %s", e)
        self._static = rows
        self._dyn_at = t


# --------------------------------------------------------------------------
# pure decision logic


def _version_tuple(s):
    nums = re.findall(r"\d+", str(s or ""))
    return tuple(int(x) for x in nums[:3]) if nums else None


def select_llama_build(builds, gpu):
    """Returns the build name to install, or None (no CPU build / no compatible CUDA build)."""
    builds = builds or {}
    if gpu is None:
        cpu = builds.get("cpu") or {}
        return "cpu" if cpu.get("url") else None
    driver = _version_tuple(gpu.get("cuda"))
    if not driver:
        return None
    best = None
    for name, b in builds.items():
        if name == "cpu" or not isinstance(b, dict) or not b.get("url"):
            continue
        v = _version_tuple(b.get("cuda"))
        if v and v <= driver and (best is None or v > best[0]):
            best = (v, name)
    return best[1] if best else None


def size_context(requested, sizing, gpu, mem_available_mib, mmproj_bytes=0):
    """Chooses the context length (docs/agent-protocol.md "Context sizing")."""
    requested = int(requested or 0)
    if requested > 0:
        return requested
    sizing = sizing or {}
    weights = int(sizing.get("weights_bytes") or 0)
    kv = int(sizing.get("kv_bytes_per_token") or 0)
    max_ctx = int(sizing.get("max_context") or 0)
    min_ctx = int(sizing.get("min_context") or 0)
    if gpu is None:
        max_ctx = min(max_ctx, 16384) if max_ctx else 16384
    if kv <= 0:
        return min(max_ctx, 8192) if max_ctx else 8192
    if min_ctx <= 0:
        min_ctx = 2048
    if max_ctx and min_ctx > max_ctx:
        min_ctx = max_ctx
    mem = (gpu["memory_total_mib"] if gpu else mem_available_mib) * MiB
    budget = mem * 0.92 - weights - mmproj_bytes - 1.5 * GiB
    ctx = int(budget // kv // 1024) * 1024 if budget > 0 else 0
    if ctx < min_ctx:
        needs = (weights + mmproj_bytes + 1.5 * GiB + min_ctx * kv) / 0.92
        if gpu:
            raise AgentError(f"model does not fit on this GPU (needs ~{fmt_gib(needs)} GiB, has {fmt_gib(mem)} GiB)")
        raise AgentError(f"model does not fit in this runtime's memory "
                         f"(needs ~{fmt_gib(needs)} GiB, has {fmt_gib(mem)} GiB available)")
    if max_ctx:
        ctx = min(ctx, max_ctx)
    return ctx


def llama_argv(binary, model_path, mmproj_path, port, ctx, served_name, gpu, kv_cache_type, nproc, extra_args):
    argv = [binary, "-m", model_path]
    if mmproj_path:
        argv += ["--mmproj", mmproj_path]
    argv += ["--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "--alias", served_name,
             "--jinja", "--metrics"]
    if gpu:
        argv += ["-ngl", "999", "-fa", "on"]
        if kv_cache_type:
            argv += ["-ctk", kv_cache_type, "-ctv", kv_cache_type]
    else:
        argv += ["-ngl", "0", "-t", str(nproc)]
    return argv + list(extra_args or [])


def vllm_argv(vllm_exe, python, model_dir, served_name, port, ctx, vcfg, compute_cap, extra_args):
    if vllm_exe:
        argv = [vllm_exe, "serve", model_dir]
    else:
        argv = [python, "-m", "vllm.entrypoints.openai.api_server", "--model", model_dir]
    argv += ["--served-model-name", served_name, "--host", "127.0.0.1", "--port", str(port),
             "--max-model-len", str(ctx), "--gpu-memory-utilization", "0.90"]
    vcfg = vcfg or {}
    if vcfg.get("tool_parser"):
        argv += ["--enable-auto-tool-choice", "--tool-call-parser", vcfg["tool_parser"]]
    if vcfg.get("reasoning_parser"):
        argv += ["--reasoning-parser", vcfg["reasoning_parser"]]
    if vcfg.get("trust_remote_code"):
        argv.append("--trust-remote-code")
    cc = _version_tuple(compute_cap)
    if cc and cc < (8, 0):
        argv += ["--dtype", "half"]
    return argv + list(extra_args or [])


def build_manifest(model_id, repo, revision, files, meta):
    return {"version": 1, "model_id": model_id, "repo": repo, "revision": revision,
            "files": [{"path": f["path"], "size": f["size"], "sha256": f.get("sha256")} for f in files],
            "completed_at": utc_now_iso(), "meta": meta or {}}


def manifest_covers(manifest, directory, files):
    """True when manifest lists every file with matching sizes and the files exist with those sizes."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        return False
    listed = {}
    for f in manifest["files"]:
        if isinstance(f, dict) and isinstance(f.get("path"), str) and isinstance(f.get("size"), int):
            listed[f["path"]] = f["size"]
    for f in files:
        size = listed.get(f["path"])
        if size is None or (f.get("size") is not None and f["size"] != size):
            return False
        try:
            if os.path.getsize(os.path.join(directory, f["path"])) != size:
                return False
        except OSError:
            return False
    return True


def file_present(directory, f):
    try:
        size = os.path.getsize(os.path.join(directory, f["path"]))
    except OSError:
        return False
    return f.get("size") is None or size == f["size"]


class Hold:
    """Keep-alive hold bookkeeping (POST /v1/hold rules)."""

    def __init__(self, stale=HOLD_STALE_SECONDS):
        self.stale = stale
        self.active_id = None
        self.last_seen = None
        self.released = False

    def check(self, hid, t):
        if self.released:
            return False
        if self.active_id is None or self.active_id == hid or t - (self.last_seen or 0) >= self.stale:
            self.active_id, self.last_seen = hid, t
            return True
        return False

    def release(self):
        self.released = True
        self.active_id = None  # a fresh cell after resume must not wait for the old one to go stale

    def resume(self):
        self.released = False

    def to_dict(self):
        return {"active_id": self.active_id, "last_seen": self.last_seen, "released": self.released}


class Watchdog:
    def __init__(self, timeout=DEFAULT_ORPHAN_TIMEOUT, now=None):
        self.timeout = timeout
        self.last_contact = time.time() if now is None else now
        self.fired_at = None

    def contact(self, t):
        self.last_contact = t

    def due(self, t):
        """True once per orphan period: no contact for timeout seconds since the last firing."""
        if self.timeout <= 0 or t - self.last_contact < self.timeout:
            return False
        return self.fired_at is None or self.fired_at < self.last_contact

    def to_dict(self):
        return {"last_contact": self.last_contact, "orphan_timeout": self.timeout, "fired_at": self.fired_at}


# --------------------------------------------------------------------------
# request normalization


def _norm_files(value):
    if not isinstance(value, list) or not value:
        raise ApiError(400, "files must be a non-empty list")
    out, seen = [], set()
    for f in value:
        if not isinstance(f, dict):
            raise ApiError(400, "files entries must be objects")
        path = safe_rel(f.get("path"), "files[].path")
        size = f.get("size")
        if size is not None and (not isinstance(size, int) or isinstance(size, bool) or size < 0):
            raise ApiError(400, f"files[].size must be a non-negative integer ({path})")
        sha = f.get("sha256") or None
        if sha is not None and not (isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha)):
            raise ApiError(400, f"files[].sha256 must be a hex SHA-256 ({path})")
        if path in seen:
            continue
        seen.add(path)
        out.append({"path": path, "size": size, "sha256": sha.lower() if sha else None})
    return out


def _str(req, key, default=""):
    v = req.get(key)
    if v is None:
        return default
    if not isinstance(v, str):
        raise ApiError(400, f"{key} must be a string")
    return v


def normalize_fetch(req):
    files = _norm_files(req.get("files"))
    repo = _str(req, "repo")
    if not repo:
        raise ApiError(400, "repo is required")
    meta = req.get("meta") or {}
    return {"task_id": _str(req, "task_id"), "model_id": safe_name(req.get("model_id"), "model_id"),
            "repo": repo, "revision": _str(req, "revision") or "main", "files": files,
            "hf_token": _str(req, "hf_token"), "drive_dir": safe_rel(req.get("drive_dir"), "drive_dir"),
            "meta": meta if isinstance(meta, dict) else {}}


def normalize_serve(req):
    model_id = safe_name(req.get("model_id"), "model_id")
    engine = _str(req, "engine") or "llama.cpp"
    if engine not in ("llama.cpp", "vllm"):
        raise ApiError(400, f"unknown engine {engine!r} (expected llama.cpp or vllm)")
    files = _norm_files(req.get("files"))
    paths = {f["path"] for f in files}
    model_file = safe_rel(req.get("model_file"), "model_file", allow_empty=True)
    mmproj_file = safe_rel(req.get("mmproj_file"), "mmproj_file", allow_empty=True)
    if engine == "llama.cpp":
        if not model_file:
            raise ApiError(400, "model_file is required for llama.cpp")
        for name, value in (("model_file", model_file), ("mmproj_file", mmproj_file)):
            if value and value not in paths:
                raise ApiError(400, f"{name} {value!r} is not listed in files")
    extra = req.get("extra_args") or []
    if not isinstance(extra, list) or not all(isinstance(a, str) for a in extra):
        raise ApiError(400, "extra_args must be a list of strings")
    context = req.get("context") or 0
    if not isinstance(context, int) or context < 0:
        raise ApiError(400, "context must be a non-negative integer")
    sizing = req.get("sizing") or {}
    llama = req.get("llama_cpp") or {}
    vcfg = req.get("vllm") or {}
    if not all(isinstance(x, dict) for x in (sizing, llama, vcfg)):
        raise ApiError(400, "sizing, llama_cpp and vllm must be objects")
    kv = _str(req, "kv_cache_type")
    if kv and not re.fullmatch(r"[A-Za-z0-9_]+", kv):
        raise ApiError(400, f"invalid kv_cache_type {kv!r}")
    return {"model_id": model_id, "served_name": _str(req, "served_name") or model_id, "engine": engine,
            "repo": _str(req, "repo"), "revision": _str(req, "revision") or "main", "files": files,
            "hf_token": _str(req, "hf_token"),
            "drive_dir": safe_rel(req.get("drive_dir"), "drive_dir", allow_empty=True),
            "save_to_drive": bool(req.get("save_to_drive")), "model_file": model_file,
            "mmproj_file": mmproj_file, "context": context, "sizing": sizing, "kv_cache_type": kv,
            "extra_args": extra, "llama_cpp": llama, "vllm": vcfg,
            "cache_dir": safe_rel(req.get("cache_dir"), "cache_dir", allow_empty=True)}


# --------------------------------------------------------------------------
# agent state


class Paths:
    def __init__(self, root):
        self.root = os.path.abspath(root)
        self.base = os.path.join(self.root, "collaborator")
        self.logs = os.path.join(self.base, "logs")
        self.models = os.path.join(self.base, "models")
        self.staging = os.path.join(self.base, "staging")
        self.engines = os.path.join(self.base, "engines")
        self.agent_json = os.path.join(self.base, "agent.json")
        self.drive = os.path.join(self.root, "drive", "MyDrive")

    def ensure(self):
        for d in (self.base, self.logs, self.models, self.staging, self.engines):
            os.makedirs(d, exist_ok=True)

    def log(self, name):
        return os.path.join(self.logs, name + ".log")

    def drive_mounted(self):
        return os.path.isdir(self.drive)

    def in_drive(self, rel):
        return os.path.join(self.drive, rel) if rel else self.drive


class Task:
    def __init__(self, tid, kind, model_id, req):
        self.id = tid
        self.kind = kind
        self.model_id = model_id
        self.req = req
        self.state = "queued"
        self.phase = ""
        self.message = "Queued"
        self.progress = None
        self.error = ""
        self.started_at = 0.0
        self.finished_at = 0.0
        self.cancel = threading.Event()
        self.local_dirs = ()

    def to_dict(self):
        return {"id": self.id, "kind": self.kind, "model_id": self.model_id, "state": self.state,
                "phase": self.phase, "message": self.message,
                "progress": self.progress.snapshot() if self.progress else None,
                "error": self.error, "started_at": self.started_at, "finished_at": self.finished_at}


def default_server():
    return {"state": "idle", "message": "", "progress": None, "model_id": "", "served_name": "",
            "engine": "", "port": None, "pid": None, "context": None, "source": "", "started_at": 0.0,
            "ready_at": 0.0, "error": "", "exit_code": None, "log_offset": 0}


_UNSET = object()


class Agent:
    def __init__(self, paths, gpu=None, downloader=None, orphan_timeout=DEFAULT_ORPHAN_TIMEOUT,
                 watchdog_interval=5.0):
        self.paths = paths
        self.lock = threading.RLock()
        self.started_at = time.time()
        self.port = None
        self.gpu = gpu or GPUProbe()
        self.dl = downloader or Downloader()
        self.hold = Hold()
        self.watchdog = Watchdog(orphan_timeout)
        self.watchdog_interval = watchdog_interval
        self.tasks = []
        self._seq = 0
        self._fetch_q = queue.Queue()
        self.server = default_server()
        self._progress = None
        self._gen = 0
        self._pipeline_cancel = threading.Event()
        self._proc = None
        self._children = set()
        self._closing = threading.Event()
        self._httpd = None
        self._threads_started = False

    # ---- lifecycle

    def start_background(self):
        if self._threads_started:
            return
        self._threads_started = True
        threading.Thread(target=self._fetch_worker, name="fetch-worker", daemon=True).start()
        threading.Thread(target=self._watchdog_loop, name="watchdog", daemon=True).start()

    def write_agent_json(self):
        atomic_write_json(self.paths.agent_json, {"version": VERSION, "pid": os.getpid(), "port": self.port,
                                                  "started_at": self.started_at, "root": self.paths.root})

    def shutdown(self):
        if self._closing.is_set():
            return
        log.info("shutting down")
        self._closing.set()
        self.stop()
        self.cancel_all_tasks()
        with self.lock:
            self.hold.release()
        info = read_json(self.paths.agent_json)
        if isinstance(info, dict) and info.get("pid") == os.getpid():
            remove_quietly(self.paths.agent_json)
        if self._httpd is not None:
            self._httpd.shutdown()

    def contact(self):
        with self.lock:
            self.watchdog.contact(time.time())

    def _watchdog_loop(self):
        while not self._closing.wait(self.watchdog_interval):
            self.check_watchdog()

    def check_watchdog(self, t=None):
        t = time.time() if t is None else t
        with self.lock:
            if not self.watchdog.due(t):
                return False
            self.watchdog.fired_at = t
            timeout = self.watchdog.timeout
        log.warning("watchdog: no daemon contact for %ss — stopping the server, canceling tasks and "
                    "releasing the keep-alive hold", timeout)
        self.stop()
        self.cancel_all_tasks()
        with self.lock:
            self.hold.release()
        return True

    # ---- status

    def system_info(self):
        gpu = self.gpu.info()
        total, avail = meminfo()
        try:
            du = shutil.disk_usage(existing_ancestor(self.paths.base))
            free, disk_total = du.free, du.total
        except OSError:
            free = disk_total = 0
        return {"gpu": gpu, "cpu_count": os.cpu_count() or 1, "mem_total_mib": total,
                "mem_available_mib": avail, "disk_free_bytes": free, "disk_total_bytes": disk_total}

    def status(self):
        system = self.system_info()
        with self.lock:
            srv = dict(self.server)
            progress = self._progress
            tasks = [t.to_dict() for t in self.tasks]
            hold = self.hold.to_dict()
            wd = self.watchdog.to_dict()
        offset = srv.pop("log_offset")
        srv["progress"] = progress.snapshot() if progress else None
        # Only lines written by the launched server process (port is set at launch).
        srv["log_tail"] = (tail_lines(self.paths.log("server"), LOG_TAIL_LINES, offset)
                           if srv["port"] is not None and srv["state"] != "idle" else [])
        return {"version": VERSION, "pid": os.getpid(), "started_at": self.started_at, "now": time.time(),
                "root": self.paths.root, "system": system,
                "drive": {"mounted": self.paths.drive_mounted(), "path": self.paths.drive},
                "tasks": tasks, "server": srv, "hold": hold, "watchdog": wd}

    def heartbeat(self, body):
        timeout = body.get("orphan_timeout")
        if timeout is not None:
            if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout < 0:
                raise ApiError(400, "orphan_timeout must be a non-negative number of seconds")
            with self.lock:
                self.watchdog.timeout = timeout
        return self.status()

    # ---- hold

    def hold_check(self, body):
        hid = body.get("id")
        if not isinstance(hid, str) or not hid:
            raise ApiError(400, "id is required")
        with self.lock:
            return {"continue": self.hold.check(hid, time.time())}

    def release_hold(self):
        with self.lock:
            self.hold.release()
        return self.status()

    def resume_hold(self):
        with self.lock:
            self.hold.resume()
        return self.status()

    # ---- tasks

    def _next_id(self, prefix):
        with self.lock:
            self._seq += 1
            return f"{prefix}-{self._seq}"

    def _add_task(self, task):
        with self.lock:
            self.tasks = [t for t in self.tasks if t.id != task.id]
            self.tasks.append(task)
            finished = [t for t in self.tasks if t.state in ("done", "failed", "canceled")]
            for t in finished[:max(0, len(finished) - MAX_FINISHED_TASKS)]:
                self.tasks.remove(t)

    def _task(self, task, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(task, k, v)

    def fetch(self, body):
        req = normalize_fetch(body)
        with self.lock:
            if req["task_id"]:
                for t in self.tasks:
                    if t.id == req["task_id"] and t.state in ("queued", "running"):
                        return {"task_id": t.id}
            tid = req["task_id"] or self._next_id("dl")
            task = Task(tid, "fetch", req["model_id"], req)
            task.local_dirs = (os.path.join(self.paths.staging, req["model_id"]),)
            self._add_task(task)
        self._fetch_q.put(task)
        return {"task_id": tid}

    def cancel(self, body):
        tid = body.get("task_id")
        with self.lock:
            task = next((t for t in self.tasks if t.id == tid), None)
            if task is None:
                raise ApiError(404, f"unknown task {tid!r}")
            task.cancel.set()
            if task.state == "queued":
                task.state, task.message, task.finished_at = "canceled", "Canceled", time.time()
        return self.status()

    def cancel_all_tasks(self):
        with self.lock:
            for t in self.tasks:
                if t.state in ("queued", "running"):
                    t.cancel.set()
                    if t.state == "queued":
                        t.state, t.message, t.finished_at = "canceled", "Canceled", time.time()

    def _fetch_worker(self):
        while not self._closing.is_set():
            try:
                task = self._fetch_q.get(timeout=1.0)
            except queue.Empty:
                continue
            if task.cancel.is_set():
                continue
            self._run_task(task, self._run_fetch)

    def _run_task(self, task, fn):
        self._task(task, state="running", started_at=time.time(), message="Starting")
        try:
            fn(task)
            self._task(task, state="done", message="Done", finished_at=time.time())
        except Canceled:
            self._task(task, state="canceled", message="Canceled", finished_at=time.time())
        except AgentError as e:
            log.error("task %s failed: %s", task.id, e)
            self._task(task, state="failed", error=str(e), message="Failed", finished_at=time.time())
        except Exception as e:  # noqa: BLE001 - every failure must end in a clear error
            log.error("task %s crashed:\n%s", task.id, traceback.format_exc())
            self._task(task, state="failed", error=f"internal error: {type(e).__name__}: {e}",
                       message="Failed", finished_at=time.time())

    def _probe_sizes(self, files, req, cancel):
        for f in files:
            if f["size"] is None:
                url = self.dl.hf_url(req["repo"], req["revision"], f["path"])
                size, _ = self.dl.probe(url, req["hf_token"], cancel, f["path"])
                if size is None:
                    raise AgentError(f"{f['path']}: could not determine the file size from Hugging Face")
                f["size"] = size

    def _run_fetch(self, task):
        req = task.req
        if not self.paths.drive_mounted():
            raise AgentError("Google Drive is not mounted on this runtime (expected "
                             f"{self.paths.drive}); mount Drive and retry")
        files = [dict(f) for f in req["files"]]
        ddir = self.paths.in_drive(req["drive_dir"])
        os.makedirs(ddir, exist_ok=True)
        self._task(task, phase="verify", message="Checking files in Google Drive")
        self._probe_sizes(files, req, task.cancel)
        pending = [f for f in files if not file_present(ddir, f)]
        remaining = sum(f["size"] for f in pending)
        staging = os.path.join(self.paths.staging, req["model_id"])
        if pending:
            direct = free_disk(self.paths.staging) < remaining + DISK_HEADROOM
            progress = Progress(remaining)
            self._task(task, progress=progress)
            n = len(pending)
            for i, f in enumerate(pending, 1):
                url = self.dl.hf_url(req["repo"], req["revision"], f["path"])
                if direct:
                    self._task(task, phase="download_direct",
                               message=f"Downloading {f['path']} into Google Drive ({i}/{n})")
                    self.dl.download(url, os.path.join(ddir, f["path"]), f["size"], req["hf_token"],
                                     progress, task.cancel, f["path"], workers=1)
                    continue
                local = os.path.join(staging, f["path"])
                self._task(task, phase="download", message=f"Downloading {f['path']} ({i}/{n})")
                if file_present(staging, f):
                    progress.add(f["size"])
                else:
                    self.dl.download(url, local, f["size"], req["hf_token"], progress, task.cancel, f["path"])
            if not direct:
                for f in pending:
                    if f["sha256"]:
                        self._task(task, phase="verify", message=f"Verifying {f['path']}")
                        got = sha256_file(os.path.join(staging, f["path"]), task.cancel)
                        if got != f["sha256"]:
                            remove_quietly(os.path.join(staging, f["path"]))
                            raise AgentError(f"{f['path']}: checksum mismatch (expected {f['sha256']}, "
                                             f"got {got}); the corrupt download was removed — retry")
                progress = Progress(remaining)
                self._task(task, progress=progress)
                for i, f in enumerate(pending, 1):
                    self._task(task, phase="copy_to_drive",
                               message=f"Copying {f['path']} to Google Drive ({i}/{n})")
                    copy_file(os.path.join(staging, f["path"]), os.path.join(ddir, f["path"]),
                              progress, task.cancel, f["path"])
        self._task(task, phase="verify", message="Verifying files in Google Drive", progress=None)
        for f in files:
            if not file_present(ddir, f):
                raise AgentError(f"{f['path']}: missing or wrong size in Google Drive after copying")
        atomic_write_json(os.path.join(ddir, MANIFEST_NAME),
                          build_manifest(req["model_id"], req["repo"], req["revision"], files, req["meta"]))
        shutil.rmtree(staging, ignore_errors=True)

    def _start_save_task(self, spec, local_dir):
        task = Task(self._next_id("save"), "save_to_drive", spec["model_id"], spec)
        task.local_dirs = (local_dir,)
        self._add_task(task)
        threading.Thread(target=self._run_task, args=(task, lambda t: self._run_save(t, local_dir)),
                         name="save-to-drive", daemon=True).start()

    def _run_save(self, task, local_dir):
        spec = task.req
        if not self.paths.drive_mounted():
            raise AgentError("Google Drive is no longer mounted; the model was not saved")
        ddir = self.paths.in_drive(spec["drive_dir"])
        os.makedirs(ddir, exist_ok=True)
        files = []
        for f in spec["files"]:
            try:
                size = os.path.getsize(os.path.join(local_dir, f["path"]))
            except OSError as e:
                raise AgentError(f"{f['path']}: local copy is gone, cannot save it to Google Drive ({e})") from None
            files.append(dict(f, size=size))
        pending = [f for f in files if not file_present(ddir, f)]
        progress = Progress(sum(f["size"] for f in pending))
        self._task(task, phase="copy_to_drive", progress=progress)
        for i, f in enumerate(pending, 1):
            self._task(task, message=f"Saving {f['path']} to Google Drive ({i}/{len(pending)})")
            copy_file(os.path.join(local_dir, f["path"]), os.path.join(ddir, f["path"]),
                      progress, task.cancel, f["path"])
        self._task(task, phase="verify", message="Writing manifest", progress=None)
        for f in files:
            if not file_present(ddir, f):
                raise AgentError(f"{f['path']}: missing or wrong size in Google Drive after copying")
        atomic_write_json(os.path.join(ddir, MANIFEST_NAME),
                          build_manifest(spec["model_id"], spec["repo"], spec["revision"], files, {}))

    # ---- drive / logs

    def drive_models(self, rel):
        rel = safe_rel(rel or "Collaborator/models", "dir")
        if not self.paths.drive_mounted():
            return {"mounted": False, "models": []}
        base = self.paths.in_drive(rel)
        try:
            entries = sorted((e for e in os.scandir(base) if e.is_dir()), key=lambda e: e.name)
        except FileNotFoundError:
            return {"mounted": True, "models": []}
        except OSError as e:
            raise ApiError(503, f"cannot list {base}: {e}") from None
        models = []
        for e in entries:
            manifest = read_json(os.path.join(e.path, MANIFEST_NAME))
            if not isinstance(manifest, dict):
                manifest = None
            complete = False
            if manifest and isinstance(manifest.get("files"), list):
                files = [f for f in manifest["files"] if isinstance(f, dict) and isinstance(f.get("path"), str)]
                complete = bool(files) and manifest_covers(manifest, e.path, files)
            if complete:
                size = sum(f["size"] for f in manifest["files"])
            else:
                size = 0
                for dirpath, _, names in os.walk(e.path):
                    for name in names:
                        try:
                            size += os.path.getsize(os.path.join(dirpath, name))
                        except OSError:
                            pass
            models.append({"dir": e.name, "complete": complete, "size": size, "manifest": manifest})
        return {"mounted": True, "models": models}

    def read_log(self, name, tail):
        if name not in ("server", "agent", "install"):
            raise ApiError(400, "name must be server, agent or install")
        return "\n".join(tail_lines(self.paths.log(name), tail)) + "\n"

    # ---- serve pipeline

    def serve(self, body):
        spec = normalize_serve(body)
        with self.lock:
            st = self.server["state"]
            unchanged = st in ACTIVE_STATES and st != "stopping" and self.server["model_id"] == spec["model_id"]
            if st in ACTIVE_STATES and not unchanged:
                if st == "stopping":
                    raise ApiError(409, f"the server for {self.server['model_id']} is stopping; retry shortly")
                raise ApiError(409, f"a server for {self.server['model_id']} is already {st}; stop it first")
        if unchanged:
            return self.status()
        with self.lock:
            if self.server["state"] in ACTIVE_STATES:
                raise ApiError(409, f"a server for {self.server['model_id']} is already "
                                    f"{self.server['state']}; stop it first")
            self._gen += 1
            gen = self._gen
            cancel = threading.Event()
            self._pipeline_cancel = cancel
            self._progress = None
            self.server = dict(default_server(), state="fetching", message="Preparing",
                               model_id=spec["model_id"], served_name=spec["served_name"],
                               engine=spec["engine"], started_at=time.time())
        threading.Thread(target=self._pipeline, args=(gen, spec, cancel), name="serve-pipeline",
                         daemon=True).start()
        return self.status()

    def _srv(self, gen, progress=_UNSET, **kw):
        with self.lock:
            if gen != self._gen:
                raise Canceled()
            self.server.update(kw)
            if progress is not _UNSET:
                self._progress = progress

    def _fail(self, gen, message):
        with self.lock:
            if gen != self._gen:
                return False
            self.server.update(state="failed", error=message, message="Failed")
            self._progress = None
            proc, self._proc = self._proc, None
        if proc is not None:
            terminate_group(proc, 5)
        return True

    def _pipeline(self, gen, spec, cancel):
        try:
            gpu = self.gpu.info()
            sizes = {f["path"]: f["size"] for f in spec["files"]}
            mmproj = (sizes.get(spec["mmproj_file"]) or 0) if spec["mmproj_file"] else 0
            ctx = size_context(spec["context"], spec["sizing"], gpu, meminfo()[1], mmproj)
            self._srv(gen, context=ctx)
            local_dir = os.path.join(self.paths.models, spec["model_id"])
            source = self._fetch_for_serve(gen, spec, cancel, local_dir)
            if spec["engine"] == "llama.cpp":
                engine_dir = self._install_llama(gen, spec, cancel, gpu)
                port = free_port()
                argv = llama_argv(os.path.join(engine_dir, "llama-server"),
                                  os.path.join(local_dir, spec["model_file"]),
                                  os.path.join(local_dir, spec["mmproj_file"]) if spec["mmproj_file"] else "",
                                  port, ctx, spec["served_name"], gpu is not None, spec["kv_cache_type"],
                                  os.cpu_count() or 1, spec["extra_args"])
                env = llama_env(engine_dir)
                health = ["/health"]
            else:
                if gpu is None:
                    raise AgentError("vLLM needs a GPU runtime; this runtime has no GPU")
                exe = self._install_vllm(gen, spec, cancel)
                port = free_port()
                argv = vllm_argv(exe, sys.executable, local_dir, spec["served_name"], port, ctx,
                                 spec["vllm"], gpu.get("compute_cap"), spec["extra_args"])
                env = dict(os.environ, MAX_JOBS="1")
                health = ["/health", "/v1/models"]
            self._launch(gen, cancel, argv, env, local_dir, port, health,
                         warmup_model=spec["served_name"] if gpu is not None else None)
            if (source == "hf" and spec["save_to_drive"] and spec["drive_dir"]
                    and self.paths.drive_mounted()):
                self._start_save_task(spec, local_dir)
        except Canceled:
            return
        except AgentError as e:
            if self._fail(gen, str(e)):
                log.error("serve %s failed: %s", spec["model_id"], e)
        except Exception as e:  # noqa: BLE001 - every failure must end in a clear error
            log.error("serve pipeline crashed:\n%s", traceback.format_exc())
            self._fail(gen, f"internal error: {type(e).__name__}: {e}")

    def _ensure_disk(self, keep_model, directory, need):
        free = free_disk(directory)
        if free >= need + DISK_HEADROOM:
            return
        with self.lock:
            busy = {d for t in self.tasks if t.state in ("queued", "running") for d in t.local_dirs}
        candidates = []
        for parent in (self.paths.models, self.paths.staging):
            try:
                for e in os.scandir(parent):
                    if e.is_dir() and e.path not in busy and not (
                            parent == self.paths.models and e.name == keep_model):
                        candidates.append((e.stat().st_mtime, e.path))
            except OSError:
                continue
        for _, path in sorted(candidates):
            log.info("freeing disk space: removing %s", path)
            shutil.rmtree(path, ignore_errors=True)
            free = free_disk(directory)
            if free >= need + DISK_HEADROOM:
                return
        raise AgentError(f"not enough disk space on the runtime: need {fmt_gib(need + DISK_HEADROOM)} GiB "
                         f"(model files + 2 GiB headroom), {fmt_gib(free)} GiB free")

    def _fetch_for_serve(self, gen, spec, cancel, local_dir):
        files = [dict(f) for f in spec["files"]]
        missing = [f for f in files if not file_present(local_dir, f)]
        if not missing:
            self._srv(gen, source="local", message="Model files already on the runtime")
            return "local"
        source = "hf"
        if spec["drive_dir"] and self.paths.drive_mounted():
            ddir = self.paths.in_drive(spec["drive_dir"])
            self._srv(gen, message="Checking Google Drive")
            manifest = read_json(os.path.join(ddir, MANIFEST_NAME))
            if manifest_covers(manifest, ddir, files):
                source = "drive"
                sizes = {f["path"]: f["size"] for f in manifest["files"]}
                for f in missing:
                    f["size"] = sizes[f["path"]]
        if source == "hf":
            if not spec["repo"]:
                raise AgentError("the model files are not on the runtime or in Google Drive, "
                                 "and no Hugging Face repo was given")
            self._srv(gen, message="Checking files on Hugging Face")
            self._probe_sizes(missing, spec, cancel)
        need = sum(f["size"] for f in missing)
        self._ensure_disk(spec["model_id"], self.paths.models, need)
        progress = Progress(need)
        self._srv(gen, source=source, progress=progress)
        n = len(missing)
        for i, f in enumerate(missing, 1):
            dest = os.path.join(local_dir, f["path"])
            if source == "drive":
                self._srv(gen, message=f"Copying from Google Drive ({i}/{n} files)")
                copy_file(os.path.join(self.paths.in_drive(spec["drive_dir"]), f["path"]), dest,
                          progress, cancel, f["path"])
            else:
                self._srv(gen, message=f"Downloading from Hugging Face ({i}/{n} files)")
                self.dl.download(self.dl.hf_url(spec["repo"], spec["revision"], f["path"]), dest, f["size"],
                                 spec["hf_token"], progress, cancel, f["path"])
        return source

    # ---- subprocess helpers

    def _run_logged(self, gen, cancel, argv, env=None, cwd=None, timeout=None, on_line=None, log_name="install"):
        """Runs argv with output appended to logs/<log_name>.log; returns (exit code, last lines)."""
        log_path = self.paths.log(log_name)
        with open(log_path, "ab") as lf:
            lf.write(f"\n=== {utc_now_iso()} $ {shlex.join(argv)}\n".encode())
        try:
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, cwd=cwd, env=env, start_new_session=True)
        except OSError as e:
            raise AgentError(f"cannot run {argv[0]}: {e}") from None
        with self.lock:
            stale = gen is not None and gen != self._gen
            if not stale:
                self._children.add(proc)
        timed_out = threading.Event()
        finished = threading.Event()

        def watch():
            deadline = None if timeout is None else time.monotonic() + timeout
            while not finished.is_set():
                if cancel.is_set() or stale:
                    terminate_group(proc, 5)
                    return
                if deadline is not None and time.monotonic() > deadline:
                    timed_out.set()
                    terminate_group(proc, 5)
                    return
                finished.wait(0.5)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        tail = collections.deque(maxlen=40)
        try:
            with open(log_path, "ab") as lf:
                for raw in proc.stdout:
                    lf.write(raw)
                    lf.flush()
                    for line in raw.decode("utf-8", "replace").split("\r"):
                        line = line.rstrip()
                        if line:
                            tail.append(line)
                            if on_line:
                                on_line(line)
            code = proc.wait()
        except BaseException:
            terminate_group(proc, 5)
            raise
        finally:
            finished.set()
            proc.stdout.close()
            with self.lock:
                self._children.discard(proc)
        if cancel.is_set() or stale:
            raise Canceled()
        if timed_out.is_set():
            raise AgentError(f"{os.path.basename(argv[0])} timed out after {timeout:.0f}s")
        return code, list(tail)

    # ---- llama.cpp

    def _download_to(self, url, dest, progress, cancel):
        if not url.startswith(("https://", "http://")):
            raise AgentError(f"invalid download URL {url!r}")
        self.dl.download(url, dest, None, "", progress, cancel, os.path.basename(dest))

    def _install_llama(self, gen, spec, cancel, gpu):
        cfg = spec["llama_cpp"]
        tag = cfg.get("tag") or ""
        if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
            raise AgentError("no valid llama.cpp release tag was provided")
        builds = cfg.get("builds") or {}
        build = select_llama_build(builds, gpu)
        self._srv(gen, state="installing", message=f"Installing llama.cpp {tag}", progress=None)
        if gpu is None:
            if build is None:
                raise AgentError("no CPU build of llama.cpp was provided for this CPU-only runtime")
            d = self._install_prebuilt(gen, cancel, tag, build, builds[build])
            self._verify_llama(gen, cancel, d, False)
            return d
        failures = []
        if build:
            try:
                d = self._install_prebuilt(gen, cancel, tag, build, builds[build])
                self._verify_llama(gen, cancel, d, True)
                return d
            except AgentError as e:
                log.warning("prebuilt llama.cpp %s/%s unusable: %s", tag, build, e)
                failures.append(f"prebuilt {build}: {e}")
        else:
            failures.append(f"no prebuilt llama.cpp build supports this driver's CUDA {gpu.get('cuda') or '?'}")
        return self._source_build(gen, spec, cancel, gpu, tag, failures)

    def _install_prebuilt(self, gen, cancel, tag, name, build):
        d = os.path.join(self.paths.engines, f"llama.cpp-{tag}-{name}")
        if os.path.exists(os.path.join(d, INSTALL_MARKER)) and os.path.exists(os.path.join(d, "llama-server")):
            return d
        urls = [build.get("url")] + ([build["cudart_url"]] if build.get("cudart_url") else [])
        if not urls[0]:
            raise AgentError(f"llama.cpp build {name} has no download URL")
        tmp = f"{d}.tmp{gen}"
        shutil.rmtree(tmp, ignore_errors=True)
        dl_dir = os.path.join(self.paths.engines, f".downloads{gen}")
        archives = []
        for url in urls:
            dest = os.path.join(dl_dir, os.path.basename(urllib.parse.urlsplit(url).path) or "llama.tar.gz")
            progress = Progress(0)
            self._srv(gen, message=f"Downloading {os.path.basename(dest)}", progress=progress)
            self._download_to(url, dest, progress, cancel)
            archives.append(dest)
        self._srv(gen, message=f"Extracting llama.cpp {tag} ({name})", progress=None)
        try:
            for a in archives:
                extract_flat(a, tmp)
        except (tarfile.TarError, OSError) as e:
            shutil.rmtree(tmp, ignore_errors=True)
            raise AgentError(f"could not extract the llama.cpp {name} archive: {e}") from None
        finally:
            shutil.rmtree(dl_dir, ignore_errors=True)
        if not os.path.isfile(os.path.join(tmp, "llama-server")):
            shutil.rmtree(tmp, ignore_errors=True)
            raise AgentError(f"the llama.cpp {name} archive does not contain llama-server")
        open(os.path.join(tmp, INSTALL_MARKER), "w").close()
        shutil.rmtree(d, ignore_errors=True)
        os.replace(tmp, d)
        return d

    def _verify_llama(self, gen, cancel, d, gpu):
        self._srv(gen, message="Checking llama.cpp", progress=None)
        server = os.path.join(d, "llama-server")
        env = llama_env(d)
        code, tail = self._run_logged(gen, cancel, [server, "--version"], env=env, cwd=d, timeout=120)
        if code != 0:
            raise AgentError(f"llama-server --version failed ({describe_exit(code)}): " + " | ".join(tail[-5:]))
        if gpu:
            code, tail = self._run_logged(gen, cancel, [server, "--list-devices"], env=env, cwd=d, timeout=180)
            if code != 0 or not any(re.match(r"\s*CUDA\d+\s*:", ln) for ln in tail):
                raise AgentError("llama-server does not see a CUDA device (--list-devices: "
                                 + " | ".join(tail[-5:]) + ")")

    def _source_build(self, gen, spec, cancel, gpu, tag, failures):
        cc = re.sub(r"[^0-9]", "", gpu.get("compute_cap") or "")
        if not cc:
            raise AgentError("cannot build llama.cpp: unknown GPU compute capability; " + "; ".join(failures))
        d = os.path.join(self.paths.engines, f"llama.cpp-{tag}-src-sm{cc}")
        if os.path.exists(os.path.join(d, INSTALL_MARKER)):
            try:
                self._verify_llama(gen, cancel, d, True)
                return d
            except AgentError as e:
                log.warning("cached source build unusable: %s", e)
                shutil.rmtree(d, ignore_errors=True)
        tmp = f"{d}.tmp{gen}"
        cache = ""
        if spec["cache_dir"] and self.paths.drive_mounted():
            cache = os.path.join(self.paths.in_drive(spec["cache_dir"]), "llama.cpp", f"{tag}-sm{cc}")
            if os.path.isfile(os.path.join(cache, "llama-server")):
                self._srv(gen, message=f"Copying llama.cpp {tag} for sm_{cc} from Google Drive")
                try:
                    shutil.rmtree(tmp, ignore_errors=True)
                    shutil.copytree(cache, tmp, symlinks=True)
                    os.chmod(os.path.join(tmp, "llama-server"), 0o755)
                    self._verify_llama(gen, cancel, tmp, True)
                    open(os.path.join(tmp, INSTALL_MARKER), "w").close()
                    shutil.rmtree(d, ignore_errors=True)
                    os.replace(tmp, d)
                    return d
                except (OSError, AgentError) as e:
                    log.warning("cached llama.cpp build in Drive unusable: %s", e)
                    failures.append(f"Drive cache: {e}")
        source_url = spec["llama_cpp"].get("source_url") or ""
        if not source_url:
            raise AgentError("no usable llama.cpp build and no source URL to build from: " + "; ".join(failures))
        try:
            self._build_from_source(gen, cancel, tag, cc, source_url, tmp)
        except AgentError as e:
            shutil.rmtree(tmp, ignore_errors=True)
            raise AgentError(f"building llama.cpp from source failed: {e} (before that: {'; '.join(failures)})") \
                from None
        open(os.path.join(tmp, INSTALL_MARKER), "w").close()
        shutil.rmtree(d, ignore_errors=True)
        os.replace(tmp, d)
        if cache:
            self._srv(gen, message="Saving the llama.cpp build to Google Drive", progress=None)
            partial = cache + ".partial"
            try:
                shutil.rmtree(partial, ignore_errors=True)
                shutil.copytree(d, partial, symlinks=True, ignore=shutil.ignore_patterns(INSTALL_MARKER))
                shutil.rmtree(cache, ignore_errors=True)
                os.replace(partial, cache)
            except OSError as e:
                log.warning("could not cache the llama.cpp build in Drive: %s", e)
        return d

    def _build_from_source(self, gen, cancel, tag, cc, source_url, out_dir):
        src = os.path.join(self.paths.engines, f"build-{tag}-sm{cc}-{gen}")
        archive = os.path.join(self.paths.engines, f".downloads{gen}", f"llama.cpp-{tag}-src.tar.gz")
        progress = Progress(0)
        self._srv(gen, message=f"Downloading llama.cpp {tag} source", progress=progress)
        self._download_to(source_url, archive, progress, cancel)
        shutil.rmtree(src, ignore_errors=True)
        try:
            extract_flat(archive, src)
        except (tarfile.TarError, OSError) as e:
            raise AgentError(f"could not extract the source archive: {e}") from None
        finally:
            shutil.rmtree(os.path.dirname(archive), ignore_errors=True)
        try:
            self._compile_llama(gen, cancel, cc, src, out_dir)
        except OSError as e:
            raise AgentError(f"could not collect the build output: {e}") from None
        finally:
            shutil.rmtree(src, ignore_errors=True)

    def _compile_llama(self, gen, cancel, cc, src, out_dir):
        env = dict(os.environ)
        if os.path.isdir("/usr/local/cuda/bin"):
            env["PATH"] = "/usr/local/cuda/bin:" + env.get("PATH", "")
            if os.path.exists("/usr/local/cuda/bin/nvcc"):
                env.setdefault("CUDACXX", "/usr/local/cuda/bin/nvcc")
        if not shutil.which("cmake", path=env.get("PATH")):
            self._srv(gen, message="Installing cmake", progress=None)
            code, tail = self._run_logged(gen, cancel, [sys.executable, "-m", "pip", "install", "cmake"],
                                          env=env, timeout=900)
            if code != 0:
                raise AgentError("cmake is missing and installing it failed: " + " | ".join(tail[-5:]))
        cmake = shutil.which("cmake", path=env.get("PATH")) or "cmake"
        self._srv(gen, message=f"Configuring llama.cpp build for sm_{cc}", progress=None)
        code, tail = self._run_logged(gen, cancel, [
            cmake, "-B", "build", "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cc}", "-DLLAMA_CURL=OFF",
            "-DCMAKE_BUILD_TYPE=Release"], env=env, cwd=src, timeout=1800)
        if code != 0:
            raise AgentError("cmake configure failed: " + " | ".join(tail[-8:]))
        progress = Progress(100)
        self._srv(gen, message=f"Building llama.cpp for sm_{cc}", progress=progress)
        pct = re.compile(r"\[\s*(\d+)%\]")

        def on_line(line):
            m = pct.search(line)
            if m:
                progress.set(int(m.group(1)))

        code, tail = self._run_logged(gen, cancel, [cmake, "--build", "build", f"-j{os.cpu_count() or 1}",
                                                    "--target", "llama-server"],
                                      env=env, cwd=src, on_line=on_line)
        if code != 0:
            raise AgentError("compilation failed: " + " | ".join(tail[-8:]))
        build = os.path.join(src, "build")
        os.makedirs(out_dir, exist_ok=True)
        bin_dir = os.path.join(build, "bin")
        if not os.path.isfile(os.path.join(bin_dir, "llama-server")):
            raise AgentError("the build finished but build/bin/llama-server is missing")
        for name in os.listdir(bin_dir):
            p = os.path.join(bin_dir, name)
            if os.path.isfile(p) or os.path.islink(p):
                shutil.copy2(p, os.path.join(out_dir, name), follow_symlinks=False)
        for dirpath, _, names in os.walk(build):
            for name in names:
                if ".so" in name and not os.path.exists(os.path.join(out_dir, name)):
                    shutil.copy2(os.path.join(dirpath, name), os.path.join(out_dir, name), follow_symlinks=False)
        self._verify_llama(gen, cancel, out_dir, True)

    # ---- vLLM

    def _install_vllm(self, gen, spec, cancel):
        pkg = (spec["vllm"].get("package") or "vllm").strip()
        self._srv(gen, state="installing", message="Checking vLLM", progress=None)
        installed = False
        if pkg == "vllm":
            code, _ = self._run_logged(gen, cancel, [sys.executable, "-c", "import vllm"], timeout=600)
            installed = code == 0
        if not installed:
            uv = shutil.which("uv")
            argv = [uv, "pip", "install", "--system", pkg] if uv else [sys.executable, "-m", "pip", "install", pkg]
            self._srv(gen, message=f"Installing {pkg}")

            def on_line(line):
                self._srv(gen, message=f"Installing {pkg}: {line[:160]}")

            code, tail = self._run_logged(gen, cancel, argv, on_line=on_line, timeout=3600)
            if code != 0:
                raise AgentError(f"installing {pkg} failed ({describe_exit(code)}): " + " | ".join(tail[-8:]))
        exe = shutil.which("vllm")
        if exe:
            self._srv(gen, message="Downloading vLLM kernels")
            try:
                code, _ = self._run_logged(gen, cancel, [exe, "download-kernels"],
                                           env=dict(os.environ, MAX_JOBS="1"), timeout=1200)
                if code != 0:
                    log.info("vllm download-kernels exited with %s (ignored)", code)
            except AgentError as e:
                log.info("vllm download-kernels failed (ignored): %s", e)
        return exe

    # ---- launch / monitor

    def _launch(self, gen, cancel, argv, env, cwd, port, health, warmup_model=None):
        log_path = self.paths.log("server")
        with open(log_path, "ab") as lf:
            lf.seek(0, os.SEEK_END)
            lf.write(f"\n=== {utc_now_iso()} collaborator: starting {shlex.join(argv)}\n".encode())
            lf.flush()
            offset = lf.tell()
            try:
                proc = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        cwd=cwd, env=env, start_new_session=True)
            except OSError as e:
                raise AgentError(f"cannot start {os.path.basename(argv[0])}: {e}") from None
        with self.lock:
            stale = gen != self._gen
            if not stale:
                self._proc = proc
                self._progress = None
                self.server.update(state="loading", message="Starting server", pid=proc.pid, port=port,
                                   log_offset=offset)
        if stale:
            terminate_group(proc, 5)
            raise Canceled()
        log.info("started server pid %d on port %d: %s", proc.pid, port, shlex.join(argv))
        monitor = threading.Thread(target=self._monitor, args=(gen, proc, offset), name="server-monitor",
                                   daemon=True)
        monitor.start()
        while True:
            if proc.poll() is not None:
                monitor.join()
                raise Canceled()  # the monitor recorded the failure
            if all(local_http_ok(port, p) for p in health):
                if warmup_model:
                    self._srv(gen, message="Warming up (compiling GPU kernels; the first request on a new runtime is slow)")
                    try:
                        warmup_server(port, warmup_model, WARMUP_TIMEOUT)
                    except Exception as e:  # noqa: BLE001 - warmup is best-effort
                        if proc.poll() is not None:
                            monitor.join()
                            raise Canceled() from None
                        if cancel.is_set():
                            raise Canceled() from None
                        log.warning("warmup request failed (continuing): %s", e)
                with self.lock:
                    if gen != self._gen:
                        raise Canceled()
                    if proc.poll() is None:
                        self.server.update(state="ready", message="Ready", ready_at=time.time())
                        log.info("server ready on port %d", port)
                        return
                continue
            last = tail_lines(log_path, 1, offset)
            self._srv(gen, message=(last[0][:200] if last else "Loading model"))
            if cancel.wait(HEALTH_INTERVAL):
                raise Canceled()

    def _monitor(self, gen, proc, offset):
        code = proc.wait()
        tail = tail_lines(self.paths.log("server"), ERROR_TAIL_LINES, offset)
        with self.lock:
            if gen != self._gen or self._proc is not proc:
                return
            self._proc = None
            st = self.server["state"]
            detail = ("\n" + "\n".join(tail)) if tail else ""
            if st == "ready":
                self.server.update(state="exited", exit_code=code, pid=None, message="Server exited",
                                   error=f"server exited unexpectedly ({describe_exit(code)}){detail}")
            else:
                self.server.update(state="failed", exit_code=code, pid=None, message="Failed",
                                   error=f"server exited while loading the model ({describe_exit(code)}){detail}")
        log.warning("server pid %d exited (%s)", proc.pid, describe_exit(code))

    def stop(self):
        with self.lock:
            self._gen += 1
            gen = self._gen
            self._pipeline_cancel.set()
            proc, self._proc = self._proc, None
            children = list(self._children)
            if self.server["state"] != "idle":
                self.server.update(state="stopping", message="Stopping server")
            self._progress = None
        for c in children:
            terminate_group(c, 5)
        if proc is not None:
            log.info("stopping server pid %d", proc.pid)
            terminate_group(proc, STOP_GRACE_SECONDS)
        with self.lock:
            if self._gen == gen:
                self.server = default_server()
        return self.status()


def llama_env(engine_dir):
    env = dict(os.environ)
    old = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = engine_dir + (":" + old if old else "")
    return env


# --------------------------------------------------------------------------
# HTTP


def _q(query, key, default=None):
    vals = query.get(key)
    return vals[-1] if vals else default


ROUTES = {
    ("GET", "/v1/status"): lambda a, b, q: a.status(),
    ("POST", "/v1/heartbeat"): lambda a, b, q: a.heartbeat(b),
    ("POST", "/v1/fetch"): lambda a, b, q: a.fetch(b),
    ("POST", "/v1/serve"): lambda a, b, q: a.serve(b),
    ("POST", "/v1/stop"): lambda a, b, q: a.stop(),
    ("POST", "/v1/cancel"): lambda a, b, q: a.cancel(b),
    ("POST", "/v1/hold"): lambda a, b, q: a.hold_check(b),
    ("POST", "/v1/release-hold"): lambda a, b, q: a.release_hold(),
    ("POST", "/v1/resume-hold"): lambda a, b, q: a.resume_hold(),
    ("GET", "/v1/drive/models"): lambda a, b, q: a.drive_models(_q(q, "dir")),
}


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "collaborator-agent/" + VERSION
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):  # noqa: A002 - quiet access logs
        pass

    def do_GET(self):  # noqa: N802
        self._dispatch("GET")

    def do_POST(self):  # noqa: N802
        self._dispatch("POST")

    def _send(self, status, payload, content_type="application/json"):
        if content_type == "application/json":
            data = json.dumps(payload).encode()
        else:
            data = payload.encode("utf-8", "replace")
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw.strip():
            return {}
        try:
            body = json.loads(raw)
        except ValueError as e:
            raise ApiError(400, f"invalid JSON body: {e}") from None
        if not isinstance(body, dict):
            raise ApiError(400, "the JSON body must be an object")
        return body

    def _dispatch(self, method):
        agent = self.server.agent
        url = urllib.parse.urlsplit(self.path)
        path = url.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(url.query)
        try:
            body = self._body() if method == "POST" else {}
            if path != "/v1/hold":
                agent.contact()
            if method == "GET" and path == "/v1/logs":
                try:
                    tail = int(_q(query, "tail", "200"))
                except ValueError:
                    raise ApiError(400, "tail must be an integer") from None
                text = agent.read_log(_q(query, "name", "server"), max(1, min(tail, 20000)))
                self._send(200, text, "text/plain")
                return
            if method == "POST" and path == "/v1/shutdown":
                self._send(200, {"ok": True})
                self.close_connection = True
                threading.Thread(target=agent.shutdown, name="shutdown", daemon=True).start()
                return
            route = ROUTES.get((method, path))
            if route is None:
                known = {p for _, p in ROUTES} | {"/v1/logs", "/v1/shutdown"}
                raise ApiError(405 if path in known else 404, f"no such endpoint: {method} {path}")
            self._send(200, route(agent, body, query))
        except ApiError as e:
            self._send(e.status, {"error": str(e)})
        except AgentError as e:
            self._send(500, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            log.error("%s %s crashed:\n%s", method, path, traceback.format_exc())
            self._send(500, {"error": f"internal error: {type(e).__name__}: {e}"})


class AgentHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, agent):
        self.agent = agent
        super().__init__(address, Handler)
        agent._httpd = self
        agent.port = self.server_address[1]


# --------------------------------------------------------------------------
# main


def setup_logging(paths):
    handler = logging.FileHandler(paths.log("agent"), encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def running_agent(paths):
    """Returns the agent.json of another live, answering agent, else None."""
    info = read_json(paths.agent_json)
    if not isinstance(info, dict):
        return None
    pid, port = info.get("pid"), info.get("port")
    if pid == os.getpid() or not pid_alive(pid) or not isinstance(port, int):
        return None
    return info if local_http_ok(port, "/v1/status", timeout=5) else None


def main(argv=None):
    p = argparse.ArgumentParser(description="Collaborator runtime agent")
    p.add_argument("--root", default=os.environ.get("COLLAB_ROOT") or "/content")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--version", action="store_true")
    args = p.parse_args(argv)
    if args.version:
        print(VERSION)
        return 0
    paths = Paths(args.root)
    paths.ensure()
    setup_logging(paths)
    other = running_agent(paths)
    if other:
        log.info("agent already running (pid %s, port %s); exiting", other["pid"], other["port"])
        return 0
    agent = Agent(paths)
    try:
        httpd = AgentHTTPServer(("127.0.0.1", args.port), agent)
    except OSError as e:
        log.error("cannot bind 127.0.0.1:%d: %s", args.port, e)
        print(f"collaborator agent: cannot bind 127.0.0.1:{args.port}: {e}", file=sys.stderr)
        return 1
    agent.write_agent_json()
    agent.start_background()
    log.info("agent v%s listening on 127.0.0.1:%d (pid %d, root %s)", VERSION, agent.port, os.getpid(),
             paths.root)

    def on_signal(signum, _frame):
        log.info("received %s", signal.Signals(signum).name)
        threading.Thread(target=agent.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    try:
        httpd.serve_forever(poll_interval=0.5)
    finally:
        httpd.server_close()
    log.info("agent exited")
    return 0


if __name__ == "__main__":
    sys.exit(main())
