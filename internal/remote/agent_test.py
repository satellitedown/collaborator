"""Tests for agent.py (stdlib unittest).

Run: python3 -m unittest internal/remote/agent_test.py
The real end-to-end test (Hugging Face + llama.cpp CPU build) runs only with COLLAB_E2E=1.
"""

import hashlib
import http.server
import io
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import agent  # noqa: E402

# Keep expected warnings from failing-path tests out of the test output.
agent.log.addHandler(__import__("logging").NullHandler())
agent.log.propagate = False

FAKE_SERVER = os.path.join(HERE, "testdata", "fake_llama_server.py")


# --------------------------------------------------------------------------
# helpers


class FakeHub(http.server.ThreadingHTTPServer):
    """Range-capable HTTP file server with failure injection (stands in for HF and GitHub)."""

    daemon_threads = True

    def __init__(self):
        self.files = {}  # url path -> bytes
        self.redirects = {}  # url path -> absolute URL
        self.require_token = {}  # url path -> token
        self.fail = {}  # url path -> list of "500" | "truncate" | "ignore-range"
        self.requests = []  # (path, authorization, range)
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), _HubHandler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def hf_path(self, repo, path, rev="main"):
        return f"/{repo}/resolve/{rev}/{path}"

    def add_hf(self, repo, path, data, rev="main"):
        self.files[self.hf_path(repo, path, rev)] = data

    def paths_requested(self):
        with self.lock:
            return [r[0] for r in self.requests]

    def close(self):
        self.shutdown()
        self.server_close()


class _HubHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        hub = self.server
        path = self.path
        auth = self.headers.get("Authorization")
        rng = self.headers.get("Range")
        with hub.lock:
            hub.requests.append((path, auth, rng))
            plan = hub.fail.get(path)
            action = plan.pop(0) if plan else None
        if path in hub.redirects:
            self.send_response(302)
            self.send_header("Location", hub.redirects[path])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        need = hub.require_token.get(path)
        if need is not None and auth != f"Bearer {need}":
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path not in hub.files:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if action == "500":
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        data = hub.files[path]
        start, end, status = 0, len(data) - 1, 200
        if rng and action != "ignore-range":
            spec = rng.split("=", 1)[1]
            a, _, b = spec.partition("-")
            start = int(a)
            end = min(int(b), len(data) - 1) if b else len(data) - 1
            status = 206
        body = data[start:end + 1]
        self.send_response(status)
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if action == "truncate":
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


def make_llama_tarball(dest, top="llama-test"):
    """A release-like tarball: top dir with a fake llama-server and a .so symlink pair."""
    with open(FAKE_SERVER) as f:
        script = f"#!{sys.executable}\n" + f.read()
    with tarfile.open(dest, "w:gz") as tf:
        def add(name, data, mode=0o755):
            ti = tarfile.TarInfo(f"{top}/{name}")
            ti.size, ti.mode = len(data), mode
            tf.addfile(ti, io.BytesIO(data))

        d = tarfile.TarInfo(top)
        d.type, d.mode = tarfile.DIRTYPE, 0o755
        tf.addfile(d)
        add("llama-server", script.encode())
        add("libggml.so.1.0", b"\x7fELF fake", 0o644)
        link = tarfile.TarInfo(f"{top}/libggml.so")
        link.type, link.linkname = tarfile.SYMTYPE, "libggml.so.1.0"
        tf.addfile(link)


def http_json(port, method, path, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read() or b"null")


def stop_process(proc):
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def wait_for(pred, timeout=20.0, interval=0.05, what="condition"):
    deadline = time.time() + timeout
    while time.time() < deadline:
        v = pred()
        if v:
            return v
        time.sleep(interval)
    raise AssertionError(f"timed out waiting for {what}")


class TmpCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="collab-agent-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)


def make_agent(root, hub=None, **dl_kwargs):
    paths = agent.Paths(root)
    paths.ensure()
    dl = agent.Downloader(endpoint=hub.base if hub else "http://127.0.0.1:9", backoff=0.01, **dl_kwargs)
    return agent.Agent(paths, gpu=agent.GPUProbe(force_cpu=True), downloader=dl, watchdog_interval=3600)


# --------------------------------------------------------------------------
# pure logic


class HoldTest(unittest.TestCase):
    def test_rules(self):
        h = agent.Hold(stale=120)
        self.assertTrue(h.check("a", 1000))  # no active hold: adopt
        self.assertTrue(h.check("a", 1030))  # same id
        self.assertFalse(h.check("b", 1100))  # other id seen 70 s ago
        self.assertTrue(h.check("b", 1150))  # 'a' stale (120 s): adopt b
        self.assertEqual(h.active_id, "b")
        self.assertFalse(h.check("a", 1160))
        h.release()
        self.assertFalse(h.check("b", 1170))  # released: everyone stops
        h.resume()
        # A fresh cell after resume is adopted immediately, not after 120 s.
        self.assertTrue(h.check("c", 1175))
        self.assertFalse(h.check("b", 1180))


class WatchdogTest(unittest.TestCase):
    def test_due_once_per_orphan_period(self):
        w = agent.Watchdog(timeout=100, now=0)
        self.assertFalse(w.due(99))
        self.assertTrue(w.due(100))
        w.fired_at = 100
        self.assertFalse(w.due(500))  # already fired, no contact since
        w.contact(510)
        self.assertFalse(w.due(600))
        self.assertTrue(w.due(610))

    def test_disabled(self):
        w = agent.Watchdog(timeout=0, now=0)
        self.assertFalse(w.due(10 ** 9))


class ContextSizingTest(unittest.TestCase):
    L4 = {"memory_total_mib": 23034}

    def test_explicit_context_wins(self):
        self.assertEqual(agent.size_context(4096, {"kv_bytes_per_token": 1}, self.L4, 0), 4096)

    def test_gpu_budget(self):
        sizing = {"weights_bytes": 5_000_000_000, "kv_bytes_per_token": 73728,
                  "max_context": 1_000_000, "min_context": 4096}
        ctx = agent.size_context(0, sizing, self.L4, 0)
        budget = 23034 * agent.MiB * 0.92 - 5_000_000_000 - 1.5 * agent.GiB
        self.assertEqual(ctx, int(budget // 73728 // 1024) * 1024)
        self.assertEqual(ctx % 1024, 0)
        sizing["max_context"] = 40960
        self.assertEqual(agent.size_context(0, sizing, self.L4, 0), 40960)

    def test_mmproj_reduces_budget(self):
        sizing = {"weights_bytes": 5_000_000_000, "kv_bytes_per_token": 73728,
                  "max_context": 10 ** 6, "min_context": 4096}
        self.assertLess(agent.size_context(0, sizing, self.L4, 0, mmproj_bytes=2 * agent.GiB),
                        agent.size_context(0, sizing, self.L4, 0))

    def test_does_not_fit(self):
        sizing = {"weights_bytes": 22 * agent.GiB, "kv_bytes_per_token": 73728,
                  "max_context": 40960, "min_context": 4096}
        with self.assertRaises(agent.AgentError) as cm:
            agent.size_context(0, sizing, self.L4, 0)
        msg = str(cm.exception)
        self.assertIn("does not fit on this GPU", msg)
        self.assertIn("has 22.5 GiB", msg)

    def test_cpu_cap_and_ram(self):
        sizing = {"weights_bytes": 100 * agent.MiB, "kv_bytes_per_token": 1024,
                  "max_context": 131072, "min_context": 2048}
        self.assertEqual(agent.size_context(0, sizing, None, 64000), 16384)
        with self.assertRaises(agent.AgentError) as cm:
            agent.size_context(0, dict(sizing, weights_bytes=60 * agent.GiB), None, 64000)
        self.assertIn("memory", str(cm.exception))

    def test_unknown_kv(self):
        self.assertEqual(agent.size_context(0, {"max_context": 4096}, self.L4, 0), 4096)
        self.assertEqual(agent.size_context(0, {"max_context": 131072}, self.L4, 0), 8192)
        self.assertEqual(agent.size_context(0, {}, None, 1000), 8192)


NVSMI_QUERY_L4 = "NVIDIA L4, 23034, 1, 0, 580.82.07, 8.9\n"
NVSMI_QUERY_2X = "Tesla T4, 15360, 100, 37, 550.54.15, 7.5\nTesla T4, 15360, 5, 0, 550.54.15, 7.5\n"
NVSMI_HEADER = """Mon Dec  1 12:00:00 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.82.07              Driver Version: 580.82.07      CUDA Version: 13.0     |
|-----------------------------------------+------------------------+----------------------+
"""
BUILDS = {
    "cuda-12.8": {"cuda": "12.8", "url": "u128", "cudart_url": "c128"},
    "cuda-13.5": {"cuda": "13.5", "url": "u135", "cudart_url": "c135"},
    "cpu": {"url": "ucpu"},
}


class GPUTest(unittest.TestCase):
    def test_parse_query(self):
        rows = agent.parse_gpu_query(NVSMI_QUERY_2X + "garbage line\n")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], {"name": "Tesla T4", "memory_total_mib": 15360, "memory_used_mib": 100,
                                   "utilization_pct": 37.0, "driver": "550.54.15", "compute_cap": "7.5"})
        na = agent.parse_gpu_query("NVIDIA H100 80GB HBM3, 81559, [N/A], [N/A], 580.1, 9.0")
        self.assertEqual(na[0]["memory_used_mib"], 0)
        self.assertEqual(na[0]["name"], "NVIDIA H100 80GB HBM3")

    def test_parse_cuda_version(self):
        self.assertEqual(agent.parse_cuda_version(NVSMI_HEADER), "13.0")
        new_header = "| NVIDIA-SMI 615.78.08              KMD Version: 615.78.08     CUDA UMD Version: 13.4     |"
        self.assertEqual(agent.parse_cuda_version(new_header), "13.4")
        self.assertEqual(agent.parse_cuda_version("no gpu"), "")

    def test_probe_caches_static_and_throttles_dynamic(self):
        calls = []
        now = [100.0]

        def runner(argv, timeout=20):
            calls.append(argv)
            if argv == ["nvidia-smi"]:
                return NVSMI_HEADER
            if argv == agent.GPU_QUERY:
                return NVSMI_QUERY_L4
            return f"{len(calls)}, 50\n"

        p = agent.GPUProbe(runner=runner, force_cpu=False, clock=lambda: now[0])
        info = p.info()
        self.assertEqual(info["name"], "NVIDIA L4")
        self.assertEqual(info["cuda"], "13.0")
        self.assertEqual(info["count"], 1)
        self.assertEqual(info["memory_total_mib"], 23034)
        n = len(calls)
        now[0] += 1.0
        p.info()
        self.assertEqual(len(calls), n)  # within 2 s: no new nvidia-smi
        now[0] += 2.0
        info = p.info()
        self.assertEqual(len(calls), n + 1)
        self.assertEqual(calls[-1], agent.GPU_DYNAMIC_QUERY)
        self.assertEqual(info["utilization_pct"], 50.0)
        self.assertEqual(sum(1 for c in calls if c == agent.GPU_QUERY), 1)

    def test_probe_without_nvidia_smi(self):
        def runner(argv, timeout=20):
            raise FileNotFoundError("nvidia-smi")

        self.assertIsNone(agent.GPUProbe(runner=runner, force_cpu=False).info())

    def test_force_cpu(self):
        p = agent.GPUProbe(runner=lambda *a, **k: self.fail("must not run nvidia-smi"), force_cpu=True)
        self.assertIsNone(p.info())


class BuildSelectionTest(unittest.TestCase):
    def gpu(self, cuda):
        return {"cuda": cuda, "compute_cap": "8.9"}

    def test_selection(self):
        self.assertEqual(agent.select_llama_build(BUILDS, None), "cpu")
        self.assertEqual(agent.select_llama_build(BUILDS, self.gpu(agent.parse_cuda_version(NVSMI_HEADER))),
                         "cuda-12.8")
        self.assertEqual(agent.select_llama_build(BUILDS, self.gpu("13.5")), "cuda-13.5")
        self.assertEqual(agent.select_llama_build(BUILDS, self.gpu("13.6")), "cuda-13.5")
        self.assertIsNone(agent.select_llama_build(BUILDS, self.gpu("12.4")))  # -> source build
        self.assertIsNone(agent.select_llama_build(BUILDS, self.gpu("")))
        self.assertIsNone(agent.select_llama_build({"cuda-12.8": BUILDS["cuda-12.8"]}, None))

    def test_versions_compare_numerically(self):
        builds = {"a": {"cuda": "12.10", "url": "x"}, "b": {"cuda": "12.8", "url": "y"}}
        self.assertEqual(agent.select_llama_build(builds, self.gpu("12.9")), "b")
        self.assertEqual(agent.select_llama_build(builds, self.gpu("12.10")), "a")


class ArgvTest(unittest.TestCase):
    def test_llama_gpu(self):
        argv = agent.llama_argv("/e/llama-server", "/m/x.gguf", "/m/mm.gguf", 4000, 32768, "qwen", True,
                                "q8_0", 8, ["--top-k", "20"])
        self.assertEqual(argv, ["/e/llama-server", "-m", "/m/x.gguf", "--mmproj", "/m/mm.gguf",
                                "--host", "127.0.0.1", "--port", "4000", "-c", "32768", "--alias", "qwen",
                                "--jinja", "--metrics", "-ngl", "999", "-fa", "on", "-ctk", "q8_0",
                                "-ctv", "q8_0", "--top-k", "20"])

    def test_llama_cpu(self):
        argv = agent.llama_argv("s", "m", "", 1, 2048, "n", False, "q8_0", 12, [])
        self.assertNotIn("--mmproj", argv)
        self.assertNotIn("-ctk", argv)
        self.assertEqual(argv[-4:], ["-ngl", "0", "-t", "12"])

    def test_vllm(self):
        cfg = {"tool_parser": "hermes", "reasoning_parser": "qwen3", "trust_remote_code": True}
        argv = agent.vllm_argv("/usr/bin/vllm", "py", "/m", "q", 9, 8192, cfg, "8.9", ["--x"])
        self.assertEqual(argv, ["/usr/bin/vllm", "serve", "/m", "--served-model-name", "q", "--host", "127.0.0.1",
                                "--port", "9", "--max-model-len", "8192", "--gpu-memory-utilization", "0.90",
                                "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
                                "--reasoning-parser", "qwen3", "--trust-remote-code", "--x"])

    def test_vllm_module_fallback_and_turing(self):
        argv = agent.vllm_argv(None, "/usr/bin/python3", "/m", "q", 9, 4096, {}, "7.5", [])
        self.assertEqual(argv[:5], ["/usr/bin/python3", "-m", "vllm.entrypoints.openai.api_server", "--model", "/m"])
        self.assertEqual(argv[-2:], ["--dtype", "half"])
        self.assertNotIn("--enable-auto-tool-choice", argv)
        self.assertNotIn("--dtype", agent.vllm_argv("v", "p", "/m", "q", 9, 4096, {}, "8.0", []))


class ManifestTest(TmpCase):
    def test_covers(self):
        with open(os.path.join(self.tmp, "a.gguf"), "wb") as f:
            f.write(b"x" * 10)
        files = [{"path": "a.gguf", "size": 10, "sha256": None}]
        m = agent.build_manifest("m", "o/r", "main", files, {})
        self.assertTrue(agent.manifest_covers(m, self.tmp, files))
        self.assertTrue(agent.manifest_covers(m, self.tmp, [{"path": "a.gguf", "size": None}]))
        self.assertFalse(agent.manifest_covers(m, self.tmp, [{"path": "a.gguf", "size": 11}]))
        self.assertFalse(agent.manifest_covers(m, self.tmp, files + [{"path": "b", "size": 1}]))
        self.assertFalse(agent.manifest_covers(None, self.tmp, files))
        os.truncate(os.path.join(self.tmp, "a.gguf"), 5)  # manifest says 10, Drive has 5
        self.assertFalse(agent.manifest_covers(m, self.tmp, files))

    def test_safe_rel(self):
        self.assertEqual(agent.safe_rel("a//b/./c", "x"), "a/b/c")
        for bad in ("/etc/passwd", "../x", "a/../../b", ""):
            with self.assertRaises(agent.ApiError):
                agent.safe_rel(bad, "x")


class ProgressTest(unittest.TestCase):
    def test_rate_is_moving_average(self):
        t = [0.0]
        p = agent.Progress(1000, clock=lambda: t[0])
        for _ in range(10):
            t[0] += 1.0
            p.add(100)
        snap = p.snapshot()
        self.assertEqual(snap["done"], 1000)
        self.assertAlmostEqual(snap["rate"], 100.0, delta=1)
        t[0] += 30  # stalled
        self.assertEqual(p.snapshot()["rate"], 0.0)


class ExtractTest(TmpCase):
    def test_flattens_top_dir_and_keeps_symlinks(self):
        tgz = os.path.join(self.tmp, "a.tgz")
        make_llama_tarball(tgz)
        out = os.path.join(self.tmp, "out")
        agent.extract_flat(tgz, out)
        self.assertTrue(os.access(os.path.join(out, "llama-server"), os.X_OK))
        self.assertEqual(os.readlink(os.path.join(out, "libggml.so")), "libggml.so.1.0")

    def test_rejects_traversal(self):
        tgz = os.path.join(self.tmp, "bad.tgz")
        with tarfile.open(tgz, "w:gz") as tf:
            ti = tarfile.TarInfo("../evil")
            ti.size = 1
            tf.addfile(ti, io.BytesIO(b"x"))
        with self.assertRaises(agent.AgentError):
            agent.extract_flat(tgz, os.path.join(self.tmp, "out"))
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "evil")))


# --------------------------------------------------------------------------
# downloader


class DownloaderTest(TmpCase):
    def setUp(self):
        super().setUp()
        self.hub = FakeHub()
        self.addCleanup(self.hub.close)
        self.data = random.Random(1).randbytes(300_000)
        self.dl = agent.Downloader(endpoint=self.hub.base, chunk_size=32_768, parallel_threshold=100_000,
                                   backoff=0.01, retries=3)
        self.cancel = threading.Event()

    def get(self, path, size, token="", **kw):
        dest = os.path.join(self.tmp, "out", os.path.basename(path))
        prog = agent.Progress(size or 0)
        self.dl.download(self.hub.base + path, dest, size, token, prog, self.cancel, "f", **kw)
        with open(dest, "rb") as f:
            return f.read(), prog

    def test_parallel_ranges_with_flaky_chunks(self):
        self.hub.files["/big"] = self.data
        self.hub.fail["/big"] = ["500", "truncate", "500"]
        got, prog = self.get("/big", len(self.data))
        self.assertEqual(got, self.data)
        self.assertEqual(prog.snapshot()["done"], len(self.data))
        ranges = [r[2] for r in self.hub.requests if r[0] == "/big"]
        self.assertTrue(all(r and r.startswith("bytes=") for r in ranges))
        self.assertGreaterEqual(len(ranges), 300_000 // 32_768)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "out", "big.part.chunks")))

    def test_parallel_resumes_from_recorded_chunks(self):
        self.hub.files["/big"] = self.data
        part = os.path.join(self.tmp, "out", "big.part")
        os.makedirs(os.path.dirname(part))
        with open(part, "wb") as f:  # first two chunks already downloaded
            f.write(self.data[:65_536] + b"\0" * (len(self.data) - 65_536))
        agent.atomic_write_json(part + ".chunks", {"size": len(self.data), "chunk": 32_768, "done": [0, 1]})
        got, _ = self.get("/big", len(self.data))
        self.assertEqual(got, self.data)
        self.assertNotIn("bytes=0-32767", [r[2] for r in self.hub.requests])

    def test_single_stream_retry_and_size_probe(self):
        self.hub.files["/small"] = self.data[:50_000]
        self.hub.fail["/small"] = ["ok", "truncate"]  # the probe passes, the stream is cut
        got, prog = self.get("/small", None)  # size probed via Range 0-0
        self.assertEqual(got, self.data[:50_000])
        self.assertEqual(prog.total, 50_000)
        # the retry resumed from where the truncated response stopped
        self.assertIn("bytes=25000-", [r[2] for r in self.hub.requests])

    def test_server_ignoring_range_restarts_cleanly(self):
        self.hub.files["/small"] = self.data[:50_000]
        self.hub.fail["/small"] = ["truncate", "ignore-range"]
        got, prog = self.get("/small", 50_000)
        self.assertEqual(got, self.data[:50_000])
        self.assertEqual(prog.snapshot()["done"], 50_000)

    def test_gated_repo_message(self):
        self.hub.files["/gated"] = b"x"
        self.hub.require_token["/gated"] = "good"
        with self.assertRaises(agent.AgentError) as cm:
            self.get("/gated", 1, token="bad")
        self.assertEqual(str(cm.exception), agent.ACCESS_DENIED)
        got, _ = self.get("/gated", 1, token="good")
        self.assertEqual(got, b"x")

    def test_not_found_and_retries_exhausted(self):
        with self.assertRaises(agent.AgentError) as cm:
            self.get("/missing", 10)
        self.assertIn("404", str(cm.exception))
        self.hub.files["/flaky"] = b"abc"
        self.hub.fail["/flaky"] = ["500"] * 10
        with self.assertRaises(agent.AgentError) as cm:
            self.get("/flaky", 3)
        self.assertIn("after 4 attempts", str(cm.exception))

    def test_size_mismatch(self):
        self.hub.files["/s"] = b"abc"
        with self.assertRaises(agent.AgentError) as cm:
            self.get("/s", 2)
        self.assertIn("size mismatch", str(cm.exception))

    def test_token_not_forwarded_to_other_host(self):
        self.hub.files["/cdn/blob"] = b"payload"
        port = self.hub.server_address[1]
        self.hub.redirects["/same"] = "/cdn/blob"
        self.hub.redirects["/other"] = f"http://localhost:{port}/cdn/blob"
        got, _ = self.get("/same", 7, token="tok")
        self.assertEqual(got, b"payload")
        self.assertEqual(self.hub.requests[-1][1], "Bearer tok")
        got, _ = self.get("/other", 7, token="tok")
        self.assertEqual(got, b"payload")
        self.assertIsNone(self.hub.requests[-1][1])

    def test_cancel(self):
        self.hub.files["/big"] = self.data
        self.cancel.set()
        with self.assertRaises(agent.Canceled):
            self.get("/big", len(self.data))


class CopyTest(TmpCase):
    def test_retries_then_succeeds(self):
        src = os.path.join(self.tmp, "src")
        with open(src, "wb") as f:
            f.write(b"y" * 5000)
        dst = os.path.join(self.tmp, "drive", "d", "x")
        real_replace = os.replace
        calls = []

        def flaky_replace(a, b):
            calls.append(a)
            if len(calls) == 1:
                raise OSError(5, "Input/output error")
            return real_replace(a, b)

        prog = agent.Progress(5000)
        with mock.patch.object(agent.os, "replace", flaky_replace):
            agent.copy_file(src, dst, prog, threading.Event(), "x", backoff=0.01)
        self.assertEqual(os.path.getsize(dst), 5000)
        self.assertFalse(os.path.exists(dst + ".partial"))
        self.assertEqual(prog.snapshot()["done"], 5000)  # failed attempt rolled back


# --------------------------------------------------------------------------
# agent: fetch tasks


class FetchTaskTest(TmpCase):
    def setUp(self):
        super().setUp()
        self.hub = FakeHub()
        self.addCleanup(self.hub.close)
        self.a = make_agent(self.tmp, self.hub)
        self.a.start_background()
        self.addCleanup(self.a._closing.set)
        self.drive = os.path.join(self.tmp, "drive", "MyDrive")
        self.f1 = b"1" * 1000
        self.f2 = b"2" * 3000
        self.hub.add_hf("org/m", "a.gguf", self.f1)
        self.hub.add_hf("org/m", "sub/b.json", self.f2)

    def req(self, **kw):
        r = {"model_id": "m", "repo": "org/m", "revision": "main",
             "files": [{"path": "a.gguf", "size": 1000, "sha256": hashlib.sha256(self.f1).hexdigest()},
                       {"path": "sub/b.json", "size": 3000, "sha256": None}],
             "drive_dir": "Collaborator/models/m", "meta": {"k": 1}}
        r.update(kw)
        return r

    def run_task(self, **kw):
        tid = self.a.fetch(self.req(**kw))["task_id"]
        return wait_for(lambda: next((t for t in self.a.status()["tasks"]
                                      if t["id"] == tid and t["state"] in ("done", "failed", "canceled")), None),
                        what="task end")

    def test_drive_not_mounted(self):
        t = self.run_task()
        self.assertEqual(t["state"], "failed")
        self.assertIn("Google Drive is not mounted", t["error"])

    def test_downloads_skips_existing_and_writes_manifest(self):
        ddir = os.path.join(self.drive, "Collaborator", "models", "m")
        os.makedirs(ddir)
        with open(os.path.join(ddir, "a.gguf"), "wb") as f:
            f.write(self.f1)  # already in Drive with the right size
        t = self.run_task()
        self.assertEqual(t["state"], "done", t)
        self.assertNotIn(self.hub.hf_path("org/m", "a.gguf"), self.hub.paths_requested())
        with open(os.path.join(ddir, "sub", "b.json"), "rb") as f:
            self.assertEqual(f.read(), self.f2)
        man = agent.read_json(os.path.join(ddir, "collaborator.json"))
        self.assertEqual(man["files"][0]["sha256"], hashlib.sha256(self.f1).hexdigest())
        self.assertEqual([f["size"] for f in man["files"]], [1000, 3000])
        self.assertEqual(man["meta"], {"k": 1})
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "collaborator", "staging", "m")))
        # Second run: everything present, nothing downloaded.
        n = len(self.hub.requests)
        self.assertEqual(self.run_task()["state"], "done")
        self.assertEqual(len(self.hub.requests), n)
        listing = self.a.drive_models("Collaborator/models")
        self.assertEqual(listing["models"][0]["dir"], "m")
        self.assertTrue(listing["models"][0]["complete"])
        self.assertEqual(listing["models"][0]["size"], 4000)

    def test_failure_writes_no_manifest(self):
        os.makedirs(self.drive)
        bad = self.req()
        bad["files"][0]["sha256"] = "0" * 64
        t = self.run_task(files=bad["files"])
        self.assertEqual(t["state"], "failed")
        self.assertIn("checksum mismatch", t["error"])
        self.assertFalse(os.path.exists(os.path.join(self.drive, "Collaborator", "models", "m",
                                                     "collaborator.json")))
        listing = self.a.drive_models("Collaborator/models")
        self.assertFalse(listing["models"][0]["complete"])

    def test_direct_to_drive_when_disk_is_low(self):
        os.makedirs(self.drive)
        with mock.patch.object(agent, "free_disk", lambda p: 100):
            t = self.run_task()
        self.assertEqual(t["state"], "done", t)
        ddir = os.path.join(self.drive, "Collaborator", "models", "m")
        self.assertEqual(os.path.getsize(os.path.join(ddir, "a.gguf")), 1000)
        self.assertTrue(os.path.exists(os.path.join(ddir, "collaborator.json")))
        self.assertEqual(t["phase"], "verify")

    def test_fifo_and_cancel_queued(self):
        os.makedirs(self.drive)
        gate = threading.Event()
        real = self.a._run_fetch
        order = []

        def slow(task):
            order.append(task.id)
            gate.wait(5)
            return real(task)

        self.a._run_fetch = slow
        t1 = self.a.fetch(self.req(task_id="t1"))["task_id"]
        t2 = self.a.fetch(self.req(task_id="t2", model_id="m2", drive_dir="Collaborator/models/m2"))["task_id"]
        t3 = self.a.fetch(self.req(task_id="t3", model_id="m3", drive_dir="Collaborator/models/m3"))["task_id"]
        self.assertEqual(self.a.fetch(self.req(task_id="t1"))["task_id"], "t1")  # idempotent
        self.a.cancel({"task_id": t2})
        gate.set()
        wait_for(lambda: all(t["state"] in ("done", "failed", "canceled") for t in self.a.status()["tasks"]))
        states = {t["id"]: t["state"] for t in self.a.status()["tasks"]}
        self.assertEqual(states, {t1: "done", t2: "canceled", t3: "done"})
        self.assertEqual(order, ["t1", "t3"])


# --------------------------------------------------------------------------
# agent: serve pipeline with a fake llama-server


class ServeTest(TmpCase):
    def setUp(self):
        super().setUp()
        self.hub = FakeHub()
        self.addCleanup(self.hub.close)
        tgz = os.path.join(self.tmp, "llama.tgz")
        make_llama_tarball(tgz)
        with open(tgz, "rb") as f:
            self.hub.files["/rel/llama-bin-ubuntu-x64.tar.gz"] = f.read()
        self.weights = b"G" * 4096
        self.hub.add_hf("org/m", "x.gguf", self.weights)
        self.root = os.path.join(self.tmp, "root")
        self.a = make_agent(self.root, self.hub)
        self.addCleanup(self.a.stop)
        self.argv_out = os.path.join(self.tmp, "argv.json")
        env = {"FAKE_ARGV_OUT": self.argv_out}
        for k in ("FAKE_FAIL_LOAD", "FAKE_EXIT_AFTER", "FAKE_LOAD_DELAY", "FAKE_CUDA"):
            env[k] = ""
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)

    def req(self, **kw):
        r = {"model_id": "m", "served_name": "m-served", "engine": "llama.cpp", "repo": "org/m",
             "revision": "main", "files": [{"path": "x.gguf", "size": 4096, "sha256": None}],
             "drive_dir": "Collaborator/models/m", "save_to_drive": True, "model_file": "x.gguf",
             "context": 0, "sizing": {"weights_bytes": 4096, "kv_bytes_per_token": 0, "max_context": 4096},
             "kv_cache_type": "q8_0", "extra_args": ["--foo"],
             "llama_cpp": {"tag": "b1", "builds": {"cpu": {"url": self.hub.base + "/rel/llama-bin-ubuntu-x64.tar.gz"}}}}
        r.update(kw)
        return r

    def wait_state(self, *states):
        return wait_for(lambda: (lambda s: s if s["server"]["state"] in states else None)(self.a.status()),
                        what=f"server state in {states}")

    def test_serve_ready_then_save_to_drive_then_stop(self):
        os.makedirs(os.path.join(self.root, "drive", "MyDrive"))
        self.a.serve(self.req())
        st = self.wait_state("ready", "failed")
        srv = st["server"]
        self.assertEqual(srv["state"], "ready", srv)
        self.assertEqual(srv["source"], "hf")
        self.assertEqual(srv["context"], 4096)
        with open(self.argv_out) as f:
            argv = json.load(f)
        model = os.path.join(self.root, "collaborator", "models", "m", "x.gguf")
        self.assertEqual(argv[1:], agent.llama_argv("", model, "", srv["port"], 4096, "m-served", False, "q8_0",
                                                    os.cpu_count(), ["--foo"])[1:])
        self.assertTrue(any("listening" in ln for ln in srv["log_tail"]))
        # save_to_drive task copies the HF download into Drive, manifest last.
        save = wait_for(lambda: next((t for t in self.a.status()["tasks"]
                                      if t["kind"] == "save_to_drive" and t["state"] == "done"), None))
        self.assertEqual(save["model_id"], "m")
        ddir = os.path.join(self.root, "drive", "MyDrive", "Collaborator", "models", "m")
        self.assertTrue(agent.manifest_covers(agent.read_json(os.path.join(ddir, "collaborator.json")), ddir,
                                              self.req()["files"]))
        # Same model again: unchanged. Another model: 409.
        self.assertEqual(self.a.serve(self.req())["server"]["pid"], srv["pid"])
        with self.assertRaises(agent.ApiError) as cm:
            self.a.serve(self.req(model_id="other"))
        self.assertEqual(cm.exception.status, 409)
        pid = srv["pid"]
        self.assertEqual(self.a.stop()["server"]["state"], "idle")
        self.assertFalse(agent.pid_alive(pid))
        # Restart: weights already local.
        self.a.serve(self.req())
        st = self.wait_state("ready", "failed")
        self.assertEqual(st["server"]["source"], "local")
        self.assertEqual(st["server"]["state"], "ready")

    def test_serve_copies_from_drive(self):
        ddir = os.path.join(self.root, "drive", "MyDrive", "Collaborator", "models", "m")
        os.makedirs(ddir)
        with open(os.path.join(ddir, "x.gguf"), "wb") as f:
            f.write(b"D" * 4096)
        agent.atomic_write_json(os.path.join(ddir, "collaborator.json"),
                                agent.build_manifest("m", "org/m", "main", self.req()["files"], {}))
        self.a.serve(self.req())
        st = self.wait_state("ready", "failed")
        self.assertEqual(st["server"]["state"], "ready", st["server"])
        self.assertEqual(st["server"]["source"], "drive")
        with open(os.path.join(self.root, "collaborator", "models", "m", "x.gguf"), "rb") as f:
            self.assertEqual(f.read(), b"D" * 4096)
        self.assertNotIn(self.hub.hf_path("org/m", "x.gguf"), self.hub.paths_requested())
        self.assertFalse(any(t["kind"] == "save_to_drive" for t in st["tasks"]))

    def test_load_failure_reports_log(self):
        os.environ["FAKE_FAIL_LOAD"] = "1"
        self.a.serve(self.req())
        srv = self.wait_state("failed")["server"]
        self.assertIn("exit code 3", srv["error"])
        self.assertIn("error loading model: fake failure", srv["error"])
        self.assertEqual(srv["exit_code"], 3)

    def test_exit_after_ready(self):
        os.environ["FAKE_EXIT_AFTER"] = "4"  # outlives the 2 s health poll
        self.a.serve(self.req())
        self.wait_state("ready")
        srv = self.wait_state("exited")["server"]
        self.assertEqual(srv["exit_code"], 7)
        self.assertIn("fatal: fake crash", srv["error"])

    def test_stop_while_loading(self):
        os.environ["FAKE_LOAD_DELAY"] = "60"
        self.a.serve(self.req())
        srv = self.wait_state("loading")["server"]
        wait_for(lambda: self.a.status()["server"]["pid"], what="pid")
        pid = self.a.status()["server"]["pid"]
        t0 = time.time()
        self.assertEqual(self.a.stop()["server"]["state"], "idle")
        self.assertLess(time.time() - t0, 10)
        self.assertFalse(agent.pid_alive(pid))
        time.sleep(2.5)  # the canceled pipeline must not resurrect the state
        self.assertEqual(self.a.status()["server"]["state"], "idle")
        self.assertEqual(srv["model_id"], "m")

    def test_gpu_without_cuda_device_and_no_source(self):
        gpu = {"name": "Fake", "count": 1, "memory_total_mib": 16000, "memory_used_mib": 0,
               "utilization_pct": 0.0, "driver": "1", "cuda": "13.0", "compute_cap": "8.9"}
        self.a.gpu = mock.Mock(info=lambda: gpu)
        builds = {"cuda-12.8": {"cuda": "12.8", "url": self.hub.base + "/rel/llama-bin-ubuntu-x64.tar.gz"}}
        self.a.serve(self.req(llama_cpp={"tag": "b1", "builds": builds}))
        srv = self.wait_state("failed")["server"]
        self.assertIn("does not see a CUDA device", srv["error"])
        self.assertIn("no source URL", srv["error"])

    def test_model_too_big(self):
        self.a.serve(self.req(sizing={"weights_bytes": 10 ** 15, "kv_bytes_per_token": 100,
                                      "max_context": 4096, "min_context": 1024}))
        srv = self.wait_state("failed")["server"]
        self.assertIn("does not fit", srv["error"])

    def test_validation(self):
        for bad in ({"model_id": "../x"}, {"engine": "tgi"}, {"model_file": "nope.gguf"}, {"files": []}):
            with self.assertRaises(agent.ApiError):
                self.a.serve(self.req(**bad))


class WatchdogAgentTest(TmpCase):
    def test_fires_stops_cancels_releases(self):
        a = make_agent(self.tmp)
        a.watchdog = agent.Watchdog(timeout=10, now=1000)
        task = agent.Task("t", "fetch", "m", {})
        a._add_task(task)
        a.hold.check("h-1", 1000)
        self.assertFalse(a.check_watchdog(1005))
        self.assertTrue(a.check_watchdog(1011))
        st = a.status()
        self.assertEqual(st["watchdog"]["fired_at"], 1011)
        self.assertTrue(st["hold"]["released"])
        self.assertEqual(st["tasks"][0]["state"], "canceled")
        self.assertFalse(a.check_watchdog(1100))


# --------------------------------------------------------------------------
# HTTP + process lifecycle


class HTTPTest(TmpCase):
    def test_endpoints_and_shutdown(self):
        env = dict(os.environ, COLLAB_FORCE_CPU="1")
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "agent.py"), "--root", self.tmp],
                                env=env)
        self.addCleanup(stop_process, proc)
        info_path = os.path.join(self.tmp, "collaborator", "agent.json")
        info = wait_for(lambda: agent.read_json(info_path), what="agent.json")
        self.assertEqual(info["pid"], proc.pid)
        port = info["port"]
        code, st = http_json(port, "GET", "/v1/status")
        self.assertEqual(code, 200)
        self.assertIsNone(st["system"]["gpu"])
        self.assertEqual(st["server"]["state"], "idle")
        self.assertFalse(st["drive"]["mounted"])
        self.assertEqual(http_json(port, "POST", "/v1/hold", {"id": "h-1"}), (200, {"continue": True}))
        self.assertEqual(http_json(port, "POST", "/v1/hold", {"id": "h-2"}), (200, {"continue": False}))
        http_json(port, "POST", "/v1/release-hold", {})
        self.assertEqual(http_json(port, "POST", "/v1/hold", {"id": "h-1"})[1], {"continue": False})
        http_json(port, "POST", "/v1/resume-hold", {})
        self.assertEqual(http_json(port, "POST", "/v1/hold", {"id": "h-3"})[1], {"continue": True})
        code, st = http_json(port, "POST", "/v1/heartbeat", {"orphan_timeout": 60})
        self.assertEqual(st["watchdog"]["orphan_timeout"], 60)
        self.assertEqual(http_json(port, "GET", "/v1/nope")[0], 404)
        self.assertEqual(http_json(port, "POST", "/v1/status")[0], 405)
        self.assertEqual(http_json(port, "POST", "/v1/fetch", {"model_id": "m"})[0], 400)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/serve", data=b"{nope", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        with cm.exception as e:
            self.assertEqual(e.code, 400)
            self.assertIn("invalid JSON", json.loads(e.read())["error"])
        self.assertEqual(http_json(port, "GET", "/v1/drive/models"), (200, {"mounted": False, "models": []}))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/logs?name=agent&tail=5", timeout=5) as r:
            self.assertTrue(r.headers["Content-Type"].startswith("text/plain"))
            self.assertIn("listening", r.read().decode())
        # Idempotent start: a second agent sees the live one and exits 0.
        second = subprocess.run([sys.executable, os.path.join(HERE, "agent.py"), "--root", self.tmp],
                                env=env, timeout=30)
        self.assertEqual(second.returncode, 0)
        self.assertEqual(agent.read_json(info_path)["pid"], proc.pid)
        self.assertEqual(http_json(port, "POST", "/v1/shutdown", {}), (200, {"ok": True}))
        self.assertEqual(proc.wait(timeout=30), 0)
        self.assertFalse(os.path.exists(info_path))

    def test_version_flag(self):
        out = subprocess.run([sys.executable, os.path.join(HERE, "agent.py"), "--version"],
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(out.stdout.strip(), agent.VERSION)

    def test_sigterm_cleans_up(self):
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "agent.py"), "--root", self.tmp],
                                env=dict(os.environ, COLLAB_FORCE_CPU="1"))
        self.addCleanup(stop_process, proc)
        info_path = os.path.join(self.tmp, "collaborator", "agent.json")
        wait_for(lambda: agent.read_json(info_path), what="agent.json")
        proc.send_signal(signal.SIGTERM)
        self.assertEqual(proc.wait(timeout=30), 0)
        self.assertFalse(os.path.exists(info_path))


# --------------------------------------------------------------------------
# real end-to-end (network): COLLAB_E2E=1


E2E_REPO = "bartowski/SmolLM2-135M-Instruct-GGUF"
E2E_FILE = "SmolLM2-135M-Instruct-Q8_0.gguf"
E2E_SIZE = 144811360
E2E_SHA = "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83"


@unittest.skipUnless(os.environ.get("COLLAB_E2E") == "1", "set COLLAB_E2E=1 for the real end-to-end test")
class EndToEndTest(TmpCase):
    def test_fetch_to_drive_then_serve_on_cpu(self):
        tag = os.environ.get("COLLAB_E2E_LLAMA_TAG") or self.latest_tag()
        drive = os.path.join(self.tmp, "drive", "MyDrive")
        os.makedirs(drive)
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "agent.py"), "--root", self.tmp],
                                env=dict(os.environ, COLLAB_FORCE_CPU="1"))
        self.addCleanup(stop_process, proc)
        info_path = os.path.join(self.tmp, "collaborator", "agent.json")
        port = wait_for(lambda: agent.read_json(info_path), what="agent.json")["port"]
        timings = {}
        files = [{"path": E2E_FILE, "size": E2E_SIZE, "sha256": E2E_SHA}]
        t0 = time.time()
        code, r = http_json(port, "POST", "/v1/fetch", {"task_id": "dl-1", "model_id": "smol", "repo": E2E_REPO,
                                                        "revision": "main", "files": files,
                                                        "drive_dir": "Collaborator/models/smol"})
        self.assertEqual((code, r), (200, {"task_id": "dl-1"}))
        task = wait_for(lambda: next((t for t in http_json(port, "GET", "/v1/status")[1]["tasks"]
                                      if t["state"] in ("done", "failed")), None), timeout=900, interval=1)
        self.assertEqual(task["state"], "done", task)
        timings["fetch_to_drive"] = time.time() - t0
        self.assertTrue(os.path.exists(os.path.join(drive, "Collaborator", "models", "smol", "collaborator.json")))

        base = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}"
        t0 = time.time()
        code, st = http_json(port, "POST", "/v1/serve", {
            "model_id": "smol", "served_name": "smol-135m", "engine": "llama.cpp", "repo": E2E_REPO,
            "revision": "main", "files": files, "drive_dir": "Collaborator/models/smol", "save_to_drive": True,
            "model_file": E2E_FILE, "context": 0,
            "sizing": {"weights_bytes": E2E_SIZE, "kv_bytes_per_token": 23040, "max_context": 8192,
                       "min_context": 2048},
            "kv_cache_type": "q8_0", "extra_args": [],
            "llama_cpp": {"tag": tag, "builds": {"cpu": {"url": f"{base}/llama-{tag}-bin-ubuntu-x64.tar.gz"}}}})
        self.assertEqual(code, 200, st)
        st = wait_for(lambda: (lambda s: s if s["server"]["state"] in ("ready", "failed") else None)(
            http_json(port, "GET", "/v1/status")[1]), timeout=900, interval=1)
        srv = st["server"]
        self.assertEqual(srv["state"], "ready", srv)
        self.assertEqual(srv["source"], "drive")
        self.assertEqual(srv["context"], 8192)
        timings["serve_to_ready"] = time.time() - t0
        t0 = time.time()
        code, resp = http_json(srv["port"], "POST", "/v1/chat/completions", {
            "model": "smol-135m", "max_tokens": 24,
            "messages": [{"role": "user", "content": "Say hello in five words."}]}, timeout=120)
        timings["chat_completion"] = time.time() - t0
        self.assertEqual(code, 200, resp)
        text = resp["choices"][0]["message"]["content"]
        self.assertTrue(text.strip(), resp)
        self.assertEqual(http_json(port, "POST", "/v1/stop", {})[1]["server"]["state"], "idle")
        self.assertEqual(http_json(port, "POST", "/v1/shutdown", {}), (200, {"ok": True}))
        self.assertEqual(proc.wait(timeout=60), 0)
        self.assertFalse(os.path.exists(info_path))
        print(f"\nE2E llama.cpp {tag}: reply {text!r}; " +
              ", ".join(f"{k} {v:.1f}s" for k, v in timings.items()), file=sys.stderr)

    @staticmethod
    def latest_tag():
        """Newest bNNNN release that ships the Ubuntu x64 CPU build."""
        req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20",
                                     headers={"Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            releases = json.load(r)
        for rel in releases:
            tag = rel["tag_name"]
            names = {a["name"] for a in rel.get("assets", [])}
            if tag.startswith("b") and f"llama-{tag}-bin-ubuntu-x64.tar.gz" in names:
                return tag
        raise AssertionError("no llama.cpp release with an Ubuntu x64 CPU build among the latest 20")


if __name__ == "__main__":
    unittest.main()
