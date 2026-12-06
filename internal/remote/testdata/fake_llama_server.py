"""Stand-in for llama-server used by agent_test.py.

Packed into a tarball by the tests and installed by the agent like a real
llama.cpp release. Behaviour is controlled through environment variables:

  FAKE_ARGV_OUT     write the argv as JSON to this path
  FAKE_CUDA=1       --list-devices reports a CUDA device
  FAKE_FAIL_LOAD=1  print an error and exit 3 instead of serving
  FAKE_LOAD_DELAY   seconds /health answers 503 before turning 200
  FAKE_EXIT_AFTER   exit with code 7 this many seconds after becoming ready
"""

import http.server
import json
import os
import sys
import threading
import time


def main():
    args = sys.argv[1:]
    if "--version" in args:
        print("version: 0 (fake)")
        return 0
    if "--list-devices" in args:
        print("Available devices:")
        print("  CUDA0: Fake GPU (16000 MiB, 15000 MiB free)" if os.environ.get("FAKE_CUDA") == "1" else "  (none)")
        return 0
    out = os.environ.get("FAKE_ARGV_OUT")
    if out:
        with open(out, "w") as f:
            json.dump(sys.argv, f)
    if os.environ.get("FAKE_FAIL_LOAD") == "1":
        print("llama_model_load: error loading model: fake failure", flush=True)
        return 3
    port = int(args[args.index("--port") + 1])
    alias = args[args.index("--alias") + 1] if "--alias" in args else "model"
    ready_at = time.time() + float(os.environ.get("FAKE_LOAD_DELAY") or "0")
    print("loading model tensors", flush=True)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                if time.time() < ready_at:
                    self._json(503, {"error": {"message": "Loading model"}})
                else:
                    self._json(200, {"status": "ok"})
            else:
                self._json(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            self._json(200, {"model": alias, "choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    exit_after = os.environ.get("FAKE_EXIT_AFTER")
    if exit_after:
        def bye():
            while time.time() < ready_at:
                time.sleep(0.05)
            time.sleep(float(exit_after))
            print("fatal: fake crash", flush=True)
            os._exit(7)

        threading.Thread(target=bye, daemon=True).start()
    print(f"server is listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
