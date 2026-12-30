"""Password gate in front of a node server, for a machine without nginx.

Serves only the paths it is given, like the Salad node's nginx; every other path is 404.
  --health PATH=UPSTREAM   GET, no password (Iris probes it)
  --post PATH              POST, HTTP Basic password required, forwarded unchanged
The defaults are the Bonsai caption node's: GET /healthz -> /health and
POST /v1/chat/completions. Standard library only.

  python3 gate.py --listen 100.x.y.z:8000 --upstream 127.0.0.1:8001 --auth-file ~/bonsai/api-auth
  python3 gate.py --listen 100.x.y.z:8010 --upstream 127.0.0.1:7870 --auth-file ~/embed8b/api-auth \
      --health /healthz=/healthz --post /embed

The auth file holds one line, user:pass, the same as the Salad group's VLM password.
"""
import argparse, base64, hmac, http.client, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TIMEOUT_S = 300   # the Salad node's nginx gives up on an upstream after 300 s as well
MAX_BODY = 256 * 1024 * 1024   # source photos reach ~100 MB as PNG; the node scales them down itself


def make_handler(upstream: tuple[str, int], expected: str, health: tuple[str, str],
                 posts: frozenset[str]):
    class Gate(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, body: bytes, ctype: str = "application/json", extra=()):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _forward(self, method: str, path: str, body: bytes | None):
            conn = http.client.HTTPConnection(*upstream, timeout=TIMEOUT_S)
            try:
                headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
                if body is not None:
                    headers["Content-Length"] = str(len(body))
                conn.request(method, path, body=body, headers=headers)
                r = conn.getresponse()
                self._send(r.status, r.read(), r.getheader("Content-Type") or "application/json")
            except OSError as e:
                self._send(502, b'{"detail":"upstream unavailable: %s"}' % type(e).__name__.encode())
            finally:
                conn.close()

        def _authorized(self) -> bool:
            h = self.headers.get("Authorization", "")
            if not h.startswith("Basic "):
                return False
            try:
                given = base64.b64decode(h[6:]).decode()
            except Exception:
                return False
            return hmac.compare_digest(given, expected)

        def do_GET(self):
            if self.path == health[0]:
                return self._forward("GET", health[1], None)
            self._send(404, b'{"detail":"not found"}')

        def do_POST(self):
            if self.path not in posts:
                return self._send(404, b'{"detail":"not found"}')
            if not self._authorized():
                return self._send(401, b'{"detail":"unauthorized"}',
                                  extra=[("WWW-Authenticate", 'Basic realm="vlm"')])
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413 if n > MAX_BODY else 411, b'{"detail":"bad length"}')
            self._forward("POST", self.path, self.rfile.read(n))

        def log_message(self, fmt, *args):
            sys.stdout.write("%s %s\n" % (self.log_date_time_string(), fmt % args))
            sys.stdout.flush()

    return Gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", required=True, help="host:port to serve on")
    ap.add_argument("--upstream", default="127.0.0.1:8001", help="llama-server host:port")
    ap.add_argument("--auth-file", required=True, help="file holding user:pass")
    ap.add_argument("--health", default="/healthz=/health", help="PATH=UPSTREAM_PATH, open GET")
    ap.add_argument("--post", action="append", help="password-protected POST path (repeatable)")
    a = ap.parse_args()
    hp, _, hu = a.health.partition("=")
    health = (hp, hu or hp)
    posts = frozenset(a.post or ["/v1/chat/completions"])
    expected = open(a.auth_file).read().strip()
    if ":" not in expected:
        sys.exit("auth file must hold user:pass")
    lh, lp = a.listen.rsplit(":", 1)
    uh, up = a.upstream.rsplit(":", 1)
    srv = ThreadingHTTPServer((lh, int(lp)), make_handler((uh, int(up)), expected, health, posts))
    srv.daemon_threads = True
    print(f"gate on {a.listen} -> {a.upstream}: GET {health[0]}, POST {sorted(posts)}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
