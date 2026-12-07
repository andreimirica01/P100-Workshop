#!/usr/bin/env python3
"""Key gate for Inkling 2 Mini: listens where Strata did (0.0.0.0:8080) and passes requests that carry the server's
API key through to the ink2 server, which has no key of its own and listens on 127.0.0.1 only (default :8081).
So every client (OpenCode, Paperclip's Strata Worker, Javris, the switch page) keeps its URL and key, and nothing on the
LAN or the tailnet reaches the model without the key. `/health` stays open (the Pi's power panel, Homepage's dot).

Key: `Authorization: Bearer KEY` or `x-api-key: KEY`, compared in constant time with the key file (the same file Strata's
profile uses). Streams both ways (server-sent events for streamed answers), one request at a time is the engine's own limit.
Stdlib only.
"""
import argparse
import hmac
import http.client
import json
import socket
import socketserver
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "authorization", "x-api-key", "content-length"}
OPEN_PATHS = {"/health"}


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IP, getattr(socket, "IP_FREEBIND", 15), 1)
        except OSError:
            pass
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def make_handler(key, up_host, up_port):
    class Gate(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"          # the body ends when the connection closes: fine for streamed answers
        server_version = "inkling-gate/1.0"

        def log_message(self, *a):
            pass

        def _deny(self, code, msg):
            body = ('{"error": {"message": "%s", "type": "authentication_error"}}' % msg).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _allowed(self):
            if self.path.split("?", 1)[0] in OPEN_PATHS:
                return True
            got = self.headers.get("Authorization", "")
            got = got[7:].strip() if got.lower().startswith("bearer ") else self.headers.get("x-api-key", "").strip()
            return bool(got) and hmac.compare_digest(got.encode(), key.encode())

        def _body(self):
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                parts = []
                while True:
                    size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                    if size == 0:
                        self.rfile.readline()
                        break
                    parts.append(self.rfile.read(size))
                    self.rfile.readline()
                return b"".join(parts)
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else None

        def _health(self):
            """ink2's /health says only {"status": "ok"}; add what Strata's says (loaded, model), which the Pi's power
            panel and the switch page read."""
            up = http.client.HTTPConnection(up_host, up_port, timeout=5)
            try:
                up.request("GET", "/health")
                r = up.getresponse()
                d = json.loads(r.read() or b"{}")
                code = r.status
            except (OSError, ValueError):
                code, d = 503, {"status": "starting"}
            finally:
                up.close()
            if code == 200 and d.get("status") == "ok":
                d.update(loaded=True, model="inkling2-mini", service="ink2", api_key=True)
            body = json.dumps(d).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _proxy(self):
            if self.command == "GET" and self.path.split("?", 1)[0] == "/health":
                return self._health()
            if not self._allowed():
                return self._deny(401, "missing or wrong API key")
            body = self._body()
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
            if body is not None:
                headers["Content-Length"] = str(len(body))
            up = http.client.HTTPConnection(up_host, up_port, timeout=3600)
            try:
                up.request(self.command, self.path, body=body, headers=headers)
                r = up.getresponse()
            except OSError as e:
                return self._deny(503, f"Inkling is not answering ({type(e).__name__}): starting or stopped")
            try:
                self.send_response(r.status, r.reason)
                for k, v in r.getheaders():
                    if k.lower() not in HOP:
                        self.send_header(k, v)
                self.end_headers()
                while True:
                    chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass                            # the client went away
            finally:
                up.close()

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _proxy

        def do_HEAD(self):
            self._proxy()

    return Gate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--upstream", default="127.0.0.1:8081")
    ap.add_argument("--key-file", default=str(Path.home() / "strata-api-key.txt"))
    a = ap.parse_args()
    key = Path(a.key_file).read_text().strip()
    if len(key) < 16:
        raise SystemExit("the API key file looks wrong (shorter than 16 characters)")
    host, port = a.upstream.rsplit(":", 1)
    srv = Server((a.bind, a.port), make_handler(key, host, int(port)))
    print(f"inkling gate: {a.bind}:{a.port} -> {a.upstream}, API key required (except /health)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
