"""Loopback-only HTTP adapter for the benchmark worker."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit

from datasets import encode, require, parse, LIMIT
from jobs import Lab, ROOT

WEB = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
       "/style.css": ("style.css", "text/css"), "/mark.svg": ("mark.svg", "image/svg+xml")}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, mime="application/json", name=None):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}.json"')
        self.end_headers()
        self.wfile.write(body)

    def route(self):
        lab = self.server.lab
        url = urlsplit(self.path)
        path = url.path
        if self.command == "GET":
            if path in WEB:
                filename, mime = WEB[path]
                return self.reply(200, (ROOT / "web" / filename).read_bytes(), mime)
            if path == "/api/state":
                return self.reply(200, encode(lab.state()))
            if match := re.fullmatch(r"/api/(datasets|runs)/([0-9a-f]{1,64})", path):
                kind, uid = match.groups()
                body = lab.manifest(uid) if kind == "datasets" else lab.report(uid)
                return self.reply(200, body, name=f"{kind}-{uid}" if url.query == "download" else None)
        else:
            require(self.headers.get("X-Benchmark") == "1" and self.headers.get_content_type() == "application/json",
                    "Expected JSON and X-Benchmark header.")
            length = int(self.headers.get("Content-Length", -1))
            require(0 < length <= LIMIT, "Send a JSON document up to 5 MB.")
            obj = parse(self.rfile.read(length))
            if path == "/api/datasets":
                result = lab.ingest(obj)
            elif path == "/api/runs":
                result = lab.submit(obj)
            elif match := re.fullmatch(r"/api/runs/([0-9]+)/([a-z]+)", path):
                result = lab.action(*match.groups())
            else:
                raise KeyError
            return self.reply(200, encode(result))
        raise KeyError

    def do_GET(self):
        try:
            self.route()
        except KeyError:
            self.reply(404, encode({"error": "Resource unavailable."}))
        except ValueError as exc:
            self.reply(400, encode({"error": str(exc)}))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self.server.handle_error(self.request, self.client_address)
            self.reply(500, encode({"error": "Server error. See the process log."}))

    do_POST = do_GET

    def log_message(self, *args):
        pass


def serve(directory, port, demo):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as http:
        http.lab = Lab(directory, demo)
        print(f"Visionbench running at http://127.0.0.1:{http.server_port}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            http.lab.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--state", type=Path, default=ROOT / ".state")
    cli.add_argument("--port", type=int, default=8765)
    cli.add_argument("--empty", action="store_true", help="Skip the first automatic Optdigits run")
    args = cli.parse_args()
    serve(args.state, args.port, not args.empty)
