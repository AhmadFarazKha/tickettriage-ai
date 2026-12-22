"""Real web app on the Python standard library http.server (no framework).

Honest stack note: FastAPI/Flask are not available in this environment, so the
backend is stdlib http.server with a vanilla JS frontend. The API contract
(POST /api/triage, GET /api/health, GET /api/stats) is framework-shaped on
purpose so it can move to FastAPI + React without changing clients.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import TriageEngine

STATIC = Path(__file__).parent / "static" / "index.html"
ENGINE = TriageEngine()


def handle_health(engine: TriageEngine = ENGINE) -> tuple[int, dict]:
    return 200, {"status": "ok", "service": "tickettriage-ai",
                 "kb_articles": len(engine.kb), "categories": list(engine.classifier.classes)}


def handle_stats(engine: TriageEngine = ENGINE) -> tuple[int, dict]:
    return 200, engine.stats()


def handle_triage(payload, engine: TriageEngine = ENGINE) -> tuple[int, dict]:
    if not isinstance(payload, dict):
        return 400, {"error": "JSON object with subject and body is required"}
    subject, body = payload.get("subject", ""), payload.get("body", "")
    if not isinstance(subject, str) or not isinstance(body, str):
        return 400, {"error": "subject and body must be strings"}
    if not subject.strip() and not body.strip():
        return 400, {"error": "subject or body is required"}
    if len(subject) > 500 or len(body) > 10000:
        return 413, {"error": "subject (<=500) or body (<=10000) too long"}
    return 200, engine.triage(subject, body)


class Handler(BaseHTTPRequestHandler):
    server_version = "TicketTriageAI/1.0"

    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802 - http.server API
        if self.path in ("/", "/index.html"):
            raw = STATIC.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif self.path == "/api/health":
            self._send_json(*handle_health())
        elif self.path == "/api/stats":
            self._send_json(*handle_stats())
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path != "/api/triage":
            self._send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self._send_json(400, {"error": "invalid JSON"})
            return
        self._send_json(*handle_triage(payload))

    def log_message(self, fmt, *args):  # keep console clean
        pass


def serve(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="TicketTriage AI web app (stdlib http.server)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    httpd = serve(args.host, args.port)
    print(f"TicketTriage AI running at http://{args.host}:{args.port}/  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.shutdown()


if __name__ == "__main__":
    main()
