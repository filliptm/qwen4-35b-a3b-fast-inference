#!/usr/bin/env python3
"""Zero-dependency web UI & streaming proxy for Qwen4-35B-A3B.

Serves ui/index.html on 0.0.0.0:30080, exposes /api/status (model + GPU telemetry),
and transparently proxies /v1/* (including SSE streaming) to the local inference engine.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import subprocess
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
UPSTREAM_HOST = os.environ.get("QWEN4_UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.environ.get("QWEN4_UPSTREAM_PORT", "30000"))


def get_gpu_telemetry() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8", errors="replace").strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "vram_used_mib": float(parts[1]),
            "vram_total_mib": float(parts[2]),
            "gpu_util_pct": float(parts[3]),
            "power_w": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else None,
            "temp_c": float(parts[5]) if len(parts) > 5 and parts[5] not in ("N/A", "[N/A]", "") else None,
        }
    except Exception as e:
        return {"error": str(e)}


def get_upstream_models() -> tuple[bool, list[str]]:
    conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=3)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read()
        if resp.status == 200:
            data = json.loads(body.decode("utf-8", errors="replace"))
            models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
            return True, models
        return False, []
    except Exception:
        return False, []
    finally:
        conn.close()


class Qwen4UIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        # Keep logs concise
        pass

    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_index(self) -> None:
        html = (UI_DIR / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html)

    def _proxy_v1(self, method: str) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else None

        fwd_headers = {}
        for k in ("Content-Type", "Authorization", "Accept"):
            if k in self.headers:
                fwd_headers[k] = self.headers[k]
        if body is not None:
            fwd_headers["Content-Length"] = str(len(body))

        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=600)
        try:
            conn.request(method, self.path, body=body, headers=fwd_headers)
            resp = conn.getresponse()

            self.send_response(resp.status, resp.reason)
            ct = resp.getheader("Content-Type", "application/octet-stream")
            self.send_header("Content-Type", ct)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")

            is_stream = "text/event-stream" in ct.lower()
            if is_stream:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while True:
                    chunk = resp.read(1024)
                    if not chunk:
                        break
                    self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                data = resp.read()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        except BrokenPipeError:
            pass
        except Exception as e:
            try:
                self._send_json(502, {"error": f"Upstream error: {e}"})
            except Exception:
                pass
        finally:
            conn.close()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._serve_index()
        elif path == "/api/status":
            ok, models = get_upstream_models()
            self._send_json(200, {
                "healthy": ok,
                "models": models,
                "active_model": models[0] if models else None,
                "upstream": f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}",
                "gpu": get_gpu_telemetry(),
            })
        elif path.startswith("/v1/"):
            self._proxy_v1("GET")
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith("/v1/"):
            self._proxy_v1("POST")
        else:
            self._send_json(404, {"error": "Not found"})


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Web UI Server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=30080)
    args = ap.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Qwen4UIHandler)
    print(f"Qwen4 UI listening on http://{args.host}:{args.port} -> upstream http://{UPSTREAM_HOST}:{UPSTREAM_PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
