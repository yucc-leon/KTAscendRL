#!/usr/bin/env python3
"""Small OpenAI-compatible round-robin proxy for non-streaming eval traffic.

The proxy intentionally uses only the Python standard library so it can run in
the same serving container without installing nginx, haproxy, or aiohttp.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Iterable


HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
}


class BackendPool:
    def __init__(self, backends: Iterable[str]) -> None:
        self.backends = [backend.rstrip("/") for backend in backends]
        if not self.backends:
            raise ValueError("at least one backend is required")
        self._lock = threading.Lock()
        self._cursor = 0

    def ordered(self, prefer_first: bool = False) -> list[str]:
        if prefer_first:
            return list(self.backends)
        with self._lock:
            start = self._cursor
            self._cursor = (self._cursor + 1) % len(self.backends)
        return self.backends[start:] + self.backends[:start]


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "OpenAIRoundRobinProxy/0.1"
    pool: BackendPool
    request_timeout: float

    def do_GET(self) -> None:  # noqa: N802
        self._proxy()

    def do_POST(self) -> None:  # noqa: N802
        self._proxy()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._proxy()

    def log_message(self, fmt: str, *args: object) -> None:
        logging.info("%s - %s", self.client_address[0], fmt % args)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("content-length", "0"))
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _proxy(self) -> None:
        body = self._read_body()
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in HOP_BY_HOP_HEADERS and key.lower() != "host"
        }
        prefer_first = self.command == "GET" and self.path.rstrip("/") == "/v1/models"
        last_error = None

        for backend in self.pool.ordered(prefer_first=prefer_first):
            target = self._target_url(backend)
            request = urllib.request.Request(target, data=body if self.command != "GET" else None, headers=headers, method=self.command)
            try:
                with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
                    response_body = response.read()
                    self.send_response(response.status)
                    for key, value in response.headers.items():
                        if key.lower() not in HOP_BY_HOP_HEADERS:
                            self.send_header(key, value)
                    self.send_header("x-openai-proxy-backend", backend)
                    self.send_header("content-length", str(len(response_body)))
                    self.end_headers()
                    self.wfile.write(response_body)
                    return
            except urllib.error.HTTPError as error:
                error_body = error.read()
                if 400 <= error.code < 500:
                    self.send_response(error.code)
                    for key, value in error.headers.items():
                        if key.lower() not in HOP_BY_HOP_HEADERS:
                            self.send_header(key, value)
                    self.send_header("x-openai-proxy-backend", backend)
                    self.send_header("content-length", str(len(error_body)))
                    self.end_headers()
                    self.wfile.write(error_body)
                    return
                last_error = f"{backend}: HTTP {error.code}: {error_body[:200]!r}"
                logging.warning("backend failed: %s", last_error)
            except Exception as error:  # noqa: BLE001
                last_error = f"{backend}: {type(error).__name__}: {error}"
                logging.warning("backend failed: %s", last_error)

        payload = json.dumps({"error": {"message": f"all backends failed; last_error={last_error}", "type": "proxy_error"}}).encode()
        self.send_response(502)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _target_url(self, backend: str) -> str:
        path = self.path
        if backend.endswith("/v1"):
            if path == "/v1":
                path = ""
            elif path.startswith("/v1/"):
                path = path[3:]
        elif not path.startswith("/"):
            path = f"/{path}"
        return f"{backend}{path}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=30141)
    parser.add_argument("--backend", action="append", required=True, help="Backend base URL, for example http://127.0.0.1:30151/v1")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    ProxyHandler.pool = BackendPool(args.backend)
    ProxyHandler.request_timeout = args.timeout
    server = ThreadingHTTPServer((args.host, args.port), ProxyHandler)

    def shutdown(_signum: int, _frame: object) -> None:
        logging.info("shutting down")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    logging.info("listening on http://%s:%s with backends=%s", args.host, args.port, args.backend)
    server.serve_forever()


if __name__ == "__main__":
    main()
