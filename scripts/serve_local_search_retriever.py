#!/usr/bin/env python3
"""Serve a tiny Search-R1-compatible retrieval API over local JSONL docs."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in TOKEN_RE.finditer(text)]


class LocalRetriever:
    def __init__(self, docs: list[dict[str, Any]]):
        self.docs = docs
        self.doc_terms = [
            Counter(tokenize(f"{doc.get('title', '')} {doc.get('content', doc.get('contents', ''))}")) for doc in docs
        ]

    def search(self, query: str, topk: int) -> list[dict[str, Any]]:
        query_terms = Counter(tokenize(query))
        scored = []
        for idx, terms in enumerate(self.doc_terms):
            overlap = sum(min(count, terms.get(term, 0)) for term, count in query_terms.items())
            if overlap:
                scored.append((overlap, idx))
        scored.sort(key=lambda item: (-item[0], self.docs[item[1]].get("doc_id", item[1])))

        results = []
        for score, idx in scored[:topk]:
            doc = self.docs[idx]
            title = doc.get("title") or doc.get("doc_id") or str(idx)
            content = doc.get("content", doc.get("contents", ""))
            results.append(
                {
                    "document": {
                        "id": doc.get("doc_id", str(idx)),
                        "contents": f"{title}\n{content}",
                        "metadata": doc.get("metadata", {}),
                    },
                    "score": float(score),
                }
            )
        return results


class RetrieveHandler(BaseHTTPRequestHandler):
    retriever: LocalRetriever
    default_topk: int

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.server.log_requests:  # type: ignore[attr-defined]
            super().log_message(fmt, *args)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in {"/", "/health"}:
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown path: {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/retrieve":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown path: {self.path}"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            queries = payload.get("queries")
            if not isinstance(queries, list) or not all(isinstance(query, str) for query in queries):
                raise ValueError("'queries' must be a list of strings")
            topk = int(payload.get("topk") or self.default_topk)
            result = [self.retriever.search(query, topk=topk) for query in queries]
            self._send_json(HTTPStatus.OK, {"result": result})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a local JSONL corpus through a Search-R1-like /retrieve API.")
    parser.add_argument("--docs", type=Path, default=Path("data/local_search_smoke/docs.jsonl"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--log-requests", action="store_true")
    args = parser.parse_args()

    docs = load_jsonl(args.docs)
    handler_cls = RetrieveHandler
    handler_cls.retriever = LocalRetriever(docs)
    handler_cls.default_topk = args.topk

    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    server.log_requests = args.log_requests  # type: ignore[attr-defined]
    print(f"Serving {len(docs)} docs at http://{args.host}:{args.port}/retrieve", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
