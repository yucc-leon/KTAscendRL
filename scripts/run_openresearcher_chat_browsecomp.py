#!/usr/bin/env python3
"""Run BrowseComp with OpenResearcher browser tools and a chat-completions model.

This is a compatibility runner for local OpenAI-compatible chat servers. It keeps
OpenResearcher's browser backend, tool schema, turn budget, and JSONL output
shape, but replaces the upstream /v1/completions + tokenizer path with native
/v1/chat/completions tool calls.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import datetime as dt
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import httpx
from openai_harmony import Author, Message, Role, TextContent


DEFAULT_DATASET_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"
OPENRESEARCHER_DIR = Path(__file__).resolve().parents[1] / "external" / "OpenResearcher"

if str(OPENRESEARCHER_DIR) not in sys.path:
    sys.path.insert(0, str(OPENRESEARCHER_DIR))

from browser import BrowserTool, LocalServiceBrowserBackend, SerperServiceBrowserBackend  # noqa: E402


DEVELOPER_CONTENT = """
You are a helpful assistant and harmless assistant.

You will be able to use a set of browsering tools to answer user queries.

Tool for browsing.
The `cursor` appears in brackets before each browsing display: `[{cursor}]`.
Cite information from the tool using the following format:
`【{cursor}†L{line_start}(-L{line_end})?】`, for example: `` or ``.
Do not quote more than 10 words directly from the tool output.
sources=web
""".strip()

TOOL_CONTENT = """
[
  {
    "type": "function",
    "function": {
      "name": "browser.search",
      "description": "Searches for information related to a query and displays top N results. Returns a list of search results with titles, URLs, and summaries.",
      "parameters": {
        "type": "object",
        "properties": {
          "query": {"type": "string", "description": "The search query string"},
          "topn": {"type": "integer", "description": "Number of results to display", "default": 10}
        },
        "required": ["query"]
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "browser.open",
      "description": "Opens a link from the current page or a fully qualified URL. Can scroll to a specific location and display a specific number of lines. Valid link ids are displayed with the formatting: 【{id}†.*】.",
      "parameters": {
        "type": "object",
        "properties": {
          "id": {"type": ["integer", "string"], "description": "Link id from current page or fully qualified URL", "default": -1},
          "cursor": {"type": "integer", "description": "Page cursor to operate on", "default": -1},
          "loc": {"type": "integer", "description": "Starting line number", "default": -1},
          "num_lines": {"type": "integer", "description": "Number of lines to display", "default": -1},
          "view_source": {"type": "boolean", "description": "Whether to view page source", "default": false},
          "source": {"type": "string", "description": "The source identifier, e.g. web"}
        },
        "required": []
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "browser.find",
      "description": "Finds exact matches of a pattern in the current page or a specified page by cursor.",
      "parameters": {
        "type": "object",
        "properties": {
          "pattern": {"type": "string", "description": "The exact text pattern to search for"},
          "cursor": {"type": "integer", "description": "Page cursor to search in", "default": -1}
        },
        "required": ["pattern"]
      }
    }
  }
]
""".strip()


def build_tools(tool_name_style: str) -> list[dict[str, Any]]:
    tools = json.loads(TOOL_CONTENT)
    if tool_name_style == "openresearcher":
        return tools
    if tool_name_style != "flat":
        raise ValueError(f"Unknown tool name style: {tool_name_style}")
    name_map = {
        "browser.search": "browser_search",
        "browser.open": "browser_open",
        "browser.find": "browser_find",
    }
    for tool in tools:
        function = tool.get("function") or {}
        function["name"] = name_map.get(function.get("name"), function.get("name"))
    return tools


class BrowserPool:
    def __init__(self, search_url: str | None, browser_backend: str) -> None:
        self.search_url = search_url
        self.browser_backend = browser_backend
        self.sessions: dict[Any, BrowserTool] = {}

    def init_session(self, qid: Any) -> None:
        if self.browser_backend == "serper":
            backend = SerperServiceBrowserBackend()
        else:
            backend = LocalServiceBrowserBackend(base_url=self.search_url)
        self.sessions[qid] = BrowserTool(backend=backend)

    async def call_tool(self, qid: Any, tool_name: str, tool_args: dict[str, Any]) -> str:
        tool = self.sessions[qid]
        flat_map = {"browser_search": "search", "browser_open": "open", "browser_find": "find"}
        actual_name = flat_map.get(tool_name, tool_name)
        actual_name = actual_name.split(".", 1)[1] if actual_name.startswith("browser.") else actual_name
        recipient_map = {"search": "browser.search", "find": "browser.find", "open": "browser.open"}
        recipient = recipient_map.get(actual_name.lower())
        if not recipient:
            return f"Unknown browser tool: {tool_name}"

        msg = Message.from_role_and_content(Role.ASSISTANT, TextContent(text=json.dumps(tool_args, ensure_ascii=False)))
        msg.recipient = recipient

        results = []
        async for result_msg in tool.process(msg):
            results.append(result_msg)
        return extract_harmony_text(results)

    def cleanup(self, qid: Any) -> None:
        self.sessions.pop(qid, None)


def extract_harmony_text(messages: list[Message]) -> str:
    chunks: list[str] = []
    for msg in messages:
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            for item in content:
                text = getattr(item, "text", None)
                if text is not None:
                    chunks.append(text)
        text = getattr(content, "text", None)
        if text is not None:
            chunks.append(text)
    return "\n".join(chunks)


def derive_key(password: str, length: int) -> bytes:
    key = hashlib.sha256(password.encode()).digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    key = derive_key(password, len(encrypted))
    return bytes(a ^ b for a, b in zip(encrypted, key)).decode("utf-8")


def load_browsecomp_rows(dataset_url: str, dataset_file: str | None) -> list[dict[str, Any]]:
    if dataset_file:
        with open(dataset_file, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        with urllib.request.urlopen(dataset_url, timeout=60) as response:
            rows = list(csv.DictReader(response.read().decode("utf-8").splitlines()))

    records = []
    for idx, row in enumerate(rows):
        question = decrypt(row["problem"], row["canary"])
        answer = decrypt(row["answer"], row["canary"])
        records.append({"qid": idx, "question": question, "answer": answer})
    return records


def openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    api_messages = []
    for msg in messages:
        item = {"role": msg.get("role", "user"), "content": msg.get("content") or ""}
        if msg.get("tool_calls"):
            item["tool_calls"] = msg["tool_calls"]
        if msg.get("tool_call_id"):
            item["tool_call_id"] = msg["tool_call_id"]
        api_messages.append(item)
    return api_messages


def normalize_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for call in tool_calls:
        function = call.get("function") or {}
        normalized.append(
            {
                "id": call.get("id") or f"call_{len(normalized)}",
                "type": call.get("type") or "function",
                "function": {
                    "name": function.get("name") or "",
                    "arguments": function.get("arguments") or "{}",
                },
            }
        )
    return normalized


async def chat_completion(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    response = await client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"HTTP {response.status_code} from chat/completions: {response.text[:2000]}") from exc
    return response.json()


async def run_one(
    item: dict[str, Any],
    *,
    client: httpx.AsyncClient,
    browser_pool: BrowserPool,
    base_url: str,
    api_key: str,
    model: str,
    max_rounds: int,
    max_tokens: int,
    temperature: float,
    top_p: float | None,
    chat_template_enable_thinking: bool | None,
    append_answer_format: bool,
    force_initial_search: bool,
    tool_name_style: str,
) -> dict[str, Any]:
    qid = item["qid"]
    browser_pool.init_session(qid)
    system_prompt = DEVELOPER_CONTENT + f"\n\nToday's date: {dt.datetime.now().strftime('%Y-%m-%d')}"
    question = item["question"]
    if force_initial_search:
        question += (
            "\n\nThis is a browsing benchmark. You must use browser.search at least once before "
            "providing a final answer, then use browser.open and browser.find as needed to verify evidence."
        )
    if append_answer_format:
        question += (
            "\n\nRespond with:\n"
            "Explanation: {brief evidence-based explanation}\n"
            "Exact Answer: {succinct final answer}\n"
            "Confidence: {0-100%}"
        )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    tools = build_tools(tool_name_style)
    tool_trace: list[dict[str, Any]] = []
    t0 = time.time()

    try:
        for round_num in range(1, max_rounds + 1):
            payload: dict[str, Any] = {
                "model": model,
                "messages": openai_messages(messages),
                "tools": tools,
                "tool_choice": "auto",
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if top_p is not None:
                payload["top_p"] = top_p
            if chat_template_enable_thinking is not None:
                payload["chat_template_kwargs"] = {"enable_thinking": chat_template_enable_thinking}

            data = await chat_completion(client, base_url=base_url, api_key=api_key, payload=payload)
            choice = data["choices"][0]
            assistant = choice.get("message") or {}
            content = assistant.get("content") or ""
            raw_tool_calls = assistant.get("tool_calls") or []
            tool_calls = normalize_tool_calls(raw_tool_calls)

            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls if tool_calls else None,
                }
            )
            if not tool_calls:
                break

            for tool_call in tool_calls:
                function = tool_call["function"]
                name = function.get("name") or ""
                try:
                    args = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    result = await browser_pool.call_tool(qid, name, args)
                except Exception as exc:
                    result = f"Error executing {name}: {type(exc).__name__}: {exc}"
                tool_trace.append({"round": round_num, "tool": name, "args": args, "chars": len(result)})
                messages.append({"role": "tool", "tool_call_id": tool_call["id"], "content": result})
        else:
            messages.append(
                {
                    "role": "user",
                    "content": "Stop browsing and provide your final answer now.",
                }
            )
            payload = {
                "model": model,
                "messages": openai_messages(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if chat_template_enable_thinking is not None:
                payload["chat_template_kwargs"] = {"enable_thinking": chat_template_enable_thinking}
            data = await chat_completion(client, base_url=base_url, api_key=api_key, payload=payload)
            messages.append({"role": "assistant", "content": data["choices"][0]["message"].get("content") or ""})

        rec = item.copy()
        rec.update(
            {
                "messages": messages,
                "latency_s": time.time() - t0,
                "error": None,
                "attempts": 1,
                "status": "success",
                "tool_trace": tool_trace,
            }
        )
        return rec
    except Exception:
        import traceback

        rec = item.copy()
        rec.update(
            {
                "messages": messages,
                "latency_s": time.time() - t0,
                "error": traceback.format_exc(),
                "attempts": 1,
                "status": "fail",
                "tool_trace": tool_trace,
            }
        )
        return rec
    finally:
        browser_pool.cleanup(qid)


async def amain() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--dataset-url", default=DEFAULT_DATASET_URL)
    parser.add_argument("--dataset-file")
    parser.add_argument("--browser-backend", choices=["serper", "local"], default="serper")
    parser.add_argument("--search-url", default="http://localhost:8000")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--chat-template-enable-thinking", choices=["true", "false", "unset"], default="false")
    parser.add_argument("--append-answer-format", action="store_true")
    parser.add_argument(
        "--force-initial-search",
        action="store_true",
        help="Append an instruction requiring at least one browser.search call before answering.",
    )
    parser.add_argument(
        "--tool-name-style",
        choices=["openresearcher", "flat"],
        default="openresearcher",
        help="Use OpenResearcher dotted tool names or provider-compatible flat names.",
    )
    args = parser.parse_args()

    enable_thinking = None
    if args.chat_template_enable_thinking != "unset":
        enable_thinking = args.chat_template_enable_thinking == "true"

    rows = load_browsecomp_rows(args.dataset_url, args.dataset_file)
    selected = rows[args.start_index : args.start_index + args.limit]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_path = output_dir / "node_0_shard_0.jsonl"

    done = set()
    if shard_path.exists():
        with shard_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["qid"])
                except Exception:
                    pass
    selected = [item for item in selected if item["qid"] not in done]
    print(f"Loaded {len(rows)} BrowseComp rows; selected {len(selected)} pending rows")

    browser_pool = BrowserPool(search_url=args.search_url, browser_backend=args.browser_backend)
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=600.0) as client:
        async def guarded(item: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                return await run_one(
                    item,
                    client=client,
                    browser_pool=browser_pool,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    max_rounds=args.max_rounds,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    chat_template_enable_thinking=enable_thinking,
                    append_answer_format=args.append_answer_format,
                    force_initial_search=args.force_initial_search,
                    tool_name_style=args.tool_name_style,
                )

        tasks = [asyncio.create_task(guarded(item)) for item in selected]
        with shard_path.open("a", encoding="utf-8") as out:
            for fut in asyncio.as_completed(tasks):
                record = await fut
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                print(
                    f"qid={record['qid']} status={record['status']} "
                    f"tools={len(record.get('tool_trace') or [])} latency={record['latency_s']:.1f}s"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
