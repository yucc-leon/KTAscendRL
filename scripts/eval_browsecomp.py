#!/usr/bin/env python3
"""Run BrowseComp with a small, dependency-light harness.

The official BrowseComp reference lives in openai/simple-evals. This runner keeps
the same prompt/decryption/grading shape, while adding a CLI that works in this
repo's cluster scripts and avoids writing benchmark questions or answers unless
explicitly requested.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import time
import html
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_DATASET_URL = "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"
DEFAULT_SCORER_MODEL = "gpt-4.1-2025-04-14"
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

QUERY_TEMPLATE = """
{Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:
extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available.
""".strip()


def derive_key(password: str, length: int) -> bytes:
    hasher = hashlib.sha256()
    hasher.update(password.encode())
    key = hasher.digest()
    return key * (length // len(key)) + key[: length % len(key)]


def decrypt(ciphertext_b64: str, password: str) -> str:
    encrypted = base64.b64decode(ciphertext_b64)
    key = derive_key(password, len(encrypted))
    decrypted = bytes(a ^ b for a, b in zip(encrypted, key))
    return decrypted.decode()


def load_rows(dataset_url: str, dataset_file: str | None) -> list[dict[str, str]]:
    if dataset_file:
        with open(dataset_file, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    with urllib.request.urlopen(dataset_url, timeout=60) as response:
        text = response.read().decode("utf-8")
    return list(csv.DictReader(text.splitlines()))


def sample_rows(
    rows: list[dict[str, str]],
    limit: int | None,
    seed: int,
    sample_mode: str = "random",
    start_index: int = 0,
) -> list[tuple[int, dict[str, str]]]:
    indexed = list(enumerate(rows))
    if start_index < 0:
        raise ValueError("--start-index must be non-negative")
    if start_index:
        indexed = indexed[start_index:]
    if limit is None:
        return indexed
    if limit < 0:
        raise ValueError("--limit must be non-negative")
    if sample_mode == "first":
        return indexed[:limit]
    if sample_mode != "random":
        raise ValueError(f"Unknown sample mode: {sample_mode}")
    rng = random.Random(seed)
    return rng.sample(indexed, min(limit, len(indexed)))


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], retries: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(min(60, 2**attempt))
                continue
            raise RuntimeError(f"HTTP {exc.code} from {url}: {error_body}") from exc
        except urllib.error.URLError as exc:
            if attempt < retries:
                time.sleep(min(60, 2**attempt))
                continue
            raise RuntimeError(f"Request failed for {url}: {exc}") from exc
    raise RuntimeError(f"Request failed for {url}")


def get_text(url: str, retries: int, timeout: int = 30) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
                charset = response.headers.get_content_charset() or "utf-8"
                return raw.decode(charset, errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(min(60, 2**attempt))
                continue
            body = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
        except urllib.error.URLError as exc:
            if attempt < retries:
                time.sleep(min(60, 2**attempt))
                continue
            raise RuntimeError(f"Request failed for {url}: {exc}") from exc
    raise RuntimeError(f"Request failed for {url}")


def html_to_text(html: str, max_chars: int) -> str:
    html = re.sub(r"(?is)<(script|style|noscript|svg).*?</\1>", " ", html)
    html = re.sub(r"(?is)<br\s*/?>", "\n", html)
    html = re.sub(r"(?is)</(p|div|li|tr|h[1-6])>", "\n", html)
    text = re.sub(r"(?is)<[^>]+>", " ", html)
    text = (
        text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()[:max_chars]


def normalize_result_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    if parsed.netloc.endswith("duckduckgo.com") and "uddg" in query:
        return query["uddg"][0]
    return url


def url_matches_skip_domains(url: str, skip_domains: set[str]) -> bool:
    if not skip_domains:
        return False
    netloc = urllib.parse.urlparse(url).netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return any(netloc == domain or netloc.endswith(f".{domain}") for domain in skip_domains)


def web_search(
    query: str,
    max_results: int,
    retries: int,
    provider: str = "bing_rss",
    serper_api_key: str | None = None,
    serper_base_url: str = "https://google.serper.dev",
    search_cache: "SearchCache | None" = None,
) -> list[dict[str, str]]:
    cache_key = {
        "provider": provider,
        "query": query,
        "max_results": max_results,
        "serper_base_url": serper_base_url if provider == "serper" else "",
    }
    if search_cache is not None:
        cached = search_cache.get(cache_key)
        if cached is not None:
            return cached

    if provider == "serper":
        results = serper_search(
            query,
            max_results=max_results,
            retries=retries,
            api_key=serper_api_key or "",
            base_url=serper_base_url,
        )
    else:
        if provider not in {"bing_rss", "free"}:
            raise ValueError(f"Unknown search provider: {provider}")
        results = bing_rss_search(query, max_results=max_results, retries=retries)
        if not results:
            results = duckduckgo_html_search(query, max_results=max_results, retries=retries)

    if search_cache is not None:
        search_cache.set(cache_key, results)
    return results


class SearchCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS search_cache (
                cache_key TEXT PRIMARY KEY,
                created_at REAL NOT NULL,
                response_json TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    @staticmethod
    def make_key(parts: dict[str, Any]) -> str:
        return json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    def get(self, parts: dict[str, Any]) -> list[dict[str, str]] | None:
        row = self.conn.execute(
            "SELECT response_json FROM search_cache WHERE cache_key = ?",
            (self.make_key(parts),),
        ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        if isinstance(data, list):
            return data
        return None

    def set(self, parts: dict[str, Any], results: list[dict[str, str]]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO search_cache(cache_key, created_at, response_json) VALUES (?, ?, ?)",
            (self.make_key(parts), time.time(), json.dumps(results, ensure_ascii=False)),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def serper_search(
    query: str,
    max_results: int,
    retries: int,
    api_key: str,
    base_url: str,
) -> list[dict[str, str]]:
    if not api_key:
        raise ValueError("SERPER_API_KEY or --serper-api-key must be set when --search-provider=serper")
    data = post_json(
        f"{base_url.rstrip('/')}/search",
        {
            "X-API-KEY": api_key,
            "Content-Type": "application/json",
        },
        {"q": query, "num": max_results},
        retries,
    )
    results: list[dict[str, str]] = []
    for item in data.get("organic", []) or []:
        title = str(item.get("title") or "")
        link = str(item.get("link") or "")
        snippet = str(item.get("snippet") or "")
        if title and link:
            results.append({"title": title, "url": link, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def bing_rss_search(query: str, max_results: int, retries: int) -> list[dict[str, str]]:
    url = "https://www.bing.com/search?" + urllib.parse.urlencode({"format": "rss", "q": query})
    xml = get_text(url, retries=retries, timeout=30)
    results: list[dict[str, str]] = []
    for item in re.findall(r"(?is)<item>(.*?)</item>", xml):
        title = re.search(r"(?is)<title>(.*?)</title>", item)
        link = re.search(r"(?is)<link>(.*?)</link>", item)
        description = re.search(r"(?is)<description>(.*?)</description>", item)
        if not title or not link:
            continue
        results.append(
            {
                "title": html.unescape(html_to_text(title.group(1), 300)),
                "url": html.unescape(html_to_text(link.group(1), 2000)),
                "snippet": html.unescape(html_to_text(description.group(1), 800)) if description else "",
            }
        )
        if len(results) >= max_results:
            break
    return results


def duckduckgo_html_search(query: str, max_results: int, retries: int) -> list[dict[str, str]]:
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    html = get_text(url, retries=retries, timeout=30)
    pattern = re.compile(
        r'<a[^>]+class="result__a"[^>]+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>.*?'
        r'<a[^>]+class="result__snippet"[^>]*>(?P<snippet>.*?)</a>',
        flags=re.IGNORECASE | re.DOTALL,
    )
    results: list[dict[str, str]] = []
    for match in pattern.finditer(html):
        href = normalize_result_url(html.unescape(match.group("href")))
        title = html.unescape(html_to_text(match.group("title"), 300))
        snippet = html.unescape(html_to_text(match.group("snippet"), 800))
        if not href or not title:
            continue
        results.append({"title": title, "url": href, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def open_url(url: str, max_chars: int, retries: int) -> dict[str, str]:
    reader_url = f"https://r.jina.ai/{url}"
    try:
        text = get_text(reader_url, retries=retries, timeout=45)
        if text.strip():
            return {"url": url, "text": text.strip()[:max_chars]}
    except Exception:
        pass
    page_html = get_text(url, retries=retries, timeout=45)
    return {"url": url, "text": html_to_text(page_html, max_chars)}


def extract_response_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]

    chunks: list[str] = []
    for item in data.get("output", []) or []:
        if item.get("type") == "message":
            for content in item.get("content", []) or []:
                text = content.get("text")
                if isinstance(text, str):
                    chunks.append(text)
    if chunks:
        return "\n".join(chunks)

    choices = data.get("choices")
    if choices:
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content
    return json.dumps(data, ensure_ascii=False)


def call_responses_api(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float | None,
    top_p: float | None,
    max_output_tokens: int | None,
    with_web_search: bool,
    web_search_tool: str,
    retries: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "input": prompt,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if max_output_tokens is not None:
        payload["max_output_tokens"] = max_output_tokens
    if with_web_search:
        payload["tools"] = [{"type": web_search_tool}]
        payload["tool_choice"] = "auto"

    data = post_json(
        f"{base_url.rstrip('/')}/responses",
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload,
        retries,
    )
    return {
        "text": extract_response_text(data),
        "raw_id": data.get("id"),
        "usage": data.get("usage"),
        "tool_calls": sum(1 for item in data.get("output", []) or [] if str(item.get("type", "")).startswith("web_search")),
    }


def call_chat_api(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float | None,
    top_p: float | None,
    max_output_tokens: int | None,
    chat_template_enable_thinking: bool | None,
    retries: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if chat_template_enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": chat_template_enable_thinking}
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if max_output_tokens is not None:
        payload["max_tokens"] = max_output_tokens

    data = post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload,
        retries,
    )
    return {
        "text": extract_response_text(data),
        "raw_id": data.get("id"),
        "usage": data.get("usage"),
        "tool_calls": 0,
    }


def extract_chat_message(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices") or []
    if not choices:
        return {}
    return choices[0].get("message") or {}


def call_chat_messages_api(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    temperature: float | None,
    top_p: float | None,
    max_output_tokens: int | None,
    chat_template_enable_thinking: bool | None,
    retries: int,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if chat_template_enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": chat_template_enable_thinking}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if temperature is not None:
        payload["temperature"] = temperature
    if top_p is not None:
        payload["top_p"] = top_p
    if max_output_tokens is not None:
        payload["max_tokens"] = max_output_tokens

    return post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload,
        retries,
    )


def browse_agent_tools(allow_search: bool = True) -> list[dict[str, Any]]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": (
                    "Search the public web for pages relevant to the question. "
                    "Use this to find candidate pages, then call visit to read the strongest sources."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "visit",
                "description": "Open a URL from search results and return readable page text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                    },
                    "required": ["url"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "find_text",
                "description": "Find a phrase in the text of pages that have already been opened.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "url": {
                            "type": "string",
                            "description": "Optional URL to restrict the search to one opened page.",
                        },
                    },
                    "required": ["pattern"],
                },
            },
        },
    ]
    if not allow_search:
        tools = [tool for tool in tools if tool["function"]["name"] != "search"]
    return tools


def find_in_open_pages(
    pages: dict[str, str],
    pattern: str,
    url: str | None,
    max_matches: int = 8,
    context_chars: int = 350,
) -> dict[str, Any]:
    if not pattern:
        return {"matches": [], "error": "empty pattern"}

    candidates = {url: pages.get(url, "")} if url else pages
    pattern_lower = pattern.lower()
    matches: list[dict[str, str]] = []
    for page_url, text in candidates.items():
        if not text:
            continue
        text_lower = text.lower()
        start = 0
        while len(matches) < max_matches:
            index = text_lower.find(pattern_lower, start)
            if index < 0:
                break
            lo = max(0, index - context_chars)
            hi = min(len(text), index + len(pattern) + context_chars)
            matches.append(
                {
                    "url": page_url,
                    "snippet": text[lo:hi].strip(),
                }
            )
            start = index + len(pattern)
        if len(matches) >= max_matches:
            break

    return {"matches": matches}


def call_compatible_agent(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float | None,
    top_p: float | None,
    max_output_tokens: int | None,
    retries: int,
    agent_max_turns: int,
    search_results: int,
    page_chars: int,
    auto_visit_topk: int,
    auto_visit_chars: int,
    auto_visit_skip_domains: set[str],
    search_provider: str,
    serper_api_key: str | None,
    serper_base_url: str,
    search_cache: SearchCache | None,
    max_search_calls: int,
    chat_template_enable_thinking: bool | None,
) -> dict[str, Any]:
    system = (
        "You are a web research agent. Use the search and visit tools to gather evidence before answering. "
        "BrowseComp questions are intentionally obscure, so do not rely on memory. "
        "When finished, answer exactly in the requested Explanation / Exact Answer / Confidence format."
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    trace: list[dict[str, Any]] = []
    opened_pages: dict[str, str] = {}
    search_calls = 0
    usage: dict[str, Any] = {}

    for _ in range(agent_max_turns):
        allow_search = max_search_calls <= 0 or search_calls < max_search_calls
        data = call_chat_messages_api(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            tools=browse_agent_tools(allow_search=allow_search),
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            chat_template_enable_thinking=chat_template_enable_thinking,
            retries=retries,
        )
        usage = data.get("usage") or usage
        message = extract_chat_message(data)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return {
                "text": message.get("content") or extract_response_text(data),
                "raw_id": data.get("id"),
                "usage": usage,
                "tool_calls": len(trace),
                "tool_trace": trace,
            }

        messages.append(message)
        for tool_call in tool_calls:
            function = tool_call.get("function") or {}
            name = function.get("name")
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}

            try:
                if name == "search":
                    query = str(arguments.get("query", ""))[:500]
                    if max_search_calls > 0 and search_calls >= max_search_calls:
                        result = {
                            "error": (
                                "search budget reached. Use visit on the most relevant URL from previous search results, "
                                "or answer from already opened evidence."
                            )
                        }
                        trace.append({"tool": "search", "query": query, "error": result["error"]})
                    else:
                        search_results_payload = web_search(
                            query,
                            max_results=search_results,
                            retries=retries,
                            provider=search_provider,
                            serper_api_key=serper_api_key,
                            serper_base_url=serper_base_url,
                            search_cache=search_cache,
                        )
                        result = {
                            "results": search_results_payload,
                        }
                        search_calls += 1
                        trace.append({"tool": "search", "query": query, "result_count": len(result["results"])})
                        if auto_visit_topk > 0:
                            auto_pages: list[dict[str, Any]] = []
                            for search_result in search_results_payload:
                                if len(auto_pages) >= auto_visit_topk:
                                    break
                                url = str(search_result.get("url", ""))[:2000]
                                if not url or url in opened_pages:
                                    continue
                                if url_matches_skip_domains(url, auto_visit_skip_domains):
                                    trace.append({"tool": "auto_visit_skip", "url": url, "reason": "skip_domain"})
                                    continue
                                try:
                                    opened = open_url(url, max_chars=auto_visit_chars, retries=retries)
                                    opened_pages[url] = opened.get("text", "")
                                    page_record = {
                                        "title": search_result.get("title", ""),
                                        "url": url,
                                        "snippet": search_result.get("snippet", ""),
                                        "text": opened_pages[url],
                                    }
                                    auto_pages.append(page_record)
                                    trace.append(
                                        {
                                            "tool": "auto_visit",
                                            "url": url,
                                            "chars": len(opened_pages[url]),
                                        }
                                    )
                                except Exception as exc:
                                    auto_pages.append(
                                        {
                                            "title": search_result.get("title", ""),
                                            "url": url,
                                            "snippet": search_result.get("snippet", ""),
                                            "error": str(exc),
                                        }
                                    )
                                    trace.append({"tool": "auto_visit", "url": url, "error": str(exc)})
                            if auto_pages:
                                result["auto_visited_pages"] = auto_pages
                elif name in {"visit", "open_url"}:
                    url = str(arguments.get("url", ""))[:2000]
                    result = open_url(url, max_chars=page_chars, retries=retries)
                    opened_pages[url] = result.get("text", "")
                    trace.append({"tool": name, "url": url, "chars": len(result["text"])})
                elif name == "find_text":
                    pattern = str(arguments.get("pattern", ""))[:500]
                    url_arg = arguments.get("url")
                    url = str(url_arg)[:2000] if url_arg else None
                    result = find_in_open_pages(opened_pages, pattern=pattern, url=url)
                    trace.append(
                        {
                            "tool": "find_text",
                            "pattern": pattern,
                            "url": url,
                            "matches": len(result.get("matches", [])),
                        }
                    )
                else:
                    result = {"error": f"unknown tool: {name}"}
                    trace.append({"tool": name, "error": result["error"]})
            except Exception as exc:  # Keep the agent loop alive on brittle web pages.
                result = {"error": str(exc)}
                trace.append({"tool": name, "error": str(exc)})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.get("id"),
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    final_prompt = (
        "Stop browsing and provide your best final answer now in the requested "
        "Explanation / Exact Answer / Confidence format."
    )
    messages.append({"role": "user", "content": final_prompt})
    data = call_chat_messages_api(
        base_url=base_url,
        api_key=api_key,
        model=model,
        messages=messages,
        tools=None,
        temperature=temperature,
        top_p=top_p,
        max_output_tokens=max_output_tokens,
        chat_template_enable_thinking=chat_template_enable_thinking,
        retries=retries,
    )
    return {
        "text": extract_response_text(data),
        "raw_id": data.get("id"),
        "usage": data.get("usage") or usage,
        "tool_calls": len(trace),
        "tool_trace": trace,
    }


def call_model(
    *,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float | None,
    top_p: float | None,
    max_output_tokens: int | None,
    with_web_search: bool,
    web_search_tool: str,
    retries: int,
    chat_template_enable_thinking: bool | None = None,
    agent_max_turns: int = 8,
    agent_search_results: int = 5,
    agent_page_chars: int = 12000,
    agent_auto_visit_topk: int = 0,
    agent_auto_visit_chars: int = 4000,
    agent_auto_visit_skip_domains: set[str] | None = None,
    search_provider: str = "bing_rss",
    serper_api_key: str | None = None,
    serper_base_url: str = "https://google.serper.dev",
    search_cache: SearchCache | None = None,
    max_search_calls: int = 0,
) -> dict[str, Any]:
    if provider == "openai-responses":
        return call_responses_api(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            with_web_search=with_web_search,
            web_search_tool=web_search_tool,
            retries=retries,
        )
    if provider in {"openai-chat", "openai-compatible"}:
        if with_web_search:
            raise ValueError("--with-web-search requires --provider openai-responses or openai-compatible-agent")
        return call_chat_api(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            chat_template_enable_thinking=chat_template_enable_thinking,
            retries=retries,
        )
    if provider == "openai-compatible-agent":
        if not with_web_search:
            return call_chat_api(
                base_url=base_url,
                api_key=api_key,
                model=model,
                prompt=prompt,
                temperature=temperature,
                top_p=top_p,
                max_output_tokens=max_output_tokens,
                chat_template_enable_thinking=chat_template_enable_thinking,
                retries=retries,
            )
        return call_compatible_agent(
            base_url=base_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_output_tokens,
            retries=retries,
            agent_max_turns=agent_max_turns,
            search_results=agent_search_results,
            page_chars=agent_page_chars,
            auto_visit_topk=agent_auto_visit_topk,
            auto_visit_chars=agent_auto_visit_chars,
            auto_visit_skip_domains=agent_auto_visit_skip_domains or set(),
            search_provider=search_provider,
            serper_api_key=serper_api_key,
            serper_base_url=serper_base_url,
            search_cache=search_cache,
            max_search_calls=max_search_calls,
            chat_template_enable_thinking=chat_template_enable_thinking,
        )
    raise ValueError(f"Unknown provider: {provider}")


def parse_correct(grading_text: str) -> bool:
    match = re.search(r"correct:\s*(yes|no)", grading_text, flags=re.IGNORECASE)
    return bool(match and match.group(1).lower() == "yes")


def parse_confidence(response_text: str) -> float:
    patterns = [
        r"confidence\s*:\s*(\d+(?:\.\d+)?)\s*%",
        r"confidence\s*:\s*(\d+(?:\.\d+)?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, response_text, flags=re.IGNORECASE)
        if match:
            value = float(match.group(1))
            if value > 1:
                value /= 100.0
            return min(1.0, max(0.0, value))
    return 1.0


def expected_calibration_error(records: list[dict[str, Any]], bins: int = 10) -> float:
    if not records:
        return 0.0
    total = len(records)
    ece = 0.0
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        bucket = [
            record
            for record in records
            if lo <= float(record["confidence"]) <= hi and (i == bins - 1 or float(record["confidence"]) < hi)
        ]
        if not bucket:
            continue
        avg_conf = sum(float(record["confidence"]) for record in bucket) / len(bucket)
        avg_acc = sum(1.0 if record["correct"] else 0.0 for record in bucket) / len(bucket)
        ece += len(bucket) / total * abs(avg_conf - avg_acc)
    return ece


def load_existing(path: Path) -> set[str]:
    if not path.exists():
        return set()
    seen = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                seen.add(json.loads(line)["question_sha256"])
            except (KeyError, json.JSONDecodeError):
                continue
    return seen


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def score_browsecomp_record(
    *,
    record: dict[str, Any],
    problem: str,
    answer: str,
    target: dict[str, Any],
    scorer_provider: str,
    scorer_base_url: str,
    scorer_api_key: str,
    scorer_model: str,
    web_search_tool: str,
    retries: int,
    scorer_chat_template_enable_thinking: bool | None,
    search_provider: str,
    serper_api_key: str | None,
    serper_base_url: str,
    save_private: bool,
) -> dict[str, Any]:
    try:
        grading_prompt = GRADER_TEMPLATE.format(question=problem, correct_answer=answer, response=target["text"])
        grade = call_model(
            provider=scorer_provider,
            base_url=scorer_base_url,
            api_key=scorer_api_key,
            model=scorer_model,
            prompt=grading_prompt,
            temperature=0.0,
            top_p=None,
            max_output_tokens=1024,
            with_web_search=False,
            web_search_tool=web_search_tool,
            retries=retries,
            chat_template_enable_thinking=scorer_chat_template_enable_thinking,
            search_provider=search_provider,
            serper_api_key=serper_api_key,
            serper_base_url=serper_base_url,
        )
        record.update(
            {
                "response": target["text"],
                "grading_response": grade["text"],
                "correct": parse_correct(grade["text"]),
                "confidence": parse_confidence(target["text"]),
                "target_usage": target.get("usage"),
                "scorer_usage": grade.get("usage"),
                "target_tool_calls": target.get("tool_calls", 0),
                "target_tool_trace": target.get("tool_trace", []),
            }
        )
    except Exception as exc:
        record.update(
            {
                "response": target.get("text", ""),
                "grading_response": "",
                "correct": False,
                "confidence": parse_confidence(target.get("text", "")),
                "target_usage": target.get("usage"),
                "scorer_usage": None,
                "target_tool_calls": target.get("tool_calls", 0),
                "target_tool_trace": target.get("tool_trace", []),
                "scorer_error": f"{type(exc).__name__}: {exc}",
            }
        )
    if save_private:
        record["question"] = problem
        record["answer"] = answer
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run BrowseComp against an API model.")
    parser.add_argument("--dataset-url", default=DEFAULT_DATASET_URL)
    parser.add_argument("--dataset-file")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=os.environ.get("BROWSECOMP_MODEL"))
    parser.add_argument("--provider", default=os.environ.get("BROWSECOMP_PROVIDER", "openai-responses"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--scorer-model", default=os.environ.get("BROWSECOMP_SCORER_MODEL", DEFAULT_SCORER_MODEL))
    parser.add_argument("--scorer-provider", default=os.environ.get("BROWSECOMP_SCORER_PROVIDER", "openai-responses"))
    parser.add_argument("--scorer-base-url", default=os.environ.get("BROWSECOMP_SCORER_BASE_URL"))
    parser.add_argument("--scorer-api-key", default=os.environ.get("BROWSECOMP_SCORER_API_KEY"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-mode", choices=["random", "first"], default="random")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument(
        "--chat-template-enable-thinking",
        choices=["true", "false", "unset"],
        default=os.environ.get("BROWSECOMP_CHAT_TEMPLATE_ENABLE_THINKING", "false"),
        help="Set vLLM chat_template_kwargs.enable_thinking for target chat requests, or unset to omit it.",
    )
    parser.add_argument(
        "--scorer-chat-template-enable-thinking",
        choices=["true", "false", "unset"],
        default=os.environ.get("BROWSECOMP_SCORER_CHAT_TEMPLATE_ENABLE_THINKING", "unset"),
        help="Set vLLM chat_template_kwargs.enable_thinking for scorer chat requests, or unset to omit it.",
    )
    parser.add_argument("--with-web-search", action="store_true")
    parser.add_argument("--web-search-tool", default=os.environ.get("BROWSECOMP_WEB_SEARCH_TOOL", "web_search"))
    parser.add_argument("--agent-max-turns", type=int, default=int(os.environ.get("BROWSECOMP_AGENT_MAX_TURNS", "8")))
    parser.add_argument(
        "--agent-search-results", type=int, default=int(os.environ.get("BROWSECOMP_AGENT_SEARCH_RESULTS", "5"))
    )
    parser.add_argument("--agent-page-chars", type=int, default=int(os.environ.get("BROWSECOMP_AGENT_PAGE_CHARS", "12000")))
    parser.add_argument(
        "--agent-auto-visit-topk",
        type=int,
        default=int(os.environ.get("BROWSECOMP_AGENT_AUTO_VISIT_TOPK", "0")),
        help="After each search, automatically open this many top results and include their text in the tool response.",
    )
    parser.add_argument(
        "--agent-auto-visit-chars",
        type=int,
        default=int(os.environ.get("BROWSECOMP_AGENT_AUTO_VISIT_CHARS", "4000")),
        help="Maximum readable characters per automatically opened result.",
    )
    parser.add_argument(
        "--agent-auto-visit-skip-domains",
        default=os.environ.get("BROWSECOMP_AGENT_AUTO_VISIT_SKIP_DOMAINS", ""),
        help="Comma-separated domains to skip when auto-opening search results.",
    )
    parser.add_argument(
        "--search-provider",
        choices=["bing_rss", "free", "serper"],
        default=os.environ.get("BROWSECOMP_SEARCH_PROVIDER", "bing_rss"),
    )
    parser.add_argument("--serper-api-key", default=os.environ.get("SERPER_API_KEY") or os.environ.get("SERPER_KEY_ID"))
    parser.add_argument("--serper-base-url", default=os.environ.get("SERPER_BASE_URL", "https://google.serper.dev"))
    parser.add_argument(
        "--search-cache",
        default=os.environ.get("BROWSECOMP_SEARCH_CACHE", ""),
        help="Optional sqlite cache for search results. Useful for repeated Serper dev-subset evaluations.",
    )
    parser.add_argument(
        "--max-search-calls",
        type=int,
        default=int(os.environ.get("BROWSECOMP_MAX_SEARCH_CALLS", "0")),
        help="Maximum search tool calls per sample for openai-compatible-agent. 0 means unlimited by this runner.",
    )
    parser.add_argument(
        "--scorer-workers",
        type=int,
        default=int(os.environ.get("BROWSECOMP_SCORER_WORKERS", "1")),
        help="Number of background scorer workers. Set 0 to score synchronously.",
    )
    parser.add_argument(
        "--max-pending-scorers",
        type=int,
        default=int(os.environ.get("BROWSECOMP_MAX_PENDING_SCORERS", "0")),
        help="Maximum queued scorer jobs before waiting. 0 means 4 * scorer workers.",
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-private", action="store_true", help="Also write decrypted questions and answers to JSONL.")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.0)
    return parser


def parse_optional_bool(value: str) -> bool | None:
    if value == "unset":
        return None
    return value == "true"


def parse_domain_set(value: str) -> set[str]:
    return {item.strip().lower().removeprefix("www.") for item in value.split(",") if item.strip()}


def main() -> int:
    args = build_parser().parse_args()
    target_chat_template_enable_thinking = parse_optional_bool(args.chat_template_enable_thinking)
    scorer_chat_template_enable_thinking = parse_optional_bool(args.scorer_chat_template_enable_thinking)
    agent_auto_visit_skip_domains = parse_domain_set(args.agent_auto_visit_skip_domains)
    rows = load_rows(args.dataset_url, args.dataset_file)
    if not rows:
        print("ERROR: BrowseComp dataset is empty", file=sys.stderr)
        return 1

    required_columns = {"problem", "answer", "canary"}
    if not required_columns.issubset(rows[0]):
        print(f"ERROR: dataset missing columns: {sorted(required_columns - set(rows[0]))}", file=sys.stderr)
        return 1

    sampled_rows = sample_rows(rows, args.limit, args.seed, args.sample_mode, args.start_index)
    first_problem = decrypt(sampled_rows[0][1]["problem"], sampled_rows[0][1]["canary"]) if sampled_rows else ""
    first_hash = hashlib.sha256(first_problem.encode("utf-8")).hexdigest() if first_problem else ""
    print(f"BrowseComp data OK: {len(rows)} rows loaded, {len(sampled_rows)} selected")
    if first_hash:
        print(f"First selected question sha256: {first_hash}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "browsecomp_predictions.jsonl"
    summary_path = output_dir / "browsecomp_summary.json"

    if args.check_only:
        print("CHECK_ONLY complete. No model or scorer calls were made.")
        return 0

    if not args.model:
        print("ERROR: --model or BROWSECOMP_MODEL must be set", file=sys.stderr)
        return 1
    if not args.api_key:
        print("ERROR: OPENAI_API_KEY or --api-key must be set for target model calls", file=sys.stderr)
        return 1

    search_cache = SearchCache(args.search_cache) if args.search_cache else None
    scorer_model = args.scorer_model or args.model
    scorer_base_url = args.scorer_base_url or args.base_url
    scorer_api_key = args.scorer_api_key or args.api_key

    seen = load_existing(records_path) if args.resume else set()
    completed = 0
    scorer_workers = max(0, args.scorer_workers)
    max_pending_scorers = args.max_pending_scorers if args.max_pending_scorers > 0 else max(1, scorer_workers * 4)
    scorer_executor = (
        concurrent.futures.ThreadPoolExecutor(max_workers=scorer_workers) if scorer_workers > 0 else None
    )
    pending_scorers: set[concurrent.futures.Future[dict[str, Any]]] = set()

    def write_record(out: Any, record: dict[str, Any]) -> None:
        nonlocal completed
        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        out.flush()
        completed += 1
        print(
            f"[{record['sample_index']}/{len(sampled_rows)}] sha256={record['question_sha256'][:12]} "
            f"correct={record['correct']} confidence={record['confidence']:.2f}"
        )

    def drain_scorers(out: Any, *, wait_for_one: bool) -> None:
        if not pending_scorers:
            return
        timeout = None if wait_for_one else 0
        done, _ = concurrent.futures.wait(
            pending_scorers,
            timeout=timeout,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        for future in done:
            pending_scorers.remove(future)
            write_record(out, future.result())

    try:
        with records_path.open("a", encoding="utf-8") as out:
            for offset, (row_index, row) in enumerate(sampled_rows, start=1):
                drain_scorers(out, wait_for_one=False)
                problem = decrypt(row["problem"], row["canary"])
                answer = decrypt(row["answer"], row["canary"])
                question_hash = hashlib.sha256(problem.encode("utf-8")).hexdigest()
                if question_hash in seen:
                    continue

                prompt = QUERY_TEMPLATE.format(Question=problem)
                record: dict[str, Any] = {
                    "row_index": row_index,
                    "sample_index": offset,
                    "question_sha256": question_hash,
                    "model": args.model,
                    "scorer_model": scorer_model,
                }
                try:
                    target = call_model(
                        provider=args.provider,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        prompt=prompt,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_output_tokens=args.max_output_tokens,
                        with_web_search=args.with_web_search,
                        web_search_tool=args.web_search_tool,
                        retries=args.retries,
                        chat_template_enable_thinking=target_chat_template_enable_thinking,
                        agent_max_turns=args.agent_max_turns,
                        agent_search_results=args.agent_search_results,
                        agent_page_chars=args.agent_page_chars,
                        agent_auto_visit_topk=args.agent_auto_visit_topk,
                        agent_auto_visit_chars=args.agent_auto_visit_chars,
                        agent_auto_visit_skip_domains=agent_auto_visit_skip_domains,
                        search_provider=args.search_provider,
                        serper_api_key=args.serper_api_key,
                        serper_base_url=args.serper_base_url,
                        search_cache=search_cache,
                        max_search_calls=args.max_search_calls,
                    )
                except Exception as exc:  # Keep full benchmark runs moving; count runtime failures as incorrect.
                    record.update(
                        {
                            "response": "",
                            "grading_response": "",
                            "correct": False,
                            "confidence": 0.0,
                            "target_usage": None,
                            "scorer_usage": None,
                            "target_tool_calls": 0,
                            "target_tool_trace": [],
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    if args.save_private:
                        record["question"] = problem
                        record["answer"] = answer
                    write_record(out, record)
                else:
                    score_kwargs = {
                        "record": record,
                        "problem": problem,
                        "answer": answer,
                        "target": target,
                        "scorer_provider": args.scorer_provider,
                        "scorer_base_url": scorer_base_url,
                        "scorer_api_key": scorer_api_key,
                        "scorer_model": scorer_model,
                        "web_search_tool": args.web_search_tool,
                        "retries": args.retries,
                        "scorer_chat_template_enable_thinking": scorer_chat_template_enable_thinking,
                        "search_provider": args.search_provider,
                        "serper_api_key": args.serper_api_key,
                        "serper_base_url": args.serper_base_url,
                        "save_private": args.save_private,
                    }
                    if scorer_executor is None:
                        write_record(out, score_browsecomp_record(**score_kwargs))
                    else:
                        pending_scorers.add(scorer_executor.submit(score_browsecomp_record, **score_kwargs))
                        while len(pending_scorers) >= max_pending_scorers:
                            drain_scorers(out, wait_for_one=True)
                if args.sleep > 0:
                    time.sleep(args.sleep)

            while pending_scorers:
                drain_scorers(out, wait_for_one=True)
    finally:
        if scorer_executor is not None:
            scorer_executor.shutdown(wait=True)
        if search_cache is not None:
            search_cache.close()

    records = read_records(records_path)
    accuracy = sum(1.0 if record["correct"] else 0.0 for record in records) / len(records) if records else 0.0
    summary = {
        "dataset_rows": len(rows),
        "selected_rows": len(sampled_rows),
        "records": len(records),
        "completed_this_run": completed,
        "model": args.model,
        "provider": args.provider,
        "with_web_search": args.with_web_search,
        "search_provider": args.search_provider,
        "search_cache": args.search_cache or None,
        "max_search_calls": args.max_search_calls,
        "scorer_model": scorer_model,
        "accuracy": accuracy,
        "expected_calibration_error": expected_calibration_error(records),
        "correct": sum(1 for record in records if record["correct"]),
        "incorrect": sum(1 for record in records if not record["correct"]),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGGREGATE METRICS")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
