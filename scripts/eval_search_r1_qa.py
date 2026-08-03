#!/usr/bin/env python3
"""Evaluate a model on Search-R1-style local retrieval QA.

This runner reads the already-preprocessed Search-R1 parquet files and queries a
local /retrieve service. It supports three protocols:

* tool_call: the veRL Search-R1-like <tool_call>/<tool_response>/<answer> format.
* search_r1: the original Search-R1 <search>/<information>/<answer> format.
* openai_tools: OpenAI-compatible function tool calls with a `search` tool.

It does not use live web search.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
SEARCH_R1_REWARD_PATH = WORKSPACE / "verl" / "verl" / "utils" / "reward_score" / "search_r1_like_qa_em.py"
_reward_spec = importlib.util.spec_from_file_location("search_r1_like_qa_em", SEARCH_R1_REWARD_PATH)
if _reward_spec is None or _reward_spec.loader is None:
    raise RuntimeError(f"Cannot load Search-R1 reward from {SEARCH_R1_REWARD_PATH}")
search_r1_like_qa_em = importlib.util.module_from_spec(_reward_spec)
_reward_spec.loader.exec_module(search_r1_like_qa_em)


TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)
SEARCH_RE = re.compile(r"<search>\s*(.*?)(?:\s*</search>|$)", re.IGNORECASE | re.DOTALL)
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
RELAXED_ANSWER_RE = re.compile(r"(?:<answer>|\(answer\))\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)

SEARCH_R1_PROMPT_TEMPLATE = (
    "Answer the given question. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "After reasoning, if you find you lack some knowledge, you can call a search engine by "
    "<search> query </search> and it will return the top searched results between <information> and </information>. "
    "You can search as many times as your want. "
    "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, "
    "without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
)
SEARCH_R1_STOP = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
OPENAI_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Searches for relevant information based on fully-formed semantic queries.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_list": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "A list of fully-formed semantic queries.",
                }
            },
            "required": ["query_list"],
        },
    },
}


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], retries: int, timeout: int = 300) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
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


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    retries: int,
    chat_template_enable_thinking: bool | None,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if chat_template_enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": chat_template_enable_thinking}
    data = post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload,
        retries,
        timeout=600,
    )
    choices = data.get("choices") or []
    if not choices:
        return json.dumps(data, ensure_ascii=False)
    content = (choices[0].get("message") or {}).get("content")
    return content if isinstance(content, str) else json.dumps(data, ensure_ascii=False)


def chat_completion_message(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    retries: int,
    chat_template_enable_thinking: bool | None,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if chat_template_enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": chat_template_enable_thinking}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    data = post_json(
        f"{base_url.rstrip('/')}/chat/completions",
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload,
        retries,
        timeout=600,
    )
    choices = data.get("choices") or []
    if not choices:
        return {"content": json.dumps(data, ensure_ascii=False)}
    message = choices[0].get("message") or {}
    return message if isinstance(message, dict) else {"content": json.dumps(data, ensure_ascii=False)}


def text_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    retries: int,
    stop: list[str] | None,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if stop:
        payload["stop"] = stop
        # vLLM extension. Harmless for vLLM, but some non-vLLM OpenAI-compatible
        # providers may reject it; those should use protocol=tool_call.
        payload["include_stop_str_in_output"] = True
    data = post_json(
        f"{base_url.rstrip('/')}/completions",
        {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload,
        retries,
        timeout=600,
    )
    choices = data.get("choices") or []
    if not choices:
        return json.dumps(data, ensure_ascii=False)
    text = choices[0].get("text")
    return text if isinstance(text, str) else json.dumps(data, ensure_ascii=False)


def retrieve(
    *,
    retriever_url: str,
    query: str,
    topk: int,
    retries: int,
) -> list[dict[str, Any]]:
    data = post_json(
        f"{retriever_url.rstrip('/')}/retrieve",
        {"Content-Type": "application/json"},
        {"queries": [query], "topk": topk, "return_scores": True},
        retries,
        timeout=120,
    )
    result = data.get("result") or []
    return result[0] if result else []


def retrieve_many(
    *,
    retriever_url: str,
    queries: list[str],
    topk: int,
    retries: int,
) -> list[list[dict[str, Any]]]:
    data = post_json(
        f"{retriever_url.rstrip('/')}/retrieve",
        {"Content-Type": "application/json"},
        {"queries": queries, "topk": topk, "return_scores": True},
        retries,
        timeout=120,
    )
    result = data.get("result") or []
    return result if isinstance(result, list) else []


def doc_text(document: Any) -> str:
    if isinstance(document, dict):
        if isinstance(document.get("contents"), str):
            return document["contents"]
        title = document.get("title") or document.get("id") or ""
        text = document.get("text") or document.get("content") or ""
        return f"{title}\n{text}".strip()
    return str(document)


def format_tool_response(results: list[dict[str, Any]], max_doc_chars: int) -> str:
    chunks = []
    for idx, item in enumerate(results, start=1):
        document = item.get("document", item)
        score = item.get("score")
        text = re.sub(r"\s+", " ", doc_text(document)).strip()[:max_doc_chars]
        score_text = f" score={score:.4f}" if isinstance(score, (int, float)) else ""
        chunks.append(f"[{idx}]{score_text}\n{text}")
    return "\n\n".join(chunks) if chunks else "No results found."


def format_openai_tool_response(query_results: list[list[dict[str, Any]]], max_doc_chars: int) -> str:
    chunks = [format_tool_response(results, max_doc_chars) for results in query_results]
    return json.dumps({"result": "\n-*-*-\n".join(chunks)}, ensure_ascii=False)


def format_information_response(results: list[dict[str, Any]], max_doc_chars: int) -> str:
    chunks = []
    for idx, item in enumerate(results, start=1):
        document = item.get("document", item)
        text = doc_text(document).strip()[:max_doc_chars]
        title, _, body = text.partition("\n")
        body = re.sub(r"\s+", " ", body or title).strip()
        chunks.append(f"Doc {idx}(Title: {title}) {body}")
    return "\n".join(chunks) if chunks else "No results found."


def to_scalar(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and len(value) == 1:
        return to_scalar(value[0])
    return value


def extract_answers(row: dict[str, Any]) -> list[str]:
    ground_truth = extract_ground_truth(row)
    target = to_scalar(ground_truth.get("target"))
    if isinstance(target, list):
        return [str(item) for item in target]
    if target is None:
        return []
    return [str(target)]


def extract_ground_truth(row: dict[str, Any]) -> dict[str, Any]:
    reward_model = row.get("reward_model") or {}
    ground_truth = reward_model.get("ground_truth") if isinstance(reward_model, dict) else None
    return ground_truth if isinstance(ground_truth, dict) else {"target": []}


def extract_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    prompt = to_scalar(row.get("prompt"))
    messages = []
    for item in prompt:
        if isinstance(item, dict):
            messages.append({"role": str(item.get("role", "user")), "content": str(item.get("content", ""))})
        else:
            messages.append({"role": "user", "content": str(item)})
    return messages


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, answers: list[str]) -> bool:
    pred = normalize_answer(prediction)
    return any(pred == normalize_answer(answer) for answer in answers if normalize_answer(answer))


def contains_match(prediction: str, answers: list[str]) -> bool:
    pred = normalize_answer(prediction)
    if not pred:
        return False
    for answer in answers:
        gold = normalize_answer(answer)
        if gold and (gold in pred or pred in gold):
            return True
    return False


def parse_answer(text: str) -> str:
    match = ANSWER_RE.search(text)
    return match.group(1).strip() if match else ""


def parse_relaxed_answer(text: str) -> str:
    match = RELAXED_ANSWER_RE.search(text)
    return match.group(1).strip() if match else parse_answer(text)


def parse_tool_call(text: str) -> str:
    match = TOOL_CALL_RE.search(text)
    return match.group(1).strip() if match else ""


def parse_search(text: str) -> str:
    match = SEARCH_RE.search(text)
    return match.group(1).strip() if match else ""


def qwen_chat_prompt(user_content: str) -> str:
    return f"<|im_start|>user\n{user_content}<|im_end|>\n<|im_start|>assistant\n"


def official_score(data_source: str, solution_str: str, ground_truth: dict[str, Any]) -> float:
    if data_source not in {
        "searchR1_nq",
        "searchR1_triviaqa",
        "searchR1_popqa",
        "searchR1_hotpotqa",
        "searchR1_2wikimultihopqa",
        "searchR1_musique",
        "searchR1_bamboogle",
    }:
        raise NotImplementedError(f"Unsupported Search-R1 data_source={data_source}")
    return float(search_r1_like_qa_em.compute_score(solution_str, ground_truth))


def normalize_data_source_name(name: str) -> str:
    name = name.strip()
    if not name:
        return name
    return name if name.startswith("searchR1_") else f"searchR1_{name}"


def parse_data_sources(value: str | None) -> set[str]:
    if not value:
        return set()
    return {normalize_data_source_name(item) for item in value.split(",") if item.strip()}


def load_rows(
    path: Path,
    limit: int | None,
    start_index: int,
    data_sources: set[str],
    random_seed: int | None,
) -> list[dict[str, Any]]:
    df = pd.read_parquet(path)
    if data_sources:
        df = df[df["data_source"].isin(data_sources)]
    if random_seed is not None:
        sample_size = len(df) if limit is None else min(limit, len(df))
        df = df.sample(n=sample_size, random_state=random_seed)
    elif start_index:
        df = df.iloc[start_index:]
    if limit is not None and random_seed is None:
        df = df.iloc[:limit]
    return df.to_dict("records")


def run_one_tool_call(args: argparse.Namespace, messages: list[dict[str, str]]) -> tuple[str, str, str, list[dict[str, Any]], list[str], str | None]:
    trace = []
    final_answer = ""
    relaxed_final_answer = ""
    official_solution_parts: list[str] = []
    error = None

    for turn in range(1, args.max_turns + 1):
        try:
            raw = chat_completion(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                retries=args.retries,
                chat_template_enable_thinking=args.chat_template_enable_thinking,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break

        answer = parse_answer(raw)
        relaxed_answer = parse_relaxed_answer(raw)
        tool_query = parse_tool_call(raw)
        trace_item: dict[str, Any] = {"turn": turn, "raw": raw}
        official_solution_parts.append(raw)
        messages.append({"role": "assistant", "content": raw})

        if relaxed_answer and not relaxed_final_answer:
            relaxed_final_answer = relaxed_answer

        if answer and tool_query:
            trace_item["action"] = "mixed"
            trace_item["answer"] = answer
            trace_item["query"] = tool_query
            trace.append(trace_item)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Invalid response. Do not combine search and final answer in one message. "
                        "Use either <tool_call> query </tool_call>, or <answer> final answer </answer>."
                    ),
                }
            )
            continue

        if answer:
            final_answer = answer
            trace_item["action"] = "answer"
            trace_item["answer"] = answer
            trace.append(trace_item)
            break
        if tool_query:
            trace_item["action"] = "search"
            trace_item["query"] = tool_query
            try:
                results = retrieve(
                    retriever_url=args.retriever_url,
                    query=tool_query,
                    topk=args.topk,
                    retries=args.retries,
                )
                tool_response = format_tool_response(results, args.max_doc_chars)
                trace_item["result_count"] = len(results)
            except Exception as exc:
                tool_response = f"Search error: {type(exc).__name__}: {exc}"
                trace_item["error"] = tool_response
            official_solution_parts.append(f"<tool_response>\n{tool_response}\n</tool_response>")
            messages.append({"role": "user", "content": f"<tool_response>\n{tool_response}\n</tool_response>"})
            trace.append(trace_item)
            continue

        trace_item["action"] = "invalid"
        trace.append(trace_item)
        messages.append(
            {
                "role": "user",
                "content": "Invalid response. Use <tool_call> query </tool_call> to search, or <answer> final answer </answer>.",
            }
        )

    return final_answer, relaxed_final_answer, "\n".join(official_solution_parts), trace, official_solution_parts, error


def parse_search_call_arguments(raw_arguments: str) -> list[str]:
    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return []
    if isinstance(arguments, dict) and "arguments" in arguments and "name" in arguments:
        if arguments.get("name") != "search":
            return []
        arguments = arguments.get("arguments") or {}
    query_list = arguments.get("query_list") if isinstance(arguments, dict) else None
    if isinstance(query_list, str):
        query_list = [query_list]
    if not isinstance(query_list, list):
        return []
    return [str(query).strip() for query in query_list if str(query).strip()]


def parse_openai_search_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls = []
    for item in message.get("tool_calls") or []:
        function = item.get("function") or {}
        if function.get("name") != "search":
            continue
        query_list = parse_search_call_arguments(function.get("arguments") or "{}")
        calls.append(
            {
                "id": item.get("id") or f"call_{len(calls)}",
                "name": "search",
                "query_list": query_list,
                "raw": item,
            }
        )
    content = message.get("content") or ""
    if isinstance(content, str):
        for match in TOOL_CALL_RE.finditer(content):
            query_list = parse_search_call_arguments(match.group(1).strip())
            if query_list:
                calls.append(
                    {
                        "id": f"content_call_{len(calls)}",
                        "name": "search",
                        "query_list": query_list,
                        "raw": match.group(0),
                    }
                )
    return calls


def run_one_openai_tools(args: argparse.Namespace, messages: list[dict[str, Any]]) -> tuple[str, str, str, list[dict[str, Any]], list[str], str | None]:
    trace = []
    final_answer = ""
    relaxed_final_answer = ""
    official_solution_parts: list[str] = []
    error = None

    for turn in range(1, args.max_turns + 1):
        try:
            message = chat_completion_message(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                messages=messages,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                retries=args.retries,
                chat_template_enable_thinking=args.chat_template_enable_thinking,
                tools=[OPENAI_SEARCH_TOOL],
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break

        content = message.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        tool_calls = parse_openai_search_calls(message)
        has_text_tool_call = "<tool_call" in content.lower()
        tagged_answer = parse_answer(content)
        answer = tagged_answer or (content.strip() if not tool_calls and not has_text_tool_call else "")
        relaxed_answer = parse_relaxed_answer(content) or answer
        trace_item: dict[str, Any] = {"turn": turn, "raw": message}
        messages.append(message)

        if relaxed_answer and not relaxed_final_answer:
            relaxed_final_answer = relaxed_answer

        if answer and tool_calls:
            trace_item["action"] = "mixed"
            trace_item["answer"] = answer
            trace_item["tool_call_count"] = len(tool_calls)
            trace.append(trace_item)
            messages.append(
                {
                    "role": "user",
                    "content": "Invalid response. Do not combine search tool calls and final answer in one message.",
                }
            )
            continue

        if tool_calls:
            trace_item["action"] = "search"
            trace_item["tool_call_count"] = len(tool_calls)
            trace_item["queries"] = []
            for tool_call in tool_calls:
                queries = tool_call["query_list"]
                trace_item["queries"].extend(queries)
                try:
                    query_results = retrieve_many(
                        retriever_url=args.retriever_url,
                        queries=queries,
                        topk=args.topk,
                        retries=args.retries,
                    )
                    tool_response = format_openai_tool_response(query_results, args.max_doc_chars)
                    trace_item.setdefault("result_counts", []).append(sum(len(results) for results in query_results))
                except Exception as exc:
                    tool_response = json.dumps({"result": f"Search error: {type(exc).__name__}: {exc}"})
                    trace_item["error"] = tool_response
                official_solution_parts.append(f"<tool_response>\n{tool_response}\n</tool_response>")
                messages.append({"role": "tool", "tool_call_id": tool_call["id"], "content": tool_response})
            trace.append(trace_item)
            continue

        if answer:
            final_answer = answer
            trace_item["action"] = "answer"
            trace_item["answer"] = answer
            trace.append(trace_item)
            official_solution_parts.append(f"<answer>{answer}</answer>")
            break

        trace_item["action"] = "invalid"
        trace.append(trace_item)
        messages.append({"role": "user", "content": "Invalid response. Use the search tool or provide a final answer."})

    return final_answer, relaxed_final_answer, "\n".join(official_solution_parts), trace, official_solution_parts, error


def run_one_search_r1(args: argparse.Namespace, question: str | None) -> tuple[str, str, str, list[dict[str, Any]], list[str], str | None]:
    question_text = (question or "").strip()
    if question_text and not question_text.endswith("?"):
        question_text += "?"
    prompt = qwen_chat_prompt(SEARCH_R1_PROMPT_TEMPLATE.format(question=question_text))
    if args.search_r1_assistant_prefill:
        prompt += args.search_r1_assistant_prefill
    trace = []
    final_answer = ""
    relaxed_final_answer = ""
    official_solution_parts: list[str] = []
    error = None

    for turn in range(1, args.max_turns + 1):
        try:
            raw = text_completion(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                prompt=prompt,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                retries=args.retries,
                stop=SEARCH_R1_STOP,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break

        if "<search>" in raw and "</search>" not in raw:
            raw = raw + "</search>"
        answer = parse_answer(raw)
        relaxed_answer = parse_relaxed_answer(raw)
        search_query = parse_search(raw)
        trace_item: dict[str, Any] = {"turn": turn, "raw": raw}
        official_solution_parts.append(raw)
        prompt += raw

        if relaxed_answer and not relaxed_final_answer:
            relaxed_final_answer = relaxed_answer

        if answer and search_query:
            trace_item["action"] = "mixed"
            trace_item["answer"] = answer
            trace_item["query"] = search_query
            trace.append(trace_item)
            invalid = (
                "\nMy previous action is invalid. If I want to search, I should put the query between "
                "<search> and </search>. If I want to give the final answer, I should put the answer between "
                "<answer> and </answer>. Let me try again.\n"
            )
            prompt += invalid
            official_solution_parts.append(invalid)
            continue

        if answer:
            final_answer = answer
            trace_item["action"] = "answer"
            trace_item["answer"] = answer
            trace.append(trace_item)
            break
        if search_query:
            trace_item["action"] = "search"
            trace_item["query"] = search_query
            try:
                results = retrieve(
                    retriever_url=args.retriever_url,
                    query=search_query,
                    topk=args.topk,
                    retries=args.retries,
                )
                information = format_information_response(results, args.max_doc_chars)
                trace_item["result_count"] = len(results)
            except Exception as exc:
                information = f"Search error: {type(exc).__name__}: {exc}"
                trace_item["error"] = information
            info_block = f"\n\n<information>{information.strip()}</information>\n\n"
            official_solution_parts.append(info_block)
            prompt += info_block
            trace.append(trace_item)
            continue

        trace_item["action"] = "invalid"
        trace.append(trace_item)
        invalid = (
            "\nMy previous action is invalid. If I want to search, I should put the query between "
            "<search> and </search>. If I want to give the final answer, I should put the answer between "
            "<answer> and </answer>. Let me try again.\n"
        )
        prompt += invalid
        official_solution_parts.append(invalid)

    return final_answer, relaxed_final_answer, "\n".join(official_solution_parts), trace, official_solution_parts, error


def run_one(args: argparse.Namespace, row: dict[str, Any], sample_index: int) -> dict[str, Any]:
    extra = row.get("extra_info") or {}
    qid = extra.get("index", sample_index - 1) if isinstance(extra, dict) else sample_index - 1
    question = extra.get("question") if isinstance(extra, dict) else None
    data_source = str(row.get("data_source", ""))
    ground_truth = extract_ground_truth(row)
    answers = extract_answers(row)
    t0 = time.time()
    if args.protocol == "search_r1":
        final_answer, relaxed_final_answer, official_solution_str, trace, _parts, error = run_one_search_r1(args, question)
    elif args.protocol == "openai_tools":
        messages = extract_messages(row)
        final_answer, relaxed_final_answer, official_solution_str, trace, _parts, error = run_one_openai_tools(args, messages)
    else:
        messages = extract_messages(row)
        final_answer, relaxed_final_answer, official_solution_str, trace, _parts, error = run_one_tool_call(args, messages)

    official_answer = search_r1_like_qa_em.extract_solution(official_solution_str)
    official_em_score = official_score(data_source, official_solution_str, ground_truth) if official_solution_str else 0.0

    return {
        "qid": qid,
        "sample_index": sample_index,
        "question": question,
        "data_source": data_source,
        "answers": answers,
        "final_answer": final_answer,
        "relaxed_final_answer": relaxed_final_answer,
        "official_answer": official_answer,
        "official_em_score": official_em_score,
        "exact_match": exact_match(final_answer, answers),
        "contains_match": contains_match(final_answer, answers),
        "relaxed_exact_match": exact_match(relaxed_final_answer, answers),
        "relaxed_contains_match": contains_match(relaxed_final_answer, answers),
        "finished": bool(final_answer),
        "turns": len(trace),
        "search_calls": sum(1 for item in trace if item.get("action") == "search"),
        "mixed_actions": sum(1 for item in trace if item.get("action") == "mixed"),
        "invalid_actions": sum(1 for item in trace if item.get("action") in {"invalid", "mixed"}),
        "latency_s": time.time() - t0,
        "error": error,
        "protocol": args.protocol,
        "trace": trace,
    }


def parse_optional_bool(value: str) -> bool | None:
    if value == "unset":
        return None
    return value == "true"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Search-R1-style local retrieval QA.")
    parser.add_argument("--data-file", default="data/search_r1/searchR1_processed_direct/test.parquet")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=os.environ.get("SEARCH_R1_EVAL_MODEL") or os.environ.get("MODEL_NAME"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    parser.add_argument("--retriever-url", default=os.environ.get("RETRIEVAL_SERVICE_URL", "http://127.0.0.1:8000"))
    parser.add_argument(
        "--data-sources",
        default=os.environ.get("SEARCH_R1_DATA_SOURCES", ""),
        help="Comma-separated data_source filters, e.g. nq,hotpotqa or searchR1_nq.",
    )
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-doc-chars", type=int, default=2000)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--protocol",
        choices=["tool_call", "search_r1", "openai_tools"],
        default=os.environ.get("SEARCH_R1_PROTOCOL", "tool_call"),
        help="tool_call uses veRL XML tags; search_r1 uses original Search-R1 text completions; openai_tools uses native function calls.",
    )
    parser.add_argument(
        "--chat-template-enable-thinking",
        choices=["true", "false", "unset"],
        default=os.environ.get("SEARCH_R1_CHAT_TEMPLATE_ENABLE_THINKING", "false"),
    )
    parser.add_argument(
        "--search-r1-assistant-prefill",
        default=os.environ.get("SEARCH_R1_ASSISTANT_PREFILL", ""),
        help="Diagnostic only: append this text after the assistant generation prompt for protocol=search_r1.",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--check-only", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.chat_template_enable_thinking = parse_optional_bool(args.chat_template_enable_thinking)
    args.data_sources = parse_data_sources(args.data_sources)
    rows = load_rows(Path(args.data_file), args.limit, args.start_index, args.data_sources, args.random_seed)
    source_text = ",".join(sorted(args.data_sources)) if args.data_sources else "all"
    print(f"Search-R1 data OK: {len(rows)} selected from {args.data_file} data_sources={source_text}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "search_r1_predictions.jsonl"
    summary_path = output_dir / "search_r1_summary.json"

    if args.check_only:
        print("CHECK_ONLY complete. No model or retriever calls were made.")
        return 0
    if not args.model:
        raise SystemExit("ERROR: --model or SEARCH_R1_EVAL_MODEL/MODEL_NAME must be set")

    records = []
    with records_path.open("w", encoding="utf-8") as out:
        for idx, row in enumerate(rows, start=1):
            record = run_one(args, row, idx)
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{idx}/{len(rows)}] qid={record['qid']} "
                f"official={record['official_em_score']:.3g} em={record['exact_match']} contains={record['contains_match']} "
                f"finished={record['finished']} searches={record['search_calls']} invalid={record['invalid_actions']}"
            )

    total = len(records)
    summary = {
        "records": total,
        "official_em_score_sum": sum(item["official_em_score"] for item in records),
        "official_em_score_rate": sum(item["official_em_score"] for item in records) / total if total else 0.0,
        "official_answer_rate": sum(1.0 for item in records if item["official_answer"] is not None) / total if total else 0.0,
        "exact_match": sum(1 for item in records if item["exact_match"]),
        "exact_match_rate": sum(1.0 for item in records if item["exact_match"]) / total if total else 0.0,
        "contains_match": sum(1 for item in records if item["contains_match"]),
        "contains_match_rate": sum(1.0 for item in records if item["contains_match"]) / total if total else 0.0,
        "relaxed_exact_match": sum(1 for item in records if item["relaxed_exact_match"]),
        "relaxed_exact_match_rate": sum(1.0 for item in records if item["relaxed_exact_match"]) / total if total else 0.0,
        "relaxed_contains_match": sum(1 for item in records if item["relaxed_contains_match"]),
        "relaxed_contains_match_rate": (
            sum(1.0 for item in records if item["relaxed_contains_match"]) / total if total else 0.0
        ),
        "finish_rate": sum(1.0 for item in records if item["finished"]) / total if total else 0.0,
        "error_count": sum(1 for item in records if item["error"]),
        "success_count": sum(1 for item in records if not item["error"]),
        "avg_turns": sum(item["turns"] for item in records) / total if total else 0.0,
        "avg_search_calls": sum(item["search_calls"] for item in records) / total if total else 0.0,
        "avg_mixed_actions": sum(item["mixed_actions"] for item in records) / total if total else 0.0,
        "avg_invalid_actions": sum(item["invalid_actions"] for item in records) / total if total else 0.0,
        "model": args.model,
        "data_file": args.data_file,
        "data_sources": sorted(args.data_sources),
        "retriever_url": args.retriever_url,
        "protocol": args.protocol,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGGREGATE METRICS")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
