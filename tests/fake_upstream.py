"""Deterministic, offline OpenAI-compatible upstream used by the end-to-end check.

It is deliberately dumb and reproducible: replies encode exactly what the proxy
forwarded, embeddings are hashed bag-of-words vectors, rerank scores are word
overlaps. Nothing leaves the loopback interface and no model is involved.

Observation endpoints (not part of the OpenAI protocol) let a test see what the
proxy actually dispatched, in what order, and how much concurrency it allowed:

    GET  /_obs/state   -> chat log, in-flight counters, embedding counts
    POST /_obs/reset

Environment:
    FAKE_DELAY_MS   artificial latency per chat request (default 0)
    FAKE_EMB_DIM    embedding dimension (default 64)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()


def _strict_tool_check(messages: list[dict]) -> str | None:
    """What a strict OpenAI-shaped server rejects, or None when the turn is valid.

    Enabled with `FAKE_STRICT_TOOLS=1`. A permissive fixture answered this round
    trip while a strict upstream rejected it, so the fixture now enforces the
    parts the protocol actually requires: every `tool` message names a
    `tool_call_id` that a preceding assistant `tool_calls` entry declared, and
    every declared call has exactly one answer.
    """
    declared: dict[str, str] = {}
    answered: set[str] = set()
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "assistant":
            for call in m.get("tool_calls") or []:
                cid = call.get("id")
                if not cid:
                    return f"messages[{i}]: assistant tool_calls entry has no id"
                if call.get("type") != "function" or not (call.get("function") or {}).get("name"):
                    return f"messages[{i}]: tool_calls entry {cid!r} is not a function call"
                declared[cid] = call["function"]["name"]
        elif role == "tool":
            cid = m.get("tool_call_id")
            if not cid:
                return f"messages[{i}]: tool message has no tool_call_id"
            if cid not in declared:
                return f"messages[{i}]: tool_call_id {cid!r} matches no preceding tool_calls entry"
            if m.get("name") and m["name"] != declared[cid]:
                return f"messages[{i}]: tool name {m['name']!r} does not match the call {declared[cid]!r}"
            answered.add(cid)
    missing = set(declared) - answered
    if missing:
        return f"tool calls never answered: {sorted(missing)}"
    return None

DELAY = float(os.environ.get("FAKE_DELAY_MS", "0")) / 1000.0
EMB_DIM = int(os.environ.get("FAKE_EMB_DIM", "64"))

_state: dict[str, Any] = {
    "chat_log": [],
    "inflight": 0,
    "max_inflight": 0,
    "embeddings": {},
}
_seq = 0


def _tokens(text: str) -> list[str]:
    out, cur = [], []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _embed(text: str) -> list[float]:
    vec = [0.0] * EMB_DIM
    for tok in _tokens(text):
        h = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "big")
        vec[h % EMB_DIM] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm else vec


def _usage_counts(text: str) -> int:
    return max(1, len(_tokens(text)))


def _tool_call(body: dict) -> dict | None:
    """A `search` tool call to emit, or None to answer directly.

    A real model decides this itself. This fake does it when the request offers
    a `search` tool and the user's wording asks for a lookup, so a test can
    drive the whole path deterministically: tool offered -> tool called -> the
    layer runs the search -> the model is called again with the result.
    """
    offered = [t for t in (body.get("tools") or []) if (t.get("function") or {}).get("name") == "search"]
    if not offered:
        return None
    last_user = next((m.get("content") or "" for m in reversed(body.get("messages") or []) if m.get("role") == "user"), "")
    if "SEARCH:" not in last_user:
        return None
    query = last_user.split("SEARCH:", 1)[1].strip()
    if any(m.get("role") == "tool" and m.get("name") == "search" for m in body.get("messages") or []):
        return None
    return {"id": f"call_{_seq}", "type": "function", "function": {"name": "search", "arguments": json.dumps({"query": query})}}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    global _seq
    body = await req.json()
    messages = body.get("messages") or []
    last_user = next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "user"), "")
    if os.environ.get("FAKE_STRICT_TOOLS") == "1":
        problem = _strict_tool_check(messages)
        if problem:
            _state["rejected"] = _state.get("rejected", 0) + 1
            return JSONResponse({"error": {"message": problem, "type": "invalid_request_error", "code": "tool_schema"}}, 400)
    call = _tool_call(body)
    if call:
        # A tool request carries no content and a `tool_calls` finish reason,
        # which is what the layer's loop looks for.
        _seq += 1
        _state["chat_log"].append({
            "seq": _seq,
            "user": req.headers.get("x-user-id", ""),
            "model": body.get("model"),
            "last_user": last_user,
            "roles": [m.get("role") for m in messages],
            "started_at": time.time(),
            "ended_at": time.time(),
            "tool_call": call["function"]["name"],
        })
        if body.get("stream"):
            # A real upstream sends the tool call as SSE deltas with a
            # `tool_calls` finish reason. Returning plain JSON to a stream
            # request is a fixture bug, not a product one: the layer would
            # rightly refuse to parse it as an event stream.
            async def tool_gen():
                base = {"id": "fake", "object": "chat.completion.chunk", "model": body.get("model")}
                yield "data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]), ensure_ascii=False) + "\n\n"
                delta = {"tool_calls": [{"index": 0, "id": call["id"], "type": "function", "function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}}]}
                yield "data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}]), ensure_ascii=False) + "\n\n"
                final = dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}, timings={"cache_n": 0, "prompt_n": 1, "predicted_n": 1, "prompt_ms": 1.0, "predicted_ms": 1.0})
                yield "data: " + json.dumps(final, ensure_ascii=False) + "\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(tool_gen(), media_type="text/event-stream")
        return JSONResponse({
            "id": "fake",
            "object": "chat.completion",
            "model": body.get("model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": sum(_usage_counts(m.get("content") or "") for m in messages), "completion_tokens": 1, "total_tokens": sum(_usage_counts(m.get("content") or "") for m in messages) + 1},
            "timings": {"cache_n": 0, "prompt_n": 1, "predicted_n": 1, "prompt_ms": 1.0, "predicted_ms": 1.0},
        })
    # After a search, the instruction is to answer from what the tool returned:
    # echo the first URL and snippet so a test can check the model saw it.
    tool_text = next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "tool" and m.get("name") == "search"), "")
    reply = json.dumps(
        {
            "upstream": "fake-chat",
            "turns": sum(1 for m in messages if m.get("role") == "user"),
            "roles": [m.get("role") for m in messages],
            "last": last_user,
            "tool": tool_text,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    prompt_n = sum(_usage_counts(m.get("content") or "") for m in messages)
    predicted_n = _usage_counts(reply)
    _seq += 1
    entry = {
        "seq": _seq,
        "user": req.headers.get("x-user-id", ""),
        "model": body.get("model"),
        "last_user": last_user,
        "roles": [m.get("role") for m in messages],
        "started_at": time.time(),
        "ended_at": None,
    }
    _state["chat_log"].append(entry)
    _state["inflight"] += 1
    _state["max_inflight"] = max(_state["max_inflight"], _state["inflight"])
    try:
        if DELAY:
            import asyncio

            await asyncio.sleep(DELAY)
        usage = {"prompt_tokens": prompt_n, "completion_tokens": predicted_n, "total_tokens": prompt_n + predicted_n}
        timings = {"cache_n": 0, "prompt_n": prompt_n, "predicted_n": predicted_n, "prompt_ms": 1.0, "predicted_ms": 1.0}
        if body.get("stream"):
            async def gen():
                base = {"id": "fake", "object": "chat.completion.chunk", "model": body.get("model")}
                pieces = [reply[i:i + max(1, len(reply) // 3)] for i in range(0, len(reply), max(1, len(reply) // 3))]
                first = dict(base, choices=[{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
                yield "data: " + json.dumps(first, ensure_ascii=False) + "\n\n"
                for piece in pieces:
                    chunk = dict(base, choices=[{"index": 0, "delta": {"content": piece}, "finish_reason": None}])
                    yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
                final = dict(
                    base,
                    choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    usage=usage,
                    timings=timings,
                )
                yield "data: " + json.dumps(final, ensure_ascii=False) + "\n\n"
                yield "data: [DONE]\n\n"
                entry["ended_at"] = time.time()

            return StreamingResponse(gen(), media_type="text/event-stream")
        entry["ended_at"] = time.time()
        return JSONResponse(
            {
                "id": "fake",
                "object": "chat.completion",
                "model": body.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": usage,
                "timings": timings,
            }
        )
    finally:
        _state["inflight"] -= 1


@app.post("/v1/embeddings")
async def embeddings(req: Request):
    body = await req.json()
    inputs = body.get("input")
    inputs = [inputs] if isinstance(inputs, str) else list(inputs)
    model = body.get("model") or "fake-emb"
    _state["embeddings"][model] = _state["embeddings"].get(model, 0) + len(inputs)
    data = [{"object": "embedding", "index": i, "embedding": _embed(t)} for i, t in enumerate(inputs)]
    prompt_n = sum(_usage_counts(t) for t in inputs)
    return JSONResponse(
        {
            "object": "list",
            "model": model,
            "data": data,
            "usage": {"prompt_tokens": prompt_n, "total_tokens": prompt_n},
        }
    )


@app.post("/v1/rerank")
async def rerank(req: Request):
    body = await req.json()
    query = set(_tokens(body.get("query") or ""))
    docs = body.get("documents") or []
    scored = []
    for i, doc in enumerate(docs):
        overlap = len(query & set(_tokens(doc)))
        scored.append((overlap, i))
    scored.sort(key=lambda p: (-p[0], p[1]))
    top_n = min(int(body.get("top_n") or len(scored)), len(scored))
    results = [{"index": i, "relevance_score": float(s)} for s, i in scored[:top_n]]
    prompt_n = _usage_counts(body.get("query") or "") + sum(_usage_counts(d) for d in docs)
    return JSONResponse(
        {
            "id": "fake-rerank",
            "model": body.get("model") or "fake-rank",
            "results": results,
            "usage": {"prompt_tokens": prompt_n, "total_tokens": prompt_n},
        }
    )


@app.post("/_obs/delay/{ms}")
async def obs_delay(ms: int):
    global DELAY
    DELAY = ms / 1000.0
    return {"delay_ms": ms}


@app.get("/_obs/state")
async def obs_state():
    return JSONResponse(_state)


@app.post("/_obs/reset")
async def obs_reset():
    _state["chat_log"].clear()
    _state["inflight"] = 0
    _state["max_inflight"] = 0
    _state["embeddings"].clear()
    return {"ok": True}


@app.get("/health")
async def health():
    return {"ok": True}
