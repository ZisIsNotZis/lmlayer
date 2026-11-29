"""A deterministic stand-in for a search backend, for tests only.

`core.search` speaks one contract:

    POST /            {"query": str, "top": int}
    ->   {"results": [{"url", "title", "snippet"}, ...]}

Any real service (a self-hosted index, or an adapter in front of a commercial
search API) can answer that shape, which is why the layer does not embed a
vendor's client. This module answers it from an in-memory corpus so the whole
path — model asks for a tool, layer runs the search, caller sees attributable
results — is reproducible offline with no key and no network.

It also exposes `/_obs/state` so a test can prove the search actually reached
the service rather than being answered from memory of an earlier turn.

    FAKE_SEARCH_CORPUS=/path/to/corpus.json uvicorn tests.fake_search:app

The corpus file is a JSON list of `{"url", "title", "snippet"}`; without one the
built-in three-document corpus below is used.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

_DEFAULT_CORPUS: list[dict[str, str]] = [
    {
        "url": "https://example.invalid/releases/v2.4",
        "title": "Version 2.4 release notes",
        "snippet": "Version 2.4 was published on 2026-11-27 and raises the default request timeout to 45 seconds.",
    },
    {
        "url": "https://example.invalid/guide/timeouts",
        "title": "Configuring request timeouts",
        "snippet": "Set TIMEOUT to override the default. The value is in seconds and applies to every upstream call.",
    },
    {
        "url": "https://example.invalid/changelog",
        "title": "Changelog",
        "snippet": "Older releases are listed here. Version 2.3 added the rerank endpoint.",
    },
]


def _load_corpus() -> list[dict[str, str]]:
    path = os.environ.get("FAKE_SEARCH_CORPUS")
    if not path:
        return _DEFAULT_CORPUS
    return json.loads(Path(path).read_text(encoding="utf-8"))


CORPUS = _load_corpus()
_state: dict[str, Any] = {"queries": [], "returned": 0}


def _tokens(text: str) -> set[str]:
    out: list[str] = []
    cur: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return set(out)


@app.post("/")
async def search(req: Request):
    """Answer one query: rank the corpus by token overlap, return the top n.

    Deliberately a little worse than a real search engine and deliberately
    deterministic: same query in, same rows out, so a test failure is a defect
    in the layer rather than noise from the ranking.
    """
    body = await req.json()
    query = str(body.get("query") or "")
    top = int(body.get("top") or 3)
    wanted = _tokens(query)
    scored = []
    for i, doc in enumerate(CORPUS):
        overlap = len(wanted & _tokens(" ".join([doc.get("title", ""), doc.get("snippet", "")])))
        if overlap:
            scored.append((overlap, i))
    scored.sort(key=lambda p: (-p[0], p[1]))
    results = [CORPUS[i] for _, i in scored[:max(0, top)]]
    _state["queries"].append(query)
    _state["returned"] = len(results)
    return JSONResponse({"query": query, "results": results})


@app.get("/search")
async def searxng_search(q: str = "", format: str = ""):
    """The SearXNG JSON contract: `GET /search?q=...&format=json`.

    SearXNG answers with `results: [{url, title, content, ...}]`; `content` is
    the snippet field there, which is the one difference from the generic
    contract. Reproducing its documented shape here is what lets the `searxng`
    backend be tested without a real instance: the code path and the field
    mapping are the real ones, only the ranking is synthetic.
    """
    if format != "json":
        # A real instance refuses the non-JSON formats it has not enabled, and
        # the JSON format itself is off by default. That refusal is the most
        # likely misconfiguration, so the fixture reproduces it rather than
        # being more permissive than the thing it stands in for.
        return JSONResponse({"error": "format not enabled"}, 403)
    wanted = _tokens(q)
    scored = []
    for i, doc in enumerate(CORPUS):
        overlap = len(wanted & _tokens(" ".join([doc.get("title", ""), doc.get("snippet", "")])))
        if overlap:
            scored.append((overlap, i))
    scored.sort(key=lambda p: (-p[0], p[1]))
    rows = [
        {"url": CORPUS[i]["url"], "title": CORPUS[i]["title"], "content": CORPUS[i]["snippet"], "engine": "fixture", "score": float(s)}
        for s, i in scored
    ]
    _state["queries"].append(q)
    _state["returned"] = len(rows)
    return JSONResponse({"query": q, "number_of_results": len(rows), "results": rows, "answers": [], "infoboxes": []})


@app.get("/_obs/state")
async def obs_state():
    return JSONResponse(_state)


@app.post("/_obs/reset")
async def obs_reset():
    _state["queries"].clear()
    _state["returned"] = 0
    return {"ok": True}


@app.get("/health")
async def health():
    return {"ok": True}
