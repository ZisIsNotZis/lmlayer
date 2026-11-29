"""Walk the README's quick start as written, with only normal synthetic use.

This is not a new capability test; it is the user's path. It executes the
commands the README gives a first-time reader and asserts that each documented
outcome actually appears, in both shapes the README describes:

* the smallest configuration (one chat server) answers a turn and reports
  `retrieval.degraded`, because retrieval is on by default and nothing serves
  it;
* the full three-model configuration seeds a document through
  `/v1/embeddings`, retrieves it on a chat turn, and returns `sources` with the
  document name it was given;
* `GET /v1/usage` reports a balance that moved by exactly the cost the turn
  reported, for a finite synthetic budget.

Everything is loopback, the fake upstream is deterministic, and the budget and
users are synthetic. Nothing here needs a database: this is the default
deployment the README documents first.

    .venv/bin/python tests/walkthrough.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.e2e import free_port, get_json_auth, wait_http  # noqa: E402

PY = sys.executable
DIM = 64
LOG = ROOT / "tests" / "_e2e_out"


def ok(msg: str) -> None:
    print("PASS " + msg)


def note(msg: str) -> None:
    print("     " + msg)


def fail(msg: str) -> None:
    print("FAIL " + msg)
    raise SystemExit(1)


def start_upstream() -> tuple[subprocess.Popen, str]:
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    LOG.mkdir(parents=True, exist_ok=True)
    log = open(LOG / "walk-upstream.log", "w")
    proc = subprocess.Popen(
        [PY, "-m", "uvicorn", "tests.fake_upstream:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT,
        env=dict(os.environ, FAKE_EMB_DIM=str(DIM)),
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    wait_http(url + "/health", timeout=60, proc=proc, log=LOG / "walk-upstream.log")
    return proc, url


def start_proxy(model: dict, quota: str | None) -> tuple[subprocess.Popen, int]:
    """Start `app:app` exactly as the README does, overriding only for loopback."""
    port = free_port()
    env = dict(os.environ)
    env["MODEL"] = json.dumps(model)
    env["EMBEDDING_DIM"] = str(DIM)
    env["EMBEDDING"] = "5"
    env["RERANK"] = "2"
    env["TOOL"] = ""
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env.pop("DB", None)  # the default deployment has no database
    if quota is None:
        env.pop("DEFAULT_QUOTA", None)
    else:
        env["DEFAULT_QUOTA"] = quota
    LOG.mkdir(parents=True, exist_ok=True)
    log = open(LOG / f"walk-proxy-{port}.log", "w")
    proc = subprocess.Popen(
        [PY, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    wait_http(f"http://127.0.0.1:{port}/docs", timeout=60, proc=proc, log=LOG / f"walk-proxy-{port}.log")
    return proc, port


def stop(proc: subprocess.Popen | None) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def post(port: int, path: str, body: dict, user: str) -> tuple[int, dict]:
    import httpx

    r = httpx.post(f"http://127.0.0.1:{port}{path}", headers={"x-user-id": user}, json=body, timeout=120)
    try:
        return r.status_code, r.json()
    except Exception:  # noqa: BLE001
        return r.status_code, {"raw": r.text[:300]}


def main() -> int:
    upstream, up_url = start_upstream()
    note(f"fake upstream on {up_url}")
    try:
        # ---------------------------------------------- the smallest configuration
        chat_only = {"qwen": {"cost": 1, "instances": {up_url: 2}}}
        proxy, port = start_proxy(chat_only, quota=None)
        try:
            status, body = post(port, "/v1/chat/completions", {"model": "qwen", "messages": [{"role": "user", "content": "Hello"}]}, "alice")
            if status != 200:
                fail(f"the README's smallest configuration did not answer: {status} {body}")
            ok("smallest configuration answers a chat turn (no 500, no database)")
            retrieval = body.get("retrieval") or {}
            if retrieval.get("degraded") is not True or retrieval.get("error") != "NotConfigured":
                fail(f"retrieval should report degraded/NotConfigured when no embedding model is listed: {retrieval}")
            ok("retrieval reports {degraded: true, error: NotConfigured} exactly as documented")

            usage = get_json_auth(f"http://127.0.0.1:{port}/v1/usage", "alice")
            if usage.get("quota") is not None:
                fail(f"an unconfigured deployment should report quota: null (unlimited), got {usage}")
            cost = float(body.get("cost") or 0)
            if cost <= 0:
                fail(f"a completed turn reported no cost: {body.get('cost')}")
            ok(f"/v1/usage reports quota: null for the default deployment; the turn cost {cost:.0f}")
        finally:
            stop(proxy)

        # ------------------------------------- the three-model retrieval walkthrough
        full = {
            "qwen": {"cost": 1, "instances": {up_url: 2}},
            "qwenEmb": {"cost": 1, "instances": {up_url: 4}, "embedding": True},
            "qwenRank": {"cost": 1, "instances": {up_url: 4}, "rerank": True},
        }
        proxy, port = start_proxy(full, quota="100000")
        try:
            opening = get_json_auth(f"http://127.0.0.1:{port}/v1/usage", "alice")["quota"]
            if not isinstance(opening, (int, float)):
                fail(f"a finite deployment should report a numeric balance, got {opening!r}")

            status, seed = post(
                port,
                "/v1/embeddings",
                {"model": "qwenEmb", "input": "The warranty is 24 months.", "document": "manual", "chunk": 10000},
                "alice",
            )
            if status != 200:
                fail(f"the documented seeding call failed: {status} {seed}")
            ok("POST /v1/embeddings with a document name seeds retrieval data")

            status, body = post(
                port,
                "/v1/chat/completions",
                {"model": "qwen", "messages": [{"role": "user", "content": "what is the warranty"}]},
                "alice",
            )
            if status != 200:
                fail(f"the chat turn after seeding failed: {status} {body}")
            sources = body.get("sources") or []
            if not sources:
                fail(f"no sources came back after seeding: retrieval={body.get('retrieval')}")
            docs = {s.get("document") for s in sources}
            if docs != {"manual"}:
                fail(f"provenance does not carry the seeded document name: {docs}")
            if not all("text" in s and "score" in s for s in sources):
                fail(f"a source is missing text or score: {sources[0]}")
            ok(f"the chat turn returns sources with the seeded document name ({len(sources)} source(s), docs={sorted(docs)})")

            turning = body.get("retrieval") or {}
            if turning.get("degraded"):
                fail(f"retrieval was degraded even though an embedding model was listed: {turning}")
            if not turning.get("candidates"):
                fail(f"retrieval reports no candidates: {turning}")
            ok(f"retrieval reports {turning['candidates']} candidate(s), reranked={turning.get('reranked')}")

            closing = get_json_auth(f"http://127.0.0.1:{port}/v1/usage", "alice")["quota"]
            moved = float(opening) - float(closing)
            chat_cost = float(body.get("cost") or 0)
            seed_cost = float(seed.get("cost") or 0)
            expected = chat_cost + seed_cost
            if abs(moved - expected) > 0.01:
                fail(
                    f"/v1/usage did not move by what the calls reported: moved {moved:.1f}, "
                    f"reported chat {chat_cost:.1f} + seed {seed_cost:.1f}"
                )
            ok(f"/v1/usage moved by exactly the reported cost: {moved:.1f} = {chat_cost:.1f} chat + {seed_cost:.1f} seed")
        finally:
            stop(proxy)
    finally:
        stop(upstream)

    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
