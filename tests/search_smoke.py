"""Check one search backend end to end, with your own instance and no fixture.

`tests/e2e.py` proves the search path against a deterministic local fixture, so
it proves the layer and nothing about a real engine. This script is the
complement: point it at the backend you actually run and it drives the ordinary
chat endpoint once, then tells you whether the caller got a web result.

    SEARCH_URL=http://127.0.0.1:8088 SEARCH_KIND=searxng \
        python tests/search_smoke.py --upstream http://127.0.0.1:8080

It needs an OpenAI-compatible chat upstream (any model server will do; the
question is a plain factual one) and nothing else. `--query` overrides the
question. The answer is not judged — a small model may answer badly — only that
a real page came back and was attributed:

    PASS backend answered, result reached the model, caller got the URL

Exit status is 0 only when that holds, so it is usable as a deployment gate.
Nothing is sent anywhere except your own upstream and your own search backend.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def free_port() -> int:
    import socket
    from contextlib import closing

    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 30.0, proc: subprocess.Popen | None = None, log: Path | None = None) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1) as r:
                if r.status < 500:
                    return
        except Exception as exc:  # noqa: BLE001
            last = exc
            if proc is not None and proc.poll() is not None:
                raise SystemExit(
                    f"{url}: exited with code {proc.returncode} before answering"
                    + (f"\n{log.read_text()[-2000:]}" if log is not None and log.exists() else "")
                )
            time.sleep(0.1)
    raise SystemExit(f"{url} did not become ready in {timeout:.0f}s: {last}")


def fail(msg: str) -> None:
    print("FAIL " + msg)
    raise SystemExit(1)


def ok(msg: str) -> None:
    print("PASS " + msg)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, help="OpenAI-compatible chat server, e.g. http://127.0.0.1:8080")
    ap.add_argument("--query", default="Who was Ada Lovelace?", help="A plain factual question")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    search_url = os.environ.get("SEARCH_URL")
    if not search_url:
        fail("SEARCH_URL is not set, so there is no backend to check")
    kind = os.environ.get("SEARCH_KIND", "generic").lower()

    model = json.dumps({"qwen": {"cost": 0, "instances": {args.upstream: 1}}})
    port = free_port()
    log = ROOT / "tests" / "_e2e_out" / "search_smoke.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        MODEL=model,
        TOOL="",
        EMBEDDING="0",
        SEARCH_TOP=str(args.top),
        DEFAULT_QUOTA="100000",
        PYTHONUNBUFFERED="1",
        OPENBLAS_NUM_THREADS="1",
    )
    env.pop("DB", None)
    print(f"     search backend {search_url} (kind {kind}), upstream {args.upstream}")
    with open(log, "w") as out:
        proxy = subprocess.Popen(
            [PY, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=ROOT,
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_http(f"http://127.0.0.1:{port}/docs", proc=proxy, log=log)
            from openai import OpenAI

            client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="unused", default_headers={"x-user-id": "smoke"})
            rsp = client.chat.completions.create(
                model="qwen",
                messages=[{"role": "user", "content": f"SEARCH: {args.query}"}],
            )
            extra = getattr(rsp, "model_extra", None) or {}
            sources = extra.get("sources") or getattr(rsp, "sources", None) or []
            search = extra.get("search") or getattr(rsp, "search", None) or {}
            if search.get("degraded"):
                fail(f"the search backend failed: {search.get('error')} (see {log})")
            if not search.get("sourced"):
                fail(f"no result was sourced from the backend: search={search} (see {log})")
            web = [i for i in sources if i.get("origin") == "search"]
            if not web:
                fail(f"the turn searched but the caller got no web source: {sources}")
            top = web[0]
            if not top.get("document", "").startswith(("http://", "https://")):
                fail(f"the returned source is not a URL: {top}")
            ok(f"backend answered; the model was given the result and the caller got {top['document']}")
            print(f"\n  query        {search.get('query')!r}")
            print(f"  results      {len(web)}")
            print(f"  top URL      {top['document']}")
            print(f"  top title    {top.get('title')!r}")
            print(f"  proxy log    {log}")
            return 0
        finally:
            proxy.terminate()
            try:
                proxy.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proxy.kill()


if __name__ == "__main__":
    sys.exit(main())
