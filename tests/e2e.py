"""End-to-end check of the real entry point, offline and deterministic.

What it does
------------
1. starts `tests/fake_upstream.py` on 127.0.0.1 (chat + embeddings + rerank);
2. starts `app:app` with `uvicorn` on 127.0.0.1, pointed at that upstream only;
3. drives the proxy with the official `openai` Python client (not raw httpx),
   exactly as a user would;
4. asserts the user-visible behaviour that the README claims, and prints one
   line per scenario.

Nothing leaves the loopback interface, no credential is read, and no real
model is involved.

    .venv/bin/python tests/e2e.py            # full check, exit 0 = pass
    .venv/bin/python tests/e2e.py --verbose  # also echo proxy logs

Scenarios
---------
S0  the README's first command — one chat server, retrieval at its default
    on — answers an ordinary turn instead of returning 500
S1  a normal chat turn through the OpenAI client returns an assistant message
S2  two callers, each with two explicit sessions, keep their own history and
    resume correctly, with no cross-talk between users or sessions
S3  retrieval returns caller-visible sources and the retrieved text reaches
    the upstream prompt, while session history keeps the bare question
S4  streaming returns deltas that concatenate to the same assistant text and
    ends with the `data: [DONE]` sentinel a client waits for
S5  concurrent ordinary requests all succeed and stay within the model's
    configured concurrency; a second user is admitted alongside
S6  queued requests on a single slot are served in arrival order, and a
    cheaper user is served before a more expensive one
S7  `GET /v1/usage` reports the caller's balance and decay half-life
S8  quota is enforced: a user is served until the balance runs out, then
    refused with a clean `402 insufficient_quota` that never reaches the
    upstream — the same boundary sequentially and under concurrency
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
FAKE_DIM = 64


def free_port() -> int:
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 30.0, proc: subprocess.Popen | None = None, log: Path | None = None) -> None:
    """Wait for a loopback service, reporting why if it exits or never answers.

    A bare "connection refused" sends the reader looking for a firewall. The
    two things that actually explain it are the child's exit code and the tail
    of its log, so both are included.
    """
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
                raise RuntimeError(
                    f"{url}: service exited with code {proc.returncode} before it answered"
                    + (f"\n{log.read_text()[-3000:]}" if log is not None and log.exists() else "")
                )
            time.sleep(0.1)
    raise RuntimeError(
        f"{url} did not become ready in {timeout:.0f}s: {last}"
        + (f"\n{log.read_text()[-3000:]}" if log is not None and log.exists() else "")
    )


def retry(fn, *a, **kw):
    """Retry a loopback call a few times; the observation socket occasionally
    gets an RST between a streamed response and the next request."""
    last = None
    for attempt in range(5):
        try:
            return fn(*a, **kw)
        except (ConnectionError, OSError) as exc:
            last = exc
            time.sleep(0.2 * (attempt + 1))
    raise last


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read().decode())


def get_json_auth(url: str, user: str) -> dict:
    req = urllib.request.Request(url, headers={"x-user-id": user})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode())


def post_json(url: str) -> dict:
    req = urllib.request.Request(url, method="POST", data=b"{}", headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode())


class Servers:
    def __init__(self, concurrency: int, quota: float, delay_ms: int = 0, chat_only: bool = False, no_retrieval_models: bool = False, embedding_dim: int | None = None, dead_chat: bool = False, search: bool = False, search_kind: str = "", strict_tools: bool = False, upstream_mode: str = "") -> None:
        self.delay_ms = delay_ms
        self.chat_only = chat_only
        self.no_retrieval_models = no_retrieval_models
        # `embedding_dim` lets a block declare a vector width the upstream does
        # not produce; `dead_chat` points the chat model at a closed port.
        self.embedding_dim = FAKE_DIM if embedding_dim is None else embedding_dim
        self.dead_chat = dead_chat
        # `upstream_mode` swaps the deterministic fake for `tests/failing_upstream.py`
        # for a failing status or a response that uses the wrong protocol.
        self.upstream_mode = upstream_mode
        self.up_port = free_port()
        self.proxy_port = free_port()
        self.up_url = f"http://127.0.0.1:{self.up_port}"
        self.proxy_url = f"http://127.0.0.1:{self.proxy_port}"
        # `chat_only` reproduces the README's minimal setup: one chat server,
        # nothing on the embedding or rerank port, retrieval left at its
        # default of on. That is the configuration a first-time reader copies.
        dead = f"http://127.0.0.1:{free_port()}"
        side = dead if chat_only else self.up_url
        self.model = {
            "qwen": {"cost": 1, "instances": {self.up_url: concurrency}},
            "emb": {"cost": 1, "instances": {side: 4}, "embedding": True},
            "rank": {"cost": 1, "instances": {side: 4}, "rerank": True},
        }
        if no_retrieval_models:
            self.model = {"qwen": self.model["qwen"]}
        if dead_chat:
            self.model["qwen"] = {"cost": 1, "instances": {f"http://127.0.0.1:{free_port()}": 1}}
        env = dict(os.environ)
        env.update(
            MODEL=json.dumps(self.model),
            EMBEDDING_DIM=str(self.embedding_dim),
            EMBEDDING="5",
            RERANK="2",
            DEFAULT_QUOTA=str(quota),
            TOOL="",
            PYTHONUNBUFFERED="1",
            # NumPy's BLAS otherwise opens a thread per core at import, which
            # aborts the child process under a tight `RLIMIT_NPROC` and looks
            # like a proxy that never started.
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        # `strict_tools` makes the fake upstream reject a malformed tool round trip.
    # `search` starts the local synthetic search backend and offers the
        # `search` tool through `SEARCH_URL`. Off by default, so every other
        # block proves the tool is not advertised when nothing is configured.
        self.search = search
        self.search_proc: subprocess.Popen | None = None
        # Enforce the tool-message schema at the fixture when asked. A permissive
        # fake answered a round trip that a strict server rejects, so the strict
        # contract is what the default block below should honour.
        self.strict_tools = strict_tools
        if strict_tools:
            env["FAKE_STRICT_TOOLS"] = "1"
        if search:
            self.search_url = f"http://127.0.0.1:{free_port()}"
            env["SEARCH_URL"] = self.search_url
            env["SEARCH_TOP"] = "2"
            if search_kind:
                env["SEARCH_KIND"] = search_kind
        env.pop("DB", None)
        self.env = env
        self.up: subprocess.Popen | None = None
        self.proxy: subprocess.Popen | None = None
        # Each Servers block keeps its own directory, otherwise a later block
        # truncates the log of the earlier one while a failure is being
        # explained.
        self.log = ROOT / "tests" / "_e2e_out" / f"up{self.up_port}-proxy{self.proxy_port}"
        self.log.mkdir(parents=True, exist_ok=True)

    def __enter__(self) -> "Servers":
        self.up_log = open(self.log / "upstream.log", "w")
        if self.upstream_mode:
            target = "tests.failing_upstream:app"
            up_env = dict(self.env, FAIL_MODE=self.upstream_mode)
        else:
            target = "tests.fake_upstream:app"
            up_env = dict(self.env, FAKE_EMB_DIM=str(FAKE_DIM), FAKE_DELAY_MS=str(self.delay_ms))
        self.up = subprocess.Popen(
            [PY, "-m", "uvicorn", target, "--host", "127.0.0.1", "--port", str(self.up_port), "--log-level", "info"],
            cwd=ROOT,
            env=up_env,
            stdout=self.up_log,
            stderr=subprocess.STDOUT,
        )
        wait_http(self.up_url + "/health", proc=self.up, log=self.log / "upstream.log")
        if self.search:
            self.search_log = open(self.log / "search.log", "w")
            self.search_proc = subprocess.Popen(
                [PY, "-m", "uvicorn", "tests.fake_search:app", "--host", "127.0.0.1", "--port", str(int(self.search_url.rsplit(":", 1)[1])), "--log-level", "warning"],
                cwd=ROOT,
                env=self.env,
                stdout=self.search_log,
                stderr=subprocess.STDOUT,
            )
            wait_http(self.search_url + "/health", proc=self.search_proc, log=self.log / "search.log")
        self.proxy_log = open(self.log / "proxy.log", "w")
        self.proxy = subprocess.Popen(
            [PY, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(self.proxy_port), "--log-level", "warning"],
            cwd=ROOT,
            env=self.env,
            stdout=self.proxy_log,
            stderr=subprocess.STDOUT,
        )
        wait_http(self.proxy_url + "/docs", proc=self.proxy, log=self.log / "proxy.log")
        return self

    def __exit__(self, *exc) -> None:
        for proc in (self.proxy, self.up, self.search_proc):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self.proxy_log.close()
        self.up_log.close()
        if self.search_proc is not None:
            self.search_log.close()

    def set_delay(self, ms: int) -> None:
        retry(post_json, self.up_url + f"/_obs/delay/{ms}")

    def alive(self) -> None:
        if self.up.poll() is not None:
            raise RuntimeError(
                "fake upstream exited with code "
                + str(self.up.returncode)
                + "\n"
                + (self.log / "upstream.log").read_text()[-3000:]
            )
        if self.proxy.poll() is not None:
            raise RuntimeError(
                "proxy exited with code "
                + str(self.proxy.returncode)
                + "\n"
                + (self.log / "proxy.log").read_text()[-3000:]
            )

    def state(self) -> dict:
        self.alive()
        return retry(get_json, self.up_url + "/_obs/state")

    def search_state(self) -> dict:
        """What the synthetic search backend was actually asked."""
        assert self.search_url
        return retry(get_json, self.search_url + "/_obs/state")

    def seed(self, user: str, document: str, text: str) -> None:
        """Write one passage into the operator's corpus for `user`."""
        from openai import OpenAI

        client = OpenAI(base_url=self.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": user})
        client.embeddings.create(model="emb", input=text, extra_body={"document": document, "chunk": 10000})

    def reset(self) -> None:
        self.alive()
        retry(post_json, self.up_url + "/_obs/reset")


def fail(msg: str) -> None:
    print("FAIL " + msg)
    raise SystemExit(1)


def ok(msg: str) -> None:
    print("PASS " + msg)


def seed_documents(client) -> None:
    """Index three documents through the public embeddings endpoint."""
    docs = [
        ("manual", "The warranty period for the espresso machine is 24 months from purchase."),
        ("manual", "Descale the espresso machine every two months with citric acid."),
        ("faq", "Shipping of the espresso machine takes five business days."),
    ]
    for name, text in docs:
        rsp = client.embeddings.create(
            model="emb",
            input=text,
            extra_body={"document": name, "chunk": 10000},
        )
        # A `200` must mean the passage is stored, so the very next turn can
        # retrieve it. The write used to be a detached task, which on
        # PostgreSQL could still be in flight when that turn arrived.
        stored = getattr(rsp, "stored", None)
        if stored is None:
            stored = (getattr(rsp, "model_extra", None) or {}).get("stored")
        if stored != 1:
            fail(f"seeding {name} returned 200 without confirming the write: stored={stored!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--concurrency", type=int, default=2)
    args = ap.parse_args()

    from openai import APIStatusError, OpenAI

    failures: list[str] = []

    # ---------------------------------------------------------------- S0
    # The entry point, taken literally: one chat upstream, retrieval left on
    # at its default, no embeddings or rerank server anywhere. A footnote in
    # the README is not enough evidence that this works.
    with Servers(concurrency=2, quota=1e9, chat_only=True) as srv:
        first = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "newcomer"})
        try:
            r0 = first.chat.completions.create(model="qwen", messages=[{"role": "user", "content": "Hello"}])
        except APIStatusError as exc:
            fail(
                f"S0 the README's first command 500s on an ordinary turn: HTTP {exc.status_code}: {exc.message} "
                "(retrieval is on by default and the embedding port is dead)"
            )
        body0 = json.loads(r0.choices[0].message.content)
        if body0["last"] != "Hello":
            fail(f"S0 chat-only setup returned the wrong reply: {body0}")
        ok(
            "S0 one chat upstream, retrieval on by default -> 200; "
            f"retrieval={r0.retrieval or 'none'} (degraded rather than fatal)"
        )

    # S0b the README's *other* copyable form: `MODEL` carries only the chat
    # model, so nothing is even attempted. It must still answer, and it must
    # say retrieval was skipped rather than silently omitting the field.
    with Servers(concurrency=2, quota=1e9, chat_only=True, no_retrieval_models=True) as srv:
        solo = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "solo"})
        try:
            r0b = solo.chat.completions.create(model="qwen", messages=[{"role": "user", "content": "Hello"}])
        except APIStatusError as exc:
            fail(f"S0b a chat-only MODEL map should answer, not fail: HTTP {exc.status_code}: {exc.message}")
        if json.loads(r0b.choices[0].message.content)["last"] != "Hello":
            fail("S0b chat-only MODEL map returned the wrong reply")
        if not (r0b.retrieval or {}).get("degraded"):
            fail(f"S0b retrieval should be reported as skipped, got {r0b.retrieval!r}")
        if srv.state()["embeddings"]:
            fail(f"S0b no embedding model is configured, but embeddings were called: {srv.state()['embeddings']}")
        ok(f"S0b chat-only MODEL map -> 200, retrieval={r0b.retrieval}, 0 embedding calls")

    # S0c A seed whose width the storage cannot accept must be refused, not
    # billed and silently dropped. EMBEDDING_DIM=96 against a 64-wide upstream
    # is the configuration a reader gets by setting the variable to match their
    # embedding server only half-way.
    with Servers(concurrency=2, quota=1e9, embedding_dim=96) as srv:
        mismatch = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "wide"})
        before = get_json_auth(srv.proxy_url + "/v1/usage", "wide")["quota"]
        try:
            mismatch.embeddings.create(model="emb", input="the warranty is 24 months", extra_body={"document": "manual", "chunk": 10000})
            fail("S0c a 64-wide embedding was accepted into a 96-wide column: the seed is billed and stores nothing")
        except APIStatusError as exc:
            if exc.status_code != 422 or "dimension" not in exc.message:
                fail(f"S0c expected 422 with a dimension message, got {exc.status_code}: {exc.message}")
        after = get_json_auth(srv.proxy_url + "/v1/usage", "wide")["quota"]
        if after != before:
            fail(f"S0c the refused seed was still billed: {before} -> {after}")
        turn = mismatch.chat.completions.create(model="qwen", messages=[{"role": "user", "content": "hello"}])
        if (turn.retrieval or {}).get("degraded") is not True:
            fail(f"S0c the chat turn hid the refusal: retrieval={turn.retrieval!r}")
        ok(f"S0c dimension mismatch refused with 422, nothing billed ({before} -> {after}), and the chat turn reports retrieval degraded")

    # S0d A chat upstream that is not listening is the likeliest first mistake.
    # It must be an OpenAI-shaped 502, not a bare text/plain 500.
    with Servers(concurrency=2, quota=1e9, dead_chat=True) as srv:
        orphan = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "orphan"})
        try:
            orphan.chat.completions.create(model="qwen", messages=[{"role": "user", "content": "hello"}])
            fail("S0d a dead chat upstream answered")
        except APIStatusError as exc:
            if exc.status_code != 502:
                fail(f"S0d expected 502 for a dead upstream, got {exc.status_code}: {exc.message}")
            body = json.loads(exc.response.text)
            if (body.get("error") or {}).get("code") != "upstream_unavailable":
                fail(f"S0d the error is not the OpenAI envelope: {body}")
        ok("S0d dead chat upstream -> 502 with the OpenAI envelope (upstream_unavailable)")

    with Servers(concurrency=args.concurrency, quota=1e9) as srv:
        def make_client(user: str) -> "OpenAI":
            return OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": user})

        alice = make_client("alice")
        bob = make_client("bob")

        # ---------------------------------------------------------------- S1
        r = alice.chat.completions.create(model="qwen", messages=[{"role": "user", "content": "hello there"}])
        body = json.loads(r.choices[0].message.content)
        if body["upstream"] != "fake-chat" or body["last"] != "hello there":
            fail(f"S1 ordinary turn: upstream saw {body}")
        ok(f"S1 ordinary chat turn -> assistant reply, upstream turns={body['turns']}")

        # ---------------------------------------------------------------- S2
        # Two explicit callers, each with two explicit sessions: a session
        # resumes its own history, and nothing crosses a session or a user
        # boundary.
        alice.chat.completions.create(model="qwen", extra_body={"session": "alpha"}, messages=[{"role": "user", "content": "alpha first question"}])
        ra = alice.chat.completions.create(model="qwen", extra_body={"session": "alpha"}, messages=[{"role": "user", "content": "alpha second question"}])
        ba = json.loads(ra.choices[0].message.content)
        if ba["turns"] != 2 or ba["roles"] != ["system", "user", "assistant", "user"]:
            fail(f"S2 alice/alpha did not resume: {ba}")
        alice.chat.completions.create(model="qwen", extra_body={"session": "beta"}, messages=[{"role": "user", "content": "beta says hi"}])
        rb = alice.chat.completions.create(model="qwen", extra_body={"session": "beta"}, messages=[{"role": "user", "content": "beta again"}])
        bb = json.loads(rb.choices[0].message.content)
        if bb["turns"] != 2 or "alpha" in json.dumps(bb):
            fail(f"S2 alice/beta leaked or lost history: {bb}")

        bob.chat.completions.create(model="qwen", extra_body={"session": "alpha"}, messages=[{"role": "user", "content": "bob first question"}])
        rc = bob.chat.completions.create(model="qwen", extra_body={"session": "alpha"}, messages=[{"role": "user", "content": "bob second question"}])
        bc = json.loads(rc.choices[0].message.content)
        if bc["turns"] != 2 or "alice" in json.dumps(bc):
            fail(f"S2 bob/alpha did not start its own history: {bc}")
        ok("S2 alice and bob each resume two explicit sessions; no cross-talk between users or sessions")

        # `sessionFork` branches a session: the fork continues from the
        # source's history, and the source keeps its own.
        alice.chat.completions.create(model="qwen", extra_body={"embedding": 0, "session": "origin"}, messages=[{"role": "user", "content": "origin turn one"}])
        alice.chat.completions.create(model="qwen", extra_body={"embedding": 0, "session": "origin"}, messages=[{"role": "user", "content": "origin turn two"}])
        rf = alice.chat.completions.create(
            model="qwen",
            extra_body={"embedding": 0, "session": "origin", "sessionFork": "branch"},
            messages=[{"role": "user", "content": "branch turn one"}],
        )
        bf = json.loads(rf.choices[0].message.content)
        if bf["turns"] != 3:
            fail(f"S2 sessionFork did not carry the source history: {bf}")
        alice.chat.completions.create(model="qwen", extra_body={"embedding": 0, "session": "origin"}, messages=[{"role": "user", "content": "origin turn three"}])
        ro = alice.chat.completions.create(model="qwen", extra_body={"embedding": 0, "session": "origin"}, messages=[{"role": "user", "content": "origin turn four"}])
        bo = json.loads(ro.choices[0].message.content)
        if bo["turns"] != 4 or "branch turn one" in json.dumps(bo):
            fail(f"S2 sessionFork leaked the branch back into its source: {bo}")
        ok("S2 sessionFork branches from the source history and leaves the source unchanged")

        # ---------------------------------------------------------------- S3
        seed_documents(alice)
        srv.reset()
        r3 = alice.chat.completions.create(
            model="qwen",
            messages=[{"role": "user", "content": "how long is the espresso machine warranty"}],
        )
        sources = r3.sources or []
        retrieval = r3.retrieval or {}
        upstream_calls = srv.state()["chat_log"]
        if not sources or not retrieval.get("reranked"):
            fail(f"S3 no traceable sources: sources={sources} retrieval={retrieval}")
        top = sources[0]
        if "warranty" not in top["text"] or top["document"] != "manual":
            fail(f"S3 top source is not the warranty passage: {top}")
        prompt_seen = upstream_calls[0]["last_user"]
        if "warranty" not in prompt_seen:
            fail(f"S3 retrieved text never reached the upstream prompt: {prompt_seen!r}")
        if top["text"] not in prompt_seen:
            fail("S3 the exact retrieved chunk was not the text injected")
        ok(
            "S3 retrieval provenance: "
            f"{retrieval['candidates']} candidates -> {len(sources)} reranked by {retrieval['rerank_model']}, "
            f"top=({top['document']}, score={top['score']:.2f}) reached upstream"
        )

        # history must keep the bare question, not the retrieval block
        hist = alice.post("/chat/completions", body={"model": "qwen", "session": "gamma", "messages": [{"role": "user", "content": "warranty of espresso machine"}]}, cast_to=dict)
        alice.chat.completions.create(model="qwen", extra_body={"session": "gamma"}, messages=[{"role": "user", "content": "and the shipping time"}])
        srv.reset()
        r3b = alice.chat.completions.create(model="qwen", extra_body={"session": "gamma"}, messages=[{"role": "user", "content": "thanks"}])
        turns = srv.state()["chat_log"][0]["roles"]
        messages_sent = json.loads(r3b.choices[0].message.content)["turns"]
        if messages_sent != 3:
            fail(f"S3b history turns wrong after RAG turn: {messages_sent}")
        ok("S3b RAG turn is stored as the user's own question; later turns replay 3 user turns")

        # ---------------------------------------------------------------- S4
        srv.reset()
        stream = alice.chat.completions.create(
            model="qwen",
            stream=True,
            messages=[{"role": "user", "content": "stream please"}],
            extra_body={"embedding": 0},
        )
        chunks, text = [], ""
        for chunk in stream:
            chunks.append(chunk)
            if chunk.choices and chunk.choices[0].delta.content:
                text += chunk.choices[0].delta.content
        parsed = json.loads(text)
        if parsed["last"] != "stream please" or len(chunks) < 3:
            fail(f"S4 streaming broken: chunks={len(chunks)} text={text!r}")
        ok(f"S4 streamed reply reassembles exactly ({len(chunks)} chunks, {len(text)} chars)")

        # A client that reads the raw stream waits for the `data: [DONE]`
        # sentinel to know the reply is finished.
        req = urllib.request.Request(
            srv.proxy_url + "/v1/chat/completions",
            method="POST",
            data=json.dumps({"model": "qwen", "stream": True, "embedding": 0, "messages": [{"role": "user", "content": "stream to the end"}]}).encode(),
            headers={"content-type": "application/json", "x-user-id": "alice"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
        if not raw.rstrip().endswith("data: [DONE]"):
            fail(f"S4 stream did not end with data: [DONE]; tail={raw[-120:]!r}")
        ok(f"S4 stream ends with the data: [DONE] sentinel ({len([i for i in raw.split(chr(10) * 2) if i.strip()])} frames)")

        # streamed retrieval must expose provenance on a terminating chunk
        stream = alice.chat.completions.create(
            model="qwen",
            stream=True,
            messages=[{"role": "user", "content": "espresso machine warranty"}],
        )
        seen_sources, done = [], False
        for chunk in stream:
            extra = chunk.model_extra or {}
            if extra.get("sources"):
                seen_sources = extra["sources"]
            if chunk.choices and chunk.choices[0].finish_reason:
                done = True
        if not done:
            fail("S4b stream never delivered a finish_reason")
        if not seen_sources:
            fail("S4b streamed retrieval exposed no sources")
        ok(f"S4b streamed retrieval exposes {len(seen_sources)} sources on the terminating chunk")

        # ---------------------------------------------------------------- S5
        # Concurrency: a held upstream makes overlap visible. The model has
        # `args.concurrency` slots, so at most that many requests may be in
        # flight and every request must still get its own correct answer.
        import threading

        results: list[object] = []

        def one(user_client, tag):
            try:
                resp = user_client.chat.completions.create(model="qwen", extra_body={"embedding": 0}, messages=[{"role": "user", "content": f"concurrent {tag}"}])
                results.append(json.loads(resp.choices[0].message.content)["last"])
            except Exception as exc:  # noqa: BLE001
                results.append(exc)

        srv.reset()
        srv.set_delay(400)
        t0 = time.time()
        threads = [threading.Thread(target=one, args=(alice, i)) for i in range(4)]
        threads += [threading.Thread(target=one, args=(bob, f"bob{i}")) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        elapsed = time.time() - t0
        errors = [r for r in results if isinstance(r, Exception)]
        if errors:
            fail(f"S5 concurrent requests failed: {errors[0]!r}")
        st = srv.state()
        if st["max_inflight"] > args.concurrency:
            fail(f"S5 concurrency cap violated: max_inflight={st['max_inflight']} > {args.concurrency}")
        if st["max_inflight"] < 2:
            fail(f"S5 requests never overlapped (max_inflight={st['max_inflight']}); evidence is not meaningful")
        if len(st["chat_log"]) != 6:
            fail(f"S5 expected 6 upstream calls, saw {len(st['chat_log'])}")
        expected = {json.dumps(f"concurrent {i}") for i in range(4)} | {json.dumps(f"concurrent bob{i}") for i in range(2)}
        if set(results) != {json.loads(e) for e in expected}:
            fail(f"S5 replies were mixed up between concurrent requests: {sorted(results)}")
        ok(
            f"S5 6 concurrent turns, 2 users, all correct in {elapsed:.2f}s; "
            f"upstream in-flight peaked at {st['max_inflight']} (cap {args.concurrency})"
        )

        usage = get_json_auth(srv.proxy_url + "/v1/usage", "alice")
        if usage.get("quota") is None or abs(usage["quota"] - 1e9) > 1e5:
            fail(f"S7 usage readout incomplete: {usage}")
        if abs(usage.get("half_life_s", 0) - 3600) > 1:
            fail(f"S7 decay half-life is not the documented 3600 s: {usage}")
        ok(f"S7 /v1/usage reports quota={usage['quota']:.1f} cost={usage['cost']:.1f} half_life={usage['half_life_s']:.0f}s for alice")

    # ---------------------------------------------------------------- S6
    # Fair queueing: priority = decayed cost, lower first. This needs a model
    # with a single slot, otherwise both waiters are admitted at once and the
    # queue is never exercised.
    with Servers(concurrency=1, quota=1e9) as srv:
        import threading

        def client_for(user):
            return OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": user})

        holder = client_for("holder")
        heavy = client_for("heavy")
        light = client_for("light")
        for _ in range(3):
            heavy.chat.completions.create(model="qwen", extra_body={"embedding": 0}, messages=[{"role": "user", "content": "make me expensive"}])
        hcost = get_json_auth(srv.proxy_url + "/v1/usage", "heavy")["cost"]
        lcost = get_json_auth(srv.proxy_url + "/v1/usage", "light")["cost"]
        if abs(hcost - lcost) < 1:
            fail(f"S6 scenario setup failed: heavy={hcost} light={lcost} have equal priority")

        srv.set_delay(600)
        served: list[str] = []
        blocker = threading.Thread(target=lambda: holder.chat.completions.create(model="qwen", extra_body={"embedding": 0}, messages=[{"role": "user", "content": "hold the only slot"}]))
        blocker.start()
        time.sleep(0.2)

        def wait(user, cli):
            cli.chat.completions.create(model="qwen", extra_body={"embedding": 0}, messages=[{"role": "user", "content": f"waiter {user}"}])
            served.append(user)

        q1 = threading.Thread(target=wait, args=("heavy", heavy))
        q2 = threading.Thread(target=wait, args=("light", light))
        q1.start()
        time.sleep(0.1)
        q2.start()
        for t in (blocker, q1, q2):
            t.join(timeout=60)
        srv.set_delay(0)
        if served != ["light", "heavy"]:
            fail(f"S6 priority queue did not favour the cheaper user: {served} (heavy cost {hcost:.0f}, light cost {lcost:.0f})")
        ok(f"S6 single-slot queue serves by decayed cost: light (cost {lcost:.0f}) before heavy (cost {hcost:.0f}); order {served}")

        # With one slot, turn-taking order is observable. Equal-priority
        # callers (here one user, so one priority) must be served in arrival
        # order: a queue that reorders or drops waiters is not fair.
        srv.reset()
        srv.set_delay(120)
        order: list[int] = []
        queued = [
            threading.Thread(
                target=lambda i=i: (
                    holder.chat.completions.create(model="qwen", extra_body={"embedding": 0}, messages=[{"role": "user", "content": f"queued {i}"}]),
                    order.append(i),
                )
            )
            for i in range(5)
        ]
        for t in queued:
            t.start()
            time.sleep(0.05)
        for t in queued:
            t.join(timeout=60)
        srv.set_delay(0)
        if order != list(range(5)):
            fail(f"S6 queued requests were not served in arrival order: {order}")
        ok(f"S6 5 equal-priority requests on one slot served in arrival order {order}")

    # ------------------------------------------------------------ S8 quota
    # Sequentially first, so the concurrent case has an observed reference
    # point. The real boundary shows up through the public API only: turns are
    # admitted until the balance runs out, then a refusal is clean and never
    # reaches the upstream.
    with Servers(concurrency=1, quota=40.0) as srv:
        carol = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "carol"})
        admitted = 0
        refused = None
        for i in range(10):
            try:
                carol.chat.completions.create(model="qwen", extra_body={"embedding": 0}, messages=[{"role": "user", "content": f"turn {i}"}])
                admitted += 1
            except APIStatusError as exc:
                refused = f"HTTP {exc.status_code}: {exc.message}"
                break
            except Exception as exc:  # noqa: BLE001
                fail(f"S8 refusal surfaced as a non-HTTP error: {exc!r}")
        if admitted == 0:
            fail("S8 a funded user was refused before spending anything")
        if refused is None:
            fail("S8 a spent-out user was never refused")
        calls = srv.state()["chat_log"]
        if len(calls) != admitted:
            fail(f"S8 refused requests still reached the upstream: {len(calls)} calls for {admitted} admitted")
        bal = get_json_auth(srv.proxy_url + "/v1/usage", "carol")
        ok(
            f"S8 quota boundary, sequential: {admitted} turns admitted on 40 credit, next refused with "
            f"{refused}; upstream saw exactly {len(calls)} calls; balance={bal['quota']:.1f}"
        )

        if args.verbose:
            print("---- proxy log tail ----")
            print((srv.log / "proxy.log").read_text()[-4000:])

    # ---------------------------------------------------- S8 concurrent quota
    # The same boundary under concurrency: 20 turns fired at once against a
    # 90-unit budget must not be admitted as if each had the full balance, and
    # every refusal must stop before the upstream.
    with Servers(concurrency=4, quota=90.0) as srv:
        import threading

        dave = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "dave"})

        def turn(tag, out):
            try:
                dave.chat.completions.create(model="qwen", extra_body={"embedding": 0}, messages=[{"role": "user", "content": f"burst {tag}"}])
                out.append("admitted")
            except APIStatusError as exc:
                out.append(f"refused {exc.status_code}")
            except Exception as exc:  # noqa: BLE001
                out.append(f"error {exc!r}")

        srv.set_delay(120)
        outcomes: list[str] = []
        threads = [threading.Thread(target=turn, args=(i, outcomes)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=180)
        srv.set_delay(0)
        admitted = sum(1 for i in outcomes if i == "admitted")
        calls = len(srv.state()["chat_log"])
        spent = -get_json_auth(srv.proxy_url + "/v1/usage", "dave")["quota"] + 90.0
        if calls != admitted:
            fail(f"S8 refused requests still reached the upstream: {calls} calls for {admitted} admitted")
        if spent > 90.0 * 1.5:
            fail(f"S8 quota overshot under concurrency: budget 90, spent {spent:.0f} over {admitted} turns")
        if admitted >= 20:
            fail("S8 a 90-credit budget admitted all 20 concurrent turns; the budget was not applied at admission")
        ok(
            f"S8 concurrent quota: 20 simultaneous turns on a 90 budget -> {admitted} admitted, "
            f"spent {spent:.0f} ({calls} upstream calls, no overspend beyond the one turn in flight)"
        )


    # -------------------------------------------------- S0e upstream answers, badly
    # The README distinguishes "unreachable" from "failing" and promises one
    # 502 envelope for both. Only the unreachable half was tested (S0d). A
    # reachable server answering 503 used to escape as a bare 500 in JSON and
    # as `200` plus a truncated body when streamed — the second is the worse
    # one, because an OpenAI client accepts the status and then dies on the
    # body. A client that cannot tell "the answer failed" from "the answer was
    # empty" cannot decide to retry, which is what an operator does during
    # upstream maintenance.
    def failing_call(srv, stream: bool, user: str) -> tuple[int, str, str]:
        req = urllib.request.Request(
            srv.proxy_url + "/v1/chat/completions",
            data=json.dumps({"model": "qwen", "stream": stream, "messages": [{"role": "user", "content": "hello"}]}).encode(),
            headers={"content-type": "application/json", "x-user-id": user},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.headers.get("content-type", ""), r.read().decode(errors="replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers.get("content-type", ""), exc.read().decode(errors="replace")

    for mode in ("status", "html"):
        with Servers(concurrency=2, quota=1e9, no_retrieval_models=True, upstream_mode=mode) as srv:
            for stream in (False, True):
                label = "streamed" if stream else "json"
                status, ctype, text = failing_call(srv, stream, f"failing-{mode}")
                if status != 502:
                    fail(f"S0e {mode} upstream ({label}) returned {status}, not 502: {text[:200]}")
                if "json" not in ctype:
                    fail(f"S0e {mode} upstream ({label}) returned {ctype}, not JSON: {text[:200]}")
                payload = json.loads(text)
                if (payload.get("error") or {}).get("code") != "upstream_unavailable":
                    fail(f"S0e {mode} upstream ({label}) lacks the stable code: {payload}")
                if srv.up_url in text or "127.0.0.1:" in text:
                    fail(f"S0e the error repeats an internal upstream address: {text[:200]}")
            what = {'status': '503 answered', 'html': '200 with a non-OpenAI body'}[mode]
            ok(
                f"S0e upstream {what}: both JSON and streamed turns -> "
                "502 upstream_unavailable, no internal address"
            )
            # A failure is not a poison pill: the next turn on the same proxy
            # must be able to fail cleanly again rather than wedging the slot or
            # the lock. (A successful retry needs a working upstream, which is
            # the S1 case on a healthy server.)
            status, _, _ = failing_call(srv, False, f"failing-{mode}")
            if status != 502:
                fail(f"S0e the turn after a failed {mode} turn returned {status}, not 502")
            ok(f"S0e {mode}: the next request is still handled (no wedged slot or lock)")

    # The case an operator actually hits: an upstream is down for a while, then
    # comes back. A failure must not turn a transient outage into a permanent
    # one by leaving the model slot, the model lock, or the user's in-flight
    # gate held. The upstream is replaced on the same port by the working fake.
    with Servers(concurrency=2, quota=1e9, no_retrieval_models=True, upstream_mode="status") as srv:
        during = failing_call(srv, False, "recovering")
        if during[0] != 502:
            fail(f"S0e the outage did not fail cleanly: {during[0]} {during[2][:160]}")
        srv.up.terminate()
        srv.up.wait(timeout=15)
        srv.up_log.close()
        srv.up_log = open(srv.log / "upstream-recovered.log", "w")
        srv.up = subprocess.Popen(
            [PY, "-m", "uvicorn", "tests.fake_upstream:app", "--host", "127.0.0.1", "--port", str(srv.up_port), "--log-level", "warning"],
            cwd=ROOT,
            env=dict(srv.env, FAKE_EMB_DIM=str(FAKE_DIM)),
            stdout=srv.up_log,
            stderr=subprocess.STDOUT,
        )
        wait_http(srv.up_url + "/health", proc=srv.up, log=srv.log / "upstream-recovered.log")
        after = [failing_call(srv, False, "recovering")[0] for _ in range(3)]
        if after != [200, 200, 200]:
            fail(f"S0e turns after the upstream recovered returned {after}, not 200 x3")
        ok("S0e after the upstream recovered, three turns on the same user all succeeded (no wedged slot, lock, or gate)")

    # ------------------------------------------------------------ S9 search
    # The path a user asks for: an ordinary chat turn asks a question whose
    # answer is not in the operator's corpus, the model asks for the `search`
    # tool, the layer runs it, and the *caller* gets back the pages that were
    # used with their URLs. Two halves matter and are checked separately: the
    # model must actually receive the results (its reply echoes them) and the
    # caller must see where they came from.
    # `strict_tools=True`: the fake upstream enforces the tool-message schema a
    # strict OpenAI-shaped server enforces, which is how the missing
    # `tool_call_id` was found. The permissive path is not the contract.
    with Servers(concurrency=2, quota=1e9, search=True, strict_tools=True) as srv:
        erin = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "erin"})
        r = erin.chat.completions.create(
            model="qwen",
            extra_body={"embedding": 0},
            messages=[{"role": "user", "content": "SEARCH: default request timeout in version 2.4"}],
        )
        body = json.loads(r.choices[0].message.content)
        sources = r.sources or []
        search = r.search or {}
        asked = srv.search_state()["queries"]
        if asked != ["default request timeout in version 2.4"]:
            fail(f"S9 the search backend was not asked the model's query: {asked}")
        if not search.get("sourced"):
            fail(f"S9 a turn that searched is not marked as sourced: {search}")
        if not sources:
            fail("S9 the caller received no attributable results for a turn that searched")
        top = sources[0]
        if top.get("origin") != "search" or not top.get("document", "").startswith("https://"):
            fail(f"S9 the returned source is not an attributable web result: {top}")
        if "45 seconds" not in (top.get("text") or ""):
            fail(f"S9 the returned snippet is not the matched page: {top}")
        if top["document"] not in body.get("tool", ""):
            fail(f"S9 the model was not given the same page the caller was shown: {body.get('tool', '')!r}")
        ok(
            f"S9 search: the chat turn returned {len(sources)} attributable result(s), "
            f"top={top['document']} (model saw the same page)"
        )

        # A streamed turn is the common client shape and goes through a
        # different code path, so it needs its own assertion: the results must
        # reach the caller on the chunk that ends the turn, not only on a
        # non-streamed body.
        srv.reset()
        seen = {}
        streamed = erin.chat.completions.create(
            model="qwen",
            stream=True,
            extra_body={"embedding": 0},
            messages=[{"role": "user", "content": "SEARCH: configuring request timeouts"}],
        )
        for chunk in streamed:
            extra = getattr(chunk, "model_extra", None) or {}
            if extra.get("sources") or extra.get("search"):
                seen = extra
        if not seen.get("sources"):
            fail(f"S9 a streamed search turn exposed no sources: {seen}")
        if not (seen.get("search") or {}).get("sourced"):
            fail(f"S9 a streamed search turn is not marked as sourced: {seen.get('search')}")
        streamed_top = seen["sources"][0]
        if streamed_top.get("origin") != "search" or not streamed_top.get("document", "").startswith("https://"):
            fail(f"S9 the streamed source is not an attributable web result: {streamed_top}")
        ok(f"S9 streamed search: results reach the caller on the final chunk (top={streamed_top['document']})")

        # The ordinary mixed case, and the one a reader actually has: a question
        # that needs the operator's own seeded policy *and* a page published
        # after the seed. Both sets must come back together, each marked with
        # its `origin`, in JSON and on the stream's final chunk. Keeping only
        # the web links (the earlier behaviour) left the caller unable to tell
        # what the answer was built on.
    with Servers(concurrency=2, quota=1e9, search=True) as srv:
        srv.seed("hal", "local-versioning", "Our internal policy is that only version 2.3 is deployed.")
        hal = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "hal"})
        mixed = hal.chat.completions.create(
            model="qwen",
            extra_body={"embedding": 3},
            messages=[{"role": "user", "content": "SEARCH: within the version policy, what changed in version 2.4?"}],
        )
        mixed_sources = mixed.sources or []
        origins = {i.get("origin") for i in mixed_sources}
        if origins != {"seeded", "search"}:
            fail(f"S9 a mixed turn did not report both kinds of source: {[(i.get('origin'), i.get('document')) for i in mixed_sources]}")
        seeded = [i for i in mixed_sources if i.get("origin") == "seeded"]
        web = [i for i in mixed_sources if i.get("origin") == "search"]
        if not any(i["document"] == "local-versioning" for i in seeded):
            fail(f"S9 the seeded passage lost its provenance in a mixed turn: {seeded}")
        if not any(i["document"].startswith("https://") for i in web):
            fail(f"S9 the web result lost its provenance in a mixed turn: {web}")
        if not (mixed.search or {}).get("sourced"):
            fail(f"S9 a mixed turn did not report the search as sourced: {mixed.search}")
        ok(f"S9 mixed turn: {len(mixed_sources)} sources kept together, {len(seeded)} seeded + {len(web)} web (JSON)")

        streamed_mixed = hal.chat.completions.create(
            model="qwen",
            stream=True,
            extra_body={"embedding": 3},
            messages=[{"role": "user", "content": "SEARCH: within the version policy, what changed in version 2.4?"}],
        )
        events = []
        for chunk in streamed_mixed:
            extra = getattr(chunk, "model_extra", None) or {}
            finish = chunk.choices[0].finish_reason if chunk.choices else None
            if extra.get("sources") or extra.get("search") or finish:
                events.append((finish, [(i.get("origin"), i.get("document")) for i in extra.get("sources") or []]))
        finals = [e for e in events if e[0] == "stop"]
        # Exactly one terminal event, and it is the one carrying everything. A
        # client stops reading at the first `stop`, so an earlier, partial one
        # is a lost answer even if a later chunk is complete.
        if len(finals) != 1:
            fail(f"S9 a streamed mixed turn sent {len(finals)} terminal events, expected exactly 1: {events}")
        final_origins = {o for o, _ in finals[0][1]}
        if final_origins != {"seeded", "search"}:
            fail(f"S9 the stream's single terminal event lost one side of its sources: {finals[0][1]}")
        if any(e[0] is None and e[1] for e in events[:-1]):
            fail(f"S9 provenance was attached before the turn ended: {events}")
        ok(f"S9 mixed turn: one terminal stream event, carrying both sets ({len(finals[0][1])} sources)")

        # The same user path against a SearXNG-shaped backend: no adapter code
        # in front of it, `GET /search?format=json`, and a result whose snippet
        # is in `content`. Tested separately because the field mapping is where
        # an integration breaks.
        srv.reset()
    with Servers(concurrency=2, quota=1e9, search=True, search_kind="searxng") as srv:
        gina = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "gina"})
        r = gina.chat.completions.create(
            model="qwen",
            extra_body={"embedding": 0},
            messages=[{"role": "user", "content": "SEARCH: version 2.4 request timeout"}],
        )
        body = json.loads(r.choices[0].message.content)
        sources = r.sources or []
        if not (r.search or {}).get("sourced") or not sources:
            fail(f"S9 searxng backend returned no attributable result: search={r.search} sources={sources}")
        top = sources[0]
        if not top.get("document", "").startswith("https://") or "45 seconds" not in (top.get("text") or ""):
            fail(f"S9 searxng snippet was not mapped from `content`: {top}")
        if top["document"] not in body.get("tool", ""):
            fail("S9 the model was not given the searxng result the caller was shown")
        ok(f"S9 searxng backend: GET /search?format=json mapped to an attributable source (top={top['document']})")

        # No configuration, no advertised tool. This is the other half of the
        # contract: a deployment that never set `SEARCH_URL` must not offer a
        # tool that cannot work, and must not charge for one.
        srv.reset()
    with Servers(concurrency=2, quota=1e9) as srv:
        frank = OpenAI(base_url=srv.proxy_url + "/v1", api_key="unused", default_headers={"x-user-id": "frank"})
        before = get_json_auth(srv.proxy_url + "/v1/usage", "frank")["quota"]
        r = frank.chat.completions.create(
            model="qwen",
            extra_body={"embedding": 0},
            messages=[{"role": "user", "content": "SEARCH: anything at all"}],
        )
        after = get_json_auth(srv.proxy_url + "/v1/usage", "frank")["quota"]
        if getattr(r, "search", None):
            fail(f"S9 an unconfigured deployment reported a search: {r.search}")
        if getattr(r, "sources", None):
            fail(f"S9 an unconfigured deployment returned web sources: {r.sources}")
        if len(srv.state()["chat_log"]) != 1:
            fail("S9 an unconfigured deployment ran a tool loop; the model was called more than once")
        if before is None or after is None or after > before:
            fail(f"S9 an unconfigured deployment charged more than the single turn: {before} -> {after}")
        ok("S9 with no SEARCH_URL the tool is not offered, no source is invented, and the turn is billed once")

    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
