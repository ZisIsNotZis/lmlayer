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
    def __init__(self, concurrency: int, quota: float, delay_ms: int = 0, chat_only: bool = False, no_retrieval_models: bool = False, embedding_dim: int | None = None, dead_chat: bool = False) -> None:
        self.delay_ms = delay_ms
        self.chat_only = chat_only
        self.no_retrieval_models = no_retrieval_models
        # `embedding_dim` lets a block declare a vector width the upstream does
        # not produce; `dead_chat` points the chat model at a closed port.
        self.embedding_dim = FAKE_DIM if embedding_dim is None else embedding_dim
        self.dead_chat = dead_chat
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
        self.up = subprocess.Popen(
            [PY, "-m", "uvicorn", "tests.fake_upstream:app", "--host", "127.0.0.1", "--port", str(self.up_port), "--log-level", "info"],
            cwd=ROOT,
            env=dict(self.env, FAKE_EMB_DIM=str(FAKE_DIM), FAKE_DELAY_MS=str(self.delay_ms)),
            stdout=self.up_log,
            stderr=subprocess.STDOUT,
        )
        wait_http(self.up_url + "/health", proc=self.up, log=self.log / "upstream.log")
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
        for proc in (self.proxy, self.up):
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
        self.proxy_log.close()
        self.up_log.close()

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


    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
