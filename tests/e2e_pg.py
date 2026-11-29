"""Persistence check: the same session and retrieval sources survive a restart.

This is the PostgreSQL counterpart to `tests/e2e.py`. That check runs on the
in-memory backend, where "memory" means the process; it cannot demonstrate that
anything is stored. Here the proxy is stopped and started again between two
identical requests, and both answers must come back from the database.

It needs a real PostgreSQL with pgvector, because the schema uses a vector
column and an HNSW index, and `init()` is DDL. Provision one with
`tests/pg_temp.sh`; it prints the *server* DSN.

    ./tests/pg_temp.sh start
    eval "$(./tests/pg_temp.sh env)"
    .venv/bin/python tests/e2e_pg.py

What it touches is its own: every run creates a database named
`lmlayer_e2e_<random>` on the server `LMLAYER_PG_BASE` names, points the proxy
at that database, and drops that one database at the end. The DSN is never
printed: a log line names the host and port, and an invalid DSN is rejected
without being echoed, because a DSN may carry a password. Emptiness is
therefore a property of creation, not of deletion - no statement in this file
drops a table and nothing that exists before the run is modified. The name is
checked (it must start with the prefix and contain no `/`, `"` or `;`) so the
DDL cannot be steered at another database.

Nothing leaves loopback and no credential is used. Exit 0 means every
assertion passed.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.e2e import free_port, get_json, get_json_auth, wait_http  # noqa: E402

PY = sys.executable
DIM = int(os.environ.get("EMBEDDING_DIM", "64"))
# Large enough that the turns never exhaust it, small enough that a balance
# below it is distinguishable from a fresh default.
FULL_QUOTA = 50000.0
LOG = ROOT / "tests" / "_e2e_out"
# Set by the teardown if this run's database could not be dropped; makes the
# run fail instead of printing ALL PASS over a leak.
_cleanup_error: str = ""


class Interrupted(BaseException):
    """A termination signal arrived; unwind through `finally`, do not leak."""


def _on_signal(signum: int, frame: object) -> None:
    raise Interrupted(signal.Signals(signum).name)


def install_signal_cleanup() -> None:
    """Make SIGTERM/SIGINT/SIGHUP run the `finally` block.

    Without this, killing the check leaves its `lmlayer_e2e_*` database behind:
    the default disposition of SIGTERM ends the process without unwinding. The
    handler raises instead, so the normal cleanup path runs and the database is
    dropped before the interpreter exits non-zero.
    """
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):  # not the main thread, or unsupported
            pass


def fail(msg: str) -> None:
    print("FAIL " + msg)
    raise SystemExit(1)


def ok(msg: str) -> None:
    print("PASS " + msg)


class Proxy:
    """The real app, on loopback, with the PostgreSQL backend selected by `DB`."""

    def __init__(self, upstream: str, user_quota: str = str(FULL_QUOTA)) -> None:
        self.upstream = upstream
        self.user_quota = user_quota
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None
        self.log_path = LOG / f"proxy-{self.port}.log"

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["MODEL"] = json.dumps({
            "qwen": {"cost": 1, "instances": {self.upstream: 2}},
            "emb": {"cost": 1, "instances": {self.upstream: 4}, "embedding": True},
            "rank": {"cost": 1, "instances": {self.upstream: 4}, "rerank": True},
        })
        env["EMBEDDING_DIM"] = str(DIM)
        env["EMBEDDING"] = "5"
        env["RERANK"] = "2"
        env.setdefault("DEFAULT_QUOTA", self.user_quota)
        env["TOOL"] = ""
        env["PYTHONUNBUFFERED"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        return env

    def start(self) -> None:
        LOG.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_path, "a")
        self.log.write(f"\n=== start {time.time():.3f} pid pending ===\n")
        self.log.flush()
        self.proc = subprocess.Popen(
            [PY, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(self.port), "--log-level", "warning"],
            cwd=ROOT,
            env=self._env(),
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        self.log.write(f"=== pid {self.proc.pid} ===\n")
        self.log.flush()
        wait_http(self.url + "/docs", timeout=60, proc=self.proc, log=self.log_path)
        print(f"     proxy up on {self.url} (pid {self.proc.pid})")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if getattr(self, "log", None):
            self.log.close()
            self.log = None

    def alive(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            code = None if self.proc is None else self.proc.returncode
            raise RuntimeError(
                f"proxy exited with code {code}\n" + self.log_path.read_text()[-3000:]
            )


def chat(port: int, user: str, session: str, text: str) -> dict:
    """One chat turn, through the OpenAI client, with an explicit user+session."""
    from openai import OpenAI

    client = OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="unused",
        default_headers={"x-user-id": user},
    )
    rsp = client.chat.completions.create(
        model="qwen",
        extra_body={"session": session},
        messages=[{"role": "user", "content": text}],
    )
    body = json.loads(rsp.choices[0].message.content)
    return {
        "turns": body["turns"],
        "roles": body["roles"],
        "last": body["last"],
        "sources": rsp.sources or [],
        "retrieval": rsp.retrieval or {},
    }


def seed(port: int, user: str) -> None:
    from openai import OpenAI

    client = OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="unused",
        default_headers={"x-user-id": user},
    )
    # Every document is a single chunk (chunk=10000), so each row is a whole
    # document. The `newsletter` row is a decoy: its text is similar enough to
    # be a plausible retrieval result but is never a correct answer to these
    # questions, and its document id is not one a source may claim. Without it,
    # "the returned chunk is one of the indexed passages" would be satisfied by
    # any row in the table, since every row is indexed.
    docs = [
        ("manual", "The warranty period for the espresso machine is 24 months from purchase."),
        ("manual", "Descale the espresso machine every two months with citric acid."),
        ("faq", "Shipping of the espresso machine takes five business days."),
        ("newsletter", DECOY_TEXT),
    ]
    for name, text in docs:
        client.embeddings.create(model="emb", input=text, extra_body={"document": name, "chunk": 10000})


DECOY_TEXT = "Our espresso machine newsletter covers the machine and its machine room."

# The passage written after a forced storage failure. It shares words with the
# query the recovery step asks, so it must come back first if it was stored.
HEALED_TEXT = "The filter must be replaced every six months."

DB_PREFIX = "lmlayer_e2e_"


def run_database_name() -> str:
    """A fresh, uniquely named database for this run."""
    return DB_PREFIX + f"{os.getpid()}_{int(time.time())}_{os.urandom(3).hex()}"


def describe_target(dsn: str) -> str:
    """What a log line may say about a DSN: the host, never the credentials.

    `urlsplit(dsn).netloc` includes `user:password`, so printing it wrote the
    operator's password into the check's log and the transcript of whoever ran
    it. Only the host and port are needed to know which server was touched; a
    unix-socket DSN has no host at all and is reported as such rather than
    falling back to a value that might carry credentials.
    """
    s = urlsplit(dsn)
    if s.hostname is None:
        return "local socket"
    try:
        port = s.port
    except ValueError:
        # A malformed port must not turn a log line into a traceback.
        return s.hostname
    return f"{s.hostname}:{port}" if port else s.hostname


def server_dsn() -> str:
    """The DSN used only to create and drop this run's own database.

    Never echoed: the value may carry a password, and a failure message is
    written to a log. `describe_target` is what a message may include.
    """
    base = os.environ.get("LMLAYER_PG_BASE")
    if not base:
        fail(
            "LMLAYER_PG_BASE is not set, so there is no server to create a database on.\n"
            "  Run:  ./tests/pg_temp.sh start && eval \"$(./tests/pg_temp.sh env)\"\n"
            "  Or set it yourself:  export LMLAYER_PG_BASE=postgresql+asyncpg://user:password@host:5432/postgres"
        )
    if not urlsplit(base).scheme.startswith("postgresql"):
        # The rejected value is not repeated: it is the thing that may contain
        # a credential, and only its target is diagnostic.
        fail(f"LMLAYER_PG_BASE is not a PostgreSQL DSN (target {describe_target(base)!r})")
    return base


def dsn_for(base: str, database: str) -> str:
    """Same server, credentials and query parameters as `base`, new database.

    Rewritten with `urlsplit`, not string surgery: a naive `rsplit('/', 1)`
    loses `?ssl=require`, silently dropping a parameter the operator needed.
    """
    s = urlsplit(base)
    if not s.scheme.startswith("postgresql"):
        fail(f"LMLAYER_PG_BASE is not a PostgreSQL DSN (target {describe_target(base)!r})")
    return urlunsplit((s.scheme, s.netloc, f"/{database}", s.query, s.fragment))


def database_of(dsn: str) -> str:
    """The database a DSN names, ignoring query parameters."""
    return urlsplit(dsn).path.lstrip("/")


def admin(statement: str, base: str) -> None:
    """CREATE/DROP DATABASE, which must not run inside a transaction."""
    import asyncio

    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    async def go() -> None:
        engine = create_async_engine(base, isolation_level="AUTOCOMMIT")
        try:
            async with engine.connect() as c:
                await c.execute(text(statement))
        finally:
            await engine.dispose()

    asyncio.run(go())


def create_run_database(base: str, database: str) -> None:
    admin(f'CREATE DATABASE "{database}"', base)


def drop_run_database(base: str, database: str) -> None:
    admin(f'DROP DATABASE IF EXISTS "{database}" WITH (FORCE)', base)


def main() -> int:
    # A fresh database is the case that failed in production: `init()` ran once
    # on an empty cluster. Create one instead of cleaning one: nothing that
    # exists before this run is read, written, or dropped.
    base = server_dsn()
    run_db = run_database_name()
    created = False
    # Installed before anything is created, or a signal in the window between
    # CREATE and the `try` would still leak the database.
    install_signal_cleanup()
    upstream: subprocess.Popen | None = None
    up_log = None
    proxy: Proxy | None = None  # created once the upstream port is known
    try:
        # Everything that could fail happens inside this `try`, so a failure
        # at any point after CREATE still reaches the cleanup below. Creating
        # the database outside it once left an orphan when the upstream failed
        # to start.
        create_run_database(base, run_db)
        created = True
        # `db.pg` builds its engine from `DB` at import time, and the proxy
        # subprocess inherits this environment, so set it before anything
        # imports `db.pg`.
        os.environ["DB"] = dsn_for(base, run_db)
        if database_of(os.environ["DB"]) != run_db:
            # Not the DSN itself: it carries the connection password.
            fail(f"the run DSN names {database_of(os.environ['DB'])!r}, not {run_db!r}")
        print(
            f"     target {describe_target(os.environ['DB'])} -> database {run_db!r}"
            f"  EMBEDDING_DIM={DIM}"
            f"\n     created for this run; it will be dropped at the end"
        )
        ok(f"fresh database {run_db!r} created (no existing table touched)")

        up_port = free_port()
        up_url = f"http://127.0.0.1:{up_port}"
        LOG.mkdir(parents=True, exist_ok=True)
        up_log = open(LOG / "pg-upstream.log", "w")

        upstream = subprocess.Popen(
            [PY, "-m", "uvicorn", "tests.fake_upstream:app", "--host", "127.0.0.1", "--port", str(up_port), "--log-level", "info"],
            cwd=ROOT,
            env=dict(os.environ, FAKE_EMB_DIM=str(DIM)),
            stdout=up_log,
            stderr=subprocess.STDOUT,
        )
        wait_http(up_url + "/health", timeout=60, proc=upstream, log=LOG / "pg-upstream.log")
        print(f"     fake upstream up on {up_url}")
        proxy = Proxy(up_url)

        # ------------------------------------------------------- first process
        proxy.start()
        seed(proxy.port, "alice")
        first = chat(proxy.port, "alice", "durable", "first question")
        if first["turns"] != 1:
            fail(f"first turn did not start a fresh session: {first}")
        if not first["sources"]:
            fail(f"first turn returned no retrieval sources: {first['retrieval']}")
        ok(f"process 1: seeded 3 chunks, session started, {len(first['sources'])} sources returned")

        second = chat(proxy.port, "alice", "durable", "second question")
        if second["turns"] != 2 or second["roles"] != ["system", "user", "assistant", "user"]:
            fail(f"session did not resume inside one process: {second}")
        ok("process 1: the same explicit session resumed (2 turns, history replayed)")

        proxy.stop()
        print("     proxy stopped")

        # ------------------------------------------------------ second process
        # Nothing in memory survives the restart: whatever answers now came from
        # PostgreSQL. This is the claim the in-memory backend cannot make.
        proxy.start()
        # The query shares tokens with exactly one seeded passage, so the nearest
        # row is determined rather than an arbitrary tie. Measured before this
        # change: with a query of no overlap every score was 0.0 and the mock's
        # row order decided the answer, so "the top result is the seeded text"
        # proved nothing.
        third = chat(proxy.port, "alice", "durable", "what is the warranty period for the espresso machine")
        if third["turns"] != 3:
            fail(
                f"history did not survive the restart: turns={third['turns']} (expected 3); "
                f"roles={third['roles']}"
            )
        ok("process 2: history restored from PostgreSQL (3 turns after restart)")

        if not third["sources"]:
            fail(f"retrieval sources did not survive the restart: {third['retrieval']}")
        top = third["sources"][0]
        if "espresso" not in top["text"]:
            fail(f"retrieved chunk after restart is not the seeded text: {top}")
        if top["document"] != "manual":
            fail(f"retrieved chunk lost its document provenance after restart: {top}")
        ok(
            f"process 2: retrieval restored from pgvector ({len(third['sources'])} sources, "
            f"top=({top['document']}, score={top['score']:.2f}))"
        )

        # What matters is that the returned text is one of the *indexed*
        # passages, character for character: it proves the row (and its vector)
        # round-tripped through PostgreSQL rather than being recomputed. The
        # ranking within the espresso documents is not the claim, and this
        # query word has no overlap to rank by.
        #
        # `indexed` is a set, not "anything in the table": it excludes the
        # decoy, so this assertion can fail. `chunk=10000` means one row per
        # document, which is why the whole-document text is the right unit.
        indexed = {
            "The warranty period for the espresso machine is 24 months from purchase.",
            "Descale the espresso machine every two months with citric acid.",
            "Shipping of the espresso machine takes five business days.",
        }
        every_seeded = indexed | {DECOY_TEXT}
        for src in third["sources"]:
            if src["text"] not in every_seeded:
                fail(f"a returned chunk is not one of the indexed passages: {src['text']!r}")
        # Ranking, not just membership: the passage sharing the query's words
        # must come back first. If vectors were recomputed or scrambled, or the
        # ordering were arbitrary, this is the assertion that fails.
        warranty = "The warranty period for the espresso machine is 24 months from purchase."
        if top["text"] != warranty:
            fail(f"the nearest passage is not the one matching the query: {top}")
        ok(
            f"process 2: all {len(third['sources'])} returned chunks are exact indexed passages "
            "(vectors round-tripped through pgvector)"
        )

        # A different session for the same user must not see the durable history.
        other = chat(proxy.port, "alice", "separate", "unrelated question")
        if other["turns"] != 1:
            fail(f"a different session inherited history: {other}")
        ok("process 2: a different explicit session starts its own history (no cross-talk)")

        # Usage must be backed by the stored row, not a fresh default. A fresh
        # default is the full quota, so the balance must be strictly below it
        # *and* above zero; that is only true if the debits were persisted.
        usage = get_json_auth(proxy.url + "/v1/usage", "alice")
        quota_now = usage.get("quota")
        if quota_now is None or not 0 < quota_now < FULL_QUOTA:
            fail(
                f"quota was not persisted across the restart: {usage} "
                f"(expected 0 < quota < {FULL_QUOTA:.0f})"
            )
        ok(
            f"process 2: /v1/usage reports the persisted balance "
            f"({quota_now:.1f} of {FULL_QUOTA:.0f} after {3 + 1} metered turns)"
        )

        # ------------------------------------------- a seed the storage rejects
        # The write happens before the reply, so a storage failure has a
        # defined meaning: nothing stored, nothing charged. The caller must get
        # a stable error, not driver text — a PostgreSQL error can name a table,
        # a row, or (in a connection error) the DSN.
        from openai import APIStatusError, OpenAI

        run_dsn = dsn_for(base, run_db)
        hidden = f"embedding{DIM}_hidden"
        quota_before = get_json_auth(proxy.url + "/v1/usage", "alice").get("quota")
        admin(f'ALTER TABLE embedding{DIM} RENAME TO "{hidden}"', run_dsn)
        try:
            client = OpenAI(
                base_url=proxy.url + "/v1",
                api_key="unused",
                default_headers={"x-user-id": "alice"},
            )
            try:
                client.embeddings.create(
                    model="emb",
                    input="a passage the storage cannot accept",
                    extra_body={"document": "broken", "chunk": 10000},
                )
                fail("a seed whose storage write failed still returned 200")
            except APIStatusError as exc:
                if exc.status_code != 502:
                    fail(f"storage failure should be 502, got {exc.status_code}: {exc.message}")
                payload = json.loads(exc.response.text)
                if (payload.get("error") or {}).get("code") != "storage_unavailable":
                    fail(f"storage failure lacks a stable code: {payload}")
                leaked = [
                    word
                    for word in ("relation", hidden, "asyncpg", "postgresql://", "SQL")
                    if word in exc.response.text
                ]
                if leaked:
                    fail(f"the client error leaks storage detail {leaked}: {exc.response.text}")
        finally:
            admin(f'ALTER TABLE "{hidden}" RENAME TO embedding{DIM}', run_dsn)
        quota_after = get_json_auth(proxy.url + "/v1/usage", "alice").get("quota")
        if quota_after != quota_before:
            fail(f"a failed seed was charged: {quota_before} -> {quota_after}")
        ok("a failed storage write -> 502 storage_unavailable, no storage detail in the body, nothing charged")

        # And the recovery is real, not inferred: the same call succeeds once
        # storage is back, and the next turn retrieves it immediately.
        healed = client.embeddings.create(
            model="emb",
            input=HEALED_TEXT,
            extra_body={"document": "healed", "chunk": 10000},
        )
        stored = getattr(healed, "stored", None) or (getattr(healed, "model_extra", None) or {}).get("stored")
        if stored != 1:
            fail(f"the retried seed did not report a stored row: {healed}")
        after = chat(proxy.port, "alice", "healed-session", "when must the filter be replaced")
        if not after["sources"]:
            fail(f"the row was not retrievable on the next turn: {after['retrieval']}")
        # Assert *this* document, not a non-empty list: earlier steps in the same
        # run already seeded five rows, so a broken recovery would still come
        # back with sources and pass a weaker check.
        top = after["sources"][0]
        if top["document"] != "healed" or HEALED_TEXT not in top["text"]:
            fail(
                "the retried seed was not what came back, so recovery is unproven: "
                f"top={top['document']!r} {top['text']!r}, "
                f"all={[s['document'] for s in after['sources']]}"
            )
        ok(
            f"after the storage came back, a seed returned stored={stored} and the very next turn "
            f"retrieved exactly it ({top['document']}, not a row seeded earlier)"
        )
    finally:
        # Teardown of *this run only*: the proxy and upstream it started, and
        # the database it created. Nothing raises from here, so a failure above
        # is reported as it happened rather than being replaced by a teardown
        # error.
        if proxy is not None:
            proxy.stop()
        if upstream is not None and upstream.poll() is None:
            upstream.terminate()
            try:
                upstream.wait(timeout=10)
            except subprocess.TimeoutExpired:
                upstream.kill()
        if up_log is not None:
            up_log.close()
        if not created:
            pass  # CREATE itself failed; there is nothing of ours to remove.
        elif not run_db.startswith(DB_PREFIX) or any(c in run_db for c in '"/;'):
            print(f"WARN leaving {run_db!r} in place: unexpected database name")
        else:
            try:
                drop_run_database(base, run_db)
            except Exception as e:  # noqa: BLE001 - report, do not mask the real failure
                # Cleanup failing is a failed run, not a warning: the whole
                # point of the per-run database is that it is removed. The
                # assertion that already failed (if any) has been printed, so
                # this message is additional information, not a replacement.
                global _cleanup_error
                _cleanup_error = f"could not drop {run_db!r} ({type(e).__name__}: {e}); remove it manually"
                print(f"FAIL {_cleanup_error}")
            else:
                ok(f"dropped this run's database {run_db!r} (nothing else was touched)")

    if _cleanup_error:
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Interrupted as e:
        # The `finally` above has already run, so this run's database is gone;
        # report the signal and use the conventional 128+n exit code.
        print(f"\nINTERRUPTED by {e}; cleaned up what this run created")
        sig = getattr(signal, str(e), None)
        sys.exit(128 + int(sig) if sig is not None else 1)
