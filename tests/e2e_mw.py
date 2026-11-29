"""What does the service promise when more than one worker process serves one database?

`tests/e2e.py` and `tests/e2e_pg.py` run a single process. This check runs the
real entry point (`app:app`) under `gunicorn` with several worker processes
sharing one PostgreSQL, and drives it the way a normal client would: an account
opened by its first ordinary request, then a handful of ordinary loopback
turns spread over the workers.

The promise under test is narrow and exact: **a completed request is billed
exactly once.** The balance after the run must be the opening balance minus the
sum of the costs the service itself reported for its own answered turns. Before
the atomic debit (`debitQuota` in `db/pg.py`) that arithmetic did not close:
two workers could each read the row and the later write erased the earlier
debit, measured at 0 to +88 units of uncollected cost per run.

The account is given a large but finite budget (`OPEN_QUOTA`). Finite matters:
with unlimited quota the balance is `inf` and no arithmetic can show a lost
debit. Large matters: the budget must never bind, because this check is about
billing ordinary traffic, not about where the boundary sits.

This check exercises only normal synthetic business, and only resources it
creates for this run: a database named `lmlayer_e2e_mw_*` on the server in
`LMLAYER_PG_BASE`, one fake upstream on loopback, and one gunicorn process. It
removes all three, including when interrupted. No credential is used and
nothing leaves loopback.

    PGTMP=/tmp/lmlayer-pg ./tests/pg_temp.sh start
    eval "$(PGTMP=/tmp/lmlayer-pg ./tests/pg_temp.sh env)"
    .venv/bin/python tests/e2e_mw.py

`pg_ctl` daemonizes, so provisioning, the check and the shutdown belong in one
command; an `eval` does not carry over into the next one.

`MW_WORKERS` changes the worker count (default 2); the assertions are the same
at any count. Exit 0 means every step below matched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.e2e import free_port, get_json_auth, wait_http  # noqa: E402
from tests.e2e_pg import (  # noqa: E402
    Interrupted,
    admin,
    describe_target,
    dsn_for,
    install_signal_cleanup,
    server_dsn,
)

PY = sys.executable
DIM = int(os.environ.get("EMBEDDING_DIM", "64"))
WORKERS = int(os.environ.get("MW_WORKERS", "2"))
# Large enough that ordinary turns never exhaust it, finite so changes to it
# are arithmetic that can be checked.
OPEN_QUOTA = 100000.0
LOG = ROOT / "tests" / "_e2e_out"
DB_PREFIX = "lmlayer_e2e_mw_"
# The port every helper talks to; set once, as soon as gunicorn is ready.
PORT = 0


def ok(msg: str) -> None:
    print("PASS " + msg)


def note(msg: str) -> None:
    print("     " + msg)


def fail(msg: str) -> None:
    print("FAIL " + msg)
    raise SystemExit(1)


def run_database_name() -> str:
    """A fresh, uniquely named database for this run."""
    return DB_PREFIX + f"{os.getpid()}_{int(time.time())}_{os.urandom(3).hex()}"


class MultiWorker:
    """`app:app` under gunicorn with N worker processes, sharing one database."""

    def __init__(self, upstream: str) -> None:
        self.upstream = upstream
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None
        self.log_path = LOG / f"mw-{self.port}.log"
        self.log = None

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["MODEL"] = json.dumps({
            "qwen": {"cost": 1, "instances": {self.upstream: 8}},
            "emb": {"cost": 1, "instances": {self.upstream: 8}, "embedding": True},
            "rank": {"cost": 1, "instances": {self.upstream: 8}, "rerank": True},
        })
        env["EMBEDDING_DIM"] = str(DIM)
        env["EMBEDDING"] = "5"
        env["RERANK"] = "2"
        env["DEFAULT_QUOTA"] = repr(OPEN_QUOTA)
        env["TOOL"] = ""
        env["PYTHONUNBUFFERED"] = "1"
        # This host sits close to a shared cgroup task ceiling; a burst of BLAS
        # threads teaches nothing here and can kill the run.
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        return env

    def start(self) -> None:
        LOG.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            [
                str(Path(PY).parent / "gunicorn"),
                "app:app",
                "--worker-class", "uvicorn.workers.UvicornWorker",
                "--workers", str(WORKERS),
                "--bind", f"127.0.0.1:{self.port}",
                "--log-level", "warning",
                "--timeout", "120",
            ],
            cwd=ROOT,
            env=self._env(),
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        wait_http(self.url + "/docs", timeout=120, proc=self.proc, log=self.log_path)
        note(f"gunicorn up on {self.url} with {WORKERS} worker processes")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.log:
            self.log.close()


def post(path: str, body: dict, user: str, timeout: float = 120.0) -> tuple[int, dict]:
    """One ordinary loopback request, with a short retry on a refused connection.

    A refusal right after readiness is this host dropping a worker, not a
    billing result: the machine runs close to its cgroup task ceiling.
    """
    import httpx

    last: Exception | None = None
    for attempt in range(4):
        try:
            r = httpx.post(
                f"http://127.0.0.1:{PORT}{path}",
                headers={"x-user-id": user, "authorization": "Bearer unused"},
                json=body,
                timeout=timeout,
            )
            try:
                return r.status_code, r.json()
            except Exception:  # noqa: BLE001 - a non-JSON body is reported as text
                return r.status_code, {"raw": r.text[:200]}
        except httpx.ConnectError as e:
            last = e
            time.sleep(0.5 * (attempt + 1))
    fail(f"the proxy refused connections after 4 attempts: {last}")
    raise AssertionError("unreachable")


def chat(user: str, text: str, retrieval: bool) -> tuple[int, dict]:
    """One chat turn. `retrieval=False` keeps a turn to a single upstream call."""
    body: dict = {"model": "qwen", "messages": [{"role": "user", "content": text}]}
    if not retrieval:
        body["embedding"] = 0
    return post("/v1/chat/completions", body, user)


def balance(user: str) -> float:
    """The stored balance `/v1/usage` reports, which is what billing changes."""
    usage = get_json_auth(f"http://127.0.0.1:{PORT}/v1/usage", user)
    quota = usage.get("quota")
    if quota is None:
        fail(f"/v1/usage reported no finite balance for {user!r}: {usage}")
    return float(quota)


def seed() -> None:
    """Three short documents for the retrieval turns, written through the proxy."""
    docs = [
        ("manual", "The warranty period for the espresso machine is 24 months."),
        ("manual", "Descale the espresso machine every two months with citric acid."),
        ("faq", "Shipping of the espresso machine takes five business days."),
    ]
    for name, text in docs:
        status, body = post("/v1/embeddings", {"model": "emb", "input": text, "document": name, "chunk": 10000}, "seed")
        if status != 200:
            fail(f"seeding a document failed: {status} {body}")


# Ordinary turns. Retrieval is on for the ones whose answer benefits from it;
# the rest keep one upstream call so their cost can be checked token for token.
TURNS = [
    ("what is the warranty period for the espresso machine", True),
    ("how often should I descale the espresso machine", True),
    ("hello there", False),
    ("what is two plus two", False),
    ("hello again", False),
    ("what is three plus three", False),
    ("how long does shipping take", True),
    ("goodbye", False),
]


def main() -> int:
    global PORT
    base = server_dsn()
    run_db = run_database_name()
    created = False
    # Installed before anything is created, so a signal in the window between
    # CREATE and the `try` still reaches the teardown.
    install_signal_cleanup()
    upstream: subprocess.Popen | None = None
    up_log = None
    mw: MultiWorker | None = None
    try:
        admin(f'CREATE DATABASE "{run_db}"', base)
        created = True
        os.environ["DB"] = dsn_for(base, run_db)
        # `describe_target` prints the host only: the DSN may carry a password.
        print(
            f"     target {describe_target(os.environ['DB'])} -> database {run_db!r}"
            f"  EMBEDDING_DIM={DIM}  workers={WORKERS}"
        )
        ok(f"created this run's database {run_db!r}")

        up_port = free_port()
        up_url = f"http://127.0.0.1:{up_port}"
        LOG.mkdir(parents=True, exist_ok=True)
        up_log = open(LOG / "mw-upstream.log", "w")
        upstream = subprocess.Popen(
            [PY, "-m", "uvicorn", "tests.fake_upstream:app", "--host", "127.0.0.1", "--port", str(up_port), "--log-level", "info"],
            cwd=ROOT,
            env=dict(os.environ, FAKE_EMB_DIM=str(DIM)),
            stdout=up_log,
            stderr=subprocess.STDOUT,
        )
        wait_http(up_url + "/health", timeout=60, proc=upstream, log=LOG / "mw-upstream.log")
        note(f"fake upstream up on {up_url}")

        mw = MultiWorker(up_url)
        mw.start()
        PORT = mw.port

        # ---------------------------------------------------- the account opens
        # A caller who has never been seen is reported with the balance their
        # first request would be admitted with. That is this run's opening
        # balance, read before any spend.
        opening = balance("ledger")
        if abs(opening - OPEN_QUOTA) > 1e-6:
            fail(f"a new account did not open with the configured budget: {opening} vs {OPEN_QUOTA}")
        ok(f"account opened at {opening:.0f} (large but finite, so debits are arithmetic)")

        seed()
        note("seeded 3 documents for the retrieval turns")

        # ------------------------------------------------- ordinary concurrent use
        # Turns are sent concurrently, so consecutive ones are answered by
        # different worker processes - which is the whole point. Every turn is
        # an ordinary request: a question, sometimes with retrieval.
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            replies = list(ex.map(lambda t: chat("ledger", t[0], t[1]), TURNS))
        for status, body in replies:
            if status != 200:
                fail(f"an ordinary turn failed: {status} {body}")

        reported = [float(b["cost"]) for _, b in replies]
        total_reported = sum(reported)
        if any(c <= 0 for c in reported):
            fail(f"a completed turn reported no cost: {reported}")
        ok(
            f"{len(replies)} ordinary turns over {WORKERS} worker processes all answered; "
            f"reported cost {total_reported:.1f}"
        )

        # The reported cost of a plain turn is `prompt_n * PP_FAC + predicted_n`
        # times the model's unit cost (1 here, `PP_FAC` 1). The upstream's own
        # token counts come back in the body, so this is checkable without
        # trusting the proxy's arithmetic. A retrieval turn also reports the
        # embedding and rerank cost in the same field, so only plain turns are
        # compared token for token.
        for (_, retrieval), (_, body) in zip(TURNS, replies):
            if retrieval:
                continue
            usage = body.get("usage") or {}
            expected = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
            if abs(float(body["cost"]) - expected) > 1e-6:
                fail(f"a turn's reported cost {body['cost']} does not match its token usage {expected}: {usage}")
        ok("each plain turn's reported cost equals its prompt + completion tokens")

        # ------------------------------------------------------- the books close
        closing = balance("ledger")
        charged = opening - closing
        gap = charged - total_reported
        note(
            f"ledger: opening {opening:.1f} - closing {closing:.1f} = {charged:.1f} charged; "
            f"turns reported {total_reported:.1f}; difference {gap:+.6f}"
        )
        if abs(gap) > 0.01:
            fail(
                f"the balance did not move by the sum of what the turns reported: "
                f"{charged:.1f} charged vs {total_reported:.1f} reported over {WORKERS} workers"
            )
        ok(f"every completed turn was billed exactly once across {WORKERS} worker processes")

        # ------------------------------------- an unseen account's first turns
        # A new user's very first requests are the other cross-process case:
        # two workers may both try to create the row. There must be no 5xx, and
        # their debits must add up the same way.
        first_texts = [f"first question {i}" for i in range(3)]
        with ThreadPoolExecutor(max_workers=len(first_texts)) as ex:
            firsts = list(ex.map(lambda t: chat("newcomer", t, False), first_texts))
        bad = [(s, b) for s, b in firsts if s != 200]
        if bad:
            fail(f"a new account's first requests failed: {bad[:1]}")
        first_reported = sum(float(b["cost"]) for _, b in firsts)
        first_charged = OPEN_QUOTA - balance("newcomer")
        if abs(first_charged - first_reported) > 0.01:
            fail(
                f"a new account's first turns were not billed exactly once: "
                f"{first_charged:.1f} charged vs {first_reported:.1f} reported"
            )
        ok(
            f"simultaneous first requests from a new account: no 5xx, "
            f"{first_reported:.1f} reported = {first_charged:.1f} charged"
        )

        print("\nMEASURED")
        print(f"  workers                 {WORKERS}")
        print(f"  ordinary turns          {len(replies)}")
        print(f"  opening balance         {opening:.1f}")
        print(f"  closing balance         {closing:.1f}")
        print(f"  charged                 {charged:.1f}")
        print(f"  reported by turns       {total_reported:.1f}")
        print(f"  difference              {gap:+.6f}")
        print(f"  new-account charged     {first_charged:.1f}  (reported {first_reported:.1f})")
    finally:
        if mw is not None:
            mw.stop()
        if upstream is not None and upstream.poll() is None:
            upstream.terminate()
            try:
                upstream.wait(timeout=10)
            except subprocess.TimeoutExpired:
                upstream.kill()
        if up_log is not None:
            up_log.close()
        if created:
            try:
                admin(f'DROP DATABASE IF EXISTS "{run_db}" WITH (FORCE)', base)
            except Exception as e:  # noqa: BLE001 - report, do not mask the real failure
                print(f"FAIL could not drop {run_db!r} ({type(e).__name__}: {e}); remove it manually")
                raise SystemExit(1) from e
            else:
                ok(f"dropped this run's database {run_db!r}")

    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Interrupted as e:
        print(f"\nINTERRUPTED by {e}; cleaned up what this run created")
        sys.exit(143)
