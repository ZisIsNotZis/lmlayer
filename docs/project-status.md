# lmlayer project status

This is the single status document for the repository. The README covers what
the project is and how to run it; this file covers where it stands, what the
code actually does, and what is known to be missing.

## Classification

Standalone tooling: an OpenAI-compatible enhancement layer (transparent proxy)
that sits in front of any LLM server speaking the OpenAI API.

## Status

### First application

The [single-application path](first-application.md) is verified through the real HTTP entry point. It includes trusted application identity, named JSON and required SSE callbacks, isolated session forks, retrieval provenance and metered usage. PostgreSQL restart readback is covered for saved histories and balances. Repository-wide completion remains open. Deployment-specific gateway and container checks depend on the chosen environment.

### Client lifecycle and service logs

The release above public base `d586e54` handles failures before and during a
reply, closes the upstream after a client disconnects, and preserves subsequent
requests on the same account. Local replay checks run against the real HTTP
application with a synthetic model and a one-slot upstream. The check also seeds
three documents, retrieves and reranks them, verifies the returned source, and
reconciles the exact debit. Run `python tests/client_release.py` to reproduce
these checks, including whether default logs omit prompt and retrieval text.

Content filtering errors and unavailable classifiers are distinguished for
callers. The model and executor share the same enabled-tool list. Dispatch
checks use a substitute executor. Container isolation and the effectiveness of
arbitrary regular expressions against an unbounded stream remain separate
deployment questions. An aging waiter gains priority only when a slot becomes
free. Previously running turns stay in service.

### Earlier measurements

This status describes the code and checks in this checkout. The preceding
public version, `c47b852`, made seeding visible before acknowledgement and
reported unsuccessful writes without debiting quota. This release adds web
search and the tool-message round trip described below.

What a reader can run here, in the order they would run it — all measured on
2026-11-29 on loopback with a deterministic fake upstream and no credential:

- `tests/e2e.py` covers the ordinary in-memory path and the web search cases listed below;
- `tests/e2e_pg.py` passes on a real PostgreSQL 18.6 with pgvector 0.8.7,
  including a forced storage failure and the recovery after it;
- `tests/e2e_mw.py` passes with two `gunicorn` worker processes: the balance
  moves by exactly the sum the answered turns reported, to `+0.000000`. The
  total is a property of the generated turn lengths, not a fixed number (1223
  on one run, 1215 on a later run on the same tree); what is fixed is that the
  difference is zero;
- `tests/walkthrough.py` passes all seven steps of the README quick start and
  reconciles 54.0 = 49.0 chat + 5.0 seed;
- `tests/quota_edge_cases.py`, `tests/log_hygiene.py` and
  `tests/smoke_import.py` pass.
- `tests/search_smoke.py` passes against a local SearXNG-protocol fixture and
  fails, as it should, against a backend that is not listening.

The declared interpreter floor was measured separately, on **Python 3.11.18**
with dependencies from PyPI: `app.py` imports with the four named routes and
`tests/walkthrough.py` passes all seven steps. The remaining checks in the table
were run on **3.12.16**. The PostgreSQL check was not repeated on 3.11.18.

Each check is listed with the behaviour it demonstrates in the table below.

| Check | What it shows | Last run |
| --- | --- | --- |
| `python tests/smoke_import.py` | the app imports and the four named routes exist | 2026-11-29, exit 0 |
| `python tests/e2e.py` | the scenarios below, through the official `openai` client | 2026-11-29, `ALL PASS` (18 assertions, including S0c/S0d); repeat attempts were cut short by the host's task ceiling, see Boundaries |
| `python tests/e2e_mw.py` | every completed request is billed exactly once across worker processes on one PostgreSQL | 2026-11-29, `ALL PASS` at `MW_WORKERS=1, 2, 4`; the earlier read-modify-write debit failed this check 3/3, see *A completed request is billed exactly once* |
| `python tests/e2e_pg.py` | the same explicit session and retrieval sources survive a proxy restart, on real PostgreSQL 18.6 + pgvector 0.8.7; a forced storage failure is `502` and uncharged; and the retried seed is the row the next turn retrieves | 2026-11-29, `ALL PASS` |
| `python tests/walkthrough.py` | the README's own quick start, both shapes: smallest config, then seed → retrieve → reconcile `/v1/usage` | 2026-11-29, `ALL PASS` (cost 54.0 = 49.0 chat + 5.0 seed) |
| `python tests/quota_edge_cases.py` | the debit arithmetic holds at both ends on PostgreSQL: unlimited stays unlimited, finite is exact | 2026-11-29, `ALL PASS` |
| `python tests/log_hygiene.py` | no check prints the DSN it was given, so a password never reaches a log | 2026-11-29, `ALL PASS` |
| web search (in `tests/e2e.py` S9, against `tests/fake_search.py`) | set `SEARCH_URL` and a chat turn searches, the model receives the results, and the caller gets them back marked `origin: "search"`; a mixed turn keeps seeded and web sources together; a streamed turn carries them on its single terminal event; with no `SEARCH_URL` the tool is not offered | 2026-11-29, `ALL PASS` in the `generic` and `searxng` contracts |
| `python tests/search_smoke.py --upstream …` | the same path against a backend you run, exiting non-zero unless a real URL came back and was attributed | 2026-11-29, `ALL PASS` against a SearXNG-protocol fixture; a real SearXNG on Wikipedia was verified separately |
| upstream failure before the reply starts (S0e in `tests/e2e.py`) | loopback 503 and a wrong-model address returning a 200 web page both yield `502 upstream_unavailable` in JSON and SSE modes; after the upstream is replaced, the same account succeeds three times in a row | 2026-11-29, isolated S0e PASS; also ran `tests/walkthrough.py` |
| seed contract (in `tests/e2e.py` S0c/S3, `tests/e2e_pg.py` last two steps) | a `200` seed is stored before the reply and retrievable on the next turn; a width mismatch is `422` and not billed; a storage failure is `502 storage_unavailable`, carries no database text, and is not billed; and the recovered seed — not an earlier row — is what retrieves | 2026-11-29, `ALL PASS`; the recovered-row assertion was shown to fail when the seed is not written |

What the change set fixes, each with the observation that motivated it:

- **A completed turn could cost nothing under several workers.** The debit read
  the `user` row, subtracted in Python, and wrote the row back under a per-user
  lock. That lock is per event loop, so two workers could each read the same
  balance and the later write erased the earlier debit. It is fixed by moving
  the decrement into the storage backend as one statement (`debitQuota`); see
  *A completed request is billed exactly once* under Boundaries for the
  measurements, the negative control, and what is still per worker.

- **Cost decay had the wrong sign.** `addCost` multiplied by
  `_TIME_FAC**(t-now)` with `t` stored as 0, so cost *grew* with elapsed time
  and every user's priority diverged instead of decaying. It now applies the
  decay for the elapsed interval and re-stamps the update time
  (`core.py:118`).
- **Quota was checked after spending, and only when negative.** Retrieval could
  push a fresh user into debt and turn their *first* request into an error.
  Admission is now decided before any embedding, rerank, or upstream call
  (`core.py:308`, and the same check at `core.py:450` and `core.py:490`).
- **A first-seen user was stored with zero quota and no id**, so the first
  request was admitted and every later one refused. `ensureUser` creates the
  record with `DEFAULT_QUOTA` (`core.py:160`), which defaults to `inf`.
- **`/v1/usage` did not match admission.** An unknown caller was reported as
  `quota: 0` while their first request was in fact admitted; `peekQuota`
  (`core.py:196`) reports the balance admission would use, without creating the
  user.
- **Concurrent turns lost quota debits.** Every request held its own `User`
  copy across the upstream call, so the last write won. Measured: 90 units of
  credit, 20 concurrent turns, all 20 admitted, committed balance `-214` for a
  tracked cost of `320`. Debits now go through `charge` (`core.py:179`) under a
  per-user lock; the same probe now commits `-230` for `320` of cost, i.e. each
  turn is charged exactly once.
- **Debits were no longer lost, but admission still ignored in-flight turns.**
  Every turn read the same untouched balance before the first debit landed, so
  a 90-unit budget admitted 20 concurrent turns for 363–378 units — measured
  three times, about 4× the budget. Reserving an estimate is not a fix, because
  completion length is unknown before the call. A user with a finite quota now
  has one turn in flight at a time (`budgetGate` in `core.py`), so the boundary
  is the sequential one and overshoot stays at the single documented turn.
  Measured after: 20 simultaneous turns on 90 credit admit **3** and spend
  **101**, against 2 admitted sequentially. `DEFAULT_QUOTA=inf` bypasses the
  gate, so unconfigured installs and multi-user concurrency are unaffected.
- **The README's first command returned 500.** Retrieval is on by default, so a
  deployment with only a chat server died on its first turn: the dead embedding
  port surfaced as an `httpx.ConnectError`, not an `HTTPException`, and escaped
  the handler. Retrieval now degrades — the turn is answered without context and
  the response says `retrieval.degraded` — and a dead reranker keeps the
  unranked candidates instead of discarding retrieval entirely.
- **A stream never ended with `data: [DONE]`.** The upstream sent the sentinel
  and `sse` swallowed it. Strict gateways that wait for it saw a truncated
  stream; the Python SDK tolerates EOF, which is why the old check passed.
- **`sessionFork` of a session with no history crashed a background task.**
  `addMessages()` was called with zero messages, raising `IndexError` inside a
  `spawn`ed task: the caller saw `200` and the fork silently did not exist.
- **An unknown model was refused only after retrieval.** The `model` check sat
  below the RAG block, so a typo still spent one embedding call. It now runs
  before the spend.
- **A fresh PostgreSQL database failed on `init()`.** `CREATE INDEX ON
  embedding` named a table that does not exist; the table is
  `embedding{EMBEDDING_DIM}`. It now interpolates the model's table name and uses
  `IF NOT EXISTS`. This was written without a server to run it against and was
  wrong twice over: `CREATE INDEX IF NOT EXISTS` also needs an index *name*, or
  PostgreSQL rejects the statement. Both are now executed by
  `tests/e2e_pg.py` and `tests/e2e_mw.py` on a fresh database at every run, and
  by four concurrent `init()` calls in the multi-worker check.
- **README overstated session and quota behaviour.** It claimed history is only
  carried when the body sets a `session`; measured, a named user with no
  `session` gets one continuous conversation. It also described quota
  enforcement without the concurrent boundary described above. Both corrected,
  in both languages, along with the `x-user-id` requirement and the retrieval
  precondition.
- **`PriorityLock` raised `TypeError` on tied priorities** and served ties in
  heap order. A monotonic sequence number makes it arrival order (`util.py:12`).
- **Retrieval results had no provenance and no merge with their scores.**
  Reranking indexed into a list of strings, so the caller could not tell which
  document a passage came from. Candidates are now `{document, text, score}`
  in both backends, and chat responses carry `sources` plus a `retrieval`
  summary (candidate count, whether rerank ran, which model) — on the final
  JSON body, or on the terminating stream chunk.
- **A seed could return `200`, charge the caller, and store nothing.** Two
  causes, both silent. `EMBEDDING_DIM` had to equal the upstream's output width
  and nothing said so: a 64-wide model against the default 1024-wide column was
  rejected by PostgreSQL inside a detached task, so the client saw `200` with a
  cost and every later retrieval returned `sources: []`. And the write itself
  was `spawn`ed, so even a matching width could still be in flight when the
  caller's next turn queried it. Now the width is checked before the write
  (`422`, not billed) and the write is awaited before the reply. The contract is
  reconcilable in both directions: `200` means stored **and** charged; a failed
  write is `502 storage_unavailable` with no database text in the body and no
  charge for the seed. `tests/e2e.py` asserts `stored` on every seed, and
  `tests/e2e_pg.py` forces a real write failure by renaming the table, checks
  the error shape and the unchanged balance, then restores it and confirms the
  next turn retrieves the retried seed. That last assertion names the document
  (`healed`) and its text rather than only requiring a non-empty source list:
  five rows were seeded earlier in the same run, so "some source came back"
  would have passed even if the recovered write had never landed. Measured as a
  negative control — with the retried seed not sent, the check returns
  `['manual', 'manual']` and fails on exactly this assertion.
- **An unreachable chat upstream returned a bare `500 text/plain`.** `app.py`
  mapped only `HTTPException`, so the `httpx` error from the chat call escaped
  the envelope every other error uses. That is the likeliest first mistake in a
  new deployment — a wrong `MODEL` host — and the one shape an OpenAI client
  cannot parse as an error. It is now `502 upstream_unavailable`.
- **The retrieval corpus is not per user, and nothing said so.** Passages are
  stored per embedding model, so anything seeded under `qwenEmb` is retrievable
  by any caller using that model. That is the feature (an operator loads
  documentation once) and also a boundary: `x-user-id` authenticates the caller
  but does not partition the corpus. Documented in both READMEs, with the
  supported way to isolate audiences — a separate deployment or embedding model
  name — and a note that re-seeding appends rather than replaces.
- **Retrieved text was written back into session history** as the user's own
  message, so every later turn replayed the previous turn's retrieval block.
  History now keeps the user's words (`core.py:301`).
- **Background writes were unowned tasks.** `Task(...)` without a reference can
  be collected before it runs, losing a quota or history write; `spawn`
  (`core.py:223`) pins them until completion.
- **Backend selection was a caught exception.** `db/__init__.py` tried the
  Postgres import and fell back on failure, printing a traceback on every start
  without `DB`. It now selects on `DB` being set.
- **Quota refusals surfaced as an opaque FastAPI 422.** Errors now use an
  OpenAI-shaped envelope with `code`/`type`; a refused request is `402` with
  `insufficient_quota`.

Implemented and unchanged in intent:

- OpenAI-compatible `/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`,
  plus transparent pass-through for every other path.
- Safety checks (regex `SAFE_RE`, optional model endpoint `SAFE_MODEL`) on the
  user prompt, the final response, and every streamed chunk.
- Server-side sessions and history keyed by user and session, with
  `sessionFork`, and cache / prompt / generation metrics stored per message.
- Auto RAG: embed the query, retrieve candidates from pgvector (or the local
  NumPy store), rerank them, and inject the result into the prompt.
- Tool execution through a subprocess with a hard 60-second timeout.
- Cost accounting with exponential decay, and quota enforcement per user.
- Priority lock per model, and least-busy instance selection per request.

What `tests/e2e.py` actually exercises, in one run, all on loopback with a
deterministic fake upstream and no credential:

- **S0 / S0b — the entry point as documented.** One chat server with retrieval
  left on: `200`, retrieval reported `degraded` (`ConnectError` when the port
  is dead, `NotConfigured` when no embedding model is listed), and zero
  embedding calls in the latter case. This is the configuration a first-time
  reader copies.
- **S0c / S0d — the two ways a first deployment goes wrong silently.** A seed
  whose width does not match `EMBEDDING_DIM` is refused with `422` before any
  write or charge, and the following chat turn reports retrieval as degraded
  rather than returning an empty `sources` with no explanation. A chat upstream
  that is not listening returns `502 upstream_unavailable` in the OpenAI
  envelope, not a bare `text/plain` 500. Both were measured to fail on the
  code before these fixes: S0c accepted the seed and billed it, S0d answered
  `500 text/plain "Internal Server Error"`.
- **S1–S3** — an ordinary turn; two explicit users each resuming two explicit
  sessions with no cross-talk, and `sessionFork` branching from a source
  history without writing back into it; retrieval provenance reaching the
  upstream prompt while history keeps the bare question.
- **S4** — streamed reassembly, the `data: [DONE]` terminator, and streamed
  retrieval provenance on the terminating chunk.
- **S5 / S6** — six concurrent turns across two users inside the configured
  instance concurrency with correct per-request replies; on a single slot,
  arrival order for equal priority and decayed-cost priority ordering.
- **S7** — `/v1/usage`: balance and decay half-life.
- **S8 — the quota boundary, sequential and concurrent.** Sequentially, a
  funded user is served until a `402 insufficient_quota`, with the upstream
  seeing exactly the admitted calls. Then 20 simultaneous turns on a 90-unit
  budget: refusals still stop before the upstream and the spend stays within
  one turn of the budget (measured: 3 admitted, 101 spent, against 2 admitted
  sequentially).

## Evidence

- `app.py` — the three OpenAI endpoints, `GET /v1/usage`, the error envelope,
  and the catch-all pass-through route (only `content-length` and
  `content-encoding` are dropped when forwarding).
- `core.py` — chat / embedding / rerank pipelines, `safeChk`, `addCost`,
  `charge`, `ensureUser`, `peekQuota`, the `PriorityLock` and cost-decay logic.
- `db/common.py` — SQLAlchemy models including a `pgvector.sqlalchemy.Vector`
  column sized by `EMBEDDING_DIM` (default 1024); `db/pg.py` and `db/local.py`
  expose the same interface, including `queryEmbeddings` returning
  `{document, text, score}`.
- `tool.py` — tool schemas and `doTool` (60-second `wait_for`, `'timeout'` exit
  code).
- `tests/smoke_import.py` — asserts the HTTP surface without a database or
  model server.
- `tests/e2e.py` / `tests/fake_upstream.py` — the loopback end-to-end check and
  its deterministic upstream (chat, embeddings, rerank, plus observation
  endpoints used only by the check).
- `docker-compose.yml` / `.env.example` — pgvector + service stack and the
  documented environment, including `DEFAULT_QUOTA` and `TIME_FAC`.
- `docs/findings.md` — a ledger of individually verified facts with file:line
  references.

## Boundaries

If an upstream fails after the proxy has started sending a streamed reply, that reply can end without a completion marker. This release verifies the HTTP error envelope for failures before the reply starts.

Not proven by the checks above:

- **Retrieval has no per-audience or per-user partitioning, and no delete.**
  Stored passages belong to the embedding model: every caller using that model
  retrieves the same corpus regardless of `x-user-id`. `document` is provenance,
  not access control. Two readers who must not see each other's documents need
  two deployments or two embedding model names. Re-seeding the same text
  appends, and `delEmbeddings` exists in both backends with no route that calls
  it, so there is no supported way to remove or replace a passage — rebuilding a
  corpus means a fresh database. Covered by the checks only as a measured
  behaviour (a second user retrieved the first user's seeded passage), not as an
  enforcement guarantee.

- **The PostgreSQL/pgvector backend is now executed, on one specific pair.**
  `tests/e2e_pg.py` passed against PostgreSQL 18.6 with pgvector 0.8.7,
  provisioned unprivileged by `tests/pg_temp.sh`, from an empty
  `$PGTMP`/`PGPORT` — the path the README documents, run exactly as written.
  The check writes only into a database it creates for the run
  (`lmlayer_e2e_<random>`) and drops that one at the end; no statement in it
  drops a table, so emptiness comes from creation and nothing that exists
  beforehand is touched. Measured: with a bystander database holding `message`,
  `"user"` and `embedding64` rows, a full run passed and the rows were
  unchanged afterwards. A run forced to fail after creating its database still
  dropped it; a run killed with `SIGTERM` dropped it too, through an installed
  signal handler. A failed `DROP` is reported as `WARN` with the exact name
  rather than as a passing line.

  A run that cannot clean up at all (`SIGKILL`, power loss) leaves its database
  behind, and that is deliberate: no later run reclaims it. A `lmlayer_e2e_*`
  name does not distinguish an abandoned database from one belonging to a check
  running in parallel, so a sweep would delete a live run's state. The leftover
  stays visible by name for an operator to confirm and remove, and
  `pg_temp.sh destroy` removes the whole throwaway cluster.

  Directory ownership is a property of creation and applies to every
  subcommand. `start` creates `$PGTMP` and writes a marker; `start`, `stop` and
  `destroy` all refuse a `$PGTMP` that does not exist or lacks that marker, so
  none of them can act on a cluster this script did not make. `PGDATA` is
  derived from `$PGTMP` rather than accepted as input, so `stop` cannot be
  aimed at another cluster's data directory. To use a PostgreSQL you already
  run, `LMLAYER_PG_BASE` is the separate path: the check then creates and drops
  only its own database there and touches no directory. `start` additionally
  refuses a port held by a server it did not launch. `destroy` deletes only
  after a confirmed shutdown: a failing `pg_ctl`, a pid file naming another
  port, or a server that still answers aborts the deletion and leaves the
  directory in place, so files are never removed under a running server.

  Every refusal was exercised: a pre-existing directory containing an
  unrelated file survived both a refused `start` and a refused `destroy`; an
  external `PGDATA` was ignored and the owner's live cluster stayed up; a
  `stop` against a nonexistent or unowned directory exited 1.

  What the check covers: a fresh database, `init()` restart idempotence, one
  HNSW index, persisted history across a proxy restart, pgvector retrieval
  returning exact indexed passages with the nearest passage determined by a
  query that actually overlaps it, session isolation, and a persisted quota
  balance. The retrieval assertion has a negative control: changing the query
  to match a different seeded document makes the check fail, so it is not
  satisfied by an arbitrary tie (the earlier query shared no token with any
  document, every score was `0.0`, and row order decided the answer).

  Not covered: other PostgreSQL or pgvector versions, other `EMBEDDING_DIM`
  values, pgvector on a large table (index quality and recall), concurrent
  writers across processes, and anything about migration from an existing
  schema.
- **The Postgres backend had three defects that only a real server exposed.**
  All are fixed, and each was found by execution, not reading: invalid index
  DDL (`CREATE INDEX IF NOT EXISTS` without an index name), `getUser`
  returning a not-found default that already carried the id (so `ensureUser`
  never created the row and a brand-new user got `402` on their first turn),
  and `expire_on_commit` expiring the returned `User` (`DetachedInstanceError`
  → `500` on the first metered turn). A fourth, the `<#>` comparison failing
  to resolve against a bound parameter, is why `queryEmbeddings` now issues an
  explicit statement. The in-memory backend cannot exhibit any of them, which
  is the point: a default check proves nothing about `db/pg.py`.
- **Quota is a spend brake, not a hard cap.** Admission reads the balance left
  by completed requests. For a user with a finite quota in one process, turns
  are serialized (`budgetGate`), so the boundary does not depend on how the
  caller times its requests, and overshoot is at most the one turn in flight.
  That gate is per process: with N workers, up to N turns can be in flight and
  cross the line. A cap to the unit would still need an estimate of completion
  cost reserved before the call, which the proxy cannot know; an estimate would
  either leak the same burst (too low) or refuse a funded user (too high). The
  gate costs a budgeted user's throughput: its turns queue behind each other.
- **A completed request is billed exactly once, with any number of workers.**
  This is the one thing a multi-worker deployment can now rely on. The debit is
  a single statement in the storage backend (`debitQuota`, `db/pg.py`):
  `UPDATE "user" SET quota = quota - :cost ... RETURNING quota`, preceded by an
  `INSERT ... ON CONFLICT DO NOTHING` so a first debit on an unseen user still
  lands. PostgreSQL serializes the row update, so concurrent debits from
  several processes each apply once; there is no read-modify-write window and no
  in-process lock in the path. `core.charge` is a call to that primitive and
  nothing else, and `setUser` was removed so there is no second way to write a
  balance.

  `tests/e2e_mw.py` checks the arithmetic through the public HTTP surface with
  ordinary traffic: an account opens at a large finite budget, eight ordinary
  turns (three with retrieval) are answered across the workers, and the change
  in `/v1/usage` must equal the sum of the costs the answered turns reported.
  Measured on 2026-11-29 with two `gunicorn` workers: **reported 1368, charged
  1368, difference +0.000000**; a new account's three simultaneous first
  requests reported and charged 77 each way. The openers are also checked
  token for token on the plain turns, so the reported cost is not just
  internally consistent.

  The check can fail, and that is why the debit is one statement: run against
  the previous ledger — read-modify-write under an in-process lock — the same
  script failed **3 of 3 runs**, with **34, 136 and 218 units** of reported
  cost that never reached the balance. That earlier build is not in this
  repository, so the numbers are a record of the measurement that motivated the
  release, not a check a reader can re-run; what a reader can re-run is
  `tests/e2e_mw.py` on this tree, which fails if the balance stops matching the
  reported cost. A separate probe drives the storage primitive from four
  processes at once (4 x 25 debits of 1.0) and gets exactly 9900 of 10000.
- **The budget boundary is still wider than one turn under several workers.**
  Admission reads the committed balance and the one-turn-in-flight gate
  (`budgetGate`) is per process, so several workers can each admit the turn that
  crosses the line. This is a *boundary* statement, not a billing one: every
  admitted turn is still billed exactly once, as above. Measured earlier on a
  90-unit budget with 20 simultaneous turns, overshoot was **+1.12 turns at one
  worker and +0.43 to +1.90 at two**, with 15-17 of 20 requests refused and the
  upstream seeing exactly the admitted turns. The ranges overlap, so the check
  cannot attribute the spread to the worker count, and the current
  `tests/e2e_mw.py` no longer measures overshoot at all: it sends ordinary
  traffic on a budget that does not bind. Attributing the boundary to the worker
  count, and closing it, is open work listed under Next steps - a hard cap needs
  in-flight cost reserved at admission, which the proxy cannot know before the
  reply.
- **Two defects only a second worker process could expose.** Both were found
  by running `tests/e2e_mw.py`, and both are fixed:

  * `init()` was not safe to run concurrently. With two workers starting
    against one fresh database, both executed `CREATE EXTENSION IF NOT EXISTS
    vector` and the loser failed with `duplicate key value violates unique
    constraint "pg_extension_name_index"`. That aborts worker startup, gunicorn
    then refuses to boot the whole master, and the symptom a caller sees is
    `connection refused` — which is why it first looked like host noise. A
    `pg_advisory_xact_lock` around the DDL serializes it; four concurrent
    `init()` calls on a fresh database now all succeed. `IF NOT EXISTS` alone
    does not make a check-then-create safe across processes.
  * `ensureUser` created a user with a read-then-insert while holding a
    per-process lock, so two workers handling a brand-new user's first two
    requests both inserted and one died on `user_pkey`. Creation now goes
    through `createUserIfAbsent`, an `ON CONFLICT (id) DO NOTHING` insert, and
    the caller re-reads whichever row won.

  A regression check is part of `tests/e2e_mw.py`: an unseen account's first
  requests are sent simultaneously across the workers, and it asserts no 5xx
  and that their debits add up to the balance change.
- **Configured queue capacity is per worker, and multiplies.** A model
  configured with one instance slot produced **peak 2 concurrent upstream calls
  under 2 workers** and peak 1 under one. Measured again directly at four slots
  and two processes: 16 concurrent turns were all served and the upstream saw
  **peak 8 in flight**, not 4 — so deployment-wide capacity is
  `sum(instances) x workers`, exactly. Every worker reads the same `MODEL` and
  builds its own lock; there is no deployment-wide setting, and least-busy
  instance selection is also computed per worker. To size a model, divide the
  total you want by the worker count. Fair ordering within a worker is
  unchanged; the queue is simply not shared. The one-slot numbers came from an
  earlier version of `tests/e2e_mw.py` that drove a single-slot model on
  purpose; the current check sends ordinary traffic which reaches a peak of 2 on
  its two-slot model, re-asserting the shape rather than the 4-slot figure.
- **`DEFAULT_QUOTA` defaults to `inf`, so the gate is off by default.** A
  deployment that sets a number gets the serialized boundary; one that does not
  gets unlimited quota and full concurrency, with no budget to protect.
- **The in-memory backend cannot serve more than one worker at all.** It
  stores state per process, so a `gunicorn` worker count above one needs
  `DB` pointed at PostgreSQL regardless of the limits above.
- **A turn that fails after retrieval still pays for the retrieval.** The
  embedding (and rerank) cost is charged when that call completes, before the
  chat call; a chat call that then fails leaves the balance moved with no
  refund. Documented in both READMEs rather than fixed, because a refund needs
  a compensating debit and a stable turn id, and because the charge is real —
  the embedding server was paid for. Reconciliation must add the retrieval cost
  of failed turns to the reported costs of answered ones.
- **`/v1/usage` `cost` is per process under several workers.** It is the
  decayed scheduling priority held in `core.py`'s in-process map, so a read can
  land on a worker that has not yet seen other workers' turns (measured by the
  reviewer: 4 distinct values across 24 reads at 4 workers, `0.0` on 19). The
  persisted `quota` is unaffected — it is the shared number — and both READMEs
  now say which field to reconcile against.
- **`.env.example` called `DB` required.** It is optional: unset, the
  in-memory backend is used. The file now says so, since it is also the
  documented default for a first run.
- **The safety pipeline has no end-to-end test.** `safeChk`, `SAFE_MODEL`, and
  the streaming regex path are not driven by `tests/e2e.py`; `SAFE_RE` itself
  only does literal matching and rewrite. `tests/e2e.py` sets neither variable.
- **The check depends on timing and on host resources.** Concurrency and
  queue-order scenarios use small sleeps, so a loaded machine can perturb
  them; the concurrency scenario asserts overlap actually happened before
  trusting its own result. `tests/e2e.py` also starts several `uvicorn`
  processes and threads per run, so it needs a few hundred tasks of headroom:
  on the machine used here the two outcomes were separated by measurement:
  with the shared cgroup at 494 of 512 tasks the run died with `fork` →
  `BlockingIOError: [Errno 11]` / `SIGABRT` before the fake upstream answered,
  and even the invoking shell could not fork; with the same tree at 166 tasks
  the same command passed all 16 assertions. That is the host, not the proxy.
  A machine this close to its task ceiling is not a useful place to judge
  timing-sensitive checks, which is why the table records one clean pass and
  why the failure is described here rather than hidden.
- Tool execution is not isolated by the code. The default `python`/`bash` run
  inside `docker run --rm ipython/ipython`; `docker/python` and `docker/bash`
  run directly in the service's own environment. Isolation depends on the
  deployment (a dedicated Docker network is recommended), and the two tool-name
  families read backwards relative to what they actually do.
- **Web search is implemented for the `searxng` and `generic` contracts, and
  not bundled with a backend.** Set `SEARCH_URL` and the model can call a
  `search` tool; the turn reports what it used with `origin` on every source,
  so a seeded passage and a freshly fetched page are distinguishable and both
  are present when a turn needed both. A self-hosted SearXNG needs no adapter
  (`SEARCH_KIND=searxng`, JSON format enabled server-side); anything else needs
  one behind the `generic` one-POST contract. With no `SEARCH_URL` the tool is
  not offered at all.

  What is proven and what is not: `tests/e2e.py` proves the path — tool offered,
  called, results reaching both the model and the caller, in JSON and SSE, with
  both contracts and the mixed seeded+web turn — against a deterministic local
  fixture whose ranking is synthetic. A fixture cannot prove that a real engine
  answers, so that was checked separately against a real SearXNG instance with
  the Wikipedia engine on one benign question; that check is an interoperability
  result about provenance, not about ranking or answer quality. `search_smoke.py`
  is the way to repeat it against your own backend. SearXNG's own availability,
  engine choices, and rate limits are the operator's concern; this layer does
  not retry or cache a failed search, it reports it degraded for that turn.
- Sticky session routing is not implemented: `_STICK` in `core.py` is read when
  choosing an instance but never written.

The project is licensed AGPL-3.0.

## Next steps

- Corpus management. There is no delete or replace route and no per-audience
  partition: `delEmbeddings` exists in both backends with nothing calling it,
  and every caller using an embedding model shares one corpus. A supported
  `DELETE` (with the same provenance semantics as seeding) and an explicit
  per-tenant scope are the two changes that would make retrieval usable for
  more than one audience without separate deployments.
- The seed write is now synchronous. That is one extra round trip per seeding
  call, which is right for a seed and would not be for per-turn embedding of a
  large corpus; if bulk loading becomes a path, it needs a batched endpoint
  rather than a return to detached writes.
- Run `tests/e2e_pg.py` against the PostgreSQL/pgvector versions you deploy,
  not only the 18.6/0.8.7 pair used here, and against an existing database with
  data rather than an empty one.
- Multi-worker deployments. Billing is settled: a completed request is billed
  exactly once at any worker count, and `tests/e2e_mw.py` re-checks it. What
  remains, in priority order: (1) the budget boundary still widens by about one
  in-flight turn per worker, because `budgetGate` is per process — a
  deployment-wide gate needs shared state (a `SELECT ... FOR UPDATE` on the user
  row, or an advisory lock) around admission, and an honest test needs a fake
  upstream with a fixed per-turn cost to attribute overshoot to worker count;
  (2) configured queue capacity multiplies by worker count, so set `instances`
  per *deployment*, not per process, or move the priority lock into PostgreSQL.
  Quota remains a spend brake rather than a hard cap; reserving in-flight cost
  at admission is the change a unit-accurate cap would need.
- End-to-end tests for the safety pipeline.
- Sticky session routing.
- Safety checks on tool arguments and tool output.
- Clarify the `python`/`bash` versus `docker/python`/`docker/bash` naming.
- Document a hardened deployment profile for tool isolation.

No schedule, milestone, or date exists in the repository; none is invented here.
