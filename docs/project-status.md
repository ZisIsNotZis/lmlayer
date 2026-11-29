# lmlayer project status

This is the single status document for the repository. The README covers what
the project is and how to run it; this file covers where it stands, what the
code actually does, and what is known to be missing.

## Classification

Standalone tooling: an OpenAI-compatible enhancement layer (transparent proxy)
that sits in front of any LLM server speaking the OpenAI API.

## Status

The upstream baseline is `6c1dfde`. The functional change set on top of it is
the commit titled `feat: make the documented entry point work, meter quota at
admission, and expose retrieval provenance`. Everything below describes that
tree, **verified by execution on 2026-11-29** on loopback with the in-memory
backend and a deterministic fake upstream:

| Check | What it shows | Last run |
| --- | --- | --- |
| `python tests/smoke_import.py` | the app imports and the four named routes exist | 2026-11-29, exit 0 |
| `python tests/e2e.py` | the scenarios below, through the official `openai` client | 2026-11-29, `ALL PASS`, twice back to back |

What the change set fixes, each with the observation that motivated it:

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
  `IF NOT EXISTS`. Still unexecuted (no Postgres available offline) — see
  Boundaries.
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

Not proven by the checks above:

- **The PostgreSQL/pgvector backend has not been executed.** No database was
  available offline; `db/pg.py` is reasoned about, not run. The in-memory
  backend is what `tests/e2e.py` uses, and it is also the documented default
  without `DB`. In particular the `init()` index fix — naming
  `embedding{EMBEDDING_DIM}` instead of a nonexistent `embedding` table, and
  `IF NOT EXISTS` for restart idempotence — is unproven; treat the first real
  start as its test.
- **Quota is a spend brake, not a hard cap.** Admission reads the balance left
  by completed requests. For a user with a finite quota, turns are serialized
  (`budgetGate`), so the boundary no longer depends on how the caller times its
  requests, and overshoot is at most the one turn in flight. A cap to the unit
  would still need an estimate of completion cost reserved before the call,
  which the proxy cannot know; an estimate would either leak the same burst
  (too low) or refuse a funded user (too high). The gate costs a budgeted
  user's throughput: its turns queue behind each other.
- **The budget gate is in-process and per user.** It serializes inside one
  event loop. Across `gunicorn` workers or replicas, the concurrent boundary
  returns and a database-side conditional update would be required — the same
  caveat as the accounting lock.
- **`DEFAULT_QUOTA` defaults to `inf`, so the gate is off by default.** A
  deployment that sets a number gets the serialized boundary; one that does not
  gets unlimited quota and full concurrency, with no budget to protect.
- **The per-user lock is per process.** It serializes accounting inside one
  event loop, not across `gunicorn` workers or replicas. Since the in-memory
  backend is also per process, multi-worker deployments already need Postgres,
  and cross-process accounting would need a database-side update.
- **The safety pipeline has no end-to-end test.** `safeChk`, `SAFE_MODEL`, and
  the streaming regex path are not driven by `tests/e2e.py`; `SAFE_RE` itself
  only does literal matching and rewrite. `tests/e2e.py` sets neither variable.
- **The check depends on timing.** Concurrency and queue-order scenarios use
  small sleeps; they pass repeatedly here but are not immune to a loaded
  machine. The concurrency scenario asserts overlap actually happened before
  trusting its own result.
- Tool execution is not isolated by the code. The default `python`/`bash` run
  inside `docker run --rm ipython/ipython`; `docker/python` and `docker/bash`
  run directly in the service's own environment. Isolation depends on the
  deployment (a dedicated Docker network is recommended), and the two tool-name
  families read backwards relative to what they actually do.
- Web search is not implemented.
- Sticky session routing is not implemented: `_STICK` in `core.py` is read when
  choosing an instance but never written.

The project is licensed AGPL-3.0.

## Next steps

- Run the same checks against a real PostgreSQL + pgvector instance and record
  the result.
- Reserve in-flight cost at admission if a hard quota cap is required, and
  decide the multi-worker accounting story.
- End-to-end tests for the safety pipeline.
- Sticky session routing.
- Safety checks on tool arguments and tool output.
- Clarify the `python`/`bash` versus `docker/python`/`docker/bash` naming.
- Document a hardened deployment profile for tool isolation.

No schedule, milestone, or date exists in the repository; none is invented here.
