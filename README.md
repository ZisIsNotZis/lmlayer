<div align="right">English | <a href="README.zh-CN.md">简体中文</a></div>

<p align="center">
  <img src="assets/logo.svg" alt="lmlayer" width="560">
</p>

# lmlayer

**Keep your model server. Add the layer it is missing.**

`lmlayer` is a drop-in, OpenAI-compatible proxy that puts safety checks, server-side session memory, automatic RAG, sandboxed tools, token quotas, and fair scheduling in front of any LLM server — llama.cpp, vLLM, SGLang, TGI, Ollama, or anything else that speaks the OpenAI API. The upstream server does not need to change.

## Why lmlayer

Most OpenAI-compatible servers expose a model. They do not give you the operational layer around it: persistent conversations, prompt and response safety, retrieval, tool isolation, per-user budgets, or fair queueing. `lmlayer` adds that layer at the protocol boundary, so existing OpenAI clients keep working.

## Quick start

For a private application that needs PostgreSQL persistence, start with the [deployment guide](docs/private-deployment.md) or [中文部署说明](docs/private-deployment.zh-CN.md). The POSIX host procedure has an offline replay; the Compose variant is pending an engine run.

**Single application.** Start the proxy on loopback behind your app or gateway. The gateway authenticates the user and sets `x-user-id` to the verified identity. Enable only the routes and features the application uses. The quick start leaves deployment tools, lookup and application callbacks disabled. [Setup, options and replay](docs/first-application.md)

Requirements: Python 3.11+ and at least one OpenAI-compatible upstream. PostgreSQL with pgvector is optional; when `DB` is not set, `lmlayer` uses an in-memory NumPy backend. Docker is needed if you opt into the deployment’s standard `python` or `bash` tools.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
TOOL= SEARCH_URL= APP_TOOL_URL= uvicorn app:app --host 127.0.0.1 --port 8000
```

The built-in default expects a chat server on `:8080`, an embeddings server on `:8081` and a reranker on `:8082`. Point them anywhere with `MODEL`:

```bash
MODEL='{"qwen":{"cost":0,"instances":{"http://localhost:8080":1}},"qwenEmb":{"cost":0,"instances":{"http://localhost:8081":1},"embedding":true},"qwenRank":{"cost":0,"instances":{"http://localhost:8082":1},"rerank":true}}' \
TOOL= SEARCH_URL= APP_TOOL_URL= uvicorn app:app --host 127.0.0.1 --port 8000
```

**Have only a chat server?** List only that model. This is the smallest configuration that answers a request:

```bash
MODEL='{"qwen":{"cost":0,"instances":{"http://localhost:8080":1}}}' \
TOOL= SEARCH_URL= APP_TOOL_URL= uvicorn app:app --host 127.0.0.1 --port 8000
```

Retrieval is on by default (`EMBEDDING=5`), so it is attempted on every turn. When nothing can serve it, the turn is still answered — without retrieved context — and the response says why: `"retrieval": {"degraded": true, "error": "NotConfigured"}` when no embedding model is listed, or `{"degraded": true, "error": "ConnectError"}` when one is listed but unreachable. Neither is a `500`. Set `EMBEDDING=0` to skip the attempt entirely.

The service is now available at `http://localhost:8000` and accepts OpenAI-style requests:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-user-id: alice' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello"}]}'
```

The calling user is the `x-user-id` header; it keys session history, quota, and scheduling priority. **Set it.** Without it every caller is the same anonymous user (`""`), so one client's prompt can replay another's earlier turn and both are billed to one bucket — a privacy hazard, not just a convenience default. `lmlayer` cannot tell your authenticated users apart on its own; only forward a header you have already authenticated.

History is keyed by user **and** `session`, and carried across requests by default: with no `session` in the body, a user has one continuous conversation for its whole lifetime. Send a `session` per conversation to keep them apart, and `sessionFork` to branch one into a new id (`sessionFork` copies the history and leaves the source session untouched). History is replayed on every turn, so it grows until you start a new session.

`GET /v1/usage` reports the same user's balance and current scheduling cost, and a refused request comes back as a 402 with an `insufficient_quota` code.

Errors use one envelope, `{"error": {"message", "type", "code"}}`, so an OpenAI client can parse them:

| Situation | Status | `code` |
| --- | --- | --- |
| quota exhausted | `402` | `insufficient_quota` |
| unknown model | `404` | `model_not_found` |
| unsafe content | `422` | `content_filter` |
| seed width does not match `EMBEDDING_DIM` | `422` | `proxy_error` |
| the seed's storage write failed | `502` | `storage_unavailable` |
| upstream unavailable, or an invalid response before streaming begins | `502` | `upstream_unavailable` |

An unreachable chat upstream is the likeliest first mistake in a new deployment (a wrong `MODEL` host). It returns `502` with this envelope instead of a bare `500 text/plain`, which no OpenAI client can parse.

Before the proxy starts a reply, an unreachable model, upstream HTTP error, or a non-protocol reply such as a `200` health page returns `502 upstream_unavailable`. The response does not include the upstream address. A stream that drops after it starts can end without a completion marker. The client should treat that stream as incomplete. See `tests/e2e.py` S0d and S0e for unreachable hosts, upstream errors, misconfigured addresses, and recovery.

**One case where a failed turn still costs.** Retrieval runs before the chat call, and its embedding (and rerank) cost is charged when that call completes. If the chat call then fails, the turn returns an error and the balance has still moved by the retrieval cost — there is no refund. So reconcile `quota` against the costs of **answered** turns plus the retrieval cost of any failed ones; in an all-answering deployment the two agree exactly, which is what `tests/e2e_mw.py` checks.

### Replies and disconnects

If the upstream fails before replying, the client receives `502 upstream_unavailable`.
An interrupted stream reports the error in the event stream and omits `[DONE]`.
A client disconnect releases the upstream connection and model slot so another
request can continue. An incomplete answer is neither billed as a completion nor
saved as a successful exchange.

### The entry points for retrieval and for the balance

**Retrieval.** It has no endpoint of its own; it is part of a chat turn. Seed data with `POST /v1/embeddings` and a `document` name — that name is what comes back as provenance:

```bash
curl http://localhost:8000/v1/embeddings \
  -H 'Content-Type: application/json' -H 'x-user-id: alice' \
  -d '{"model":"qwenEmb","input":"The warranty is 24 months.","document":"manual","chunk":10000}'
```

A `200` means the passages are stored: the write is committed before the reply, so the very next chat turn can retrieve them, on PostgreSQL as well as in memory. If the write fails the call returns `502` with code `storage_unavailable` instead of a `200` that stored nothing, the body carries no database text, and the seed is **not** charged — so the response is reconcilable: `200` means stored and charged, `502` means neither. (The upstream embedding call did happen; the operator absorbs that cost.)

The response also says how many rows it stored (`stored`). **`EMBEDDING_DIM` must equal the width of the vectors your embedding server returns** (1024 by default). A seed whose width differs is refused with `422` and is not billed — it used to return `200`, charge you, and store nothing, which made every later retrieval silently empty.

**The corpus is not per user.** Stored passages belong to the embedding model, not to the caller: anything seeded under `qwenEmb` is retrievable by every request that uses that model, whatever its `x-user-id`. That is what makes seeding useful (an operator loads documentation once) and it is also why `x-user-id` is not a security boundary for the corpus. Run a separate `lmlayer` (or a separate embedding model name) per audience that must not see another's documents; the `document` field is provenance, not an access control.

A chat turn then retrieves from it when `EMBEDDING` is non-zero (the default is 5). Read the answer from the response body: `sources` lists `{document, text, score}` for the passages used, and `retrieval` says how many candidates there were, whether a reranker ran, and — if retrieval was skipped — `{"degraded": true, "error": ...}`. On a streamed turn both fields arrive on the chunk carrying `finish_reason`. `EMBEDDING=0` in the request body skips retrieval for that one turn.

Seeding twice appends: the same passage sent again is stored again and can be returned twice. There is no delete or replace route, so seed each document once, or use a fresh database when you rebuild a corpus.

**The balance.** `GET /v1/usage` with the same `x-user-id` is the only authority for what a user has left: `quota` is the stored balance (`null` for unlimited) and every metered turn moves it, so that is what you reconcile against. Its `cost` field is narrower: it is the decayed scheduling priority, and with several workers it is **per process** — a read can land on a worker that has not yet seen other workers' turns, so treat `cost` as a scheduling hint, not an accounting figure. `quota` is the number that is shared.

### What one default process guarantees, and what changes when you scale out

The default deployment is **one process with no database** (the in-memory backend). In that shape all three of these are real and tested: fair ordering (a per-model priority lock, priority = decayed user cost, ties served in arrival order), a one-turn-in-flight gate for a user with a finite budget, and a debit that applies exactly once per completed turn.

With **several worker processes on one PostgreSQL**, only the last of those still holds across the whole deployment:

| | one process | N workers, one PostgreSQL |
| --- | --- | --- |
| a completed request is billed once | yes | **yes** — the debit is one `UPDATE` in the database (`debitQuota`) |
| a budgeted user has one turn in flight | yes | no — the gate is per process, so up to N turns can cross the limit |
| fair ordering and queue capacity are deployment-wide | n/a | no — the priority lock and `instances` are per process |
| `/v1/usage` `cost` reflects every worker's traffic | n/a | no — it is per process; `quota` is the shared number |

So if you meter quota, one worker gives you the boundary described above. If you run several, you still collect every debit, but two limits multiply.

**Queue capacity is per worker, and the arithmetic is a multiplication.** Every worker reads the same `MODEL` and builds its own lock with one slot per configured instance, so the number of calls a model can have in flight across the deployment is

> `sum(instances) × workers`

A model configured with `instances: {"http://a":2}` under 4 workers serves **8** concurrent calls, not 2. There is no deployment-wide knob to shrink: `instances` only exists inside each worker. To size it, divide the total you want by the worker count — `instances: {"http://a":2}` with 4 workers for 8 slots, or `{"http://a":1}` with 4 workers if 4 is acceptable — and remember each address needs a whole number of slots, so a per-address total is always a multiple of the worker count. Least-busy instance selection is also computed inside each worker, so with several instances the same upstream can still receive up to one call per slot per worker.

**A budgeted user's in-flight turns are per worker too.** The one-turn gate is an in-process lock, so N workers can each have one turn in flight for the same user: a finite budget can be crossed by up to one turn per worker, and the cost of each crossing turn is known only after its reply. One worker is the only configuration where the gate is a deployment-wide boundary.

The in-memory backend cannot serve more than one worker at all, since it stores everything per process.

### Persistent storage

Start PostgreSQL with pgvector and pass its DSN to `lmlayer`:

```bash
docker run --network host -d --name lmlayer-db \
  -e POSTGRES_USER=root \
  -e POSTGRES_PASSWORD=root \
  -e POSTGRES_DB=postgres \
  pgvector/pgvector:pg18

DB=postgresql+asyncpg://root:root@127.0.0.1:5432/postgres \
uvicorn app:app --host 0.0.0.0 --port 8000
```

On first start, `lmlayer` creates the `vector` extension, the tables, and an HNSW index; starting again is a no-op. `EMBEDDING_DIM` fixes both the vector column and the table name (`embedding1024` by default, `embedding64` in the check), so it must not change once data exists.

To verify persistence yourself without Docker, on any machine whose package sources carry PostgreSQL 18 and pgvector:

This recipe uses a **dedicated throwaway instance**, created by the script itself, and is the only supported way to run the persistence check. It is not a recipe for pointing the check at a server you already run.

```bash
PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh start   # create + start a new instance
PGTMP=/tmp/lmlayer-pg-check eval "$(PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh env)"
.venv/bin/python tests/e2e_pg.py   # same session and sources survive a restart
PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh stop    # stop it; data is kept
PGTMP=/tmp/lmlayer-pg-check ./tests/pg_temp.sh destroy # delete that instance
```

`PGTMP` defaults to `/tmp/lmlayer-pg`, so in a shell where you set it once the flags above are unnecessary; they are shown because every subcommand needs the same value. Everything stays on loopback and the script needs `apt-get download` and `dpkg -x` — no install, no service, no password.

**What the directory commands touch.** Only the directory this script created, and that rule covers all three of them. `start` creates `$PGTMP` and writes a marker; `start`, `stop` and `destroy` each refuse a `$PGTMP` that does not exist or lacks that marker, so none of them can adopt, stop or delete a directory you made. The data directory is derived from `$PGTMP` and is not an input, so `stop` cannot be pointed at another cluster's data. `destroy` deletes only after a confirmed shutdown: if `pg_ctl` fails, or the server still answers afterwards, it stops with an error and leaves the directory in place rather than removing files under a running server. If you want to use a PostgreSQL you already run, that is the separate `LMLAYER_PG_BASE` path below, not this script.

**What the check touches.** Each run creates a database of its own (`lmlayer_e2e_<random>`) on the server named by `LMLAYER_PG_BASE`, points the proxy at it, and drops that one database in a `finally`. A failing run cleans up, and so does an interrupted one: `SIGTERM`, `SIGINT` and `SIGHUP` are turned into an exception so the same cleanup runs. A run that cannot clean up at all (`SIGKILL`, power loss) leaves its database behind, named `lmlayer_e2e_*`, and it is left there on purpose: a later run cannot tell an abandoned database from one belonging to a check running in parallel, so it never reclaims anything it did not create. Drop it yourself if you care; `./tests/pg_temp.sh destroy` removes the whole throwaway cluster anyway. The check contains no `DROP TABLE`: emptiness comes from creating the database, and no database that already exists is read, written, or cleaned. It takes no `DB` of yours — `env` deliberately leaves `DB` unset — and the DSN is rewritten with `urlsplit`, so query parameters such as `?ssl=require` are preserved and still point at the new database.

That isolation is why the check is safe to run on a shared PostgreSQL *you control for testing*. It is not a claim that it is safe to point at production: a run still creates and drops a database on that server, and `WITH (FORCE)` ends any other session connected to a database of the same generated name. Use a throwaway instance for the check.

To run the check against a server you already have, set `LMLAYER_PG_BASE` yourself and skip this script; the check still creates and drops only its own database, and never touches anything else on that server.

### Docker Compose

The backend services use private networks. Start with the [Compose variant of the private deployment guide](docs/private-deployment.md#3-compose-variant-not-container-tested) to configure `.env.private`, attach your authenticated gateway, and start the stack. Image build and runtime checks still need a container engine.

## What it can do now

- **OpenAI-compatible endpoints** — `/v1/chat/completions`, `/v1/embeddings`, and `/v1/rerank`, plus transparent pass-through for every other path.
- **Safety checks** — regex and optional model-based checks on prompts, responses, and every streamed chunk. Tool arguments and tool output are not checked yet.
- **Server-side sessions** — conversation history keyed by user and session, with history forking and cache/prompt/generation metrics.
- **Automatic RAG** — embed the query, retrieve candidates from pgvector or the local NumPy store, rerank them, and inject context into the prompt.
- **Web search tool** — set `SEARCH_URL` and the model can search; the turn's response lists the pages it used with their URLs, or reports the search as degraded. See *Web search* below.
- **Tool loop** — Python and Bash tools run as subprocesses with a hard 60-second timeout. The default `python`/`bash` execute inside `docker run --rm ipython/ipython`; the confusingly named `docker/python`/`docker/bash` run directly in the service's own environment, with no isolation.
- **Quota and cost accounting** — per-user, exponentially decaying scheduling cost plus a quota check *before* any spend, so a spent-out user costs nothing: no embedding, no rerank, no upstream call, and a `402 insufficient_quota`. A user with a finite budget has one turn in flight at a time, so the boundary is the same whether the caller sends turns one at a time or twenty at once. `DEFAULT_QUOTA` is unset by default, meaning no budget and no gate; set a number to meter a user. Cost is known only after a response is metered, so a turn already in flight can cross the line by its own cost — it is a spend brake, not a hard cap. See the boundaries in [`docs/project-status.md`](docs/project-status.md).
- **Fair scheduling** — a priority lock per model (priority = decayed user cost) and least-busy instance selection per request.

> **What a completed request costs, with more than one worker.** A completed request is billed exactly once. The debit is a single `UPDATE ... SET quota = quota - :cost` in PostgreSQL (`debitQuota`, `db/pg.py`), so several worker processes cannot overwrite each other's debit; `tests/e2e_mw.py` checks that the balance moves by exactly the sum the answered turns reported. Two things are still per worker and you should know them before you scale out. **Queue capacity** is per process and multiplies: a model's in-flight calls across the deployment are `sum(instances) × workers`, so `instances: 1` under 4 workers is 4 concurrent calls, and there is no deployment-wide setting — divide the total you want by the worker count. **A budgeted user's one-turn-in-flight gate** is also per process, so a finite budget can be exceeded by more than one in-flight turn (one per worker) until the gate moves into shared storage. The +1 turn is unavoidable at any worker count, because cost is known only after the reply — quota is a spend brake, not a hard cap. An unconfigured deployment (`DEFAULT_QUOTA` unset) has neither a gate nor a budget, so neither applies.
- **Streaming** — SSE streaming with checks while tokens arrive.
- **Flexible storage** — PostgreSQL/pgvector for production, in-memory storage for development.

## Architecture

```
OpenAI client
     │  /v1/chat/completions · /v1/embeddings · /v1/rerank · /*
     ▼
┌──────────────────────────── lmlayer ────────────────────────────┐
│  safety  →  RAG (embed → retrieve → rerank)  →  quota + lock    │
│     →  upstream request  →  stream / tool loop  →  response     │
└───────────────┬───────────────────────────────┬─────────────────┘
                │                               │
      PostgreSQL + pgvector              OpenAI-compatible upstreams
      (or in-memory NumPy)               (llama.cpp, vLLM, SGLang, …)
```

| Path | Responsibility |
| --- | --- |
| `app.py` | FastAPI routes, streaming responses, transparent pass-through |
| `core.py` | Chat/embedding/rerank pipelines, safety, RAG, cost and scheduling |
| `tool.py` | Tool schemas and subprocess execution |
| `util.py` | Priority lock and text chunking |
| `db/` | PostgreSQL and in-memory backends with a shared interface |
| `tests/smoke_import.py` | Imports the app and asserts the OpenAI-compatible surface |
| `tests/e2e.py`, `tests/fake_upstream.py` | Loopback end-to-end check with a deterministic fake upstream |

### Web search

Retrieval answers from the corpus you seeded; it cannot answer a question about a page that was published after you seeded it. For that, set `SEARCH_URL` to a search backend and the model gets a `search` tool it can call on its own:

```bash
SEARCH_URL=http://127.0.0.1:8088 python -m uvicorn app:app
```

Two backend kinds, chosen by `SEARCH_KIND`:

**`SEARCH_KIND=searxng`** — a self-hosted [SearXNG](https://docs.searxng.org/) instance. This is the shortest path from a checkout to real results: no adapter to write. SearXNG has JSON output off by default, so enable it in `settings.yml`, and pin the engine you want to trust:

```yaml
use_default_settings:
  engines:
    keep_only: [wikipedia]
general:
  contact_url: https://search.example.org/contact
search:
  formats: [html, json]
  default_lang: en-US
engines:
  - name: wikipedia
    display_type: [list]
server:
  bind_address: 127.0.0.1
  port: 8088
  limiter: false
```

Replace the example contact URL with a page where you can be reached.
SearXNG's Wikipedia engine requires the operator contact URL. Set your own
server secret in the instance's configuration.

Then:

```bash
SEARCH_URL=http://127.0.0.1:8088 SEARCH_KIND=searxng \
  python tests/search_smoke.py --upstream http://127.0.0.1:8080 --query "Who was Ada Lovelace?"
```

`tests/search_smoke.py` drives the ordinary chat endpoint once against *your* backend and exits non-zero unless a real page came back and was attributed to the caller, so it works as a deployment gate. It is not a model-quality test: the answer text is not judged, only the provenance. (The release was verified this way against a real SearXNG at `d96f0ec9b` using its Wikipedia engine: one question returned the seeded local passage and `https://en.wikipedia.org/wiki/Ada_Lovelace` together.)

**`SEARCH_KIND=generic`** (the default) — anything else, behind one POST. A small adapter in front of a commercial search API, or your own index:

```
POST <SEARCH_URL>  {"query": "...", "top": 3}
 -> {"results": [{"url": "...", "title": "...", "snippet": "..."}]}
```

When the model calls the tool, the turn's response carries two things the caller can act on. `sources` lists everything the answer was built on, each entry marked with `origin`: a passage you seeded is `"seeded"` (`document` is the name you gave it), and a page fetched on this turn is `"search"` (`document` is its URL, with `title` and `text` alongside). A turn can need both — your internal policy *and* release notes published after you seeded — and then both are present, marked, so you can tell which is which. `search` says whether the turn was `sourced` from a backend, or `degraded` because the backend failed; a degraded turn still answers, reporting the failure rather than erroring.

A streamed turn carries all of this exactly once, on the single chunk with `finish_reason: "stop"` — the event a client stops at. It is not attached to the mid-turn tool call, so a client that stops reading at the first `stop` still has every source.

Without `SEARCH_URL` the tool is not offered to the model at all, so an unconfigured deployment cannot spend a turn on a search that would only fail. `tests/e2e.py` drives this path against a local synthetic backend (`tests/fake_search.py`), in both the `generic` and `searxng` contracts, including the mixed seeded+web turn; no traffic leaves the machine.

## Configuration

All settings are environment variables. The complete, commented list lives in [`.env.example`](.env.example). The ones you are most likely to change:

| Variable | Purpose |
| --- | --- |
| `DB` | Async PostgreSQL DSN; omit it to use the in-memory backend |
| `MODEL` | JSON map of model names to upstream instances, cost, and roles |
| `EMBEDDING_DIM` | pgvector dimension (default `1024`) |
| `EMBEDDING`, `RERANK` | Retrieval candidate count and reranked result count |
| `DEFAULT_QUOTA` | Credit given to a first-seen user, same units as model cost (default `inf`, i.e. no budget) |
| `TIME_FAC` | Fraction of a user's scheduling cost surviving one second (default: a 3600 s half-life) |
| `SAFE_RE`, `SAFE_MODEL` | Regex safety pattern and optional safety-model endpoint |
| `LOG_BODY` | `markers` (default) logs request shape and response sizes, `full` also logs the bodies, and `off` suppresses per-turn body and summary lines |
| `TOOL` | Tools exposed to the model (default `python bash`) |
| `SEARCH_URL` | Endpoint of a search backend; unset means the `search` tool is not offered at all |
| `SEARCH_KIND` | `searxng` for a self-hosted SearXNG, `generic` for the one-POST contract (default `generic`) |
| `SEARCH_TOP` | Results returned to the model per search (default `3`) |
| `PROMPT`, `PROMPT_RAG` | System prompt and RAG prompt template |

Session history uses the configured storage backend. The default service log
records metadata such as upstream addresses, message counts and roles, while
keeping prompt and answer text in the session store. Enable `LOG_BODY=full`
only for local debugging where the conversation can be written to the log.

## Development

Run `python tests/client_release.py` to check response lifecycle, ordinary
retrieval and the default log on loopback with a synthetic model. It needs only
the project's installed requirements.

Run the smoke check — it imports the app and verifies the four named routes without starting a database or contacting a model server:

```bash
python tests/smoke_import.py
```

Run the end-to-end check — it starts a deterministic fake upstream and the real proxy on loopback, drives them with the official `openai` client, and asserts the user-visible behaviour described above:

```bash
pip install openai
python tests/e2e.py            # --verbose also prints the proxy log
```

It needs no database, no real model, and no credential, and nothing leaves `127.0.0.1`. It covers an ordinary turn, explicit users and sessions (including forking), retrieval provenance, web search (against the synthetic `tests/fake_search.py`), streaming, fair queueing under concurrency, and the quota boundary both sequentially and under load. It runs on the in-memory backend, so it says nothing about `db/pg.py`.

`tests/e2e_pg.py` covers the PostgreSQL backend: it creates a throwaway database on the server, starts the proxy against it, stops it, starts it again, and asserts that the same explicit session and the same retrieval sources come back; then it drops that database. Nothing it does can reach an existing database or table. It needs a real cluster — see [Persistent storage](#persistent-storage) for the one-command way to get a throwaway one. A pass is one piece of evidence, not a guarantee: the boundaries listed in [`docs/project-status.md`](docs/project-status.md) still apply.

`tests/e2e_mw.py` checks the promise that matters when more than one worker process serves one database: **a completed request is billed exactly once.** It runs the app under `gunicorn` with `UvicornWorker` against one PostgreSQL, opens an account with its first ordinary request, sends a handful of ordinary turns spread over the workers, and compares the sum of the costs those turns reported with the change in the stored balance that `GET /v1/usage` shows. The same account's first simultaneous requests are checked the same way. `MW_WORKERS=1` runs the identical check as a control. It needs a real cluster the same way `tests/e2e_pg.py` does, and creates and drops only its own `lmlayer_e2e_mw_*` database.

`tests/walkthrough.py` follows this page rather than testing a feature: it runs the quick start in its smallest shape (one chat server), then seeds retrieval data exactly as documented above and checks that the seeded document name comes back in `sources`, that `retrieval` reports candidates instead of degrading, and that `/v1/usage` moves by exactly the cost the calls reported. It needs no database, so it covers the default deployment.

`tests/quota_edge_cases.py` covers the two balance values ordinary traffic never reaches, on a real server: an unlimited account (`DEFAULT_QUOTA` unset) must keep working and stay unlimited, and `/v1/usage` must render it as `null`; a finite balance must debit exactly.

`tests/log_hygiene.py` needs no database: it checks that the PostgreSQL checks never print the DSN they were given. A DSN may carry a password, so a log line names only the host and port, and an invalid DSN is rejected without being echoed.

The codebase is plain Python with no build step. `docker-compose.yml` provides a local pgvector + service stack, and [`docs/project-status.md`](docs/project-status.md) records the current implementation status and known boundaries.

## How to contribute

Issues and pull requests are welcome. Keep changes focused, run the smoke check (and `python tests/e2e.py` if you touched a pipeline) before opening a PR, and update the docs when behavior or configuration changes. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the short version.

## Roadmap

**Implemented**

- [x] OpenAI-compatible chat, embedding, and rerank endpoints with pass-through, plus `GET /v1/usage`
- [x] Prompt, response, and streaming safety checks
- [x] Server-side session history and fork support
- [x] Auto RAG over pgvector or an in-memory NumPy store
- [x] Docker/host tool execution with a hard timeout
- [x] Per-user cost, quota enforcement, and decay
- [x] Priority-based fair scheduling and least-busy upstream selection
- [x] SSE streaming with incremental safety checks

**Planned**

- [x] Web search tool integration (`SEARCH_URL`; see *Web search*. A SearXNG instance needs no adapter; anything else needs one behind the `generic` contract. The backend itself is not bundled.)
- [ ] End-to-end tests for the safety pipeline (the safety paths have no end-to-end test yet; retrieval does, in `tests/e2e.py`)
- [x] PostgreSQL/pgvector backend in an end-to-end check (`tests/e2e_pg.py`, needs a real cluster; one version pair is covered)
- [ ] Sticky session routing — `_STICK` is declared and read, but nothing ever writes to it
- [ ] Safety checks on tool arguments and tool output
- [ ] Clarify the `python`/`bash` versus `docker/python`/`docker/bash` naming so the isolation mode is explicit
- [ ] Document a hardened deployment profile for tool isolation

The long-term aim is for `lmlayer` to be the invisible operational layer between an application and any model server: one endpoint that already knows about safety, memory, retrieval, tools, budgets, and fair access, while the model server stays replaceable.

## License

[AGPL-3.0](LICENSE).
