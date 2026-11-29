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

Requirements: Python 3.11+ and at least one OpenAI-compatible upstream. PostgreSQL with pgvector is optional; when `DB` is not set, `lmlayer` uses an in-memory NumPy backend. Docker is only needed for the default `python`/`bash` tools.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

The built-in default expects a chat server on `:8080`, an embeddings server on `:8081` and a reranker on `:8082`. Point them anywhere with `MODEL`:

```bash
MODEL='{"qwen":{"cost":0,"instances":{"http://localhost:8080":1}},"qwenEmb":{"cost":0,"instances":{"http://localhost:8081":1},"embedding":true},"qwenRank":{"cost":0,"instances":{"http://localhost:8082":1},"rerank":true}}' \
uvicorn app:app --host 0.0.0.0 --port 8000
```

**Have only a chat server?** List only that model. This is the smallest configuration that answers a request:

```bash
MODEL='{"qwen":{"cost":0,"instances":{"http://localhost:8080":1}}}' \
uvicorn app:app --host 0.0.0.0 --port 8000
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

```bash
cp .env.example .env
# Edit .env: DB and MODEL hosts must be reachable from inside the container.
docker compose up --build
```

`.env.example` is written for a host-run process (`127.0.0.1`). When using Compose, set the database host to `db` and upstream hosts to addresses the container can reach.

## What it can do now

- **OpenAI-compatible endpoints** — `/v1/chat/completions`, `/v1/embeddings`, and `/v1/rerank`, plus transparent pass-through for every other path.
- **Safety checks** — regex and optional model-based checks on prompts, responses, and every streamed chunk. Tool arguments and tool output are not checked yet.
- **Server-side sessions** — conversation history keyed by user and session, with history forking and cache/prompt/generation metrics.
- **Automatic RAG** — embed the query, retrieve candidates from pgvector or the local NumPy store, rerank them, and inject context into the prompt.
- **Tool loop** — Python and Bash tools run as subprocesses with a hard 60-second timeout. The default `python`/`bash` execute inside `docker run --rm ipython/ipython`; the confusingly named `docker/python`/`docker/bash` run directly in the service's own environment, with no isolation.
- **Quota and cost accounting** — per-user, exponentially decaying scheduling cost plus a quota check *before* any spend, so a spent-out user costs nothing: no embedding, no rerank, no upstream call, and a `402 insufficient_quota`. A user with a finite budget has one turn in flight at a time, so the boundary is the same whether the caller sends turns one at a time or twenty at once. `DEFAULT_QUOTA` is unset by default, meaning no budget and no gate; set a number to meter a user. Cost is known only after a response is metered, so a turn already in flight can cross the line by its own cost — it is a spend brake, not a hard cap. See the boundaries in [`docs/project-status.md`](docs/project-status.md).
- **Fair scheduling** — a priority lock per model (priority = decayed user cost) and least-busy instance selection per request.

> **What a completed request costs, with more than one worker.** A completed request is billed exactly once. The debit is a single `UPDATE ... SET quota = quota - :cost` in PostgreSQL (`debitQuota`, `db/pg.py`), so several worker processes cannot overwrite each other's debit; `tests/e2e_mw.py` checks that the balance moves by exactly the sum the answered turns reported. Two things are still per worker and you should know them before you scale out. **Queue capacity** is per process: a model configured with one instance slot serves one call per worker, so configure `instances` per deployment, not per process. **A budgeted user's one-turn-in-flight gate** is also per process, so a finite budget can be exceeded by more than one in-flight turn (one per worker) until the gate moves into shared storage. The +1 turn is unavoidable at any worker count, because cost is known only after the reply — quota is a spend brake, not a hard cap. An unconfigured deployment (`DEFAULT_QUOTA` unset) has neither a gate nor a budget, so neither applies.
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
| `TOOL` | Tools exposed to the model (default `python bash`) |
| `PROMPT`, `PROMPT_RAG` | System prompt and RAG prompt template |

## Development

Run the smoke check — it imports the app and verifies the four named routes without starting a database or contacting a model server:

```bash
python tests/smoke_import.py
```

Run the end-to-end check — it starts a deterministic fake upstream and the real proxy on loopback, drives them with the official `openai` client, and asserts the user-visible behaviour described above:

```bash
pip install openai
python tests/e2e.py            # --verbose also prints the proxy log
```

It needs no database, no real model, and no credential, and nothing leaves `127.0.0.1`. It covers an ordinary turn, explicit users and sessions (including forking), retrieval provenance, streaming, fair queueing under concurrency, and the quota boundary both sequentially and under load. It runs on the in-memory backend, so it says nothing about `db/pg.py`.

`tests/e2e_pg.py` covers the PostgreSQL backend: it creates a throwaway database on the server, starts the proxy against it, stops it, starts it again, and asserts that the same explicit session and the same retrieval sources come back; then it drops that database. Nothing it does can reach an existing database or table. It needs a real cluster — see [Persistent storage](#persistent-storage) for the one-command way to get a throwaway one. A pass is one piece of evidence, not a guarantee: the boundaries listed in [`docs/project-status.md`](docs/project-status.md) still apply.

`tests/e2e_mw.py` checks the promise that matters when more than one worker process serves one database: **a completed request is billed exactly once.** It runs the app under `gunicorn` with `UvicornWorker` against one PostgreSQL, opens an account with its first ordinary request, sends a handful of ordinary turns spread over the workers, and compares the sum of the costs those turns reported with the change in the stored balance that `GET /v1/usage` shows. The same account's first simultaneous requests are checked the same way. `MW_WORKERS=1` runs the identical check as a control. It needs a real cluster the same way `tests/e2e_pg.py` does, and creates and drops only its own `lmlayer_e2e_mw_*` database.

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

- [ ] Web search tool integration
- [ ] End-to-end tests for the safety pipeline (the safety paths have no end-to-end test yet; retrieval does, in `tests/e2e.py`)
- [x] PostgreSQL/pgvector backend in an end-to-end check (`tests/e2e_pg.py`, needs a real cluster; one version pair is covered)
- [ ] Sticky session routing — `_STICK` is declared and read, but nothing ever writes to it
- [ ] Safety checks on tool arguments and tool output
- [ ] Clarify the `python`/`bash` versus `docker/python`/`docker/bash` naming so the isolation mode is explicit
- [ ] Document a hardened deployment profile for tool isolation

The long-term aim is for `lmlayer` to be the invisible operational layer between an application and any model server: one endpoint that already knows about safety, memory, retrieval, tools, budgets, and fair access, while the model server stays replaceable.

## License

[AGPL-3.0](LICENSE).
