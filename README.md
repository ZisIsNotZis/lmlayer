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

It needs no database, no real model, and no credential, and nothing leaves `127.0.0.1`. It covers an ordinary turn, explicit users and sessions (including forking), retrieval provenance, streaming, fair queueing under concurrency, and the quota boundary both sequentially and under load. The PostgreSQL backend is not exercised by it. A pass is one piece of evidence, not a guarantee: the boundaries listed in [`docs/project-status.md`](docs/project-status.md) still apply.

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
- [ ] PostgreSQL/pgvector backend in the end-to-end check; it is currently only exercised by reading the code
- [ ] Sticky session routing — `_STICK` is declared and read, but nothing ever writes to it
- [ ] Safety checks on tool arguments and tool output
- [ ] Clarify the `python`/`bash` versus `docker/python`/`docker/bash` naming so the isolation mode is explicit
- [ ] Document a hardened deployment profile for tool isolation

The long-term aim is for `lmlayer` to be the invisible operational layer between an application and any model server: one endpoint that already knows about safety, memory, retrieval, tools, budgets, and fair access, while the model server stays replaceable.

## License

[AGPL-3.0](LICENSE).
