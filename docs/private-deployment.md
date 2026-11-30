# Deploy one private application

Use this path when your application has signed-in users and needs to keep conversations and balances across restarts. It uses one lmlayer worker, PostgreSQL with pgvector, one OpenAI-compatible model, and optionally one application callback. Built-in code execution, web search and retrieval are off in the starter profile.

**Only the authenticated application or gateway should be reachable by clients.** lmlayer trusts `x-user-id`; it does not authenticate users or authorize application records. The model and callback should be reachable from lmlayer, not directly from clients. The host path below has been replayed with real PostgreSQL and the OpenAI Python SDK. The Compose variant has not been container-tested.

## 1. Prepare the host deployment (POSIX)

From the checkout, with Python 3.12 and PostgreSQL 18 plus pgvector already installed:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
(umask 077; cp -n .env.private.example .env.private)
chmod 600 .env.private
```

An operator creates a dedicated database. For example, from an administrator's `psql` connected to the local PostgreSQL instance (run once on a fresh installation):

```sql
CREATE ROLE lmlayer LOGIN;
\password lmlayer
CREATE DATABASE lmlayer OWNER lmlayer;
\connect lmlayer
CREATE EXTENSION vector;
```

Use a generated password. The service role is the database owner, not a cluster superuser. It needs to create its tables and indexes; the operator installs `vector` first. Do not use the test cluster as production storage. Keep PostgreSQL on loopback or restrict access to trusted service hosts. If the database password includes reserved URL characters, percent-encode those characters in the DSN.

Edit `.env.private`:

```dotenv
DB='postgresql+asyncpg://lmlayer:YOUR_PASSWORD@127.0.0.1:5432/lmlayer'
MODEL='{"orders":{"cost":1,"instances":{"http://127.0.0.1:8080":1}}}'
DEFAULT_QUOTA=100
EMBEDDING=0
TOOL=
SEARCH_URL=
```

Replace the model URL with your OpenAI-compatible service's **base URL** (no `/v1/chat/completions` suffix) and use `orders` as the model name in this example. Use a private model service (or a trusted model proxy that adds its own upstream credential). Client login credentials are not forwarded, and `APP_TOOL_TOKEN` goes only to the application callback, not the model. Keep `MODEL` free of embedding/reranker entries for the text-only setup; `EMBEDDING=0` sets the default rather than disabling configured retrieval for every request. At the default weights `cost` is per reported token, so choose your units and starting quota together; changing `DEFAULT_QUOTA` is not a quota reset for existing users. An unedited template refuses to start rather than falling back to in-memory storage. When using `--env-file`, values in the file win over the same environment variables.

If using application tools, set `APP_TOOL_URL` to your application's fixed callback endpoint (including its path) and `APP_TOOL_TOKEN` to a separate secret shared with the callback. Leave both blank for chat without callbacks. The callback receives `Authorization: Bearer …`, `x-lmlayer-user`, and JSON `{"name": "…", "arguments": "…"}`. Verify the token, validate the operation and arguments, and authorize each record using that user, not a user ID in `arguments`. See the [callback contract](first-application.md).

## 2. Start lmlayer and connect the authenticated gateway

Run this under a dedicated service account; on the host, run the gateway under that same account so it can access the private socket. Use a dedicated directory on a local POSIX filesystem that supports Unix sockets and modes (e.g. not `/mnt/c` under WSL).

```sh
runtime_dir="$HOME/.local/run/lmlayer-private"
install -d -m 700 "$runtime_dir"
python -m private_deploy --env-file .env.private --socket-dir "$runtime_dir"
```

Wait for `Application startup complete`. The service listens only at `$runtime_dir/lmlayer.sock` (mode `0600`); it does not bind a TCP port. For a supervised service, run the same command from the checkout, keep the socket path stable across restarts, and have the service manager create the mode-`0700` runtime directory if it is ephemeral. Do not share the dedicated directory with another service.

In your app or gateway:

1. Authenticate the caller and resolve a stable account ID from the verified login. Reject unsigned-in requests. Only forward `POST /v1/chat/completions` and `GET /v1/usage`; leave document ingestion, other API routes and upstream pass-through off the client-facing listener.
2. Set a fresh `x-user-id` header from the verified account; do not forward a client-supplied identity, cookie or login token. Send the request to the socket (for example, `httpx.AsyncHTTPTransport(uds=socket_path)` with `base_url="http://lmlayer"`).
3. Relay response status, content type and stream chunks as they arrive. Disable buffering for SSE throughout the gateway/ingress chain. Use TLS where clients connect over a network. The [loopback gateway fixture](../tests/application_gateway.py) shows the forwarding and SSE relay; its synthetic tokens are **not** a production login implementation.

An already signed-in client uses the gateway's URL, not the socket or model URL. For example, with `pip install openai`:

```python
import os
from openai import OpenAI

client = OpenAI(base_url=os.environ["APP_GATEWAY_BASE_URL"],  # e.g. https://app.example/v1
                api_key=os.environ["APP_SESSION_TOKEN"])      # issued by your gateway
with client.chat.completions.create(
    model="orders", messages=[{"role": "user", "content": "Hello"}],
    extra_body={"session": "first-conversation"}, stream=True,
) as events:
    for event in events:
        for choice in event.choices:
            print(choice.delta.content or "", end="", flush=True)
```

Read `/v1/usage` with the same login. To inspect saved history without spending more quota, send `messages=[]` with that same `session`, no tools, and no streaming. To restart, let any active turns finish, stop lmlayer, and run the same command with the same DSN, database and socket directory. The gateway and SDK keep their addresses, and a completed session and remaining quota should read back unchanged. A new empty history on restart usually means the gateway supplied a different account/session, or the service was pointed at a different database. If startup fails, check the DB address/role and extension first; `502 upstream_unavailable` on a turn points instead to the configured model or its response protocol.

## 3. Compose variant (not container-tested)

Use a current Docker Engine and Compose v2. Start from the same template. Set `PRIVATE_DB_PASSWORD` to a new hex password (`openssl rand -hex 24`); Compose uses it to construct `DB` and initialize the bundled database. Shell variables of the same name can override the `--env-file` values in Compose, so use a clean operator shell. In Compose, do **not** configure `DB` manually; `MODEL` and `APP_TOOL_URL` use network-reachable names (e.g. `http://model:8080` and `http://gateway:8081/lookup`), not container-local `127.0.0.1`. Compose forces the starter profile's execution, search and retrieval settings off.

Add your gateway, model and callback services to the `application` network in your Compose project (or attach equivalent trusted services to that network). Only the gateway publishes an application endpoint. On that network the upstream URL for the gateway is `http://lmlayer:8000`. Do not attach untrusted services: anyone who can directly reach lmlayer can supply `x-user-id`. PostgreSQL is on a separate `database` network shared only with lmlayer. The supplied file intentionally publishes **neither** lmlayer nor PostgreSQL to the host; it is the backend, not a gateway. The bundled PostgreSQL cluster uses a bootstrap superuser confined to this dedicated cluster; use the host procedure or a separately managed database when you need a distinct runtime role.

```sh
docker compose --env-file .env.private config --quiet
docker compose --env-file .env.private up --build -d
docker compose --env-file .env.private logs lmlayer
```

Do not print interpolated Compose config into a shared terminal/log; it contains credentials. Verify no published ports with `docker compose --env-file .env.private ps` and send the smoke request through your gateway, not `localhost:8000`. To test Compose persistence on a test stack, complete a chat, record history and usage, `docker compose --env-file .env.private down`, then `up -d` without changing the project name; check the same account and session from the gateway. Do **not** use `down -v` to restart. The `private-pg18` volume is mounted at PostgreSQL 18's parent data directory. This is a new volume name, not an automatic migration from the old `pgdata` example; back up/export any old data and restore it explicitly. Editing `PRIVATE_DB_PASSWORD` does not rotate the initialized role's password.

Container build, DB health gating and named-volume readback, network isolation, and SSE through actual container ingress still need an Engine run. The host replay does not prove those properties.

## Reproduce the host acceptance offline

With the repository requirements and `openai` already installed and an unprivileged user, point at local PostgreSQL binaries with pgvector available to that installation. The test provisions and stops its own temporary server, never reuses an existing database, loads a copy of `.env.private.example` through the documented entry point, and connects two synthetic logged-in SDK clients to a loopback gateway. It does not download packages or contact actual services.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u tests/private_deployment.py \
  --pg-bin /usr/lib/postgresql/18/bin
```

If the checkout filesystem cannot enforce `0700` or create Unix sockets, add `--runtime-dir /tmp` (a mode-`0700` temporary subdirectory is used only for `PGDATA` and the socket, then removed; config and logs stay in ignored `.tmp/` and are removed too). See the [measured results](evidence/private-deployment.md).
