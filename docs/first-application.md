# Connect one application

Start lmlayer on a private listener using the [quick start](../README.md#quick-start). Configure your gateway or application to authenticate the caller and set `x-user-id` to its verified identity before forwarding the request. The gateway owns public access and authorization. Use an application-specific service and keep shared document ingestion on the operator side.

| Feature | How the application uses it |
| --- | --- |
| Text chat | Use `/v1/chat/completions` with a configured model. Text messages may contain a string or a list of text parts. |
| Session | Set `session` per conversation. Numeric IDs are normalized to text. To copy history into a new conversation, set `sessionFork` to a distinct ID. |
| Retrieval | Configure an embedding model and optionally a reranker. An operator can seed shared documents. Responses include `sources` and `retrieval`. |
| Quota | Set a starting quota and model costs. Read the same user's remaining balance at `GET /v1/usage`. |
| Application callbacks | Keep `TOOL=` and `SEARCH_URL=` for this deployment. Set a fixed `APP_TOOL_URL` and supply `APP_TOOL_TOKEN` from your service configuration. Send function definitions in the standard `tools` field. |

The application callback receives one POST per function call with `name` and `arguments`. Authorize the request using the bearer token and the user in `x-lmlayer-user` (or your configured `APP_TOOL_USER_HEADER`). Validate the name and arguments against your application's function definitions and return JSON. The same callback contract is used for JSON and streaming chat.

## Local verification

Install the repository requirements and the OpenAI Python SDK in an isolated environment. These checks use local synthetic upstreams and generated fixtures.

```sh
python tests/client_release.py
python tests/application_callback.py
DB= python tests/session_fork.py
```

The callback replay checks verified identity and one ordinary order lookup in both reply modes, then reconciles 28 fixture tokens. The client regression checks disconnect recovery, retrieval provenance, balance changes and metadata-only default logs. The session replay checks source and copied histories, two account balances and readback. For a restart check, point `DB` at a disposable loopback PostgreSQL with pgvector, run `python tests/session_fork.py`, restart that test database, then use `python tests/session_fork.py read` with the same database. The replay expects its own clean test database.

These results cover one private application and the verified local storage paths. [Current project status](project-status.md) records the remaining deployment verification.
