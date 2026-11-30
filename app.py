"""HTTP API endpoints for the service.

Provides FastAPI routes for chat, embeddings, reranking and a simple passthrough handler.
Each route converts incoming requests, calls business logic in `core` and returns JSON or streaming SSE.
"""

from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from typing import AsyncIterable
from re import compile, IGNORECASE
from random import choice
from math import isfinite, log
import core
from core import *
_TF = core._TIME_FAC  # `import *` skips leading-underscore names
app = FastAPI()

# OpenAI-shaped error envelope. Clients built on the OpenAI SDK surface
# `{"detail": "no quota"}` as an opaque message; `code` and `type` let a
# caller branch on the cause and show something useful to its own user.
_ERROR_CODES = {
    'no quota': ('insufficient_quota', 402),
    'unsafe': ('content_filter', 422),
    'unsupport': ('model_not_found', 404),
    'embedding storage failed': ('storage_unavailable', 502),
    'upstream response invalid': ('upstream_unavailable', 502),
}


def errorCode(detail, status: int) -> tuple[str, int]:
    """Map an `HTTPException` detail to `(code, status)`.

    Two refusals are about the request rather than about a model: a caller that
    sends `tools` this deployment cannot run, and a tool name this deployment
    already owns. Both answer `422` with their own code so an integrating
    application can tell them apart from `model_not_found`; before, every
    unlisted detail was `proxy_error` and a caller could only read the message.
    """
    detail = str(detail)
    if detail.startswith('unsupport: '):
        if 'application tools' in detail or 'cannot use every tool' in detail:
            return 'tools_unavailable', 422
        if 'already provided' in detail:
            return 'tool_name_conflict', 422
        if any(rule in detail for rule in (
            'must be a list', 'entries must be objects', 'must be a string, not', 'must not contain NUL',
        )):
            # An ordinary shape mistake, named so the client can fix it rather
            # than decode `proxy_error` from a bare `500`.
            return 'invalid_request', 422
        if 'name a session other than' in detail:
            return 'invalid_session_fork', 422
        if 'reads text only' in detail:
            # The OpenAI protocol lets a message carry image, audio or file
            # parts; this deployment's prompt path (regex safety, embedding,
            # context rewrite) reads text only. Naming it lets an integrating
            # client fall back or narrow its request instead of decoding
            # `proxy_error`.
            return 'content_parts_unsupported', 422
    return _ERROR_CODES.get(detail, ('proxy_error', status))


@app.exception_handler(StarletteHTTPException)
async def openai_error(req: Request, exc: StarletteHTTPException) -> JSONResponse:
    code, status = errorCode(exc.detail, exc.status_code)
    return JSONResponse(
        {'error': {'message': str(exc.detail), 'type': 'invalid_request_error', 'code': code}},
        status,
    )


@app.exception_handler(HTTPError)
async def upstream_error(req: Request, exc: HTTPError) -> JSONResponse:
    """Report an unreachable or failing upstream as an OpenAI-shaped error.

    Retrieval already degrades (`retrieval.degraded`); the chat call itself
    cannot, so its `httpx` error used to escape as a bare
    `500 text/plain "Internal Server Error"`. That is the most likely first
    mistake a new deployment makes — a wrong `MODEL` host — and it was the one
    response shape an OpenAI client cannot parse as an error. `502` says the
    layer is up and the upstream is not.
    """
    # The class name, not `str(exc)`: a client error can quote the internal
    # upstream URL (a model host an operator may consider private), and the
    # caller can do nothing with it either way. The class is enough to tell
    # "never connected" from "the server answered with an error".
    detail = type(exc).__name__
    return JSONResponse(
        {'error': {'message': f'upstream request failed: {detail}', 'type': 'api_error', 'code': 'upstream_unavailable'}},
        502,
    )


def clean(headers) -> dict[str, str]:
    """Normalize and sanitize headers for internal requests.

    Removes hop-by-hop and dynamic headers that should not be forwarded.
    Returns a plain dict of headers suitable for httpx and FastAPI responses.
    """
    headers = dict(headers)
    # Remove headers that may interfere with content handling or cause spurious differences
    headers.pop('content-length', None)
    headers.pop('content-encoding', None)
    return headers


# The caller's own headers that must not reach any other server. A caller
# authenticating against *this* layer puts its credential in `Authorization`,
# `Cookie`, `X-Api-Key` or a vendor header; before this, `clean()` forwarded
# every caller header verbatim to the chat, embedding and rerank upstreams and
# to the pass-through route. That leaks the application's own session token to
# whatever model server is configured, which for a hosted model is a third
# party. `x-user-id` is dropped for the same reason it is used: it is the
# caller's claim about identity, and an upstream does not need it.
_FORWARD_DROP = compile(
    r'^(authorization|proxy-authorization|cookie|cookie2|set-cookie|x-api-key|api-key|'
    r'x-user-id|x-auth-[^/]*|x-[^/]*-token|x-[^/]*-api-key|sec-.*|x-forwarded-.*|x-real-ip)$',
    IGNORECASE,
)
# Dropped from the *response* so a caller cannot learn this layer's deployment
# secrets (the host name of an internal model server, a gateway hint). The
# caller's own body/headers are still passed through untouched.
_REPLY_DROP = frozenset({'server', 'date', 'x-powered-by', 'via', 'connection', 'keep-alive', 'transfer-encoding', 'upgrade'})


def forward(headers) -> dict[str, str]:
    """Headers to send to an upstream: the request's, minus the caller's own
    authentication and identity.

    A layer that decides *who* the caller is (`x-user-id`) and what they may
    spend must not also hand that caller's credential to a downstream service
    it does not control. Nothing here is needed by an OpenAI-compatible
    upstream; a deployment that needs to authenticate *to* its upstreams
    configures that at the model server, which is where the credential
    belongs.
    """
    return {k: v for k, v in clean(headers).items() if not _FORWARD_DROP.match(k)}


def reply(headers) -> dict[str, str]:
    """Headers from an upstream that a caller may see."""
    return {k: v for k, v in clean(headers).items() if k.lower() not in _REPLY_DROP}


async def sse(rsp: AsyncIterable) -> AsyncIterable[str]:
    """Turn an async iterable of JSON-able objects into SSE (text) frames.

    Yields server-sent events (SSE) encoded as text frames.
    """
    failed = False
    try:
        async for i in rsp:
            # A frame with `finish_reason: error` is this layer reporting that
            # the turn could not be answered (see `core.failureChunk`). The
            # sentinel below means "this stream is complete", which is exactly
            # what a client must not conclude from a failure, so it is withheld.
            failed = any((j.get('finish_reason') == 'error') for j in i.get('choices') or [])
            yield 'data: '+dumps(i, separators=(',', ':'), ensure_ascii=False)+'\n\n'
    finally:
        # A client that disconnects mid-stream leaves the producer suspended.
        # Closing it here runs its `finally` (upstream slot, model lock, and
        # the budget gate) instead of waiting for garbage collection.
        #
        # The timing is worth knowing because it is visible from outside: this
        # close hands the consumer's `GeneratorExit` to the producer, and the
        # producer's last `finally` runs when the event loop next resumes it,
        # not before `aclose()` returns. So for a moment after a disconnect the
        # upstream body is still open. Measured on the fixture's own clock, that
        # window is under a millisecond in both phases — a client that read some
        # deltas and one that left at the headers — and the next caller's first
        # byte still arrives immediately on a one-slot model. `tests/e2e.py` S13
        # asserts both; `rc-verify/disconnect4.py` prints the raw numbers. An
        # earlier probe read this window as a leak because it sampled through
        # HTTP, whose own latency was larger than the window.
        await rsp.aclose()
    if failed:
        # No `[DONE]`: the last frame already said the turn failed, and a
        # sentinel after it would be read by a strict client as success.
        return
    # The OpenAI protocol terminates a stream with `data: [DONE]`. The upstream
    # sends it; the proxy used to swallow it, so strict clients and gateways
    # that wait for the sentinel saw a truncated stream. EOF alone is not a
    # terminator for them, even though the Python SDK tolerates it.
    yield 'data: [DONE]\n\n'

@app.on_event('startup')
async def startup():
    """Application startup hook.

    Initializes the storage backend (database or local store).
    """
    await init()


@app.post('/v1/chat/completions')
async def doChat(httpReq: Request) -> Response:
    """HTTP endpoint to handle chat completion requests.

    Accepts a `ChatRequest` body, delegates to `core.chat`, and returns either
    a streaming SSE response (if `stream` is enabled) or a single JSON response.
    The `x-user-id` header is used to identify the user.
    """
    req: ChatRequest = await httpReq.json()
    response = chat(httpReq.headers.get('x-user-id', ''), forward(httpReq.headers), req)
    headers = reply(await anext(response))
    if req.get('stream'):
        return StreamingResponse(sse(response), 200, headers)
    try:
        body = await anext(response)
    finally:
        # Drive the producer to a close rather than abandoning it after two
        # items: suspension inside a `finally`-guarded gate would otherwise
        # leak until the garbage collector ran.
        await response.aclose()
    return JSONResponse(body, 200, headers)


@app.post('/v1/embeddings')
async def doEmbedding(httpReq: Request) -> JSONResponse:
    """HTTP endpoint to create embeddings for input text.

    Delegates to `core.embedding` and returns the embedding response as JSON.
    """
    headers, rsp = await embedding(httpReq.headers.get('x-user-id', ''), forward(httpReq.headers), await httpReq.json())
    return JSONResponse(rsp, 200, reply(headers))


@app.post('/v1/rerank')
async def doRerank(httpReq: Request) -> JSONResponse:
    """HTTP endpoint to rerank a list of documents for a query.

    Delegates to `core.rerank` and returns the ranked results as JSON.
    """
    headers, rsp = await rerank(httpReq.headers.get('x-user-id', ''), forward(httpReq.headers), await httpReq.json())
    return JSONResponse(rsp, 200, reply(headers))


@app.get('/v1/usage')
async def usage(httpReq: Request) -> JSONResponse:
    """Billing/quota readout for the calling user (`x-user-id`).

    `cost` is the current decayed scheduler priority; `remaining` is the
    user's quota balance (zero or below means refused). It does not spend
    quota or create the user, and an unknown caller is reported with the
    balance their first request would be admitted with.
    """
    userId = httpReq.headers.get('x-user-id', '')
    quota = await peekQuota(userId)
    return JSONResponse({
        'user': userId,
        # `null` means unlimited. JSON has no Infinity literal, so the default
        # unlimited balance must not be serialized as one.
        'quota': quota if isfinite(quota) else None,
        'cost': costOf(userId),
        'time_fac': _TF,
        'half_life_s': (log(0.5)/log(_TF)) if 0 < _TF < 1 else None,
    })


# Query-string names that are a caller's credential. OpenAI clients send
# `?api_key=...` to their own gateway and Azure clients send
# `?api-version=` (harmless) next to `?api-key=`. The header filter above
# already drops these names as headers; without the same rule here the
# application's key travelled to the model server in the URL, where it also
# landed in the *upstream's* access log rather than only in transit. The rule
# is by name, not by value, so a deployment that needs a query parameter for
# routing keeps it under its own name.
_QUERY_DROP = compile(
    r'^(api[-_]?key|apikey|access[-_]?token|id[-_]?token|refresh[-_]?token|bearer|token|key|secret|'
    r'password|passwd|auth|authorization|credential|credentials|x[-_]?api[-_]?key|x[-_]?user[-_]?id|'
    r'code|signature|sig|session|sessionid|jwt)$',
    IGNORECASE,
)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def forward_unregistered_requests(req: Request, path: str) -> StreamingResponse:
    """Pass-through for any unregistered route to a downstream model instance.

    Forwards the request method, path and body to a chosen model instance and streams back the response,
    with the caller's credentials removed from both the headers and the query string.
    """
    params = [(k, v) for k, v in req.query_params.multi_items() if not _QUERY_DROP.match(k)]
    rsp = await CLIENT.request(req.method, choice(list(choice(list(MODEL.values()))['instances']))+'/'+path, params=params, headers=forward(req.headers), content=await req.body())
    return StreamingResponse(rsp.aiter_bytes(), rsp.status_code, reply(rsp.headers))
