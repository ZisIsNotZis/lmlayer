"""HTTP API endpoints for the service.

Provides FastAPI routes for chat, embeddings, reranking and a simple passthrough handler.
Each route converts incoming requests, calls business logic in `core` and returns JSON or streaming SSE.
"""

from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from typing import AsyncIterable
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


@app.exception_handler(StarletteHTTPException)
async def openai_error(req: Request, exc: StarletteHTTPException) -> JSONResponse:
    code, status = _ERROR_CODES.get(str(exc.detail), ('proxy_error', exc.status_code))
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
    response = chat(httpReq.headers.get('x-user-id', ''), clean(httpReq.headers), req)
    headers = clean(await anext(response))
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
    headers, rsp = await embedding(httpReq.headers.get('x-user-id', ''), clean(httpReq.headers), await httpReq.json())
    return JSONResponse(rsp, 200, clean(headers))


@app.post('/v1/rerank')
async def doRerank(httpReq: Request) -> JSONResponse:
    """HTTP endpoint to rerank a list of documents for a query.

    Delegates to `core.rerank` and returns the ranked results as JSON.
    """
    headers, rsp = await rerank(httpReq.headers.get('x-user-id', ''), clean(httpReq.headers), await httpReq.json())
    return JSONResponse(rsp, 200, clean(headers))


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


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def forward_unregistered_requests(req: Request, path: str) -> StreamingResponse:
    """Pass-through for any unregistered route to a downstream model instance.

    Forwards the request method, path and body to a chosen model instance and streams back the response.
    """
    rsp = await CLIENT.request(req.method, choice(list(choice(list(MODEL.values()))['instances']))+'/'+path, params=req.query_params, headers=clean(req.headers), content=await req.body())
    return StreamingResponse(rsp.aiter_bytes(), rsp.status_code, clean(rsp.headers))
