"""Core logic for request processing, model routing and cost accounting.

Defines typed DTOs for requests/responses and the async handlers that call
backend model instances. Also provides a simple cost-decay accounting helper.
"""

from time import time
from math import isfinite
from typing import AsyncIterator
from asyncio import Lock, Semaphore, Task, gather
from typing import Awaitable
from httpx import AsyncClient, AsyncHTTPTransport, Headers, HTTPError
from httpx_sse import aconnect_sse
from re import compile
from typing import TypedDict, NotRequired, Annotated
from json import loads, dumps, JSONDecodeError
from traceback import format_exc
from os import getenv
from tool import *
from util import *
from db import *
from fastapi import HTTPException


class Model(TypedDict):
    instances: dict[str, int]
    cost: NotRequired[float]
    prompt: NotRequired[str]
    chat: NotRequired[Annotated[bool, True]]
    embedding: NotRequired[bool]
    rerank: NotRequired[bool]


class Message(TypedDict):
    role: str
    content: NotRequired[str | None]
    reasoning_content: NotRequired[str]
    tool_calls: NotRequired[list[Tool]]
    name: NotRequired[str]
    # Required on a `tool` message that answers a call: a strict upstream
    # rejects the continuation without it.
    tool_call_id: NotRequired[str]


class ChatRequest(TypedDict):
    model: NotRequired[str]
    messages: list[Message]
    session: NotRequired[str | int | float | bool | None]
    stream: NotRequired[bool]
    tools: NotRequired[list[Tool]]
    sessionFork: NotRequired[str | int | float | bool | None]
    embeddingModel: NotRequired[str]
    embedding: NotRequired[int]
    rerankModel: NotRequired[str]
    rerank: NotRequired[int]


class Choice(TypedDict):
    delta: Message
    message: Message


class Timings(TypedDict):
    cache_n: NotRequired[int]
    prompt_n: NotRequired[int]
    predicted_n: NotRequired[int]
    prompt_ms: NotRequired[float]
    predicted_ms: NotRequired[float]


class Usage(TypedDict):
    completion_tokens: NotRequired[int]
    prompt_tokens: NotRequired[int]
    total_tokens: NotRequired[int]


class ChatResponse(TypedDict):
    model: NotRequired[str]
    choices: list[Choice]
    usage: NotRequired[Usage]
    timings: NotRequired[Timings]
    messages: NotRequired[list[Message]]
    cost: NotRequired[float]


class EmbeddingRequest(TypedDict):
    model: NotRequired[str]
    input: str | list[str]
    document: NotRequired[str]
    chunk: NotRequired[int]


class EmbeddingData(TypedDict):
    embedding: list[float]


class EmbeddingResponse(TypedDict):
    model: str
    data: list[EmbeddingData]
    usage: NotRequired[Usage]
    cost: float


class RerankRequest(TypedDict):
    model: NotRequired[str]
    query: str
    documents: list[str]
    top_n: int


class RerankResult(TypedDict):
    index: int


class RerankResponse(TypedDict):
    model: str
    results: list[RerankResult]
    usage: NotRequired[Usage]
    cost: float


def sessionId(value: object, field: str = 'session') -> str:
    """Normalize a request's session id to the one form both stores key on.

    The in-memory backend keys a dict, so it accepted any hashable value the
    JSON body could carry; PostgreSQL compares against a `varchar` column. The
    same ordinary request therefore had two behaviours: `"session": 7`
    answered `200` in memory and a bare `500 text/plain` on PostgreSQL.
    Normalize both read and write keys before they reach either backend.

    `bool` is deliberately folded to text rather than to `1`/`0`: `true` is not
    an id any client means, and calling it `1` would quietly merge it with the
    session named `1`.
    """
    if value is None:
        return ''
    if isinstance(value, str):
        if '\x00' in value:
            raise HTTPException(422, f'unsupport: `{field}` must not contain NUL')
        return value
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        # `7.0` and `7` are the same id, and JSON has one number type. `repr`
        # keeps the value exact for ids that are not integers.
        return str(int(value)) if value.is_integer() else repr(value)
    raise HTTPException(422, f"unsupport: `{field}` must be a string, not " + type(value).__name__)


def forkCopy(messages: list[DbMessage], session: str) -> list[DbMessage]:
    """Copy a session's stored exchange into `session` as new rows.

    A fork has to *add* copies. The version this replaces relabelled the rows
    `getMessages` had just returned (`i.session = sessionFork`) and handed them
    to `addMessages`, which on PostgreSQL is one `add_all()`: SQLAlchemy saw
    loaded instances with existing primary keys and treated the write as an
    `UPDATE`, so the source conversation was moved into the fork instead of
    copied from it. Measured on a real PostgreSQL 18.6: a two-turn source read
    back as 0 turns after its fork, while the in-memory backend kept it - the
    opposite of what `README` promises (`sessionFork` copies the history and
    leaves the source untouched). A fresh instance with an unset `id` is an
    `INSERT`, and the source rows are never touched.

    Only the data columns are copied. Copying the primary key too is what made
    the old write an `UPDATE`; `create_at` is regenerated from the default.
    """
    return [DbMessage(
        user=i.user,
        session=session,
        role=i.role,
        userMsg=i.userMsg,
        reasoning_content=i.reasoning_content,
        content=i.content,
        cache_n=i.cache_n,
        prompt_n=i.prompt_n,
        predicted_n=i.predicted_n,
        cost=i.cost,
        prompt_ms=i.prompt_ms,
        predicted_ms=i.predicted_ms,
        tool=i.tool,
        arguments=i.arguments,
    ) for i in messages]


def addCost(user: str, cost: float = 0.) -> float:
    """Update and return decayed cost for a given user.

    Costs decay exponentially with wall-clock time. `TIME_FAC` is the fraction
    of cost that survives one second (default half-life: 3600 s). The stored
    value holds the timestamp it was last updated, so decay is applied for the
    time that actually elapsed and the new total is stamped with `now`.
    """
    now = time()
    v, t = _COST.get(user, (0., now))
    v = v*_TIME_FAC**(now-t)+cost
    _COST[user] = v, now
    return v


def costOf(user: str) -> float:
    """Current decayed cost for `user` without spending or updating anything."""
    v, t = _COST.get(user, (0., time()))
    return v*_TIME_FAC**(time()-t)


_DEFAULT_QUOTA = float(getenv('DEFAULT_QUOTA', 'inf'))
_BG: set[Task] = set()


_USER_LOCK: dict[str, Lock] = {}
_BUDGET_GATE: dict[str, Semaphore] = {}


def userLock(userId: str) -> Lock:
    """Per-user lock guarding the read-modify-write of a quota balance.

    A request holds a `User` copy while it waits for the upstream, so without
    serialization two concurrent turns both start from the same balance and the
    later write erases the earlier debit. With 20 concurrent turns on a 90 -
    credit budget, all 20 were admitted and the final balance was -214 for a
    tracked cost of 320: debits were lost. The lock is only held around the
    accounting read/write, never across an upstream call. Created lazily and
    without awaiting, which is atomic on the event loop.
    """
    return _USER_LOCK.setdefault(userId, Lock())


async def ensureUser(userId: str) -> User:
    """Return the stored user, creating it with `DEFAULT_QUOTA` on first sight.

    A first-seen user has no record at all. Without this, `getUser` returns a
    zero-quota default *without* an id, so the very first request is admitted
    and every later one is refused, and `GET /v1/usage` cannot tell a new user
    from an unknown one. `DEFAULT_QUOTA` is prepaid credit in the same units as
    model cost; it defaults to `inf` so an unconfigured deployment does not
    refuse everyone.
    """
    async with userLock(userId):
        user = await getUser(userId)
        if not user.id:
            # The lock only spans this event loop. Two processes can reach
            # here for the same new user at once, so creation happens in the
            # backend with an insert that tolerates losing the race; then read
            # back whichever row won.
            await createUserIfAbsent(userId, _DEFAULT_QUOTA)
            user = await getUser(userId)
        return user


async def charge(userId: str, cost: float) -> float:
    """Debit `cost` from the stored balance; return the balance after it.

    The debit is a single conditional update in the storage backend
    (`debitQuota`), not a read-modify-write here. That is what makes one
    completed turn cost exactly one debit no matter how many worker processes
    are serving the same user: a read under a lock and a later write is only
    atomic within one event loop, and with two workers the later write used to
    erase the earlier debit (measured: 0 to +88 units of reported cost never
    reaching the balance).

    The per-user lock is still taken, because it also serializes admission
    against a debit inside one process, and because the in-memory backend's
    debit reads and writes the same `User` object it hands to `/v1/usage`.
    """
    async with userLock(userId):
        return await debitQuota(userId, cost, _DEFAULT_QUOTA)


async def peekQuota(userId: str) -> float:
    """Quota `userId` would be admitted with, without creating or writing.

    A caller who has never made a request has no stored record, and both
    backends report one as zero quota. Reporting that directly would tell a
    brand-new user they are blocked while their first request is in fact
    admitted with `DEFAULT_QUOTA`. So an unknown user is reported with the
    same balance `ensureUser` would give them.
    """
    user = await getUser(userId)
    return user.quota if user.id else _DEFAULT_QUOTA


def hasQuota(user: User) -> bool:
    """True while the user has credit left.

    Cost is only known after a response is metered, so admission is against the
    balance left by *completed* requests. Requests already in flight for the
    same user are not reserved, so a finite budget can be pushed below zero by
    up to the cost of the turns that were concurrent with it. Each such turn is
    then debited once (see `charge`); nothing is lost. The default
    `DEFAULT_QUOTA` is `inf`: an operator who has not configured budgets must
    not find the proxy refusing everyone out of the box.
    """
    return user.quota > 0


def spawn(coro: Awaitable) -> Task:
    """Schedule a background write, keeping a strong reference until it finishes.

    `Task(...)` on its own is only weakly held by the event loop, so an
    unreferenced task (a quota or session write) may be garbage-collected
    before it ever runs. The set below pins it until completion.
    """
    task = Task(coro)
    _BG.add(task)
    task.add_done_callback(_BG.discard)
    return task

MODEL: dict[str, Model] = loads(getenv('MODEL', '{"qwen":{"cost":0,"instances":{"http://localhost:8080":1}},"qwenEmb":{"cost":0,"instances":{"http://localhost:8081":1},"embedding":true},"qwenRank":{"cost":0,"instances":{"http://localhost:8082":1},"rerank":true}}'))
# The model map is configuration, not caller data: host names and costs are what an
# operator needs to check a deployment, and it is printed once, at import.
print('MODEL:', {name: sorted(cfg['instances']) for name, cfg in MODEL.items()})
_LOCK = {i: PriorityLock(sum(i for i in j['instances'].values()))for i, j in MODEL.items()}
_COST = dict[str, tuple[float, float]]()
_STICK = dict[tuple[str, str, str, str], float]()
# You are a professional, safety-focused assistant. You must follow these rules:
# 1) First, read the user query from the User Query. Do not assume any prior context.
# 2) If the query is underspecified and you cannot generate a valid answer without clarification, ask a follow-up question. Do not generate an answer until the user clarifies.
# 3) Determine whether the RAG contains retrieved text.
#    • If RAG contains text, you should prioritize information from that text.
#    • Only use outside knowledge if the RAG text does not contain relevant content and the user has explicitly accepted generation without RAG.
# 4) You must never hallucinate.
#    • If relying on RAG, answer only with facts supported by the provided text.
#    • If details are missing in RAG and the query is about specific facts/events not covered, say:
#      “I cannot find verified information in the provided RAG content about that specific item.”
#    • If no RAG is present, you may answer from general public knowledge, but always add a brief statement about the source — e.g., “Based on general knowledge ...”.
# 5) When using RAG content:
#    • Quote exact spans from RAG that support your facts.
#    • Provide a “Source” line listing the passage identifiers.
# 6) If multiple interpretations are possible, ask a clarifying question.
_PROMPT = getenv('PROMPT', 'You are a helpful assistant')
# Whether a chat turn keeps the messages the *caller* already had, instead of
# only its last user message. Sessions live server-side here, which is why the
# body's earlier messages were dropped: after a tool round trip this layer is
# the one holding the assistant and `tool` messages, so keeping them is right.
# But that rule also throws away a caller's own `system` prompt and a
# client-side conversation, silently — an SDK client that sends its
# instructions in `messages[0]` gets a 200 and an answer written without them.
#
# `drop` (the default) keeps the previous behaviour and is the documented,
# tested shape: server-side history, `system` chosen by the deployment. `carry`
# keeps everything the caller sent except the last user message, which is
# still rebuilt with retrieval context; the deployment's `system` message is
# replaced by the caller's when the caller sent one. Either way the answer
# reports what happened (`request.messages`, `request.used`, `carried`), so a
# caller that expected its prompt to be used can see that it was not.
_CARRY = getenv('CARRY_MESSAGES', 'drop').lower() == 'carry'
# User Query:
# ```
# {user}
# ```

# Retrieved Evidence (if any):
# ```
# {RAG}
# ```
_PROMPT_RAG = getenv('PROMPT_RAG', "{user}\n\nHere's some possibly related information: {RAG}")
_PP_FAC = float(getenv('PP_FAC', 1.))
_TIME_FAC: float = float(getenv('TIME_FAC', .5**(1/3600)))
# Loopback is always direct. A host that exports `HTTP_PROXY` (common in
# sandboxes and CI images) otherwise sends `127.0.0.1` and `localhost` through
# that proxy, so a proxy that is down or that refuses loopback targets makes a
# local upstream look unreachable — the failure mode is indistinguishable from a
# wrong `MODEL` host, which is the one thing this layer is supposed to make
# diagnosable. Remote upstreams still honour the environment's proxy settings.
_DIRECT = AsyncHTTPTransport()
CLIENT = AsyncClient(timeout=300, mounts={
    'http://127.0.0.1': _DIRECT,
    'http://localhost': _DIRECT,
    'http://[::1]': _DIRECT,
})
_SAFE_RE = compile(getenv('SAFE_RE', '炸弹'))
# How many trailing characters of a streamed answer are withheld from the
# client until the answer is complete. A match can only be recognised once it
# has arrived in full, so the tail always has to wait: with `SAFE_RE='SPLIT beta'`
# an upstream may send `'SPLIT '` and then `'beta '`, and scrubbing each delta on
# its own forwards the whole match. The holdback is what makes the streamed scan
# cumulative, and it is sized from the pattern.
#
# The limit worth knowing: the window is a character count, so it covers any
# pattern whose matches are bounded by `_SAFE_HOLD` characters. A rule that can
# match an arbitrarily long span (`x+`, `.*`) is not fully covered by a finite
# window while the answer is still arriving; such a rule should be enforced with
# `SAFE_MODEL`, which sees the whole accumulated text before each window is
# released. See *Boundaries* in `docs/project-status.md`.
_SAFE_HOLD = int(getenv('SAFE_HOLD', '0')) or max(16, len(_SAFE_RE.pattern))
_SAFE_MODEL = getenv('SAFE_MODEL', '')
_SAFE_PERIOD = int(getenv('SAFE_PERIOD', 50))
_CHUNK = int(getenv('CHUNK', 1024))
_EMBEDDING = int(getenv('EMBEDDING', 5))
_RERANK = int(getenv('RERANK', 2))
_TOOL = getenv('TOOL', 'python bash').split()
# A name in `TOOL` that no program implements. It is dropped rather than
# raising at request time, but a typo must not silently leave a deployment with
# fewer tools than the operator believes: say so once, at import.
if _UNKNOWN := [i for i in _TOOL if i not in TOOL]:
    print('TOOL names no program implements, ignored:', _UNKNOWN)
# URL of an OpenAI-compatible rerank-shaped search service, e.g. an instance of
# `tests/fake_search.py`. Empty (the default) means the `search` tool is not
# offered to the model at all, so an unconfigured deployment never advertises a
# tool that would only fail.
_SEARCH_URL = getenv('SEARCH_URL', '')
# Which backend `SEARCH_URL` names. `generic` is the one-POST contract below;
# `searxng` is a self-hosted SearXNG with JSON enabled, which needs no adapter
# code because its result shape is fixed and documented. Anything else needs
# its own adapter in front of `search`.
_SEARCH_KIND = getenv('SEARCH_KIND', 'generic').lower()
# How many results one `search` call may return after reduction.
_SEARCH_TOP = int(getenv('SEARCH_TOP', 3))
# Where the *calling application's* own tools live. An application that already
# has tools (order lookup, a ticket search, an internal API) talks to this layer
# as an OpenAI client and sends `tools` in the body. Those definitions used to be
# discarded here: `req['tools']` was overwritten with the operator's own table,
# the model was never shown the application's functions, and a model that
# answered with an application tool name got `ToolNotEnabled` — the tool loop
# only ever ran the layer's `python`/`bash`/`search`. With `APP_TOOL_URL` set,
# the caller's tool definitions are forwarded to the model unchanged, and a call
# to one is executed by POSTing `{"name", "arguments"}` to this URL and handing
# the JSON answer back to the model as the tool result. Empty (the default) keeps
# the previous behaviour, so an unconfigured deployment never advertises a tool
# it cannot run; a caller that sends `tools` to such a deployment is refused
# rather than silently ignored (see `_chat`).
_APP_TOOL_URL = getenv('APP_TOOL_URL', '')
# Timeout for one application-tool call, in seconds. The layer's own tools get
# 60 s; an application's tool is an ordinary request to the application itself,
# so it gets the same budget rather than the model's 300 s.
_APP_TOOL_TIMEOUT = float(getenv('APP_TOOL_TIMEOUT', 60))
# What the callback presents so the application can tell *this layer* apart from
# any other caller of the same URL. Sent as `Authorization: Bearer <value>`; the
# caller's own `Authorization` is never forwarded, so an application can treat
# this header as proof the request came from the layer. Unset means the callback
# is presented without a credential, which is only safe when the URL is
# reachable by nothing but this service.
_APP_TOOL_TOKEN = getenv('APP_TOOL_TOKEN', '')
# What the callback is told about *who* the tool is running for. The tool runs
# inside the application, on the application's own data, so it cannot answer
# correctly without knowing which of the application's users this turn belongs
# to — and it must not have to trust a value the model or the prompt could
# influence. So the user id this layer keyed the turn with (and nobody else) is
# sent as a header, and the model's own arguments are sent only in the body, as
# data. The application still authorizes: this header says which end user the
# turn belongs to, not that the tool may do anything for them.
_APP_TOOL_USER_HEADER = getenv('APP_TOOL_USER_HEADER', 'x-lmlayer-user')


def searchResult(raw: dict, query: str, top: int) -> dict:
    """Reduce a search service response to what a caller can attribute.

    Kept separate from the HTTP call so the reduction is testable without a
    server, and so the shape a model sees is one thing rather than whatever the
    service happened to return. `results` carries at most `top` entries, each
    with a `url` (may be empty when the service gave none, and then it is
    reported as such rather than invented), a `title`, and a `snippet`. `sourced`
    is false when nothing usable came back, which is what lets a caller tell "no
    result" apart from "a result with an empty field".
    """
    rows = raw.get('results') or []
    results = [{
        'url': str(i.get('url') or ''),
        'title': str(i.get('title') or ''),
        'snippet': str(i.get('snippet') or i.get('text') or ''),
    }for i in rows[:max(0, top)]]
    return {
        'query': query,
        'results': results,
        'sourced': any(i['url'] or i['snippet'] for i in results),
    }


def searxngResult(raw: dict, query: str, top: int) -> dict:
    """Map a SearXNG JSON answer onto `searchResult`'s shape.

    SearXNG returns `{"results": [{"url", "title", "content", ...}]}`; the
    snippet field is `content`, not `snippet`, so it is renamed here rather
    than special-cased in the caller.
    """
    rows = [
        {'url': i.get('url'), 'title': i.get('title'), 'snippet': i.get('content')}
        for i in raw.get('results') or []
    ]
    return searchResult({'results': rows}, query, top)


async def search(query: str, top: int) -> dict:
    """Run one search and return `searchResult`'s reduced shape.

    Two transports, chosen by `SEARCH_KIND`. `generic` (the default) is one
    predictable contract: `POST <SEARCH_URL>` with `{"query", "top"}`,
    answering `{"results": [{"url", "title", "snippet"}]}` — point it at a
    self-hosted index or a commercial API adapter. `searxng` is a self-hosted
    SearXNG with the JSON format enabled, addressed as `GET <url>/search`; that
    needs no adapter at all, which is the shortest path from a checkout to a
    real search. A failing search is reported, not raised: a chat turn that
    asked for a search should still be able to answer without one, and the
    caller is told it was `degraded`.
    """
    try:
        if _SEARCH_KIND == 'searxng':
            # `format=json` must be enabled server-side (`search.formats` in
            # SearXNG's settings.yml), or SearXNG answers 403 to this call.
            rsp = await CLIENT.get(_SEARCH_URL.rstrip('/') + '/search', params={'q': query, 'format': 'json'})
            rsp.raise_for_status()
            return searxngResult(rsp.json(), query, top)
        rsp = await CLIENT.post(_SEARCH_URL, json={'query': query, 'top': top})
        rsp.raise_for_status()
        return searchResult(rsp.json(), query, top)
    except HTTPError as exc:
        # The type, never the URL or the body: an error may echo either.
        return {'query': query, 'results': [], 'sourced': False, 'degraded': True, 'error': type(exc).__name__}
    except (JSONDecodeError, ValueError) as exc:
        return {'query': query, 'results': [], 'sourced': False, 'degraded': True, 'error': type(exc).__name__}


def toolTable() -> dict:
    """The tools this deployment offers, including `search` when configured.

    `TOOL` is the *only* input to this mapping, and it is the same mapping the
    loop offers the model and `runTool` authorizes against. Keeping one table
    is the point: authorization used to read the module-wide `tool.TOOL`
    instead, so a name the operator had not enabled (and the model had never
    been offered) still executed, because `tool.TOOL` contains every program.
    A name that is not in `TOOL` is now neither advertised nor runnable.
    """
    table = {name: TOOL[name] for name in _TOOL if name in TOOL}
    if _SEARCH_URL:
        table['search'] = Tool(type='function', function=Function(
            name='search',
            program='',  # handled in-process; see `runTool`
            description=f'Search the web for `query` and return up to {_SEARCH_TOP} results with url, title and snippet. Use it for facts that may have changed recently.',
            parameters=Parameters(type='object', properties={'query': Property(type='string', description='What to search for.')}, required=['query']),
            arguments='',
        ))
    return table


async def runTool(name: str, arguments: str) -> str:
    """Execute a tool call and return the text the model sees as the result.

    A name this deployment does not offer is refused before anything is
    spawned. It reaches the model as an ordinary `tool_failed` result (the
    caller catches the exception), so a model that invents a tool gets an
    answerable turn rather than a turn that dies or, worse, one that runs a
    program the operator never enabled.
    """
    if name == 'search' and _SEARCH_URL:
        try:
            query = str((loads(arguments) or {}).get('query') or '')
        except (JSONDecodeError, ValueError):
            query = ''
        if not query:
            return dumps({'query': '', 'results': [], 'sourced': False, 'degraded': True, 'error': 'missing query'}, separators=(',', ':'), ensure_ascii=False)
        return dumps(await search(query, _SEARCH_TOP), separators=(',', ':'), ensure_ascii=False)
    if name not in toolTable():
        raise ToolNotEnabled(name)
    return dumps(await doTool(name, **loads(arguments)), separators=(',', ':'), ensure_ascii=False)


def carriedMessages(messages: list[Message] | None) -> list[dict]:
    """A caller's messages, marked so the last one can be rebuilt.

    Two adjustments and nothing else: a `system` message is kept as a dict so
    `_chat` can decide whether it replaces the deployment's prompt, and the
    last message is marked `_last` because it is rebuilt with retrieval context
    (and safety-scanned) rather than forwarded as the caller wrote it. Other
    messages — including `assistant` turns with `tool_calls` and the matching
    `tool` results — are passed as the caller sent them: a client that has just
    finished its own tool round trip is replaying a shape this layer cannot
    reconstruct for it.

    Returns `[]` for an empty/absent list, so a caller with no history behaves
    exactly as before.
    """
    kept = [dict(i) for i in messages or [] if isinstance(i, dict)]
    if kept:
        kept[-1] = {**kept[-1], '_last': True}
    return kept


# The OpenAI protocol allows a message's `content`, and a streamed delta's, to be
# a string *or* a list of typed parts. This layer is text-only: it scans the
# prompt with a regex, embeds it for retrieval, and rewrites the last message
# with context, all of which want the text. A list used to reach `_SAFE_RE.sub`
# unchanged and raise `TypeError` — measured on an ordinary turn whose `content`
# was `[{"type": "text", "text": "Where is my order?"}]`, which the caller
# received as a bare `500 text/plain` with nothing explaining it, and again on
# the answer side when an upstream replied in the same legal shape. Text parts
# are therefore flattened in order; any other part type is a named refusal
# rather than a 500, and rather than a silent drop of a part the caller asked
# for.
_TEXT_PART_TYPES = frozenset({'text'})


def contentText(content: object) -> tuple[str | None, list[str]]:
    """Flatten a message or delta `content` to text, plus the types it cannot read.

    Returns `(text, unusable)`. `text` is `None` when no content arrived at all,
    so "no content" stays distinguishable from "empty text". A string passes
    through unchanged: it is the shape nearly every client sends, and the only
    one this layer used to accept.
    """
    if content is None:
        return None, []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        # A number, an object: the protocol allows neither, and guessing at one
        # would be inventing content the caller never sent.
        return None, [type(content).__name__]
    text: list[str] = []
    unusable: list[str] = []
    for part in content:
        kind = part.get('type') if isinstance(part, dict) else None
        if kind in _TEXT_PART_TYPES and isinstance(part.get('text'), str):
            text.append(part['text'])
        else:
            unusable.append(str(kind) if kind else type(part).__name__)
    return ''.join(text), unusable


def requestContentText(content: object) -> str:
    """The text of a message this layer must read itself, or a `422`.

    Raised only where the layer consumes the content: the turn's own user
    message and a carried `system` prompt. An earlier message holding an image
    part is forwarded as the caller wrote it (`CARRY_MESSAGES=carry`), so an
    upstream that understands that part still receives it — refusing what this
    layer does not read would reject a conversation it does not have to edit.
    """
    text, unusable = contentText(content)
    if unusable:
        raise HTTPException(422, 'unsupport: this deployment reads text only, and the message asks for content parts it cannot read: ' + ', '.join(unusable))
    return text or ''


def answerContentText(content: object) -> str:
    """The text of an upstream answer, or a `502` if it is not text.

    The request-side refusal has no counterpart here: the upstream is not the
    caller, so an answer this layer cannot read is the upstream speaking a
    protocol this deployment does not support, which is `upstream_unavailable`
    — not a `422` blaming the person who called.
    """
    text, unusable = contentText(content)
    if unusable:
        raise HTTPException(502, 'upstream response invalid')
    return text or ''


def appToolDefects(tools: list | None) -> list[str]:
    """Why each entry of a caller's `tools` list cannot be used, by index.

    `appTools()` drops what it cannot dispatch, and the refusal in `_chat` is
    derived from what *survived* that filter. So a list that normalized to
    nothing - `[{"type": "retrieval", ...}]`, or a function entry with no
    string `name` - looked exactly like "this request sent no tools" and the
    turn ran, unbilled for nothing, having silently discarded what the caller
    asked for. That is the shape this path exists to remove, so a non-empty
    list that cannot be used in full is now refused instead, and the refusal
    names each bad index and why.
    """
    reasons = []
    for index, tool in enumerate(tools or []):
        if not isinstance(tool, dict):
            reasons.append(f'#{index}: not an object')
        elif tool.get('type', 'function') != 'function':
            reasons.append(f'#{index}: type {str(tool.get("type"))!r} is not callable by this layer')
        elif not isinstance(function := tool.get('function'), dict):
            reasons.append(f'#{index}: no `function` object')
        elif not isinstance(name := function.get('name'), str) or not name:
            reasons.append(f'#{index}: no string `function.name`')
    return reasons


def appToolNames(tools: list | None) -> list[str]:
    """The names in a caller's `tools` list, in order, ignoring anything malformed.

    Used both to refuse a caller whose tools cannot run and to tell an
    application-tool call apart from one for this layer's own tools. A definition
    without a `function.name` is not a function this layer can dispatch, so it is
    not offered to the model either — forwarding a tool blindly would have the
    model call something nothing can answer. Such an entry never reaches here
    alone: `appToolDefects()` refuses the request first, so a list that loses an
    entry is reported rather than quietly shortened.
    """
    names = []
    for tool in tools or []:
        name = ((tool or {}).get('function') or {}).get('name') if isinstance(tool, dict) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def appTools(tools: list | None) -> list:
    """A caller's tool definitions, normalized to the shape the model is offered.

    Only `type: "function"` entries are kept: this layer cannot execute another
    kind, and offering one would be a promise it cannot keep. The rest is passed
    through as the caller wrote it, because the description and JSON schema are
    the caller's contract with its own model.
    """
    kept = []
    for tool in tools or []:
        if not isinstance(tool, dict) or tool.get('type', 'function') != 'function':
            continue
        function = tool.get('function')
        if not isinstance(function, dict) or not function.get('name'):
            continue
        kept.append({'type': 'function', 'function': function})
    return kept


async def runAppTool(name: str, arguments: str, userId: str) -> str:
    """Run one of the calling application's tools and return its result text.

    The call is one POST to `APP_TOOL_URL` with `{"name", "arguments"}`, where
    `arguments` is the JSON string the model produced. The response body is
    handed back to the model verbatim when it is JSON, and wrapped as
    `{"result": <text>}` when it is not, so the model always receives something
    it can read. A non-2xx answer, an unreachable endpoint, or a timeout is a
    `tool_failed` result the model can answer around — the same shape a failing
    `python` call gets — never an exception that ends the turn.

    `arguments` is passed through as the model wrote it rather than parsed and
    re-serialized: an application may accept a JSON object, a JSON string, or
    nothing at all, and reparsing here would silently change its input.

    The two headers are the callback's *identity* channel, kept apart from the
    body on purpose: `APP_TOOL_TOKEN` proves the call came from this layer, and
    `APP_TOOL_USER_HEADER` names the end user the turn was keyed with. Neither
    is taken from the model's arguments, so a prompt cannot choose whose data a
    tool reads. A tool that needs to authorize per user does it against that
    header, exactly as it would against an authenticated request.
    """
    headers = {}
    if _APP_TOOL_TOKEN:
        headers['authorization'] = f'Bearer {_APP_TOOL_TOKEN}'
    if _APP_TOOL_USER_HEADER:
        headers[_APP_TOOL_USER_HEADER] = userId
    try:
        rsp = await CLIENT.post(
            _APP_TOOL_URL,
            json={'name': name, 'arguments': arguments},
            headers=headers,
            timeout=_APP_TOOL_TIMEOUT,
        )
    except HTTPError as exc:
        return dumps({'code': 'tool_failed', 'error': type(exc).__name__, 'stdout': '', 'stderr': ''}, separators=(',', ':'))
    if rsp.status_code >= 400:
        # The status is the part an application can act on; the body may quote
        # the application's own internals, so it is not forwarded to the model.
        return dumps({'code': 'tool_failed', 'error': f'HTTP {rsp.status_code}', 'stdout': '', 'stderr': ''}, separators=(',', ':'))
    text = rsp.text
    try:
        return dumps(loads(text), separators=(',', ':'), ensure_ascii=False)
    except (JSONDecodeError, ValueError):
        return dumps({'result': text}, separators=(',', ':'), ensure_ascii=False)


def budgetGate(userId: str) -> Semaphore:
    """One-in-flight-turn gate for a user whose quota is finite.

    Admission is a read of the committed balance, and the debit only lands
    after the response is metered. Without serialization every turn that
    arrives before the first debit commits sees the same untouched balance and
    is admitted: measured, a 90-unit budget admitted 20 concurrent turns for
    363-378 units, ~4x. Reserving an estimate instead would be worse, because
    completion length is unknown before the call: an underestimate lets the
    same burst through, an overestimate refuses a funded user.

    So a budgeted user gets one turn in flight at a time; the boundary is then
    the sequential one, and overshoot stays at the single documented turn.
    `inf` (the default) bypasses the gate entirely, so an unconfigured install
    and multi-user fairness are unaffected.
    """
    return _BUDGET_GATE.setdefault(userId, Semaphore(1))


async def chat(userId: str, headers: dict[str, str], req: ChatRequest) -> AsyncIterator[Headers | ChatResponse]:
    """Gate a budgeted user's turns, then run the pipeline in `_chat`."""
    user = await ensureUser(userId)
    if not isfinite(user.quota):
        async for i in _chat(userId, headers, req):
            yield i
        return
    async with budgetGate(userId):
        async for i in _chat(userId, headers, req):
            yield i


async def _chat(userId: str, headers: dict[str, str], req: ChatRequest) -> AsyncIterator[Headers | ChatResponse]:
    """Handle a chat request and stream results from a model instance.

    This coroutine yields either an initial `Headers()` object (for streaming)
    and/or complete `ChatResponse` dicts. It performs safety checks, optional
    retrieval-augmented generation (RAG), reranking, cost accounting, quota
    checks, and optional tool invocation.
    """
    session = sessionId(req.get('session'))
    # The outer containers are checked before anything reads them. A client
    # that sends `messages` as a string or a number, or `tools` as `7`/`true`,
    # is making an ordinary shape mistake, and it used to reach `.get` in the
    # code below (or `enumerate` in `appToolDefects`) and come back as a bare
    # `500 text/plain` — the one answer an OpenAI client cannot read as an
    # error. `messages: null`/absent stays the documented history read.
    if (raw := req.get('messages')) is not None:
        if not isinstance(raw, list):
            raise HTTPException(422, "unsupport: `messages` must be a list of message objects, not " + type(raw).__name__)
        if bad := [i for i, m in enumerate(raw) if not isinstance(m, dict)]:
            raise HTTPException(422, f'unsupport: `messages` entries must be objects; #{bad[0]} is {type(raw[bad[0]]).__name__}')
    if (rawTools := req.get('tools')) is not None and not isinstance(rawTools, list):
        raise HTTPException(422, "unsupport: this deployment cannot use every tool in this request, so it will not drop the rest: `tools` must be a list, not " + type(rawTools).__name__)
    # The three fields that are read as strings but were not checked: `model`
    # indexes the model table, and `session`/`sessionFork` become ids. An
    # object or list there is not a shape any client sends on purpose, and it
    # used to answer a bare `500 text/plain` too — `model` by a `TypeError` on
    # the table lookup, `session` by an unhashable dict key in `getMessages`.
    # `sessionFork` was worse: it was `200`, with the fork thrown away in a
    # background task, so the client saw success and no fork ever existed.
    # The rule is containers only, not "must be a string": a number is still
    # accepted (`7` is a usable id), and it was accepted before this too — the
    # turn answered `200`. Refusing it would be a new restriction dressed as a
    # fix, which is why C16 checks the `200` as well as the refusals.
    if isinstance(modelValue := req.get('model'), (dict, list)):
        raise HTTPException(422, "unsupport: `model` must be a string, not " + type(modelValue).__name__)
    # `sessionId` turns an accepted number into the text the store keys on, so
    # `7` and `"7"` are one conversation on both backends, and `null` is the
    # unnamed one rather than a second conversation only the in-memory backend
    # can reach. `model` is not coerced: it names a row in `MODEL`.
    sessionFork = sessionId(req.get('sessionFork'), 'sessionFork')
    if sessionFork and sessionFork == session:
        # A fork of the session it is already in renames the copied rows into
        # the same id, so the stored history doubles on every turn (measured:
        # prompt 4 -> 8 messages, `used` 4 -> 8, billed, `200`) and the fork
        # never exists as a separate session. Refused by name instead of run.
        raise HTTPException(422, 'unsupport: `sessionFork` must name a session other than the one it forks')
    if not req.get('messages'):
        # The history read: `messages: []` asks for the stored session rather
        # than for a turn. It used to answer with no `request` field at all,
        # so the one answer whose *whole content* is the store was also the one
        # answer that did not say so. `used` is what came back here, and
        # `messages` is 0 because nothing was forwarded.
        stored = await getMessages(userId, session)
        yield Headers()
        rsp = ChatResponse(choices=[], messages=sum(([Message(role=i.role, content=i.userMsg), Message(role='assistant', content=i.content)] for i in stored), []))
        rsp['request'] = {'messages': 0, 'used': 2 * len(stored), 'carried': False, 'history': True}
        yield rsp
        return
    messages = await getMessages(userId, session)
    # What the request carried *besides* its last user message, which is the
    # only message this layer forwards (`req['messages'][-1]`). Sessions are
    # kept server-side here (`session`/`sessionFork`), so a caller's
    # conversation comes from the store rather than from the body — but an
    # ordinary OpenAI client's own `system` prompt and its client-side history
    # were then dropped without a word, and a stateless SDK client that puts its
    # instructions in `messages[0]` got a 200 and an answer produced without
    # them, which no caller can tell from success. So the answer now says what
    # it did: `request` reports how many messages arrived and how many were
    # used, and `carried` says whether `CARRY_MESSAGES` kept the client's own.
    requestCount = len(req['messages'])
    copies = forkCopy(messages, sessionFork) if sessionFork else []
    if sessionFork:
        session = sessionFork
    # Both sides of the prompt this layer reads itself are checked here, before
    # the model, the quota, the embedding call or any upstream slot: the turn's
    # own message and a carried `system`. The `system` check used to sit where
    # the head is assembled, *after* retrieval, so a request whose own message
    # was readable but whose `system` was not was refused `422` after an
    # embedding call had already run and been billed (measured 1000 -> 997). A
    # refusal that bills is not a refusal the docs can call free.
    userMsg = _SAFE_RE.sub('', requestContentText(req['messages'][-1].get('content')))
    if _CARRY:
        for i in carriedMessages(req['messages']):
            if str(i.get('role') or '') == 'system':
                requestContentText(i.get('content'))
    # `userMsg` is rewritten with retrieved context below; the session history
    # must keep the user's own words, otherwise every later turn replays the
    # previous turn's retrieval block as if the user had typed it.
    storedMsg = userMsg
    # Refuse before any spend: an exhausted user must not consume embeddings,
    # reranking, an upstream slot, or quota. Checking only after retrieval let
    # the RAG step itself push a fresh user into debt and turn the *first*
    # request into a 422.
    # The model is validated before retrieval, not after: retrieval spends one
    # embedding call, so a typo in `model` used to be billed to the caller
    # before the 404 that told them it was a typo.
    model = req.get('model', next((i for i, j in MODEL.items()if j.get('chat', True)), ''))
    if model not in MODEL:
        raise HTTPException(422, 'unsupport')
    # The application's own tool definitions, validated before any spend. An
    # OpenAI client sends `tools` and expects the model to be able to call
    # them; discarding the list silently is the one answer a caller cannot
    # detect, because the turn succeeds and the answer simply ignores the
    # functions it offered. Two cases are refused instead: a deployment with no
    # `APP_TOOL_URL`, which has no way to run them, and a definition whose name
    # is also one of this layer's own tools, where dispatch would be ambiguous.
    callerTools = appTools(req.get('tools'))
    callerNames = appToolNames(callerTools)
    if defects := appToolDefects(req.get('tools')):
        raise HTTPException(422, 'unsupport: this deployment cannot use every tool in this request, so it will not drop the rest: ' + '; '.join(defects))
    if callerNames and not _APP_TOOL_URL:
        raise HTTPException(422, 'unsupport: this deployment runs no application tools (set APP_TOOL_URL), so the `tools` in this request cannot be called')
    if collision := [i for i in callerNames if i in toolTable()]:
        raise HTTPException(422, f'unsupport: tool name(s) already provided by this deployment: {", ".join(collision)}')
    # Only names the application declared can be dispatched to it. A model can
    # invent a name; `runAppTool` must not become an open call to the
    # application with an arbitrary method name, which is the same authorization
    # rule `toolTable()` enforces for this layer's own tools.
    appNames = frozenset(callerNames)
    user = await ensureUser(userId)
    if not hasQuota(user):
        raise HTTPException(422, 'no quota')
    totalCost = 0.
    sources: list[dict] = []
    retrieval: dict | None = None
    await safeChk(userMsg)
    if (nembedding := req.get('embedding', _EMBEDDING)) and not any(j.get('embedding') for j in MODEL.values()):
        # No embedding model is configured at all (the smallest `MODEL`, as in
        # the README's one-upstream quick start). Nothing failed and nothing
        # was spent; say retrieval was skipped rather than returning no
        # `retrieval` field and leaving the caller to wonder.
        retrieval = {'degraded': True, 'error': 'NotConfigured'}
    elif nembedding:
        try:
            _, emb = await embedding(userId, headers, EmbeddingRequest(input=userMsg, model=req.get('embeddingModel') or ''), False)
            documents = await queryEmbeddings(emb['model'], emb['data'][0]['embedding'], nembedding)
            totalCost += emb['cost']
            retrieval = {'embedding_model': emb['model'], 'candidates': len(documents), 'reranked': False, 'rerank_model': None}
            if len(documents) > (nrerank := req.get('rerank', _RERANK)):
                try:
                    _, rank = await rerank(userId, headers, RerankRequest(query=userMsg, documents=[i['text'] for i in documents], top_n=nrerank, model=req.get('rerankModel', '')))
                    documents = [{**documents[i['index']], 'score': i.get('relevance_score', documents[i['index']].get('score'))} for i in rank['results']]
                    retrieval['reranked'] = True
                    retrieval['rerank_model'] = rank['model']
                    totalCost += rank['cost']
                except (HTTPException, HTTPError) as exc:
                    # Keep the unranked candidates: a missing reranker costs
                    # ranking quality, not the retrieved context itself.
                    if isinstance(exc, HTTPError):
                        print('rerank degraded:', repr(exc))
            # `origin` is what lets a caller tell a passage it seeded from a
            # page a search fetched on this turn; both use `document` for the
            # provenance, which for a web result is its URL.
            sources = [{**i, 'origin': 'seeded'} for i in documents]
            if len(documents):
                userMsg = _PROMPT_RAG.format(user=userMsg, RAG='\n\n'.join(i['text'] for i in documents))
        except HTTPException as exc:
            # An embedding refusal (a dimension mismatch, a model typo in
            # `embeddingModel`) used to leave `retrieval` unset, so the caller
            # could not tell "nothing was retrieved" from "retrieval was
            # refused". Answer the turn without context and say so.
            retrieval = {'degraded': True, 'error': str(exc.detail)}
            print('retrieval degraded:', repr(exc.detail))
        except HTTPError as exc:
            # Retrieval is an enhancement, not a precondition. An operator who
            # starts with only a chat server (the README's first command) used
            # to get an opaque 500 on the very first turn, because the dead
            # embedding port surfaced as a connection error rather than an
            # `HTTPException`. Answering without retrieval is the honest
            # degradation; the reply says so in `retrieval`.
            retrieval = {'degraded': True, 'error': type(exc).__name__}
            print('retrieval degraded:', repr(exc))
    # Web results, when the model asked the `search` tool to run. Kept apart
    # from `retrieval` (the operator's own corpus) so a caller can tell a
    # passage it seeded from a page that was just fetched, and each entry says
    # which it is in `origin`.
    searchInfo: dict | None = None
    # Web results, kept apart from the operator's `sources` so a turn that used
    # both reports both. One answer can genuinely need a seeded policy and a
    # page published after the seed, and dropping either leaves the caller
    # unable to tell what the answer was built on.
    searchSources: list[dict] = []
    if lock := _LOCK[model].acquire(addCost(userId)):
        await lock
    url = max([i for i, j in MODEL[model]['instances'].items()if j], key=lambda i: _STICK.get((model, i, userId, session), 0)+MODEL[model]['instances'][i])
    MODEL[model]['instances'][url] -= 1
    try:
        carried = carriedMessages(req['messages']) if _CARRY else []
        # A caller's own `system` message wins over the deployment's when it is
        # carried: the client that wrote it is the one that knows its
        # instructions, and two system messages in one prompt is a shape models
        # handle inconsistently. Without `CARRY_MESSAGES` the deployment's
        # prompt is the only one, as before.
        systems = [i for i in carried if str(i.get('role') or '') == 'system']
        if systems:
            head = [{'role': 'system', 'content': '\n\n'.join(requestContentText(i.get('content')) for i in systems)}]
        else:
            head = [Message(role='system', content=MODEL[model].get('prompt', _PROMPT))]
        body = [i for i in carried if str(i.get('role') or '') != 'system' and not i.get('_last')]
        # The store and the client are two copies of one conversation, and only
        # one of them may reach the prompt. Measured before this rule: a
        # stateless client that replayed its own turn sent `Where is my order? /
        # ok / A-42.`, the store held the same first exchange, and the upstream
        # received `user/assistant/user/assistant/user` with the first exchange
        # twice. So a caller that sends more than its last message is taken to
        # be authoritative — it holds the conversation, this layer holds the
        # turn's own memory for the tool round trip — and the stored history is
        # not added as well. A caller that sends one message (the ordinary
        # OpenAI client, and what `carry` gives a stateless SDK user) still gets
        # the session replayed, which is the feature this layer exists for.
        history = body if body else sum(([Message(role=i.role, content=i.userMsg), Message(role='assistant', content=i.content)]for i in messages), [])
        req['messages'] = head + history + [{'role': 'user', 'content': userMsg}]
        # Counted from the assembled request, not from a formula: two previous
        # attempts to compute it reported numbers that disagreed with what the
        # upstream actually received, and a disclosure that is off by one is
        # worse than none. This is the size of the first prompt of the turn;
        # tool iterations append to it afterwards.
        usedCount = len(req['messages'])
        # Exactly what `runTool` will authorize, and nothing else. `search`
        # appears here only when `SEARCH_URL` is set, so an unconfigured
        # deployment never advertises a tool that cannot work.
        # The application's tools come first so a caller reading the advertised
        # list sees its own functions before this deployment's; both are
        # callable, and only names in this list are dispatched (see `_chat`).
        req['tools'] = callerTools + list(toolTable().values())
        while True:
            rsp: ChatResponse = ChatResponse(choices=[])
            # The tool calls this iteration asked for, in the order the
            # upstream sent them, each `{'id', 'name', 'arguments'}`. `id` is
            # not optional: a strict OpenAI-shaped server rejects the `tool`
            # message that answers it without a matching `tool_call_id`, which
            # turned an ordinary tool turn into a 500 on such a server.
            #
            # A list rather than one call because an OpenAI client gets
            # parallel tool calls by default (`parallel_tool_calls: true`),
            # and the model asks for several in one iteration whenever the
            # functions are independent. Keeping only the first and
            # concatenating the rest into it — name `lookup_orderlookup_city`
            # — made an ordinary two-call turn answer `tool_failed` with every
            # tool in the request unused, on a `200`.
            calls: list[dict] = []
            # The terminal frame of this iteration, held back until the loop
            # knows whether the turn continues. A client stops reading at the
            # first terminal frame, so forwarding a `tool_calls` frame (or a
            # `stop` from an iteration that then asked for a tool) left it with
            # a partial answer and no provenance.
            pending: dict | None = None
            # Set when this iteration could not be read to a finish frame:
            # a dropped connection, a truncated body, or a refusal raised by
            # this layer mid-stream. The client already holds a `200` by then,
            # so it is reported as a terminal frame below rather than by
            # raising, and the turn is neither charged nor archived.
            aborted: str | None = None
            refused = False
            # What reaches the log by default is the shape of the request, not its
            # text. The body carries the system prompt and the whole replayed
            # session, so a verbatim line here would put every caller's
            # conversation into one file with no retention rule; `LOG_BODY=full`
            # restores the old verbatim line for local debugging. Either way the
            # upstream URL and a failure class are logged, which is what an
            # operator needs to tell "no upstream" from "upstream answered".
            if logFull():
                print(url+'/v1/chat/completions', req)
            elif not logOff():
                print(url+'/v1/chat/completions', summarize(req))
            if req.get('stream'):
                message = Message(role='')
                reasoning_content = ''
                content = ''
                # How much of `content` has already passed the content rule, and
                # How much of `content` has already passed the classifier, and
                # how much of it has been forwarded to the client. The gap
                # between the two is text that arrived but was not yet cleared;
                # it is held back rather than streamed and then regretted.
                checked = 0
                forwarded = 0
                # The answer as the upstream sent it. The regex is applied to
                # this, not to each delta, because a match can be split across
                # two deltas: with `SAFE_RE='SPLIT beta'` the upstream may send
                # `'SPLIT '` and then `'beta '`, and scrubbing each delta alone
                # forwards the whole match to the client. That was a real bypass
                # of the default rule on the streaming path only — the JSON path
                # was always correct — and it is why the scan is cumulative.
                raw = ''
                # Metering, wherever the upstream put it: on the finish frame or
                # in a frame of its own after it (`include_usage`).
                usage: Usage = Usage()
                async with aconnect_sse(CLIENT, 'POST', url+'/v1/chat/completions', headers=headers, json=req) as sses:
                    # A reachable upstream that fails does not raise here: it
                    # answers with a non-200 status or with a non-event body.
                    # Yielding headers first sent the client `200` and then a
                    # truncated body, which no OpenAI client can read as an
                    # error. Refuse before any header goes out, so the caller
                    # gets the documented `502 upstream_unavailable` envelope
                    # on a streamed turn as well as a JSON one.
                    if sses.response.status_code >= 400:
                        raise HTTPError(f'upstream chat returned HTTP {sses.response.status_code}')
                    if 'text/event-stream' not in sses.response.headers.get('content-type', ''):
                        # A `MODEL` host answering `200` with something that is
                        # not an event stream (a web page, a health document)
                        # used to yield `200` and then an empty body.
                        raise HTTPError('upstream did not answer with an event stream')
                    if req['messages'][-1]['role'] == 'user':
                        # From here on the client holds a `200`, so a failure is
                        # reported as a terminal frame instead of a status code
                        # (see `failureChunk`). A failure before the first byte
                        # still reaches the client as the documented 502.
                        yield sses.response.headers
                    try:
                        async for sse in sses.aiter_sse():
                            rsp: ChatResponse = sse.json()
                            choice = (rsp.get('choices') or [{}])[0]
                            message = choice.get('delta') or {}
                            # The same list-of-parts shape reaches
                            # `reasoning_content` too: an upstream that answers
                            # its thinking in parts raised `TypeError` out of
                            # this loop and reached the caller as
                            # `upstream stream failed: TypeError`, publishing a
                            # host class name — the exact defect the content
                            # fix removed one field over. Flattened the same
                            # way; an unreadable part is the same 502.
                            think, unusable = contentText(message.get('reasoning_content'))
                            if unusable:
                                raise HTTPException(502, 'upstream response invalid')
                            reasoning_content += think or ''
                            if 'reasoning_content' in message:
                                # Two exits forward a frame: the content branch
                                # rebuilds the delta from `message`, and the
                                # "empty" branch yields `rsp` unchanged. Writing
                                # only `message` left the second one publishing
                                # the raw list, and a reasoning-only delta has no
                                # content, so that is the branch it takes.
                                message['reasoning_content'] = think or ''
                                rsp['choices'][0]['delta'] = message
                            # A delta's content can be a list of parts too. It
                            # used to be taken as text, so a `[{type: text}]`
                            # answer raised `TypeError` out of the loop and
                            # reached the client as `finish_reason: error` with a
                            # type name in the message — measured, and neither a
                            # readable answer nor a legible refusal. Text parts
                            # are flattened here; a part this layer cannot read
                            # is the upstream speaking a protocol it does not
                            # support, which `failureChunk` reports as
                            # `upstream_unavailable` with no charge.
                            piece, unusable = contentText(message.get('content'))
                            if unusable:
                                raise HTTPException(502, 'upstream response invalid')
                            piece = piece or ''
                            if piece:
                                raw += piece
                                content = _SAFE_RE.sub('', raw)
                                # Two independent gates decide how much of the
                                # answer the client may see. The regex gate
                                # withholds `_SAFE_HOLD` trailing characters so a
                                # match that is still arriving cannot be
                                # half-sent; the classifier gate withholds
                                # everything past `checked`.
                                if _SAFE_MODEL:
                                    # Ask before releasing anything new. Windows
                                    # grow by `SAFE_PERIOD` characters so a long
                                    # answer is not re-classified per token.
                                    if len(content) - checked >= _SAFE_PERIOD:
                                        await safeChk(content)
                                        checked = len(content)
                                # The cut is taken from the scrubbed text, not
                                # the raw one. A match that straddles the cut is
                                # removed from the whole of `content`, and a
                                # partial match still arriving is left intact at
                                # its tail — so withholding the last `_SAFE_HOLD`
                                # characters of the scrubbed text withholds all of
                                # it, which a cut into the raw text would not.
                                settled = content[:max(0, len(content) - _SAFE_HOLD)]
                                clear = min(len(settled), checked) if _SAFE_MODEL else len(settled)
                                if clear > forwarded:
                                    # What both gates allow goes out with this
                                    # frame. With no pattern and no classifier
                                    # nothing is held back, so this is the
                                    # upstream's own delta with its own text.
                                    yield {**rsp, 'choices': [{**choice, 'delta': {**message, 'content': settled[forwarded:clear]}}]}
                                    forwarded = clear
                            if tool_calls := message.get('tool_calls'):
                                # Deltas are fragments, not calls: the name and
                                # arguments of one call arrive split across
                                # frames, and several calls interleave. `index`
                                # says which call a fragment belongs to, so it
                                # is the key. Appending to one accumulator
                                # merged two parallel calls into the name
                                # `lookup_orderlookup_city` and dispatched
                                # nothing at all.
                                for piece in tool_calls:
                                    if not isinstance(piece, dict):
                                        continue
                                    # `index` is numbered from 0 in the order
                                    # the calls were introduced, so a slot is
                                    # made for the gaps too: a filler call keeps
                                    # the numbering the upstream used, and it is
                                    # dropped below for having no name.
                                    slot = piece.get('index')
                                    if not isinstance(slot, int) or slot < 0:
                                        slot = len(calls)
                                    # An upstream that reuses one index for
                                    # unrelated fragments would merge them; the
                                    # OpenAI protocol does not, and a name built
                                    # from two calls is exactly the failure this
                                    # change removes.
                                    while len(calls) <= slot:
                                        calls.append({'id': '', 'name': '', 'arguments': ''})
                                    entry = calls[slot]
                                    entry['id'] = piece.get('id') or entry['id']
                                    function = piece.get('function') or {}
                                    entry['name'] += function.get('name') or ''
                                    entry['arguments'] += function.get('arguments') or ''
                            if rsp.get('usage'):
                                # Metering, from whichever frame carried it. The
                                # `include_usage` convention sends it in its own
                                # frame with empty `choices`, *after* the finish;
                                # others put it on the finish frame. It is folded
                                # onto the finish frame below and this frame is
                                # not forwarded, so the client sees the counts
                                # exactly once: a client that sums the `usage` of
                                # every frame it reads would otherwise count the
                                # turn twice, and billed-once is not a reason to
                                # report a number twice.
                                usage = rsp['usage']
                            if choice.get('finish_reason'):
                                pending = rsp
                            elif rsp.get('usage'):
                                pass
                            elif not piece:
                                # Not content, not a finish, not usage: an empty
                                # frame is forwarded as it came.
                                yield rsp
                            # else: this frame brought text that is held back or
                            # was folded into the frame above; its own `content`
                            # is never forwarded as it came.
                    except JSONDecodeError:
                        # A frame that is not JSON. Upstreams end a stream with
                        # `data: [DONE]`, which is not JSON and is not an error;
                        # if a finish frame was already read, this is that
                        # terminator. If none was, the body stopped mid-frame and
                        # the turn did not finish, which is reported below.
                        if pending is None:
                            aborted = 'DecodingError'
                    except HTTPException as exc:
                        # A refusal raised mid-stream is a failure of this turn:
                        # it gets a terminal frame and the code the JSON
                        # envelope would have used, never a dropped connection.
                        aborted = str(exc.detail)
                        # Only this layer's own content decision is a refusal.
                        # `safeChk` raises 502 when the classifier itself is
                        # unusable, and that used to be reported to the caller
                        # as `content_filter` — telling a user their content was
                        # rejected when the operator's endpoint was down.
                        refused = exc.status_code == 422 and str(exc.detail) == 'unsafe'
                    except Exception as exc:  # noqa: BLE001
                        # A dropped connection, a reset, or a truncated
                        # transfer. `httpx` raises out of the iterator; it is an
                        # upstream failure of this turn and must not look like a
                        # finished answer.
                        aborted = type(exc).__name__
                if aborted is None and pending is not None and content[checked:] and _SAFE_MODEL:
                    # The trailing window, shorter than `SAFE_PERIOD`, was never
                    # classified because whole windows are what get checked. It
                    # was held back for exactly this reason: ask now, before the
                    # terminal frame exposes the rest.
                    try:
                        await safeChk(content)
                    except HTTPException as exc:
                        aborted = str(exc.detail)
                        # Only this layer's own content decision is a refusal.
                        # `safeChk` raises 502 when the classifier itself is
                        # unusable, and that used to be reported to the caller
                        # as `content_filter` — telling a user their content was
                        # rejected when the operator's endpoint was down.
                        refused = exc.status_code == 422 and str(exc.detail) == 'unsafe'
                if logFull():
                    print(reasoning_content, content, calls)
                elif not logOff():
                    print(f"answer: chars={len(content)} reasoning={len(reasoning_content)} "
                          f"tools={len(calls) or '-'} args={sum(len(i['arguments']) for i in calls)}")
                if aborted is None and pending is None and not any(i['name'] for i in calls):
                    # No frame ever finished the answer. Whether some text or
                    # usage arrived first is irrelevant to that: a `stop` is the
                    # upstream's own statement that the answer is complete, and
                    # inventing one here would turn "the stream stopped" into
                    # "the answer finished" — and bill for it. So everything
                    # that was not finished is a failure, including an answer
                    # that arrived whole followed by silence. A finished tool
                    # call is left to the loop as before: the call itself
                    # carries the intent, and the next iteration reads its own
                    # answer.
                    aborted = 'IncompleteStream'
                if aborted is None and pending is not None:
                    # The upstream finished. Put the metering on the frame the
                    # client stops at, whichever frame it arrived in, so a
                    # `usage` reported separately is neither lost nor turned
                    # into a second terminal chunk.
                    if usage and not pending.get('usage'):
                        pending = {**pending, 'usage': usage}
                    if rsp.get('timings'):
                        pending = {**pending, 'timings': rsp['timings']}
                if aborted is None and pending is not None and len(content) > forwarded:
                    # The turn finished and the tail was classified above: send
                    # it now, on its own frame, rather than dropping it. A
                    # client that concatenates deltas ends with the same text
                    # whether or not a content rule is configured.
                    yield {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': content[forwarded:]}, 'finish_reason': None}]}
                    forwarded = len(content)
                if aborted is not None:
                    # The turn has no answer: whether the bytes were cut off or
                    # this layer refused them, say so on the wire, do not bill
                    # it, and do not write it into the session as if the user
                    # had been answered.
                    #
                    # A streamed upstream reports `usage` only in its final
                    # frame, so a failure mid-answer leaves no token count to
                    # report: the upstream read the prompt and this layer cannot
                    # measure how much of the answer it sent. Nothing is charged,
                    # and the frame carries no invented number for it.
                    yield failureChunk(aborted, refused)
                    return
            else:
                httpRsp = await CLIENT.post(url+'/v1/chat/completions', headers=headers, json=req)
                # A reachable upstream answering 4xx/5xx is a failure of *this
                # turn*, not a bare 500 from here: `raise_for_status` surfaces it
                # as the same `502 upstream_unavailable` envelope an unreachable
                # host gets. Checked before the body is parsed, since an error
                # body has no `choices`.
                httpRsp.raise_for_status()
                if req['messages'][-1]['role'] == 'user':
                    yield httpRsp.headers
                try:
                    rsp: ChatResponse = httpRsp.json()
                    message = rsp['choices'][0]['message']
                except (JSONDecodeError, ValueError, KeyError, IndexError, TypeError):
                    # `200` with a web page or a health document is a `MODEL`
                    # pointed at the wrong service, not an empty answer.
                    raise HTTPException(502, 'upstream response invalid')
                if logFull():
                    print(rsp)
                elif not logOff():
                    print('answer:', summarize(rsp))
                # Flattened for the same reason as the streamed path (see the
                # note there). On this path the list used to be handed back to
                # the caller verbatim and stored as a list in a string column,
                # so the answer looked like success while its thinking field was
                # a type this layer does not promise.
                reasoning_content = answerContentText(message.get('reasoning_content')) if message.get('reasoning_content') is not None else ''
                if message.get('reasoning_content') is not None:
                    message['reasoning_content'] = reasoning_content
                # Scrubbing the answer means putting the scrubbed text back into
                # the reply, not only into the copy this layer keeps. The two
                # used to diverge on a JSON turn: `content` was scrubbed for the
                # classifier and for history, and `rsp` was then yielded as the
                # upstream sent it, so the caller received the matched text while
                # README promised the answer was rewritten. The streamed path had
                # the same class of bug from the other direction (a match split
                # across deltas); both are covered by S10 now.
                # The same shape on the JSON path, where it was a bare 500 that
                # the caller could not read as anything. `answerContentText`
                # returns the text for the legal parts shape and refuses the
                # rest as `502 upstream response invalid`, before the charge.
                rawContent = answerContentText(message.get('content'))
                content = _SAFE_RE.sub('', rawContent)
                if message.get('content') is not None:
                    message['content'] = content
                await safeChk(content)
                if tool_calls := message.get('tool_calls'):
                    # Every call in the answer, not only `[0]`. A call without
                    # a `function.name` is dropped: it names nothing this
                    # layer can dispatch, and answering it would invent a
                    # exchange the model never asked for.
                    calls = [{
                        'id': tool.get('id') or '',
                        'name': function.get('name') or '',
                        'arguments': function.get('arguments') or '',
                    } for tool in tool_calls if isinstance(tool, dict)
                        and isinstance(function := tool.get('function'), dict) and function.get('name')]
                    if not calls:
                        # A `tool_calls` answer with nothing usable in it names
                        # no function, so this turn has no answer and nothing
                        # to run: that is a `MODEL` that does not speak the
                        # protocol, the same class as one answering with a web
                        # page. Refused before the charge, like the parse
                        # failure above.
                        raise HTTPException(502, 'upstream response invalid')
            # A streamed fragment can open a slot and never name it — the empty
            # frames some upstreams send between real ones. Such a call cannot
            # be run and must not be listed on the assistant message either: a
            # continuation that names a call without answering it is rejected
            # by a strict upstream.
            calls = [i for i in calls if i['name']]
            # A streamed turn keeps its metering in `usage`/`pending`, since the
            # frame that finished the answer need not be the frame that carried
            # the counts. The JSON path has both on the same object.
            timings = rsp.get('timings', Timings()) if not req.get('stream') else (pending or {}).get('timings', Timings())
            usage = usage if req.get('stream') else rsp.get('usage', Usage())
            predicted_n = timings.get('predicted_n', usage.get('completion_tokens', 0))
            prompt_n = timings.get('prompt_n', usage.get('prompt_tokens', usage.get('total_tokens', 0)-predicted_n))
            cost = (prompt_n*_PP_FAC + predicted_n)*MODEL[model].get('cost', 1.)
            addCost(userId, cost)
            await charge(userId, cost)
            totalCost += cost
            rsp['cost'] = totalCost
            if calls:
                # The assistant turn that asked, once, naming every call — an
                # OpenAI upstream rejects a continuation whose `tool` results do
                # not each answer a call listed on the assistant message.
                req['messages'].append(Message(
                    role='assistant',
                    content=message.get('content'),
                    tool_calls=[{
                        'id': i['id'],
                        'type': 'function',
                        'function': {'name': i['name'], 'arguments': i['arguments']},
                    } for i in calls],
                ))
                # Then one result per call, in the model's order. A tool that
                # could not run is a result the model must see, not an
                # exception that ends the turn: it can answer around it, and
                # the caller is told in the same shape a failed search uses.
                # The detail is the exception's *class*, never `format_exc()`:
                # a traceback quotes the host's paths and the command line,
                # which is exactly what a tool must not hand to a model the
                # caller is talking to.
                for call in calls:
                    try:
                        # An application tool is the caller's own function: it
                        # runs in the application, not here. Everything else is
                        # this layer's, and `runTool` refuses anything not in
                        # `TOOL`.
                        if call['name'] in appNames:
                            userMsg = await runAppTool(call['name'], call['arguments'], userId)
                        else:
                            userMsg = await runTool(call['name'], call['arguments'])
                    except Exception as exc:  # noqa: BLE001
                        print('tool failed:', call['name'], type(exc).__name__)
                        userMsg = dumps(
                            {'code': 'tool_failed', 'error': type(exc).__name__, 'stdout': '', 'stderr': ''},
                            separators=(',', ':'),
                        )
                    if call['name'] == 'search' and 'search' not in appNames and not searchInfo:
                        # A search answer is only attributable if the caller can
                        # see where it came from. The tool result is what the
                        # model reads; this is what the caller receives. A
                        # degraded search is reported as degraded, with no
                        # fabricated URL.
                        # `search` here is this deployment's own tool, because a
                        # caller tool named `search` is refused at admission
                        # whenever `SEARCH_URL` is set and is excluded above when
                        # it is not. The answer is still parsed defensively: a
                        # JSON array is legal JSON and has no `.get`, and it used
                        # to raise `AttributeError` here — after the charge, as a
                        # bare 500 the caller could not read as an error.
                        try:
                            found = loads(userMsg)
                        except (JSONDecodeError, ValueError):
                            found = None
                        if not isinstance(found, dict):
                            found = {'query': '', 'results': [], 'sourced': False, 'degraded': True, 'error': 'unparsable tool result'}
                        searchInfo = {'query': found.get('query', ''), 'sourced': bool(found.get('sourced'))}
                        if found.get('degraded'):
                            searchInfo['degraded'] = True
                            searchInfo['error'] = found.get('error')
                        searchSources = [{
                            'document': str(i.get('url') or ''),
                            'text': str(i.get('snippet') or ''),
                            'score': None,
                            'title': str(i.get('title') or ''),
                            'origin': 'search',
                        }for i in found.get('results') or [] if isinstance(i, dict)]
                    req['messages'].append(Message(role='tool', name=call['name'], tool_call_id=call['id'], content=userMsg))
                # A forced choice selects the first tool call, not every
                # internal continuation. Once the result is in the prompt,
                # let the model answer or choose a follow-up tool itself.
                choice = req.get('tool_choice')
                if choice == 'required' or (isinstance(choice, dict) and choice.get('type') == 'function'):
                    req['tool_choice'] = 'auto'
                continue
            # The turn is over. This is the only frame a caller sees as terminal,
            # and the only one carrying provenance.
            # Persist the exchange here, once, when the turn is over — not per
            # loop iteration. Writing it inside the loop stored the tool-calling
            # exchange under whatever role the last message had (a `tool`
            # message), and replaying that history later produced a `tool`
            # message with no `tool_call_id`, which a strict upstream rejects.
            exchange = DbMessage(
                user=userId,
                session=session,
                role='user',
                userMsg=storedMsg,
                reasoning_content=reasoning_content,
                content=content,
                cache_n=timings.get('cache_n', 0),
                prompt_n=prompt_n,
                predicted_n=predicted_n,
                cost=cost,
                prompt_ms=timings.get('prompt_ms', 0.),
                predicted_ms=timings.get('predicted_ms', 0.),
                # Several calls in one iteration are recorded as the
                # comma-joined names, which is what the column held before for
                # a single call. They are already in the assistant `tool_calls`
                # message replayed above; this is the operator's view.
                tool=', '.join(i['name'] for i in calls) if calls else '',
                arguments=dumps([{'name': i['name'], 'arguments': i['arguments']} for i in calls], separators=(',', ':')) if len(calls) > 1 else (calls[0]['arguments'] if calls else ''),
            )
            # Persist the copied prefix and its new turn in one write. A
            # separate task could commit the new turn ahead of its prefix.
            spawn(addMessages(*copies, exchange))
            # What the turn did with the request's own messages, once, on the
            # frame the caller treats as terminal. `used` counts the messages
            # this layer forwarded from the request body: 1 is the last user
            # message alone (the default), more means the caller's own history
            # came along, and a caller can compare it with what it sent. This
            # is a disclosure, not a refusal: dropping the caller's history is
            # the documented design when sessions are server-side, and a
            # request is not wrong for assuming an OpenAI-shaped proxy replays
            # it — it just has to be able to see that it did not.
            requestInfo = {'messages': requestCount, 'used': usedCount, 'carried': bool(carried)}
            if req.get('stream'):
                if pending is not None or retrieval is not None or searchInfo:
                    if pending is None:
                        # The upstream sent no terminal frame at all. Emit one
                        # well-formed chunk rather than a `choices: []` frame
                        # that strict OpenAI clients may reject.
                        pending = {'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]}
                    pending['sources'] = sources + searchSources
                    pending['request'] = requestInfo
                    if retrieval is not None:
                        pending['retrieval'] = retrieval
                    if searchInfo:
                        pending['search'] = searchInfo
                    yield pending
            else:
                if retrieval is not None or searchInfo:
                    rsp['sources'] = sources + searchSources
                    if retrieval is not None:
                        rsp['retrieval'] = retrieval
                    if searchInfo:
                        rsp['search'] = searchInfo
                rsp['request'] = requestInfo
                yield rsp
            break
    finally:
        MODEL[model]['instances'][url] += 1
        _LOCK[model].release()


async def embedding(userId: str, headers: dict[str, str], req: EmbeddingRequest, add=True) -> tuple[Headers, EmbeddingResponse]:
    model = req.get('model') or next((i for i, j in MODEL.items()if j.get('embedding')), '')
    if model not in MODEL:
        raise HTTPException(422, 'unsupport')
    user = await ensureUser(userId)
    if not hasQuota(user):
        raise HTTPException(422, 'no quota')
    if lock := _LOCK[model].acquire(addCost(userId)):
        await lock
    url = max([i for i, j in MODEL[model]['instances'].items()if j], key=lambda i: MODEL[model]['instances'][i])
    MODEL[model]['instances'][url] -= 1
    try:
        input = req['input']
        await safeChk(input if isinstance(input, str)else ''.join(input))
        input = req['input'] = list(chunkit(input, req.get('chunk', _CHUNK if add else 99999)))if isinstance(input, str)else input
        if logFull():
            print(url+'/v1/embeddings', req)
        elif not logOff():
            print(url+'/v1/embeddings', f"inputs={len(input)} dim={EMBEDDING_DIM} seed={bool(add)}")
        httpRsp = await CLIENT.post(url+'/v1/embeddings', headers=headers, json=req)
        # A `MODEL` entry pointing at something that is not an embedding server
        # is a common misconfiguration: the host answers `200` with a web page
        # or a health document. That used to reach `rsp['data']` and raise
        # `KeyError`, surfacing as a bare 500. It is an upstream that does not
        # speak the protocol, which is the same class as one that is down.
        httpRsp.raise_for_status()
        try:
            rsp: EmbeddingResponse = httpRsp.json()
            rsp['data'][0]['embedding']
        except (JSONDecodeError, ValueError, KeyError, IndexError, TypeError):
            raise HTTPException(502, 'upstream response invalid')
        if logFull():
            print(rsp)
        elif not logOff():
            print('embedding answer:', f"vectors={len(rsp['data'])}")
        rsp['model'] = model
        # `EMBEDDING_DIM` sizes the vector column and must equal the upstream's
        # output width. A mismatch used to be silent and paid for: the row was
        # rejected inside a detached task, so the caller saw `200` with a cost,
        # stored nothing, and every later retrieval returned `sources: []`.
        # Checked here, before the write and the charge, so a seed that cannot
        # be stored is refused and not billed.
        dims = {len(i['embedding']) for i in rsp['data'] if i.get('embedding') is not None}
        if dims and dims != {EMBEDDING_DIM}:
            got = ', '.join(map(str, sorted(dims)))
            raise HTTPException(422, f'embedding dimension mismatch: EMBEDDING_DIM is {EMBEDDING_DIM} but the model returned {got}')
        usage = rsp.get('usage', Usage())
        prompt_n = usage.get('prompt_tokens', usage.get('total_tokens', 0))
        cost = prompt_n*_PP_FAC*MODEL[model].get('cost', 1.)
        if add:
            # Stored before the reply and before the charge, not with `spawn`.
            # Two reasons. The caller's next request is allowed to retrieve
            # this document, and a detached write can still be in flight when
            # that request arrives — measured on PostgreSQL, a `200` seed
            # followed immediately by a chat turn returned `sources: []` while
            # the row landed a moment later. And the order makes the response
            # reconcilable: `200` means stored *and* charged, while a storage
            # failure means nothing was written and nothing was charged for the
            # seed, with the upstream cost absorbed by the operator. (The
            # upstream call did happen; only the caller is not billed for it.)
            try:
                await addEmbeddings([Embedding(
                    model=model,
                    document=req.get('document', ''),
                    embedding=i['embedding'],
                    text=j,
                    prompt_n=prompt_n,
                    cost=cost,
                )for i, j in zip(rsp['data'], input)])
            except Exception:
                # The detail goes to the log, not to the caller: a driver error
                # can carry a DSN, a table name, or a row the client never sent.
                # The caller gets a stable code it can branch on.
                print('embedding storage failed:', repr(format_exc()))
                raise HTTPException(502, 'embedding storage failed')
            rsp['stored'] = len(rsp['data'])
        await charge(userId, cost)
        rsp['cost'] = cost
        return httpRsp.headers, rsp
    finally:
        MODEL[model]['instances'][url] += 1
        _LOCK[model].release()


async def rerank(userId: str, headers: dict[str, str], req: RerankRequest) -> tuple[Headers, RerankResponse]:
    model = req.get('model') or next((i for i, j in MODEL.items()if j.get('rerank')), '')
    if model not in MODEL:
        raise HTTPException(422, 'unsupport')
    user = await ensureUser(userId)
    if not hasQuota(user):
        raise HTTPException(422, 'no quota')
    if lock := _LOCK[model].acquire(addCost(userId)):
        await lock
    url = max([i for i, j in MODEL[model]['instances'].items()if j], key=lambda i: MODEL[model]['instances'][i])
    MODEL[model]['instances'][url] -= 1
    try:
        if logFull():
            print(url+'/v1/rerank', req)
        elif not logOff():
            print(url+'/v1/rerank', f"documents={len(req.get('documents') or [])}")
        httpRsp = await CLIENT.post(url+'/v1/rerank', headers=headers, json=req)
        httpRsp.raise_for_status()
        try:
            rsp: RerankResponse = httpRsp.json()
            rsp['results']
        except (JSONDecodeError, ValueError, KeyError, TypeError):
            raise HTTPException(502, 'upstream response invalid')
        if logFull():
            print(rsp)
        elif not logOff():
            print('rerank answer:', f"results={len(rsp['results'])}")
        usage = rsp.get('usage', Usage())
        prompt_n = usage.get('prompt_tokens', usage.get('total_tokens', 0))
        cost = prompt_n*_PP_FAC*MODEL[model].get('cost', 1.)
        await charge(userId, cost)
        rsp['cost'] = cost
        return httpRsp.headers, rsp
    finally:
        MODEL[model]['instances'][url] += 1
        _LOCK[model].release()


def failureChunk(detail: str, refused: bool = False) -> ChatResponse:
    """The terminal chunk of a streamed turn that failed after its headers.

    A `200` was already sent, so the status line cannot be taken back. What is
    still under this layer's control is the last thing the client reads, and
    the OpenAI chunk schema leaves room: `finish_reason` is an open string, so
    `error` is carried there and is what a client branches on. It is
    deliberately not `stop`; a client that only looked at `finish_reason` for
    `stop` would otherwise hold a partial answer it cannot tell from a complete
    one. The body carries the same `error` object as the JSON envelope, with
    the class of the failure and no upstream address or upstream text.

    `refused` distinguishes this layer's own decision (a safety check that
    fired mid-answer) from an upstream failure: the client needs to know
    whether retrying could help, and the JSON path already reports the two as
    `content_filter` and `upstream_unavailable`.

    `cost` is `0.0` because a turn that was not answered is not billed here.
    An operator still absorbed the upstream read; that is the documented
    *one case where a failed turn still costs*, and it is not measurable from
    this side, so no number is invented for it.
    """
    return {
        'object': 'chat.completion.chunk',
        'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'error'}],
        'error': {
            'message': f'stream refused: {detail}' if refused else f'upstream stream failed: {detail}',
            'type': 'invalid_request_error' if refused else 'api_error',
            'code': 'content_filter' if refused else 'upstream_unavailable',
        },
        'cost': 0.0,
    }


async def safeChk(s: str):
    """Ask the optional classifier whether `s` may proceed; raise if not.

    A classifier that is down, answers a non-2xx, or answers a body without a
    boolean `safe` field is *not* a content refusal. It used to escape as a
    bare `500 text/plain` (an unhandled `HTTPError`, or a `KeyError` on a body
    with no `safe`), which reads to a caller as "this layer is broken" and to a
    user as nothing at all. It is reported as `502 upstream_unavailable`, the
    same envelope as a chat upstream that fails, so a client retries instead of
    telling its user their content was rejected.
    """
    if not _SAFE_MODEL:
        return
    try:
        httpRsp = await CLIENT.post(_SAFE_MODEL, json={'text': s})
        httpRsp.raise_for_status()
        body = httpRsp.json()
    except (HTTPError, JSONDecodeError, ValueError) as exc:
        print('safety classifier failed:', type(exc).__name__)
        raise HTTPException(502, 'upstream response invalid')
    # A body that is not an object carrying a boolean `safe` is a broken
    # classifier, not a verdict about this text. It used to escape as a bare
    # `500` (a `KeyError`/`AttributeError`), and reading it as "not true" would
    # be worse: a caller would be told its content was rejected while the
    # operator's endpoint was the thing that failed. The text is still blocked;
    # it is blocked as an outage, which is what a client should retry.
    if not isinstance(body, dict) or not isinstance(body.get('safe'), bool):
        print('safety classifier failed: no boolean `safe` field')
        raise HTTPException(502, 'upstream response invalid')
    if body['safe'] is not True:
        # Only an explicit `false` is a refusal. A classifier that stops
        # answering at all is handled above and never becomes a pass-through.
        raise HTTPException(422, 'unsafe')
