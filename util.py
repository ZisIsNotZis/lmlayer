"""Utility helpers used across the codebase.

Includes a tiny priority-lock helper and a simple chunk iterator for splitting text into fixed sizes.
"""

from asyncio import Future
from itertools import count
from os import getenv
from time import monotonic
from typing import Iterator

# How much of a request or an answer goes to the service log.
#
# `markers` (the default) prints what an operator needs to diagnose a turn and
# nothing a caller would not want in a log: which model, the upstream URL, the
# roles in order, how many messages and characters, token counts, the cost, and
# the class of any failure. `full` prints the request and the answer verbatim,
# which is what a developer wants locally and what a deployment must not have by
# accident: the request body carries the system prompt and the whole session
# history, so a verbatim log puts every caller's conversation in one file with
# no retention rule. `off` prints neither.
_LOG_BODY = getenv('LOG_BODY', 'markers').lower()


def logFull() -> bool:
    """Whether the service log may contain request and answer text."""
    return _LOG_BODY == 'full'


def logOff() -> bool:
    """Whether the service log should stay silent about turn content."""
    return _LOG_BODY == 'off'


def summarize(body: dict) -> str:
    """A request or answer in one line: shape, sizes and roles, never text.

    This is the default log line. It answers "did the turn reach the upstream,
    with what, and how big" without writing the prompt, the history, or the
    answer to disk. `roles` is the message kinds in order, which is what tells
    an operator whether history and retrieval were injected; character counts
    say how large it got without saying what it said.
    """
    msgs = body.get('messages') or []
    roles = [str(m.get('role', '')) for m in msgs]
    chars = sum(len(str(m.get('content') or '')) for m in msgs)
    parts = [f"msgs={len(msgs)}", f"chars={chars}", f"roles={'/'.join(roles)}"]
    if tools := body.get('tools'):
        parts.append(f"tools={len(tools)}")
    if body.get('stream'):
        parts.append('stream')
    if usage := body.get('usage'):
        parts.append(f"tokens={usage.get('prompt_tokens', usage.get('total_tokens'))}+{usage.get('completion_tokens')}")
    if 'cost' in body:
        parts.append(f"cost={body['cost']}")
    if body.get('choices'):
        parts.append(f"choices={len(body['choices'])}")
    return ' '.join(parts)
# on being overtaken, not on finishing: it does not end a turn already running
# and does not skip waiters already ahead.
_AGING = 1.0 / 60.0


class PriorityLock(list):
    """A lightweight priority-based semaphore where no waiter can be overtaken forever.

    When `acquire` is called, if capacity exists (`n>0`) it consumes one slot
    and returns immediately. Otherwise the caller is enqueued and receives a
    Future that will be resolved when capacity is released.

    Lower priority value wins; equal priorities are served in arrival order,
    because a monotonic sequence number breaks ties. Without it, two waiters
    with the same priority would raise `TypeError` when Python compared the
    `Future` objects.

    **Aging, because ordering is not fairness.** A strict "lowest cost first"
    queue never serves a high-cost waiter while cheaper arrivals keep coming,
    and the cost decay that was supposed to rescue it is far too slow to be the
    mechanism. Measured on this queue with the repository's own `_TIME_FAC`
    (`rc-verify/starvation.py`): one expensive turn queued behind a held slot,
    then three cheap turns — all three cheap turns were served first, and a 10x
    cost gap needed ~11 959 s of *complete silence* from the expensive caller to
    close. A caller who keeps using the service could therefore wait
    indefinitely: a livelock in the component the README calls fair scheduling,
    reachable by ordinary traffic, and the callers it hits are the ones who
    spend the most.

    So a waiter's key improves for as long as it waits: `priority * (1 -
    aging * waited)`, never below 0. A cheaper arrival still goes first, which
    is the point of the priority; a waiter passed over long enough eventually
    outranks anything *new*. What `1/aging` bounds is being overtaken, not
    finishing: the next released slot is very likely the aged waiter's, but the
    wait still lasts however long the turns already ahead of it take. Against
    the livelock above that is the whole difference — a heavy caller is delayed
    by the queue in front of it instead of indefinitely by new arrivals.

    The clock is `monotonic`, so a wall-clock jump cannot reorder the queue.
    Queue length is the number of turns waiting on one model, so a linear scan
    at release is cheaper than maintaining a heap that the aging would have to
    re-key anyway.
    """

    def __init__(self, n: int = 1, aging: float = _AGING) -> None:
        super().__init__()
        self.n = n
        self.aging = aging
        self._queue = count()

    def _key(self, priority: float, queued_at: float) -> float:
        """Effective ordering key; lower wins, and waiting is what lowers it."""
        waited = max(0.0, monotonic() - queued_at)
        return max(0.0, priority * (1.0 - self.aging * waited))

    def acquire(self, priority: float) -> None | Future:
        """Attempt to acquire a slot and return a Future if waiting is required."""
        if self.n:
            self.n -= 1
            return None
        future = Future()
        self.append([priority, next(self._queue), monotonic(), future])
        return future

    def release(self) -> None:
        """Release a slot to the waiter whose *current* effective key is best."""
        while self:
            # Ties keep arrival order: `seq` is consulted after the aged key.
            best = min(range(len(self)), key=lambda i: (self._key(self[i][0], self[i][2]), self[i][1]))
            _, _, _, future = self.pop(best)
            if not future.done():
                return future.set_result(None)
        self.n += 1


def chunkit(s: str, n=4096) -> Iterator[str]:
    """Yield successive chunks of `s` with maximum length `n`."""
    while s:
        yield s[:n]
        s = s[n:]
