"""A reachable OpenAI-shaped upstream that always fails. Test fixture only.

Exists to separate the two ways a deployment goes wrong, which the README
promises to distinguish and which is easy to conflate in code:

* the upstream cannot be reached (a wrong host or a dead server), and
* the upstream answers, but with an error.

Both must reach the caller as the same `502 upstream_unavailable` envelope, in
JSON and on a streamed turn; a bare `500 text/plain`, or a `200` followed by a
truncated body, is neither parseable nor actionable.

`FAIL_MODE=status` (default) answers `FAIL_STATUS`. `FAIL_MODE=html` answers
`200` with a non-OpenAI body, as a wrong `MODEL` host might.
"""

import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()

STATUS = int(os.environ.get("FAIL_STATUS", "503"))
MODE = os.environ.get("FAIL_MODE", "status")


@app.post("/v1/chat/completions")
async def chat(req: Request):
    # Read the body before answering. A server that replies without consuming
    # the request can close the connection with unread bytes, and the client
    # then reports a transport error instead of the status actually sent.
    await req.body()
    if MODE == "html":
        # The likeliest wrong `MODEL` host: something answering `200` that is
        # not a model at all. A health page, a status document, a web server's
        # index.
        from fastapi.responses import HTMLResponse

        return HTMLResponse("<html><body>Service is running</body></html>")
    return JSONResponse({"error": {"message": "model overloaded", "type": "server_error"}}, STATUS)


@app.get("/health")
async def health():
    return {"ok": True}
