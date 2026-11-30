"""Replay one private application behind an authenticated loopback gateway (POSIX)."""

import asyncio
from contextlib import asynccontextmanager
from hmac import compare_digest
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
import httpx
from openai import AsyncOpenAI
import uvicorn

from client_release import serve

TOKEN = "synthetic-layer-callback"
ACCOUNTS = {"fixture-alice-token": "alice", "fixture-bob-token": "bob"}
ORDERS = {"A-42": ("alice", "ready"), "B-17": ("bob", "shipped")}
SHIPPED_REPLY = "Order shipped. The parcel is on its way."
USAGE = {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
DEFINITION = {"type": "function", "function": {"name": "lookup", "parameters": {
    "type": "object", "properties": {"order": {"type": "string"}}, "required": ["order"]}}}
NAMED = {"type": "function", "function": {"name": "lookup"}}


def synthetic_services():
    model, callback = FastAPI(), FastAPI()
    executions, choices = [], []
    content_seen = asyncio.Event()

    @callback.post("/lookup")
    async def lookup(req: Request):
        if not compare_digest(req.headers.get("authorization", ""), f"Bearer {TOKEN}"):
            raise HTTPException(401)
        user = req.headers.get("x-lmlayer-user")
        if user not in ACCOUNTS.values():
            raise HTTPException(403)
        body = await req.json()
        args = json.loads(body["arguments"])
        assert body["name"] == "lookup" and set(args) == {"order"}
        order = args["order"]
        record = ORDERS.get(order)
        status = record[1] if record and record[0] == user else "unavailable"
        executions.append((user, order, status))
        return {"status": status}

    @model.post("/v1/chat/completions")
    async def answer(req: Request):
        body = await req.json()
        assert "authorization" not in req.headers and "x-user-id" not in req.headers
        choices.append(body.get("tool_choice"))
        last = body["messages"][-1]
        if last["role"] == "tool":
            assert body["tool_choice"] == "auto"
            status = json.loads(last["content"])["status"]
            text = SHIPPED_REPLY if status == "shipped" else f"Order {status}."
            payload, stop = {"content": text}, "stop"
        else:
            assert body["tools"] == [DEFINITION]
            order = last["content"].removeprefix("Look up order ").removesuffix(".")
            call = {"id": "lookup-1", "type": "function", "function": {
                "name": "lookup", "arguments": json.dumps({"order": order})}}
            payload, stop = {"tool_calls": [call]}, "tool_calls"
        common = {"id": "gateway-fixture", "created": 1, "model": "fake"}
        if not body.get("stream"):
            return {**common, "object": "chat.completion", "usage": USAGE, "choices": [
                {"index": 0, "message": {"role": "assistant", **payload}, "finish_reason": stop}]}

        async def events():
            if stop == "tool_calls":
                payload["tool_calls"][0]["index"] = 0
            for delta, finish, usage in ((payload, None, {}), ({}, stop, {"usage": USAGE})):
                frame = {**common, **usage, "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                yield "data: " + json.dumps(frame) + "\n\n"
                if stop == "stop" and delta:
                    # The client must see text before the model can finish.
                    await asyncio.wait_for(content_seen.wait(), 3)
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return model, callback, executions, choices, content_seen


@asynccontextmanager
async def private_proxy(app):
    # The socket filesystem may differ from the checkout (e.g. a mounted drive).
    with TemporaryDirectory(prefix="lmlayer-gateway-", dir="/tmp") as directory:
        path = os.path.join(directory, "proxy.sock")
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(path)
            os.chmod(path, 0o600)
            listener.listen(20)
            server = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=2))
            task = asyncio.create_task(server.serve(sockets=[listener]))
            try:
                async with asyncio.timeout(3):
                    while not server.started:
                        await asyncio.sleep(.01)
                assert os.stat(directory).st_mode & 0o077 == 0
                assert os.stat(path).st_mode & 0o777 == 0o600
                yield path
            finally:
                server.should_exit = True
                await asyncio.wait_for(task, 4)


def gateway_for(proxy):
    gateway = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @gateway.post("/v1/chat/completions")
    @gateway.get("/v1/usage")
    async def forward(req: Request):
        scheme, _, token = req.headers.get("authorization", "").partition(" ")
        user = ACCOUNTS.get(token) if scheme.lower() == "bearer" else None
        if not user:
            raise HTTPException(401)
        # Allowlist, not merge: even a legacy client identity hint is ignored.
        headers = {"x-user-id": user}
        if req.method == "POST":
            headers["content-type"] = "application/json"
        rsp = await proxy.send(proxy.build_request(req.method, req.url.path, headers=headers,
                                                  content=await req.body()), stream=True)

        async def relay():
            try:
                async for data in rsp.aiter_bytes():
                    yield data
            finally:
                await rsp.aclose()

        return StreamingResponse(relay(), status_code=rsp.status_code,
                                 headers={"content-type": rsp.headers["content-type"]})

    return gateway



@asynccontextmanager
async def authenticated_gateway(path):
    async with httpx.AsyncClient(
        base_url="http://lmlayer", transport=httpx.AsyncHTTPTransport(uds=path),
        trust_env=False, timeout=6,
    ) as proxy, serve(gateway_for(proxy)) as url, httpx.AsyncClient(trust_env=False, timeout=6) as http:
        # Both clients send the same ordinary legacy hint. Only their login differs.
        hint = {"x-user-id": "legacy-default"}
        clients = [AsyncOpenAI(base_url=url + "/v1", api_key=token, http_client=http,
                               default_headers=hint, max_retries=0) for token in ACCOUNTS]
        yield url, http, hint, clients


async def write_turns(clients, executions, choices, content_seen):
    alice, bob = clients

    async def turn(client, order, stream=False):
        res = await client.chat.completions.create(
            model="fake", messages=[{"role": "user", "content": f"Look up order {order}."}],
            extra_body={"session": "orders"}, tools=[DEFINITION],
            tool_choice="required" if stream else NAMED, stream=stream,
            **({"stream_options": {"include_usage": True}} if stream else {}),
        )
        if not stream:
            assert res.choices[0].finish_reason == "stop"
            return res.choices[0].message.content
        async with res:
            chunks = []
            async for chunk in res:
                chunks.append(chunk)
                if any(item.delta.content for item in chunk.choices):
                    content_seen.set()
        items = [item for chunk in chunks for item in chunk.choices]
        assert [item.finish_reason for item in items if item.finish_reason] == ["stop"]
        return "".join(item.delta.content or "" for item in items)

    assert await turn(alice, "A-42") == "Order ready."
    assert await turn(bob, "B-17", stream=True) == SHIPPED_REPLY
    assert await turn(bob, "A-42") == "Order unavailable."
    assert executions == [("alice", "A-42", "ready"), ("bob", "B-17", "shipped"),
                          ("bob", "A-42", "unavailable")], executions
    assert choices == [NAMED, "auto", "required", "auto", NAMED, "auto"], choices
    print("PASS authenticated JSON and SSE: unbuffered SSE, one callback per turn, order scope enforced")


async def read_state(url, http, hint, clients, executions, choices):
    expected = [("alice", ["Look up order A-42."], 86),
                ("bob", ["Look up order B-17.", "Look up order A-42."], 72)]
    for client, (user, texts, quota) in zip(clients, expected, strict=True):
        history = await client.chat.completions.create(model="fake", messages=[], extra_body={"session": "orders"})
        assert [m["content"] for m in history.messages if m["role"] == "user"] == texts
        rsp = await http.get(url + "/v1/usage", headers={**hint, "authorization": f"Bearer {client.api_key}"})
        usage = rsp.raise_for_status().json()
        assert (usage["user"], usage["quota"]) == (user, quota), usage
    assert len(choices) == 6 and len(executions) == 3  # free history and usage reads
    print("PASS same client identity hint and session ID: separate histories and balances (86, 72)")


async def main():
    model, callback, executions, choices, content_seen = synthetic_services()
    async with serve(model) as backend, serve(callback) as callback_url:
        os.environ["MODEL"] = json.dumps({"fake": {"cost": 1, "instances": {backend: 1}}})
        os.environ["APP_TOOL_URL"] = callback_url + "/lookup"
        os.environ["APP_TOOL_TOKEN"] = TOKEN
        from app import app

        async with private_proxy(app) as path, authenticated_gateway(path) as gateway:
            await write_turns(gateway[-1], executions, choices, content_seen)
            await read_state(*gateway, executions, choices)

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    scratch = root / ".tmp"
    scratch.mkdir(exist_ok=True)
    sys.path.insert(0, str(root))
    settings = {"TOOL": "", "SEARCH_URL": "", "SAFE_RE": "(?!)", "EMBEDDING": "0", "DEFAULT_QUOTA": "100",
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "EMBEDDING_DIM": "4", "DB": ""}
    with TemporaryDirectory(prefix="application-gateway.", dir=scratch) as directory, patch.dict(
        os.environ, settings, clear=True,
    ):
        os.chdir(directory)
        asyncio.run(main())
