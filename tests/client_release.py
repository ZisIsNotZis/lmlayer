"""Exercise ordinary loopback client lifecycle and local retrieval.

Run `python tests/client_release.py` from the repository root after installing
requirements.txt. All configuration is synthetic. No external model is used.
"""

import asyncio
from contextlib import asynccontextmanager, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse


def frame(data):
    return "data: " + json.dumps(data) + "\n\n"


def delta(text, finish=None):
    return {"model": "qwen", "choices": [{"delta": {"content": text}, "finish_reason": finish}]}


usage = {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
closed = asyncio.Event()
upstream = FastAPI()


@upstream.post("/v1/chat/completions")
async def produce(req: Request):
    body = await req.json()
    message = body["messages"][-1]["content"]
    if message == "Before reply":
        return JSONResponse({"error": "fixture temporarily unavailable"}, 503)
    if not body.get("stream"):
        return {"model": "qwen", "choices": [{"message": {"role": "assistant", "content": "Fixture answer."}, "finish_reason": "stop"}], "usage": usage}

    async def stream():
        if message == "Leave early":
            try:
                yield frame(delta("A plain locally streamed answer. " * 3))
                await asyncio.sleep(12)
            finally:
                closed.set()
        elif message == "End early":
            yield frame(delta("Partial fixture answer that stops early."))
        else:
            yield frame(delta("Fixture answer."))
            yield frame({**delta("", "stop"), "usage": usage})
            yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


@asynccontextmanager
async def serve(app):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(20)
    address = f"http://127.0.0.1:{listener.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", timeout_graceful_shutdown=2))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        async with asyncio.timeout(3):
            while not server.started:
                await asyncio.sleep(.01)
        yield address
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 4)
        listener.close()


def body(message, stream=False):
    return {"model": "qwen", "messages": [{"role": "user", "content": message}], "stream": stream, "stream_options": {"include_usage": True}, "embedding": 0}


@upstream.post("/v1/embeddings")
async def embed(req: Request):
    data = await req.json()
    inputs = data["input"]
    return {"model": "embed", "data":[{"index":i,"embedding":[1,0,0,0]} for i,_ in enumerate(inputs)],
            "usage":{"prompt_tokens":2,"total_tokens":2}}

@upstream.post("/v1/rerank")
async def rerank(req: Request):
    data=await req.json()
    return {"model":"ranking","results":[{"index":0,"relevance_score":0.9}],
            "usage":{"prompt_tokens":3,"total_tokens":3}}


async def run():
    async with serve(upstream) as model:
        route = {"cost": 1, "instances": {model: 1}}
        os.environ["MODEL"] = json.dumps({
            "qwen": {**route, "chat": True},
            "embed": {**route, "embedding": True, "chat": False},
            "ranking": {**route, "rerank": True, "chat": False},
        })
        from app import app
        async with serve(app) as proxy:
            async with httpx.AsyncClient(base_url=proxy, headers={"x-user-id": "visitor"}, timeout=4, trust_env=False) as client:
                path = "/v1/chat/completions"

                async def quota():
                    r = await client.get("/v1/usage")
                    r.raise_for_status()
                    return r.json()["quota"]

                pre = await quota()
                first = await client.post(path, json=body("Before reply"))
                assert first.status_code == 502 and first.json()["error"]["code"] == "upstream_unavailable"
                assert await quota() == pre
                print("Before reply failure: structured 502, no debit")
                interrupted = await client.post(path, json=body("End early", True))
                assert interrupted.status_code == 200 and "upstream_unavailable" in interrupted.text
                assert "[DONE]" not in interrupted.text
                assert await quota() == pre
                print("Incomplete stream: structured failure, no success terminator, no debit")
                async with client.stream("POST", path, json=body("Leave early", True)) as active:
                    async for line in active.aiter_lines():
                        if line.startswith("data: ") and "locally streamed" in line:
                            break
                    else:
                        raise AssertionError("No partial content before closing the client transport")
                async with asyncio.timeout(3):
                    await closed.wait()
                assert await quota() == pre
                normal = await client.post(path, json=body("Continue", True))
                assert "Fixture answer." in normal.text and "[DONE]" in normal.text
                assert await quota() == pre - 7
                print("Actual client disconnect: upstream closed, same account recovered, next streamed answer debited 7")

                post_recovery = await quota()
                seed_cost = 0
                for document, text in (
                    ("manual-a", "WARRANTY APRICOT FIXTURE"),
                    ("manual-b", "DELIVERY PERIWINKLE FIXTURE"),
                    ("manual-c", "PAYMENTS INDIGO FIXTURE"),
                ):
                    response = await client.post(
                        "/v1/embeddings", json={"model": "embed", "input": text, "document": document}
                    )
                    response.raise_for_status()
                    seed_cost += response.json()["cost"]

                reply = await client.post(path, json={**body("OPERATOR JUNIPER FIXTURE"), "embedding": 3})
                reply.raise_for_status()
                answer = reply.json()
                assert answer["retrieval"]["reranked"] and answer["retrieval"]["candidates"] == 3
                assert [(source["document"], source["origin"]) for source in answer["sources"]] == [
                    ("manual-a", "seeded")
                ]
                assert post_recovery - await quota() == seed_cost + answer["cost"]
                print("Seeded retrieval and reranking returned provenance and reconciled with quota")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    options = {
        "OPENBLAS_NUM_THREADS": "1",
        "TOOL": "",
        "DEFAULT_QUOTA": "100",
        "SAFE_RE": "(?!)",
        "EMBEDDING_DIM": "4",
    }
    output = StringIO()
    with patch.dict(os.environ, options, clear=True), redirect_stdout(output):
        asyncio.run(run())
    logs = output.getvalue()
    for text in (
        "OPERATOR JUNIPER FIXTURE",
        "WARRANTY APRICOT FIXTURE",
        "DELIVERY PERIWINKLE FIXTURE",
        "PAYMENTS INDIGO FIXTURE",
        "A plain locally streamed answer.",
    ):
        assert text not in logs
    assert "msgs=" in logs and "rerank answer:" in logs
    print(logs, end="")
    print("Default log retained metadata without conversation or retrieval text")
