"""Verify a normal, application-owned order callback using the OpenAI SDK."""

import asyncio, json, os, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from client_release import serve
import httpx
from openai import AsyncOpenAI

upstream, callback = FastAPI(), FastAPI()
choices, executions = [], []
usage = {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}
args = '{"order":"A-42"}'
tool = {"name": "lookup", "arguments": args}

@callback.post("/lookup")
async def lookup(req: Request):
    assert req.headers["authorization"] == "Bearer local-callback-fixture"
    assert req.headers["x-lmlayer-user"] == "fixture-choice"
    body = await req.json()
    assert body == tool, body
    executions.append(body)
    return {"status": "ready"}

@upstream.post("/v1/chat/completions")
async def answer(req: Request):
    request = await req.json()
    choices.append(request.get("tool_choice"))
    responses = [m for m in request["messages"] if m["role"] == "tool"]
    if responses:
        assert request["tool_choice"] == "auto"
        assert json.loads(responses[-1]["content"]) == {"status": "ready"}, responses
        payload = {"role": "assistant", "content": "Order ready."}
        stop = "stop"
    else:
        call = {"id": "lookup-42", "type": "function", "function": tool}
        payload = {"role": "assistant", "content": None, "tool_calls": [call]}
        stop = "tool_calls"
    common = {"id": "fixture-42", "created": 1, "model": "fake"}
    if not request.get("stream"):
        return {**common, "object": "chat.completion", "usage": usage,
            "choices": [{"index": 0, "message": payload, "finish_reason": stop}]}
    async def events():
        if not responses:
            payload["tool_calls"][0]["index"] = 0
        for delta, finish, account in ((payload, None, {}), ({}, stop, {"usage": usage})):
            frame = {**common, **account, "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            yield "data: " + json.dumps(frame) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")

async def main():
    async with serve(upstream) as backend, serve(callback) as callback_url:
        os.environ["MODEL"] = json.dumps({"fake": {"cost": 1, "instances": {backend: 1}}})
        os.environ["APP_TOOL_URL"] = callback_url + "/lookup"
        os.environ["APP_TOOL_TOKEN"] = "local-callback-fixture"
        from app import app
        async with serve(app) as proxy, httpx.AsyncClient(trust_env=False, timeout=6) as http:
            client = AsyncOpenAI(base_url=proxy + "/v1", api_key="synthetic", http_client=http, max_retries=0)
            headers = {"x-user-id": "fixture-choice"}
            definition = {"type": "function", "function": {"name": "lookup", "parameters": {
                "type": "object", "properties": {"order": {"type": "string"}}, "required": ["order"]}}}
            named = {"type": "function", "function": {"name": "lookup"}}
            for choice, stream in ((named, False), ("required", True)):
                choices.clear()
                executions.clear()
                try:
                    res = await client.chat.completions.create(model="fake", messages=[{"role": "user", "content": "Check order A-42."}],
                        tools=[definition], tool_choice=choice, stream=stream, extra_headers=headers,
                        **({"stream_options": {"include_usage": True}} if stream else {}))
                except Exception:
                    print("ordinary fixture received choices:", choices, "callback count:", len(executions))
                    raise
                if stream:
                    content, stops = [], 0
                    async for chunk in res:
                        for item in chunk.choices:
                            content.append(item.delta.content or "")
                            stops += item.finish_reason == "stop"
                    assert "".join(content) == "Order ready." and stops == 1, (content, stops)
                else:
                    assert res.choices[0].message.content == "Order ready."
                assert choices == [choice, "auto"] and len(executions) == 1
                print(("SSE" if stream else "JSON") + ": forced first choice, one callback, continuation auto, final reply")
            q = await http.get(proxy + "/v1/usage", headers=headers)
            assert q.json()["quota"] == 72, q.json()
            print("28 tokens charged across four ordinary upstream turns")

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    scratch = root / ".tmp"
    scratch.mkdir(exist_ok=True)
    sys.path.insert(0, str(root))
    options = {
        "TOOL": "",
        "SAFE_RE": "(?!)",
        "EMBEDDING": "0",
        "DEFAULT_QUOTA": "100",
        "OPENBLAS_NUM_THREADS": "1",
        "EMBEDDING_DIM": "4",
        "DB": "",
    }
    with TemporaryDirectory(prefix="first-application.", dir=scratch) as directory:
        with patch.dict(os.environ, options, clear=True):
            os.chdir(directory)
            asyncio.run(main())
