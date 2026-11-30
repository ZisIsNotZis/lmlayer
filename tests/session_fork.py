"""Check ordinary session writes, forks and optional PostgreSQL readback."""

import asyncio
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi import FastAPI, Request
import httpx
from openai import AsyncOpenAI, UnprocessableEntityError
from client_release import serve

model=FastAPI()
seen=[]

@model.post("/v1/chat/completions")
async def reply(req: Request):
    body=await req.json()
    seen.append(body["messages"])
    return {"id":"session-fixture","object":"chat.completion","model":"fake","created":1,
            "choices":[{"index":0,"message":{"role":"assistant","content":"Saved."},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":4,"completion_tokens":3,"total_tokens":7}}

async def run(recover):
    async with serve(model) as backend:
        os.environ["MODEL"]=json.dumps({"fake":{"cost":1,"instances":{backend:1}}})
        from app import app
        async with serve(app) as proxy:
            async with httpx.AsyncClient(trust_env=False,timeout=5) as http:
                def client(user):
                    return AsyncOpenAI(base_url=proxy+"/v1",api_key="synthetic",http_client=http,max_retries=0,
                                       default_headers={"x-user-id":user})
                async def turn(c,text,session,**fields):
                    return await c.chat.completions.create(model="fake",messages=[{"role":"user","content":text}],
                                                         extra_body={"session":session,**fields})
                async def inspect(c,session):
                    got=await c.chat.completions.create(model="fake",messages=[],extra_body={"session":session})
                    return got.request, [m["content"] for m in got.messages if m["role"]=="user"]
                async def quota(user):
                    r=await http.get(proxy+"/v1/usage",headers={"x-user-id":user})
                    r.raise_for_status()
                    return r.json()["quota"]
                alice,bob=client("alice-fixture"),client("bob-fixture")
                if recover:
                    assert (await inspect(alice,7))[1]==["Keep the first itinerary.","Save the museum."]
                    assert (await inspect(bob,"7"))[1]==["Build another itinerary."]
                    assert (await inspect(alice,"42"))[1]==["Keep the first itinerary.","Save the museum.","Try the train."]
                    assert await quota("alice-fixture")==79 and await quota("bob-fixture")==93
                    assert not seen
                    print("Fresh proxy process: both users, source, branch and exact balances persisted")
                    return
                await turn(alice,"Keep the first itinerary.",7)
                await turn(alice,"Save the museum.","7")
                await turn(bob,"Build another itinerary.","7")
                original,alice_text=await inspect(alice,7)
                _,bob_text=await inspect(bob,7)
                assert alice_text==["Keep the first itinerary.","Save the museum."],alice_text
                assert bob_text==["Build another itinerary."],bob_text
                assert original["used"]==4
                assert await quota("alice-fixture")==86 and await quota("bob-fixture")==93
                assert len(seen)==3
                print("POST numeric 7 and text 7 share one ordered session; other account and free reads verified")
                await turn(alice,"Try the train.","7",sessionFork=42)
                saved,alice_text=await inspect(alice,"7")
                forked,branch_text=await inspect(alice,42)
                assert alice_text==["Keep the first itinerary.","Save the museum."],alice_text
                assert branch_text==["Keep the first itinerary.","Save the museum.","Try the train."],branch_text
                assert saved["used"]==4 and forked["used"]==6
                assert await quota("alice-fixture")==79 and await quota("bob-fixture")==93 and len(seen)==4
                print("Numeric fork target 42: source preserved and both copied turns precede the new turn")
                try:
                    await turn(alice,"Try the bus.",42,sessionFork="42")
                except UnprocessableEntityError as exc:
                    assert exc.body["code"]=="invalid_session_fork",exc.body
                else:
                    raise AssertionError("same-session fork must not be accepted")
                assert await quota("alice-fixture")==79 and len(seen)==4
                assert (await inspect(alice,"42"))[1]==branch_text
                print("Same-session mistake: structured error, no debit and no duplicated messages")

if __name__=="__main__":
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
        "DB": os.environ.get("DB", ""),
    }
    with TemporaryDirectory(prefix="first-application.", dir=scratch) as directory:
        with patch.dict(os.environ, options, clear=True):
            os.chdir(directory)
            asyncio.run(run(sys.argv[1:] == ["read"]))
