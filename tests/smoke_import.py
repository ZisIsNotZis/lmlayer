"""Smoke test: import the app and assert the OpenAI-compatible surface exists.

No database or model server is contacted (the SQLAlchemy engine is lazy), and
no credential is needed: with `DB` unset the in-memory backend is used.

    python tests/smoke_import.py
    # or, from anywhere, without installing the package:
    .venv/bin/python tests/smoke_import.py

The repository root is added to `sys.path` so the check works from a clean
checkout with no `pip install -e .` step.

Exit code 0 = the service imports and serves the OpenAI-compatible endpoints
this layer exists to provide.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.pop("DB", None)  # documented default: in-memory backend
os.environ.setdefault("MODEL", "{}")
os.environ.setdefault("TOOL", "")

import app  # noqa: E402

REQUIRED = {"/v1/chat/completions", "/v1/embeddings", "/v1/rerank", "/v1/usage"}
paths = {getattr(r, "path", "") for r in app.app.routes}
missing = REQUIRED - paths
if missing:
    sys.exit(f"missing required routes: {sorted(missing)}")
print("OK: OpenAI-compatible surface present ->", sorted(REQUIRED))
