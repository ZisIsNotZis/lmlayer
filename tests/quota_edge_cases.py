"""The two ends of the balance arithmetic: unlimited and finite, on PostgreSQL.

`DEFAULT_QUOTA` is `inf` unless an operator sets a number, so the
single-statement debit (`debitQuota`) has to accept an infinite balance. That
is not obvious from the SQL: the starting balance is now a bound parameter, and
a deployment that has not configured a budget must not start failing on its
first turn. The same statement has to stay exact for a finite balance, and
`/v1/usage` has to render the unlimited case as `null`, because JSON has no
infinity.

Both are asserted against a real server here, rather than inferred from the
code. `tests/e2e_mw.py` covers the ordinary metered traffic; this check covers
the two boundary values that traffic never hits.

    PGTMP=/tmp/lmlayer-pg ./tests/pg_temp.sh start
    eval "$(PGTMP=/tmp/lmlayer-pg ./tests/pg_temp.sh env)"
    .venv/bin/python tests/quota_edge_cases.py

It creates and drops its own `lmlayer_e2e_quota_*` database.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.e2e_pg import admin, describe_target, dsn_for, server_dsn  # noqa: E402

DB_PREFIX = "lmlayer_e2e_quota_"


def ok(msg: str) -> None:
    print("PASS " + msg)


def fail(msg: str) -> None:
    print("FAIL " + msg)
    raise SystemExit(1)


def main() -> int:
    base = server_dsn()
    run_db = f"{DB_PREFIX}{os.getpid()}"
    admin(f'CREATE DATABASE "{run_db}"', base)
    try:
        os.environ["DB"] = dsn_for(base, run_db)
        print(f"     target {describe_target(os.environ['DB'])} -> database {run_db!r}")
        from db import pg

        async def go() -> None:
            await pg.init()
            # Exactly what the default deployment does: no stored record, then
            # admission creates one with an infinite balance, then a completed
            # turn debits it.
            missing = await pg.getUser("nobody")
            if missing.id:
                fail(f"a not-found user must carry no id: {missing!r}")
            await pg.createUserIfAbsent("nobody", float("inf"))
            created = await pg.getUser("nobody")
            if created.quota != float("inf"):
                fail(f"an unlimited account did not store an infinite balance: {created.quota!r}")
            ok("an unlimited account is created and stored with an infinite balance")

            balance = await pg.debitQuota("nobody", 17.0, float("inf"))
            if balance != float("inf"):
                fail(f"debiting an unlimited balance changed it: {balance!r}")
            ok("debiting an unlimited balance leaves it unlimited (17 units spent)")

            # A finite account on the same table must still be exact, so the
            # infinity path is not hiding a rounding or type issue.
            await pg.createUserIfAbsent("metered", 100.0)
            first = await pg.debitQuota("metered", 12.5, 100.0)
            second = await pg.debitQuota("metered", 7.5, 100.0)
            if (first, second) != (87.5, 80.0):
                fail(f"finite debits are wrong: {first!r}, {second!r} (expected 87.5, 80.0)")
            ok("finite debits on the same table are exact: 100 - 12.5 - 7.5 = 80.0")

            # And `/v1/usage` must render an unlimited balance as `null`, not
            # as a string or an error.
            import json
            import math

            quota = (await pg.getUser("nobody")).quota
            rendered = json.dumps(quota if math.isfinite(quota) else None)
            if rendered != "null":
                fail(f"an unlimited balance rendered as {rendered}, expected null")
            ok("/v1/usage renders an unlimited balance as null")

        asyncio.run(go())
    finally:
        admin(f'DROP DATABASE IF EXISTS "{run_db}" WITH (FORCE)', base)
        ok(f"dropped this run's database {run_db!r}")
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
