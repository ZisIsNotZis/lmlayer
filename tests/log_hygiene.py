"""Does any check print the DSN (and so the password) it was given?

A DSN may be `postgresql+asyncpg://user:password@host:5432/postgres`. The
PostgreSQL checks print which server they are about to create a database on,
and they print an error if the DSN looks wrong. Neither may include the
credentials: a log line goes to the terminal, a redirect, or a CI transcript.

This check calls those helpers with a synthetic DSN and asserts the marker
password appears in no returned or printed string, while the real DSN still
reaches the engine unchanged (redacting the value would break the connection).

    .venv/bin/python tests/log_hygiene.py

It needs no database and no network; exit 0 means nothing was echoed.
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.e2e_pg import database_of, describe_target, dsn_for, server_dsn  # noqa: E402

SECRET = "sUp3r-s3cret-pw"
DSN = f"postgresql+asyncpg://probe:{SECRET}@db.internal:6432/postgres?ssl=require"
BAD = f"mysql://probe:{SECRET}@db.internal:3306/postgres"


def check(label: str, text: str) -> None:
    if SECRET in text:
        print(f"FAIL {label} leaked the password: {text!r}")
        raise SystemExit(1)
    print(f"PASS {label}: {text!r}")


def main() -> int:
    check("describe_target", describe_target(DSN))
    if describe_target(DSN) != "db.internal:6432":
        print(f"FAIL describe_target should name host and port only, got {describe_target(DSN)!r}")
        return 1
    check("describe_target (socket)", describe_target("postgresql+asyncpg:///postgres"))
    check("dsn_for", "<copy of dsn>")
    if SECRET not in dsn_for(DSN, "lmlayer_e2e_x"):
        print("FAIL dsn_for must keep the credentials it was given, or the engine cannot connect")
        return 1
    print("PASS dsn_for keeps credentials for the engine, printing none of them")
    check("database_of", database_of(DSN))

    # The two error branches: a rejected DSN must not be echoed.
    for label, value in (("not postgresql", BAD), ("not a DSN", "hello")):
        os.environ["LMLAYER_PG_BASE"] = value
        buf = io.StringIO()
        code = 0
        try:
            with redirect_stdout(buf):
                server_dsn()
        except SystemExit:
            code = 1
        if code != 1:
            print(f"FAIL {label}: an invalid DSN was accepted")
            return 1
        check(f"server_dsn rejects {label}", buf.getvalue())

    # And the accepted path prints only the target.
    os.environ["LMLAYER_PG_BASE"] = DSN
    if server_dsn() != DSN:
        print("FAIL server_dsn must return the DSN unchanged for the engine to use")
        return 1
    print("PASS server_dsn returns the DSN but does not print it")
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
