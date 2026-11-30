"""Postgres storage backend using SQLAlchemy Async engine.

This module provides helpers to initialize the DB schema and perform basic
CRUD/lookup operations for users, messages and embeddings. Functions either
return results or schedule writes via coroutine wrappers.
"""

from .common import *
from typing import Coroutine
from sqlalchemy import select, delete, text
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from os import environ

_ENGINE = create_async_engine(environ['DB'])
# `expire_on_commit=False` is required, not stylistic. With the default, every
# attribute of an object is expired when its session commits, so reading a
# value afterwards on the now-detached instance raises `DetachedInstanceError`.
# `charge()` returns `user.quota` after `commit()` and `ensureUser()` returns
# the `User` itself, so both fail — a `500` on the first metered turn, visible
# only against a real PostgreSQL.
_MAKER = async_sessionmaker(_ENGINE, expire_on_commit=False)
# Arbitrary constant: one lock serializing schema creation across processes.
_INIT_LOCK_KEY = 0x2A1_5C4E


async def init():
    """Initialize Postgres schema and required extensions/indexes.

    Ensures pgvector extension is available and creates tables and HNSW index used for nearest-neighbor searches.

    Every worker process runs this at startup, so the DDL has to be safe when
    several run it at once. `IF NOT EXISTS` is not enough: measured with two
    `gunicorn` workers on one fresh database, both executed
    `CREATE EXTENSION IF NOT EXISTS vector` and the loser failed with
    `duplicate key value violates unique constraint "pg_extension_name_index"`,
    which aborts worker startup and takes the whole master down. A PostgreSQL
    advisory lock held for the whole block serializes the check-and-create
    across processes, which is what `IF NOT EXISTS` alone cannot do.
    """
    async with _ENGINE.begin() as connection:
        await connection.exec_driver_sql(f'SELECT pg_advisory_xact_lock({_INIT_LOCK_KEY});')
        await connection.exec_driver_sql('CREATE EXTENSION IF NOT EXISTS vector;')
        await connection.run_sync(Base.metadata.create_all)
        # The table is `embedding{EMBEDDING_DIM}` (`embedding64` in the e2e
        # config, `embedding1024` by default). A bare `embedding` made `init()`
        # fail on a fresh database, i.e. on every first production start.
        #
        # `CREATE INDEX IF NOT EXISTS` requires an index *name*; without one
        # PostgreSQL rejects the whole statement (`syntax error at or near
        # "ON"`), so naming the table alone did not make `init()` work on a
        # fresh database. Measured against PostgreSQL 18.6 + pgvector 0.8.7.
        # Naming the index also makes a restart idempotent.
        await connection.exec_driver_sql(f'CREATE INDEX IF NOT EXISTS {Embedding.__tablename__}_hnsw ON {Embedding.__tablename__} USING hnsw(embedding vector_ip_ops);')


async def _set(*o):
    """Batch-insert provided ORM objects into the database and commit.

    Small helper used by the public wrappers which return coroutines for background scheduling.
    """
    async with _MAKER() as session:
        session.add_all(o)
        await session.commit()


async def getUser(id: str) -> User:
    """Fetch a user by id. Returns an empty User with zero quota if not found.

    The not-found default must carry **no** id, exactly like the in-memory
    backend. `ensureUser` decides "this user has no record yet" by `not
    user.id`; setting the id here made that test false on PostgreSQL, so the
    row was never created, `DEFAULT_QUOTA` was never granted, and a brand-new
    user was refused with `402 insufficient_quota` on their very first turn.
    The in-memory check could not see it because its default already omits
    the id — measured only against a real PostgreSQL 18.6 + pgvector 0.8.7.
    """
    async with _MAKER() as session:
        return (await session.scalars(select(User).where(User.id == id))).first() or User(quota=0)


async def createUserIfAbsent(userId: str, quota: float) -> None:
    """Create the user row if it does not exist; safe to race.

    `ensureUser` checks for a row and then inserts one, which is a
    read-then-write race between *processes*: the per-user lock that makes it
    safe within one event loop does not span workers. Measured with two
    `gunicorn` workers and one PostgreSQL, two first requests from the same new
    user produced `duplicate key value violates unique constraint
    "user_pkey"`, which surfaced as a 500 and killed the request. `ON CONFLICT
    DO NOTHING` makes creation idempotent, so the loser of the race simply
    finds the winner's row on its next read.
    """
    async with _MAKER() as session:
        async with session.begin():
            # `create_at`/`update_at` are ORM-side `default=func.now()`, which
            # a raw INSERT does not run, so they are supplied here. Without
            # them PostgreSQL rejects the row with a NOT NULL violation and
            # every first request for a user fails.
            await session.execute(
                text(
                    'INSERT INTO "user" (id, quota, create_at, update_at) '
                    'VALUES (:id, :quota, now(), now()) '
                    'ON CONFLICT (id) DO NOTHING'
                ),
                {'id': userId, 'quota': quota},
            )


async def debitQuota(userId: str, cost: float, defaultQuota: float) -> float:
    """Subtract `cost` from `userId`'s quota in one statement; return the new balance.

    `charge()` in `core.py` used to read the row, subtract, and write it back.
    That read-modify-write is safe inside one event loop (where a per-user lock
    serializes it) but not across processes: with two workers, two turns can
    both read the same balance and the later `UPDATE` erases the earlier debit.
    Measured on two `gunicorn` workers over one PostgreSQL, the gap between the
    cost admitted turns reported and the balance the database actually moved
    was 0 to +88 units in different runs - money the deployment never
    collected.

    A single `UPDATE ... SET quota = quota - :cost RETURNING quota` has no
    read-modify-write window: PostgreSQL serializes the row update itself, so
    concurrent debits from any number of processes each apply exactly once.
    The `INSERT ... ON CONFLICT` step keeps a first debit working for a caller
    whose row does not exist yet (admission normally creates it first, but a
    debit must never be silently dropped for lack of a row).

    `defaultQuota` is the balance a new row starts from, so a first debit on an
    unseen user gives the same result as `ensureUser` followed by `charge`.
    """
    async with _MAKER() as session:
        async with session.begin():
            await session.execute(
                text(
                    'INSERT INTO "user" (id, quota, create_at, update_at) '
                    'VALUES (:id, :default, now(), now()) '
                    'ON CONFLICT (id) DO NOTHING'
                ),
                {'id': userId, 'default': defaultQuota},
            )
            balance = (
                await session.execute(
                    text(
                        'UPDATE "user" SET quota = quota - :cost, update_at = now() '
                        'WHERE id = :id RETURNING quota'
                    ),
                    {'id': userId, 'cost': cost},
                )
            ).scalar_one()
        return float(balance)


async def getMessages(user: str, sessionId: str) -> list[DbMessage]:
    """Return list of `DbMessage` for a user/session ordered by creation time.

    `sessionId` is always the text `core.sessionId` produced, never the raw
    body value: this column is a `varchar`, so an integer id compared against
    it answered a bare `500` while the in-memory backend accepted the same
    request.

    `create_at` is `now()`, which is the *transaction* start time, so rows
    written together share it exactly - the copies a `sessionFork` inserts are
    one batch, and ordering by time alone replayed them in whatever order the
    planner happened to return. `id` is the insertion order, so it breaks the
    tie and makes replay deterministic.
    """
    async with _MAKER() as session:
        return list((await session.scalars(select(DbMessage).where(DbMessage.user == user, DbMessage.session == sessionId).order_by(DbMessage.create_at, DbMessage.id))).all())


def addMessages(*messages: DbMessage) -> Coroutine:
    """Return a coroutine that will persist provided messages when executed."""
    return _set(*messages)


async def getDocuments(model: str) -> list[str]:
    """Return a list of distinct document identifiers for the given model."""
    async with _MAKER() as session:
        return list((await session.scalars(select(Embedding.document).where(Embedding.model == model).distinct())).all())


async def queryEmbeddings(model: str, embedding: list[float], n: int = 5) -> list[dict]:
    """Return up to `n` nearest chunks for `model` as `{document, text, score}`.

    `pgvector`'s `<#>` is the negative inner product, so `-x` is the score
    (larger is closer); ordering is ascending on the raw operator.

    The comparison value must reach PostgreSQL as something the `<#>` operator
    can resolve. Measured on PostgreSQL 18.6 + pgvector 0.8.7, against the real
    `embedding64` table:

    * `Embedding.embedding.op('<#')(python_list)` - the previous form - fails
      with `operator does not exist: vector <# unknown`; the list is bound
      without a vector type, so the operator has no right-hand signature.
    * Adding `bindparam(type_=Vector(dim))` to that same `.op()` form fails
      identically, so a type hint on the bind is not the fix.
    * `Embedding.embedding.max_inner_product(python_list)` **works**, and is the
      ORM-native form.
    * `CAST(:q AS vector)` on a text parameter (what this function issues)
      works, and so does `CAST(:q AS vector(dim))`.

    The explicit statement is kept because one text statement with one cast is
    easier to read than an `.op()` chain, not because the ORM path is broken;
    `max_inner_product` is the form to reach for if this is ever rewritten.
    What failed originally was the untyped bind, not an inexpressible
    operation.

    `n <= 0` returns `[]` without touching the database, matching
    `db/local.py`; PostgreSQL rejects a negative `LIMIT` outright
    (`LIMIT must not be negative`), which surfaced as a `500` on a retrieval
    turn where the in-memory backend answered normally.
    """
    if n <= 0:
        return []
    # pgvector's text input format; asyncpg encodes the parameter, PostgreSQL
    # parses it as a vector through the explicit cast.
    literal = '[' + ','.join(repr(float(i)) for i in embedding) + ']'
    statement = text(
        f'SELECT document, text, embedding <#> CAST(:q AS vector) AS distance '
        f'FROM {Embedding.__tablename__} WHERE model = :model '
        f'ORDER BY embedding <#> CAST(:q AS vector) LIMIT :n'
    )
    async with _MAKER() as session:
        rows = (await session.execute(statement, {'q': literal, 'model': model, 'n': n})).all()
    return [{'document': i[0], 'text': i[1], 'score': -float(i[2])} for i in rows]


def addEmbeddings(embeddings: list[Embedding]) -> Coroutine:
    """Return a coroutine that will insert provided embeddings into the DB."""
    return _set(*embeddings)


async def delEmbeddings(model: str, document: str):
    """Delete embeddings for a given model/document pair."""
    async with _MAKER() as session:
        await session.execute(delete(Embedding).where(Embedding.model == model, Embedding.document == document))
