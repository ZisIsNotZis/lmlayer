"""Postgres storage backend using SQLAlchemy Async engine.

This module provides helpers to initialize the DB schema and perform basic
CRUD/lookup operations for users, messages and embeddings. Functions either
return results or schedule writes via coroutine wrappers.
"""

from .common import *
from typing import Coroutine
from sqlalchemy import select, delete
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
from os import environ

_ENGINE = create_async_engine(environ['DB'])
_MAKER = async_sessionmaker(_ENGINE)


async def init():
    """Initialize Postgres schema and required extensions/indexes.

    Ensures pgvector extension is available and creates tables and HNSW index used for nearest-neighbor searches.
    """
    async with _ENGINE.begin() as connection:
        await connection.exec_driver_sql('CREATE EXTENSION IF NOT EXISTS vector;')
        await connection.run_sync(Base.metadata.create_all)
        # The table is `embedding{EMBEDDING_DIM}` (`embedding64` in the e2e
        # config, `embedding1024` by default). A bare `embedding` made `init()`
        # fail on a fresh database, i.e. on every first production start.
        # `IF NOT EXISTS` also makes a restart idempotent.
        await connection.exec_driver_sql(f'CREATE INDEX IF NOT EXISTS ON {Embedding.__tablename__} USING hnsw(embedding vector_ip_ops);')


async def _set(*o):
    """Batch-insert provided ORM objects into the database and commit.

    Small helper used by the public wrappers which return coroutines for background scheduling.
    """
    async with _MAKER() as session:
        session.add_all(o)
        await session.commit()


async def getUser(id: str) -> User:
    """Fetch a user by id. Returns an empty User with zero quota if not found."""
    async with _MAKER() as session:
        return (await session.scalars(select(User).where(User.id == id))).first() or User(id=id, quota=0)


def setUser(user: User) -> Coroutine:
    """Return a coroutine that will persist `user` when executed by the event loop."""
    return _set(user)


async def getMessages(user: str, sessionId: str) -> list[DbMessage]:
    """Return list of `DbMessage` for a user/session ordered by creation time."""
    async with _MAKER() as session:
        return list((await session.scalars(select(DbMessage).where(DbMessage.user == user, DbMessage.session == sessionId).order_by(DbMessage.create_at))).all())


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
    """
    async with _MAKER() as session:
        rows = (await session.execute(
            select(Embedding.document, Embedding.text, Embedding.embedding.op('<#')(embedding)).where(Embedding.model == model).order_by(Embedding.embedding.op('<#')(embedding)).limit(n)
        )).all()
    return [{'document': i[0], 'text': i[1], 'score': -float(i[2])} for i in rows]


def addEmbeddings(embeddings: list[Embedding]) -> Coroutine:
    """Return a coroutine that will insert provided embeddings into the DB."""
    return _set(*embeddings)


async def delEmbeddings(model: str, document: str):
    """Delete embeddings for a given model/document pair."""
    async with _MAKER() as session:
        await session.execute(delete(Embedding).where(Embedding.model == model, Embedding.document == document))
