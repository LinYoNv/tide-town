from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Iterable

import aiosqlite

logger = logging.getLogger(__name__)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _is_in_transaction(conn: aiosqlite.Connection) -> bool:
    try:
        return bool(conn.in_transaction)
    except ValueError:
        return False


class Database:
    """Single-process SQLite WAL database wrapper with serialized write lock."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def connect(self) -> None:
        if self._conn is not None:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self.db_path), isolation_level=None)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute("PRAGMA busy_timeout=10000;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn = conn
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    async def _shield_rollback(self, conn: aiosqlite.Connection) -> None:
        """Guarantee SQLite ROLLBACK completes before releasing `_write_lock`, even on cancellation."""

        async def _do_rollback() -> None:
            if _is_in_transaction(conn):
                await conn.execute("ROLLBACK;")
            else:
                # Drain the aiosqlite worker queue so any in-flight BEGIN IMMEDIATE that
                # landed on the worker thread after a CancelledError is also rolled back
                # (sqlite3.Connection.rollback() is a clean no-op when idle).
                await conn.rollback()

        rollback_task = asyncio.ensure_future(_do_rollback())
        pending_cancel: BaseException | None = None
        rollback_exc: Exception | None = None
        while not rollback_task.done():
            try:
                await asyncio.shield(rollback_task)
            except asyncio.CancelledError as cancel_exc:
                pending_cancel = cancel_exc
            except Exception as exc:
                rollback_exc = exc
                break

        if rollback_exc is None and not rollback_task.cancelled():
            task_exc = rollback_task.exception()
            if isinstance(task_exc, Exception):
                rollback_exc = task_exc

        if rollback_exc is not None:
            if _is_in_transaction(conn):
                logger.exception(
                    "SQLite ROLLBACK failed while transaction remained active",
                    exc_info=rollback_exc,
                )
            else:
                logger.debug(
                    "SQLite ROLLBACK cleanup ended without active transaction: %r",
                    rollback_exc,
                )

        if pending_cancel is not None:
            raise pending_cancel

    @asynccontextmanager
    async def write_transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        async with self._write_lock:
            conn = self.conn
            try:
                await conn.execute("BEGIN IMMEDIATE;")
                yield conn
                await conn.execute("COMMIT;")
            except BaseException:
                await self._shield_rollback(conn)
                raise

    async def fetchone(self, sql: str, params: Iterable[Any] = ()) -> aiosqlite.Row | None:
        async with self.conn.execute(sql, tuple(params)) as cursor:
            return await cursor.fetchone()

    async def fetchall(self, sql: str, params: Iterable[Any] = ()) -> list[aiosqlite.Row]:
        async with self.conn.execute(sql, tuple(params)) as cursor:
            rows = await cursor.fetchall()
            return list(rows)

    async def execute_write(self, sql: str, params: Iterable[Any] = ()) -> int:
        async with self.write_transaction() as conn:
            cursor = await conn.execute(sql, tuple(params))
            return cursor.lastrowid or 0

    async def next_timeline_seq(self, conn: aiosqlite.Connection) -> int:
        """Must be called inside write_transaction()."""
        async with conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM timeline_messages") as cur:
            row = await cur.fetchone()
            return int(row["next_seq"])

    async def get_config(self, key: str, default: Any = None) -> Any:
        row = await self.fetchone("SELECT value_json FROM system_config WHERE key = ?", (key,))
        if row is None:
            return default
        return json.loads(row["value_json"])

    async def set_config(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        payload = json.dumps(value, ensure_ascii=False)
        await self.execute_write(
            """
            INSERT INTO system_config (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (key, payload, now),
        )
