from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import weakref
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Iterable

import aiosqlite

logger = logging.getLogger(__name__)

# Private system_config key tracking the strictly monotonic timeline_messages.seq high-water mark.
# MUST NEVER be exposed in PUBLIC_CONFIG_KEYS.
TIMELINE_SEQ_HWM_CONFIG_KEY = "timeline_seq_hwm"

# Fallback storage for synchronous world-switch generation counters on bare/slotted stub DB objects.
_FALLBACK_WORLD_SWITCH_GENS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()


def _sql_touches_active_world_id(sql: str, params: tuple[Any, ...]) -> bool:
    """Return True if a write SQL statement targets `system_config` key `active_world_id`."""
    sql_lower = sql.lower()
    if "system_config" not in sql_lower:
        return False
    if "active_world_id" in sql_lower:
        return True
    return any(isinstance(p, str) and p == "active_world_id" for p in params)


def get_world_switch_generation(db: Any) -> int:
    """Safely read the synchronous world-switch generation counter from a Database or bare stub."""
    if db is None:
        return 0
    fn = getattr(db, "get_world_switch_generation", None)
    if callable(fn):
        val = fn()
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    raw = getattr(db, "_world_switch_generation", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    try:
        return _FALLBACK_WORLD_SWITCH_GENS.get(db, 0)
    except TypeError:
        return 0


def bump_world_switch_generation(db: Any) -> int:
    """Safely increment and return the synchronous world-switch generation counter."""
    if db is None:
        return 0
    fn = getattr(db, "bump_world_switch_generation", None)
    if callable(fn):
        val = fn()
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    raw = getattr(db, "_world_switch_generation", None)
    if isinstance(raw, int) and not isinstance(raw, bool):
        nxt = raw + 1
    else:
        try:
            nxt = _FALLBACK_WORLD_SWITCH_GENS.get(db, 0) + 1
        except TypeError:
            nxt = 1
    try:
        setattr(db, "_world_switch_generation", nxt)
    except (AttributeError, TypeError):
        pass
    try:
        _FALLBACK_WORLD_SWITCH_GENS[db] = nxt
    except TypeError:
        pass
    return nxt


def _is_missing_schema_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "no such table" in msg or "no such column" in msg


def _parse_nonneg_int_json(raw: Any) -> int:
    """Safely parse a JSON/scalar integer value into a non-negative int (0 on invalid/bool/negative)."""
    if raw is None or isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return max(0, raw)
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return 0
        try:
            parsed = json.loads(cleaned)
        except (TypeError, ValueError):
            try:
                return max(0, int(cleaned))
            except ValueError:
                return 0
        if isinstance(parsed, bool):
            return 0
        if isinstance(parsed, int):
            return max(0, parsed)
        if isinstance(parsed, str):
            try:
                return max(0, int(parsed.strip()))
            except ValueError:
                return 0
    return 0


def _max_positive_int_in_json_dict(
    raw_json: Any,
    *,
    keys: Iterable[str] | None = None,
) -> int:
    """Return the largest positive int among values (or specified `keys`) of a JSON object."""
    if raw_json is None:
        return 0
    if isinstance(raw_json, dict):
        parsed = raw_json
    elif isinstance(raw_json, str):
        cleaned = raw_json.strip()
        if not cleaned:
            return 0
        try:
            obj = json.loads(cleaned)
        except (TypeError, ValueError):
            return 0
        if not isinstance(obj, dict):
            return 0
        parsed = obj
    else:
        return 0

    candidates = (parsed.get(k) for k in keys) if keys is not None else parsed.values()
    best = 0
    for val in candidates:
        if isinstance(val, bool):
            continue
        if isinstance(val, int):
            if val > best:
                best = val
        elif isinstance(val, str):
            try:
                iv = int(val.strip())
            except ValueError:
                continue
            if iv > best:
                best = iv
    return best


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
        self._world_switch_generation: int = 0

    def get_world_switch_generation(self) -> int:
        return self._world_switch_generation

    def bump_world_switch_generation(self) -> int:
        self._world_switch_generation += 1
        return self._world_switch_generation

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
        params_tuple = tuple(params)
        touches_active_world = _sql_touches_active_world_id(sql, params_tuple)
        if touches_active_world:
            self.bump_world_switch_generation()
        try:
            async with self.write_transaction() as conn:
                cursor = await conn.execute(sql, params_tuple)
                if touches_active_world:
                    self.bump_world_switch_generation()
                return cursor.lastrowid or 0
        finally:
            if touches_active_world:
                self.bump_world_switch_generation()

    async def sync_timeline_seq_hwm_in_conn(self, conn: aiosqlite.Connection) -> int:
        """Compute and persist the monotonic timeline seq high-water mark inside an active write tx.

        Takes the maximum across:
        - `system_config['timeline_seq_hwm']`
        - `timeline_messages.seq`
        - `character_read_cursors.last_seen_seq`
        - `character_window_anchors.anchor_seq`
        - `character_states.{last_read_seq,last_summarized_seq}` (when present in custom/legacy schemas)
        - `system_config['phone_read_cursors']` cursor values
        - `system_config['window_bridge_summary:%']` (`upto_seq`, `anchor_seq`, `max_group_seq`)

        Gracefully tolerates missing tables/columns (`sqlite3.OperationalError`) for minimal test schemas.
        If the computed high-water mark exceeds the persisted value, atomically UPSERTs it to
        `system_config['timeline_seq_hwm']` before returning.
        """
        has_system_config = True
        has_stored_row = False
        stored_hwm = 0

        try:
            async with conn.execute(
                "SELECT value_json FROM system_config WHERE key = ?",
                (TIMELINE_SEQ_HWM_CONFIG_KEY,),
            ) as cur:
                row = await cur.fetchone()
            if row is not None:
                has_stored_row = True
                stored_hwm = _parse_nonneg_int_json(row["value_json"])
        except sqlite3.OperationalError as exc:
            if _is_missing_schema_error(exc):
                has_system_config = False
            else:
                raise

        hwm = stored_hwm

        for sql in (
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM timeline_messages",
            "SELECT COALESCE(MAX(last_seen_seq), 0) AS max_seq FROM character_read_cursors",
            "SELECT COALESCE(MAX(anchor_seq), 0) AS max_seq FROM character_window_anchors",
        ):
            try:
                async with conn.execute(sql) as cur:
                    row = await cur.fetchone()
                if row is not None and row["max_seq"] is not None:
                    val = int(row["max_seq"])
                    if val > hwm:
                        hwm = val
            except sqlite3.OperationalError as exc:
                if not _is_missing_schema_error(exc):
                    raise

        # Support custom/legacy schemas where character_states exposes last_read_seq / last_summarized_seq.
        try:
            async with conn.execute("PRAGMA table_info(character_states)") as cur:
                col_rows = await cur.fetchall()
            col_names = {str(r["name"]) for r in col_rows}
            for col in ("last_read_seq", "last_summarized_seq"):
                if col in col_names:
                    async with conn.execute(
                        f"SELECT COALESCE(MAX({col}), 0) AS max_seq FROM character_states"
                    ) as cur:
                        row = await cur.fetchone()
                    if row is not None and row["max_seq"] is not None:
                        val = int(row["max_seq"])
                        if val > hwm:
                            hwm = val
        except sqlite3.OperationalError as exc:
            if not _is_missing_schema_error(exc):
                raise

        if has_system_config:
            try:
                async with conn.execute(
                    "SELECT value_json FROM system_config WHERE key = ?",
                    ("phone_read_cursors",),
                ) as cur:
                    row = await cur.fetchone()
                if row is not None:
                    val = _max_positive_int_in_json_dict(row["value_json"])
                    if val > hwm:
                        hwm = val

                async with conn.execute(
                    "SELECT value_json FROM system_config WHERE key LIKE 'window_bridge_summary:%'"
                ) as cur:
                    bridge_rows = await cur.fetchall()
                for brow in bridge_rows:
                    val = _max_positive_int_in_json_dict(
                        brow["value_json"],
                        keys=("upto_seq", "anchor_seq", "max_group_seq"),
                    )
                    if val > hwm:
                        hwm = val
            except sqlite3.OperationalError as exc:
                if _is_missing_schema_error(exc):
                    has_system_config = False
                else:
                    raise

        if has_system_config and (not has_stored_row or hwm > stored_hwm):
            now = utc_now_iso()
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                  value_json = excluded.value_json,
                  updated_at = excluded.updated_at
                """,
                (TIMELINE_SEQ_HWM_CONFIG_KEY, str(hwm), now),
            )

        return hwm

    async def next_timeline_seq(self, conn: aiosqlite.Connection) -> int:
        """Allocate and persist the next strictly monotonic timeline seq inside write_transaction().

        Fast path when `system_config['timeline_seq_hwm']` is already initialized (by `run_migrations`,
        destructive delete hooks, or a prior allocation): uses `MAX(stored_hwm, MAX(timeline_messages.seq))`
        so normal appends run in 2 queries and never jump ahead of synthetic baseline cursors on an
        empty DB. When `timeline_seq_hwm` is absent (pre-HWM legacy DB), bootstraps once via
        `sync_timeline_seq_hwm_in_conn(conn)`.
        """
        has_stored_row = False
        stored_hwm = 0
        has_system_config = True
        try:
            async with conn.execute(
                "SELECT value_json FROM system_config WHERE key = ?",
                (TIMELINE_SEQ_HWM_CONFIG_KEY,),
            ) as cur:
                row = await cur.fetchone()
            if row is not None:
                has_stored_row = True
                stored_hwm = _parse_nonneg_int_json(row["value_json"])
        except sqlite3.OperationalError as exc:
            if _is_missing_schema_error(exc):
                has_system_config = False
            else:
                raise

        if has_stored_row:
            hwm = stored_hwm
            try:
                async with conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM timeline_messages"
                ) as cur:
                    mrow = await cur.fetchone()
                if mrow is not None and mrow["max_seq"] is not None:
                    tbl_max = int(mrow["max_seq"])
                    if tbl_max > hwm:
                        hwm = tbl_max
            except sqlite3.OperationalError as exc:
                if not _is_missing_schema_error(exc):
                    raise
        else:
            hwm = await self.sync_timeline_seq_hwm_in_conn(conn)

        next_seq = hwm + 1
        if has_system_config:
            now = utc_now_iso()
            try:
                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                      value_json = excluded.value_json,
                      updated_at = excluded.updated_at
                    """,
                    (TIMELINE_SEQ_HWM_CONFIG_KEY, str(next_seq), now),
                )
            except sqlite3.OperationalError as exc:
                if not _is_missing_schema_error(exc):
                    raise
        return next_seq

    async def get_config(self, key: str, default: Any = None) -> Any:
        row = await self.fetchone("SELECT value_json FROM system_config WHERE key = ?", (key,))
        if row is None:
            return default
        return json.loads(row["value_json"])

    async def set_config(self, key: str, value: Any) -> None:
        is_active_world_switch = key == "active_world_id"
        if is_active_world_switch:
            self.bump_world_switch_generation()
        now = utc_now_iso()
        payload = json.dumps(value, ensure_ascii=False)
        try:
            await self.execute_write(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, payload, now),
            )
        finally:
            if is_active_world_switch:
                self.bump_world_switch_generation()
