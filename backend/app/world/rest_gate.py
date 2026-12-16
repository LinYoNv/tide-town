"""Zero-new-table sleep gate (rest_gate) using character_states, character_read_cursors, and timeline_messages."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso

logger = logging.getLogger(__name__)

VALID_SLEEP_STATES: tuple[str, ...] = ("awake", "drowsy", "asleep")
DEFAULT_ASLEEP_NOTICE: str = "她现在睡着了，醒来后会看到你的消息"
MAX_WAKEUP_UNREAD_LIMIT: int = 32
WAKEUP_PENDING_SCOPE_PREFIX: str = "wakeup_pending:"
PHONE_READ_SCOPE_PREFIX: str = "phone_read:"
DEFAULT_WAKEUP_MAX_AGE_HOURS: int = 18
DEFAULT_WAKEUP_LIMIT_PER_ROOM: int = 20
MANUAL_WAKE_HOLD_CONFIG_KEY: str = "in_person_manual_wake_timestamps"
DEFAULT_IN_PERSON_SLEEP_PROTECT_MINUTES: int = 20

_TRUE_STRINGS: frozenset[str] = frozenset({"true", "1", "yes", "on", "y", "t"})
_FALSE_STRINGS: frozenset[str] = frozenset({"false", "0", "no", "off", "n", "f", "", "none", "null"})

# Matches background_life._is_sleep_closing_message semantics so wake/hot-chat holds expire cleanly on goodnight.
_SLEEP_ANTI_CLOSING_RE = re.compile(
    r"(?:别|不要|不准|不许|还没|没|不想|睡不着|别直接|差点|醒醒|醒了没|睡了吗|睡着了吗|再聊|陪我聊|别关灯|还早)"
    r"|[？?]"
)
_SLEEP_CLOSING_RE = re.compile(
    r"(?:"
    r"晚安(?:啦|呀|哦|呢|安|咯|好梦|吧)?"
    r"|做个好梦|好梦(?:呀|啦|哦)?"
    r"|(?:那我|我先|我也|咱们|我们|一起|那就|关灯|熄灯|闭上眼|闭眼|躺好|盖好被子)?(?:先)?(?:去)?(?:睡觉|睡了|睡啦|睡吧|入睡|安睡)(?:了|啦|吧|哦|呀)?"
    r"|已经(?:睡着|入睡|熟睡)了"
    r")"
)

# 0ms emergency keyword detector: wakes an asleep character immediately.
_EMERGENCY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:急事|出事|出大事|救命|帮帮我|救救我|紧急|急救|快醒醒)"),
    re.compile(r"(?:发烧|高烧|生病|医院|住院|受伤|流血|摔倒|摔伤|晕了|晕倒|昏倒|车祸|过敏了|胸口疼|呼吸困难|疼死了)"),
    re.compile(r"(?:失火|着火|煤气|报警|打120|打110)"),
    re.compile(r"(?:丢了钥匙|钥匙丢了|回不去|进不去门|被锁在门外)"),
)


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _row_to_wakeup_message(row: Any, visible_ids: list[str]) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "seq": int(row["seq"]),
        "channel": row["channel"],
        "room_key": row["room_key"],
        "room_id": row["room_id"],
        "sender_type": row["sender_type"],
        "sender_id": row["sender_id"],
        "visible_char_ids": visible_ids,
        "content": row["content"],
        "attachments": json.loads(row["attachments_json"] or "[]"),
        "created_at": row["created_at"],
    }


def _is_sleep_closing_message(text: str) -> bool:
    """Return True only when an in-person message clearly expresses going to sleep / goodnight closing."""
    raw = (text or "").strip()
    if not raw:
        return False
    if _SLEEP_ANTI_CLOSING_RE.search(raw):
        return False
    return bool(_SLEEP_CLOSING_RE.search(raw))


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_utc_iso(dt: datetime) -> str:
    return _ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


async def _db_fetchone(db_or_conn: Any, sql: str, params: tuple[Any, ...] = ()) -> Any | None:
    """Execute a single-row read transparently on either a `Database` or `aiosqlite.Connection`."""
    if isinstance(db_or_conn, Database) or callable(getattr(db_or_conn, "fetchone", None)):
        return await db_or_conn.fetchone(sql, params)
    async with db_or_conn.execute(sql, params) as cur:
        return await cur.fetchone()


async def _db_fetchall(db_or_conn: Any, sql: str, params: tuple[Any, ...] = ()) -> list[Any]:
    """Execute a multi-row read transparently on either a `Database` or `aiosqlite.Connection`."""
    if isinstance(db_or_conn, Database) or callable(getattr(db_or_conn, "fetchall", None)):
        return list(await db_or_conn.fetchall(sql, params))
    async with db_or_conn.execute(sql, params) as cur:
        return list(await cur.fetchall())


def parse_bool_config(raw: Any, default: bool = False) -> bool:
    """Safely parse boolean system_config values (including stringified 'false'/'0'/'true'/'1')."""
    if raw is None:
        return bool(default)
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and raw != raw:  # NaN
            return bool(default)
        return raw != 0
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
        logger.warning(
            "Unrecognized boolean config string %r; falling back to default=%s",
            raw,
            bool(default),
        )
        return bool(default)
    logger.warning(
        "Unexpected boolean config value type=%s (%r); falling back to default=%s",
        type(raw).__name__,
        raw,
        bool(default),
    )
    return bool(default)


async def is_sleep_gate_enabled(db_or_conn: Any, default: bool = False) -> bool:
    """Read `system_config['sleep_gate_enabled']` safely from `Database` or `aiosqlite.Connection`."""
    if db_or_conn is None:
        return bool(default)
    row = await _db_fetchone(
        db_or_conn,
        "SELECT value_json FROM system_config WHERE key = ?",
        ("sleep_gate_enabled",),
    )
    if row is None:
        return bool(default)
    raw_val = row["value_json"]
    if raw_val is None:
        return bool(default)
    if isinstance(raw_val, str):
        try:
            parsed = json.loads(raw_val)
        except (TypeError, ValueError):
            parsed = raw_val
    else:
        parsed = raw_val
    return parse_bool_config(parsed, default=default)


def _extract_wake_hold_timestamp(raw_entry: Any) -> datetime | None:
    if isinstance(raw_entry, str):
        return _parse_iso_utc(raw_entry)
    if isinstance(raw_entry, dict):
        for field in ("timestamp", "at", "woken_at", "updated_at"):
            dt = _parse_iso_utc(raw_entry.get(field))
            if dt is not None:
                return dt
    return None


async def record_manual_wake_hold(
    db_or_conn: Any,
    character_ids: Iterable[str] | str,
    *,
    source: str = "manual_wake",
    reference_utc: datetime | None = None,
    now_iso: str | None = None,
) -> list[str]:
    """Persist wake hold timestamp(s) in `system_config[MANUAL_WAKE_HOLD_CONFIG_KEY]` (anti-60s re-sleep).

    Stores plain UTC ISO string values per character_id so `background_life.py` and shared helpers
    read the exact same schema. Accepts either `Database` or an open `aiosqlite.Connection`.
    """
    raw_list = [character_ids] if isinstance(character_ids, str) else list(character_ids)
    seen: set[str] = set()
    clean: list[str] = []
    for item in raw_list:
        cid = str(item or "").strip()
        if cid and cid not in seen:
            seen.add(cid)
            clean.append(cid)
    if not clean or db_or_conn is None:
        return []

    parsed_now = _parse_iso_utc(now_iso) if now_iso else None
    if parsed_now is not None:
        now_dt = parsed_now
        ts_iso = str(now_iso).strip()
    elif reference_utc is not None:
        now_dt = _ensure_utc(reference_utc)
        ts_iso = _format_utc_iso(now_dt)
    else:
        now_dt = datetime.now(timezone.utc)
        ts_iso = _format_utc_iso(now_dt)
    cutoff_dt = now_dt - timedelta(hours=24)

    async def _write_tx(conn: Any) -> None:
        async with conn.execute(
            "SELECT value_json FROM system_config WHERE key = ?",
            (MANUAL_WAKE_HOLD_CONFIG_KEY,),
        ) as cur:
            row = await cur.fetchone()
        current: dict[str, str] = {}
        if row is not None and row["value_json"]:
            try:
                parsed = json.loads(row["value_json"])
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        k_str = str(k or "").strip()
                        parsed_dt = _extract_wake_hold_timestamp(v)
                        if k_str and parsed_dt is not None and parsed_dt >= cutoff_dt:
                            current[k_str] = v.strip() if isinstance(v, str) else _format_utc_iso(parsed_dt)
            except (TypeError, ValueError):
                current = {}
        for cid in clean:
            current[cid] = ts_iso
        await conn.execute(
            """
            INSERT INTO system_config (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
              value_json = excluded.value_json,
              updated_at = excluded.updated_at
            """,
            (MANUAL_WAKE_HOLD_CONFIG_KEY, json.dumps(current, ensure_ascii=False), ts_iso),
        )

    if isinstance(db_or_conn, Database):
        async with db_or_conn.write_transaction() as conn:
            await _write_tx(conn)
    else:
        await _write_tx(db_or_conn)

    logger.info(
        "Recorded wake hold timestamp(s) for char_ids=%s at %s (source=%s)",
        clean,
        ts_iso,
        source,
    )
    return clean


async def has_active_wake_or_hot_chat_hold(
    db_or_conn: Any,
    character_id: str,
    *,
    room_id: str | None = None,
    reference_utc: datetime | None = None,
    hold_minutes: int | None = None,
) -> tuple[bool, str]:
    """Check whether `character_id` is protected against falling back to `asleep`.

    Accepts either `Database` or `aiosqlite.Connection` (safe inside active transactions, zero circular imports).
    Checks:
    1. Active manual/keyword/emergency wake hold in `MANUAL_WAKE_HOLD_CONFIG_KEY` within the protect window
       without a subsequent in-person sleep-closing message -> `(True, "manual_wake_hold")`;
    2. Active same-room in-person hot chat with user participation within the protect window
       without a sleep-closing latest message -> `(True, "in_person_hot_chat")`;
    3. Otherwise -> `(False, "")`.
    """
    cid = str(character_id or "").strip()
    if not cid or db_or_conn is None:
        return False, ""

    ref_utc = _ensure_utc(reference_utc)

    if hold_minutes is not None:
        resolved_minutes = max(0, min(120, int(hold_minutes)))
    else:
        resolved_minutes = DEFAULT_IN_PERSON_SLEEP_PROTECT_MINUTES
        cfg_row = await _db_fetchone(
            db_or_conn,
            "SELECT value_json FROM system_config WHERE key = ?",
            ("in_person_sleep_protect_minutes",),
        )
        if cfg_row is not None and cfg_row["value_json"]:
            try:
                parsed_min = json.loads(cfg_row["value_json"])
                if isinstance(parsed_min, (int, float)) and not isinstance(parsed_min, bool):
                    resolved_minutes = max(0, min(120, int(parsed_min)))
            except (TypeError, ValueError):
                resolved_minutes = DEFAULT_IN_PERSON_SLEEP_PROTECT_MINUTES

    if resolved_minutes <= 0:
        return False, ""

    state_row = await _db_fetchone(
        db_or_conn,
        "SELECT room_id, sleep_state FROM character_states WHERE character_id = ?",
        (cid,),
    )
    if state_row is not None:
        current_sleep = str(state_row["sleep_state"] or "awake").strip().lower()
        if current_sleep == "asleep":
            return False, ""
        state_room_id = str(state_row["room_id"] or "").strip() or None
    else:
        state_room_id = None

    check_room_id = (str(room_id).strip() if isinstance(room_id, str) else "") or state_room_id
    protect_seconds = float(resolved_minutes * 60)

    recent_msgs: list[tuple[Any, datetime]] = []
    if check_room_id:
        room_key = f"room:{check_room_id}"
        msg_rows = await _db_fetchall(
            db_or_conn,
            """
            SELECT id, seq, sender_type, sender_id, content, created_at
            FROM timeline_messages
            WHERE channel = 'in_person'
              AND room_key = ?
              AND sender_type IN ('user', 'character')
              AND recalled_at IS NULL
              AND EXISTS (
                SELECT 1 FROM json_each(timeline_messages.visible_char_ids_json)
                WHERE value = ?
              )
            ORDER BY seq DESC
            LIMIT 10
            """,
            (room_key, cid),
        )
        for row in msg_rows:
            msg_dt = _parse_iso_utc(row["created_at"])
            if msg_dt is None:
                continue
            elapsed_s = (ref_utc - msg_dt).total_seconds()
            if -60.0 <= elapsed_s <= protect_seconds:
                recent_msgs.append((row, msg_dt))

    # 1. Explicit wake hold (manual button, in-person wake/direct call, phone emergency wake, sleep_gate_disabled)
    wake_cfg_row = await _db_fetchone(
        db_or_conn,
        "SELECT value_json FROM system_config WHERE key = ?",
        (MANUAL_WAKE_HOLD_CONFIG_KEY,),
    )
    wake_map: dict[str, Any] = {}
    if wake_cfg_row is not None and wake_cfg_row["value_json"]:
        try:
            parsed_map = json.loads(wake_cfg_row["value_json"])
            if isinstance(parsed_map, dict):
                wake_map = parsed_map
        except (TypeError, ValueError):
            wake_map = {}

    wake_dt = _extract_wake_hold_timestamp(wake_map.get(cid))
    if wake_dt is not None:
        wake_elapsed_s = (ref_utc - wake_dt).total_seconds()
        if -60.0 <= wake_elapsed_s <= protect_seconds:
            if recent_msgs:
                latest_row, latest_dt = recent_msgs[0]
                if latest_dt > wake_dt and _is_sleep_closing_message(str(latest_row["content"] or "")):
                    logger.info(
                        "Wake hold cleared by subsequent sleep closing for char=%s room=%s (msg_id=%s)",
                        cid,
                        check_room_id,
                        latest_row["id"],
                    )
                    return False, ""
            return True, "manual_wake_hold"

    # 2. Recent same-room in-person hot chat with user participation
    has_recent_user_msg = any(str(row["sender_type"]) == "user" for row, _ in recent_msgs)
    if has_recent_user_msg and recent_msgs:
        latest_row, _latest_dt = recent_msgs[0]
        if _is_sleep_closing_message(str(latest_row["content"] or "")):
            logger.info(
                "Hot-chat sleep hold cleared by sleep closing for char=%s room=%s (msg_id=%s)",
                cid,
                check_room_id,
                latest_row["id"],
            )
            return False, ""
        return True, "in_person_hot_chat"

    return False, ""


def is_emergency_message(text: str) -> bool:
    """Detect urgent/emergency messages in 0ms without LLM calls."""
    raw = (text or "").strip()
    if not raw:
        return False
    return any(pat.search(raw) for pat in _EMERGENCY_PATTERNS)


class RestGate:
    """Zero-new-table sleep gate & wakeup unread collector."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    async def evaluate_phone_message(self, character_id: str, text: str) -> dict[str, Any]:
        """Evaluate whether a phone message should reply now, wake the character, or defer while asleep."""
        gate_enabled = await is_sleep_gate_enabled(self.db)
        if not gate_enabled:
            return {"action": "reply_now", "reason": "awake_or_disabled"}

        state_row = await self.db.fetchone(
            "SELECT sleep_state FROM character_states WHERE character_id = ?",
            (character_id,),
        )
        sleep_state = str(state_row["sleep_state"]) if state_row is not None else "awake"
        if sleep_state != "asleep":
            return {"action": "reply_now", "reason": "awake_or_disabled"}

        if is_emergency_message(text):
            now = utc_now_iso()
            async with self.db.write_transaction() as conn:
                await conn.execute(
                    """
                    UPDATE character_states
                    SET sleep_state = 'awake', updated_at = ?
                    WHERE character_id = ?
                    """,
                    (now, character_id),
                )
                await record_manual_wake_hold(
                    conn,
                    [character_id],
                    source="phone_emergency_wake",
                    now_iso=now,
                )
            logger.info(
                "Emergency keyword woke asleep character_id=%s; transitioning sleep_state -> awake with wake hold",
                character_id,
            )
            return {"action": "wake_and_reply", "reason": "emergency_keyword"}

        logger.info(
            "Deferred phone message while character_id=%s is asleep (global read cursor preserved)",
            character_id,
        )
        return {
            "action": "defer_asleep",
            "reason": "character_asleep",
            "notice": DEFAULT_ASLEEP_NOTICE,
        }

    async def set_sleep_state(self, character_id: str, sleep_state: str) -> dict[str, Any]:
        """Transition character sleep_state (awake/drowsy/asleep) and report whether character woke up."""
        if sleep_state not in VALID_SLEEP_STATES:
            raise AppError(
                "ERR_INVALID_SLEEP_STATE",
                f"无效的睡眠状态：{sleep_state}",
                status_code=400,
                detail={"sleep_state": sleep_state, "allowed": list(VALID_SLEEP_STATES)},
            )

        char_row = await self.db.fetchone("SELECT id FROM characters WHERE id = ?", (character_id,))
        if char_row is None:
            raise AppError(
                "ERR_CHARACTER_NOT_FOUND",
                f"角色不存在：{character_id}",
                status_code=404,
                detail={"character_id": character_id},
            )

        now = utc_now_iso()
        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT sleep_state FROM character_states WHERE character_id = ?",
                (character_id,),
            ) as cur:
                existing = await cur.fetchone()

            if existing is None:
                prev_state = "awake"
                await conn.execute(
                    """
                    INSERT INTO character_states (
                      character_id, room_id, activity_text, activity_basis,
                      energy, mood_joy, mood_anger, mood_sorrow, mood_fear,
                      mood_updated_at, sleep_state, busy_until, conditions_json,
                      input_epoch, updated_at
                    )
                    VALUES (?, NULL, '', 'planned', 80, 6.0, 6.0, 6.0, 6.0, ?, ?, NULL, '[]', 0, ?)
                    """,
                    (character_id, now, sleep_state, now),
                )
            else:
                prev_state = str(existing["sleep_state"] or "awake")
                await conn.execute(
                    """
                    UPDATE character_states
                    SET sleep_state = ?, updated_at = ?
                    WHERE character_id = ?
                    """,
                    (sleep_state, now, character_id),
                )

        woke_up = prev_state == "asleep" and sleep_state in ("drowsy", "awake")
        logger.info(
            "Updated sleep_state for character_id=%s: %s -> %s (woke_up=%s)",
            character_id,
            prev_state,
            sleep_state,
            woke_up,
        )
        return {
            "prev_state": prev_state,
            "new_state": sleep_state,
            "woke_up": woke_up,
        }

    async def record_deferred_phone_message(
        self,
        character_id: str,
        room_key: str,
        msg_seq: int,
    ) -> None:
        """Record a phone message deferred while character_id is asleep (per room_key, idempotent)."""
        cid = str(character_id or "").strip()
        rk = str(room_key or "").strip()
        try:
            seq_val = int(msg_seq)
        except (TypeError, ValueError):
            seq_val = 0
        if not cid or not rk.startswith("phone:") or seq_val <= 0:
            logger.info(
                "Skipped record_deferred_phone_message (invalid input): character_id=%r room_key=%r msg_seq=%r",
                character_id,
                room_key,
                msg_seq,
            )
            return

        scope_key = f"{WAKEUP_PENDING_SCOPE_PREFIX}{rk}"
        await self.db.execute_write(
            """
            INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq, last_spoke_at)
            VALUES (?, ?, ?, NULL)
            ON CONFLICT(character_id, scope_key) DO UPDATE SET
              last_seen_seq = MAX(character_read_cursors.last_seen_seq, excluded.last_seen_seq)
            """,
            (cid, scope_key, seq_val),
        )
        logger.info(
            "Recorded wakeup_pending phone message: character_id=%s room_key=%s seq=%d",
            cid,
            rk,
            seq_val,
        )

    async def clear_wakeup_pending(
        self,
        character_id: str,
        room_key: str,
        *,
        up_to_seq: int | None = None,
    ) -> None:
        """Clear wakeup_pending:{room_key} when up_to_seq covers it, and advance phone_read:{room_key}."""
        cid = str(character_id or "").strip()
        rk = str(room_key or "").strip()
        if not cid or not rk.startswith("phone:"):
            logger.info(
                "Skipped clear_wakeup_pending (invalid input): character_id=%r room_key=%r",
                character_id,
                room_key,
            )
            return

        pending_scope = f"{WAKEUP_PENDING_SCOPE_PREFIX}{rk}"
        read_scope = f"{PHONE_READ_SCOPE_PREFIX}{rk}"

        deleted_count = 0
        kept_newer_seq: int | None = None
        async with self.db.write_transaction() as conn:
            if up_to_seq is not None:
                seq_val = int(up_to_seq)
                if seq_val > 0:
                    await conn.execute(
                        """
                        INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq, last_spoke_at)
                        VALUES (?, ?, ?, NULL)
                        ON CONFLICT(character_id, scope_key) DO UPDATE SET
                          last_seen_seq = MAX(character_read_cursors.last_seen_seq, excluded.last_seen_seq)
                        """,
                        (cid, read_scope, seq_val),
                    )
                cur = await conn.execute(
                    """
                    DELETE FROM character_read_cursors
                    WHERE character_id = ? AND scope_key = ? AND last_seen_seq <= ?
                    """,
                    (cid, pending_scope, seq_val),
                )
                deleted_count = max(0, int(cur.rowcount or 0))
                if deleted_count == 0:
                    async with conn.execute(
                        """
                        SELECT last_seen_seq FROM character_read_cursors
                        WHERE character_id = ? AND scope_key = ?
                        """,
                        (cid, pending_scope),
                    ) as rem_cur:
                        rem_row = await rem_cur.fetchone()
                    if rem_row is not None:
                        kept_newer_seq = int(rem_row["last_seen_seq"] or 0)
            else:
                cur = await conn.execute(
                    """
                    DELETE FROM character_read_cursors
                    WHERE character_id = ? AND scope_key = ?
                    """,
                    (cid, pending_scope),
                )
                deleted_count = max(0, int(cur.rowcount or 0))

        if deleted_count > 0:
            logger.info(
                "Cleared wakeup_pending: character_id=%s room_key=%s up_to_seq=%s",
                cid,
                rk,
                up_to_seq,
            )
        elif kept_newer_seq is not None:
            logger.info(
                "Preserved newer wakeup_pending: character_id=%s room_key=%s up_to_seq=%s pending_seq=%d",
                cid,
                rk,
                up_to_seq,
                kept_newer_seq,
            )

    async def get_pending_wakeup_rooms(self, character_id: str) -> dict[str, int]:
        """Return {room_key: latest_deferred_seq} for all wakeup_pending:phone:* scopes of character_id."""
        cid = str(character_id or "").strip()
        if not cid:
            return {}
        prefix = f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:"
        rows = await self.db.fetchall(
            """
            SELECT scope_key, last_seen_seq
            FROM character_read_cursors
            WHERE character_id = ?
              AND substr(scope_key, 1, ?) = ?
            ORDER BY last_seen_seq ASC, scope_key ASC
            """,
            (cid, len(prefix), prefix),
        )
        pending: dict[str, int] = {}
        for row in rows:
            scope_key = str(row["scope_key"] or "")
            if not scope_key.startswith(WAKEUP_PENDING_SCOPE_PREFIX):
                continue
            rk = scope_key[len(WAKEUP_PENDING_SCOPE_PREFIX) :]
            if rk.startswith("phone:"):
                pending[rk] = int(row["last_seen_seq"] or 0)
        return pending

    async def _get_room_read_floor_seq(self, character_id: str, room_key: str) -> int:
        """Return max(phone_read:{room_key}, latest unrecalled message seq sent by character_id in room_key)."""
        read_scope = f"{PHONE_READ_SCOPE_PREFIX}{room_key}"
        cursor_row = await self.db.fetchone(
            """
            SELECT last_seen_seq
            FROM character_read_cursors
            WHERE character_id = ? AND scope_key = ?
            """,
            (character_id, read_scope),
        )
        cursor_seq = int(cursor_row["last_seen_seq"] or 0) if cursor_row is not None else 0

        spoke_row = await self.db.fetchone(
            """
            SELECT MAX(seq) AS max_seq
            FROM timeline_messages
            WHERE channel = 'phone'
              AND room_key = ?
              AND sender_type = 'character'
              AND sender_id = ?
              AND recalled_at IS NULL
            """,
            (room_key, character_id),
        )
        spoke_seq = (
            int(spoke_row["max_seq"])
            if (spoke_row is not None and spoke_row["max_seq"] is not None)
            else 0
        )
        return max(0, cursor_seq, spoke_seq)

    async def get_unread_group_floor_seq(self, character_id: str) -> int | None:
        """Return character_id's read floor in phone:group if wakeup_pending:phone:group exists, else None."""
        cid = str(character_id or "").strip()
        if not cid:
            return None
        pending_scope = f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:group"
        pending_row = await self.db.fetchone(
            """
            SELECT last_seen_seq
            FROM character_read_cursors
            WHERE character_id = ? AND scope_key = ?
            """,
            (cid, pending_scope),
        )
        if pending_row is None:
            return None
        return await self._get_room_read_floor_seq(cid, "phone:group")

    async def list_awake_pending_wakeup_characters(self) -> list[dict[str, Any]]:
        """Return enabled characters in ('drowsy', 'awake') that still have wakeup_pending:phone:* rows."""
        prefix = f"{WAKEUP_PENDING_SCOPE_PREFIX}phone:"
        rows = await self.db.fetchall(
            """
            SELECT DISTINCT c.id AS character_id,
                            c.name AS character_name,
                            COALESCE(cs.sleep_state, 'awake') AS sleep_state
            FROM character_read_cursors crc
            INNER JOIN characters c ON c.id = crc.character_id
            LEFT JOIN character_states cs ON cs.character_id = c.id
            WHERE c.enabled = 1
              AND substr(crc.scope_key, 1, ?) = ?
              AND COALESCE(cs.sleep_state, 'awake') IN ('drowsy', 'awake')
            ORDER BY c.sort_order ASC, c.id ASC
            """,
            (len(prefix), prefix),
        )
        return [
            {
                "character_id": str(r["character_id"]),
                "character_name": str(r["character_name"]),
                "sleep_state": str(r["sleep_state"] or "awake"),
            }
            for r in rows
        ]

    async def collect_wakeup_unread_by_room(
        self,
        character_id: str,
        *,
        max_age_hours: int = DEFAULT_WAKEUP_MAX_AGE_HOURS,
        limit_per_room: int = DEFAULT_WAKEUP_LIMIT_PER_ROOM,
        now: datetime | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Collect unread deferred phone user messages per pending room_key within max_age_hours.

        Only scans rooms explicitly marked in wakeup_pending:phone:* (never replays ancient history).
        Automatically cleans up stale/empty wakeup_pending rows with an explicit INFO log.
        """
        cid = str(character_id or "").strip()
        if not cid:
            return {}
        pending_rooms = await self.get_pending_wakeup_rooms(cid)
        if not pending_rooms:
            return {}

        effective_limit = max(1, min(int(limit_per_room), MAX_WAKEUP_UNREAD_LIMIT))
        age_hours = max(0, int(max_age_hours))
        now_utc = (
            now.astimezone(timezone.utc)
            if (now is not None and now.tzinfo is not None)
            else (now.replace(tzinfo=timezone.utc) if now is not None else datetime.now(timezone.utc))
        )
        cutoff_dt = now_utc - timedelta(hours=age_hours) if age_hours > 0 else None

        result: dict[str, list[dict[str, Any]]] = {}
        for room_key, pending_seq in pending_rooms.items():
            read_floor = await self._get_room_read_floor_seq(cid, room_key)
            rows = await self.db.fetchall(
                """
                SELECT id, seq, channel, room_key, room_id, sender_type, sender_id,
                       visible_char_ids_json, content, attachments_json, created_at
                FROM timeline_messages
                WHERE channel = 'phone'
                  AND room_key = ?
                  AND sender_type = 'user'
                  AND recalled_at IS NULL
                  AND seq > ?
                  AND EXISTS (
                    SELECT 1
                    FROM json_each(timeline_messages.visible_char_ids_json)
                    WHERE json_each.value = ?
                  )
                ORDER BY seq ASC
                """,
                (room_key, read_floor, cid),
            )

            messages: list[dict[str, Any]] = []
            expired_count = 0
            for row in rows:
                visible_ids = json.loads(row["visible_char_ids_json"] or "[]")
                if cid not in visible_ids:
                    logger.warning(
                        "Skipped timeline message seq=%s failing visibility double-check for character_id=%s room_key=%s",
                        row["seq"],
                        cid,
                        room_key,
                    )
                    continue
                if cutoff_dt is not None:
                    msg_dt = _parse_iso_utc(row["created_at"])
                    if msg_dt is None:
                        logger.warning(
                            "Skipped timeline message seq=%s with unparseable created_at=%r for character_id=%s room_key=%s",
                            row["seq"],
                            row["created_at"],
                            cid,
                            room_key,
                        )
                        expired_count += 1
                        continue
                    if msg_dt < cutoff_dt:
                        expired_count += 1
                        continue
                messages.append(_row_to_wakeup_message(row, visible_ids))

            if expired_count > 0:
                logger.info(
                    "Filtered %d expired wakeup unread phone message(s) (>%dh): character_id=%s room_key=%s",
                    expired_count,
                    age_hours,
                    cid,
                    room_key,
                )

            if len(messages) > effective_limit:
                dropped = len(messages) - effective_limit
                messages = messages[-effective_limit:]
                logger.info(
                    "Capped wakeup unread messages to latest %d (trimmed %d older): character_id=%s room_key=%s",
                    effective_limit,
                    dropped,
                    cid,
                    room_key,
                )

            if not messages:
                await self.clear_wakeup_pending(
                    cid,
                    room_key,
                    up_to_seq=pending_seq if pending_seq > 0 else None,
                )
                logger.info(
                    "Cleared empty/stale wakeup_pending room during collection: "
                    "character_id=%s room_key=%s pending_seq=%d read_floor=%d expired=%d max_age_hours=%d",
                    cid,
                    room_key,
                    pending_seq,
                    read_floor,
                    expired_count,
                    age_hours,
                )
                continue

            result[room_key] = messages

        return result

    async def collect_wakeup_unread(self, character_id: str, limit: int = 32) -> list[dict[str, Any]]:
        """Collect pending user messages visible strictly to character_id since global last_seen_seq."""
        effective_limit = max(1, min(int(limit), MAX_WAKEUP_UNREAD_LIMIT))

        cursor_row = await self.db.fetchone(
            """
            SELECT last_seen_seq FROM character_read_cursors
            WHERE character_id = ? AND scope_key = 'global'
            """,
            (character_id,),
        )
        last_seen_seq = int(cursor_row["last_seen_seq"]) if cursor_row is not None else 0

        rows = await self.db.fetchall(
            """
            SELECT id, seq, channel, room_key, room_id, sender_type, sender_id,
                   visible_char_ids_json, content, attachments_json, created_at
            FROM timeline_messages
            WHERE recalled_at IS NULL
              AND channel = 'phone'
              AND sender_type = 'user'
              AND seq > ?
              AND EXISTS (
                SELECT 1
                FROM json_each(timeline_messages.visible_char_ids_json)
                WHERE json_each.value = ?
              )
            ORDER BY seq ASC
            LIMIT ?
            """,
            (last_seen_seq, character_id, effective_limit),
        )

        messages: list[dict[str, Any]] = []
        for row in rows:
            visible_ids = json.loads(row["visible_char_ids_json"] or "[]")
            # Defense-in-depth strict character isolation check
            if character_id not in visible_ids:
                logger.warning(
                    "Skipped timeline message seq=%s failing visibility double-check for character_id=%s",
                    row["seq"],
                    character_id,
                )
                continue
            messages.append(_row_to_wakeup_message(row, visible_ids))

        return messages

    async def mark_wakeup_processed(self, character_id: str, max_seq: int) -> None:
        """Advance character_read_cursors(character_id, 'global') monotonically to max_seq."""
        seq_val = int(max_seq)
        if seq_val <= 0:
            logger.debug("Skipped mark_wakeup_processed for character_id=%s with non-positive max_seq=%s", character_id, seq_val)
            return

        await self.db.execute_write(
            """
            INSERT INTO character_read_cursors (character_id, scope_key, last_seen_seq, last_spoke_at)
            VALUES (?, 'global', ?, NULL)
            ON CONFLICT(character_id, scope_key) DO UPDATE SET
              last_seen_seq = MAX(character_read_cursors.last_seen_seq, excluded.last_seen_seq)
            """,
            (character_id, seq_val),
        )
