"""KV-cache-preserving stepped sliding-window bridge summary service.

Maintains a concise, per-character, per-world third-person factual handoff summary
covering messages evicted when `TimelineService.get_visible_history_for_character`
steps its hysteresis window anchor forward.

Core invariants:
- Zero DB schema change: persisted in `system_config` under
  `window_bridge_summary:{character_id}` and `window_bridge_invgen:{character_id}`
  (neither is ever exposed in `PUBLIC_CONFIG_KEYS`).
- Strict isolation by `character_id`, `world_id`, and unread sleep-group floor:
  summaries from another world are never returned or merged, cross-character and
  cross-world source messages are filtered out before LLM calls, and summaries
  covering unread `phone:group` messages (`max_group_seq > unread_group_floor`)
  are blocked in non-group rooms.
- Strict non-overlap: `get_valid_summary` only returns a summary when `summary` is
  non-empty, `world_id == active_world_id`, and (when `current_window_first_seq` is
  provided) `upto_seq < current_window_first_seq`.
- Precision CAS & recall-race fence: re-verifies DB message existence/seq/recall/
  visibility/world after acquiring the per-character lock (before calling LLM), and
  inside the SQLite write transaction verifies `active_world_id`, per-character
  `window_bridge_invgen:{character_id}`, prior summary `revision` CAS,
  `character_window_anchors.anchor_seq >= new_anchor_seq`, character existence, and
  evicted message integrity—without discarding valid summaries on ordinary new user
  messages that only advance `character_states.input_epoch`.
- Per-character serialization via `asyncio.Lock` and clean task tracking/shutdown.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import weakref
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID
from app.world.rest_gate import parse_bool_config

logger = logging.getLogger(__name__)

BRIDGE_SUMMARY_KEY_PREFIX = "window_bridge_summary:"
BRIDGE_INVGEN_KEY_PREFIX = "window_bridge_invgen:"
BRIDGE_SUMMARY_MAX_CHARS = 360
BRIDGE_INPUT_MAX_CHARS = 4500
BRIDGE_LLM_TIMEOUT_S = 18.0
BRIDGE_LLM_TEMPERATURE = 0.2
BRIDGE_LLM_MAX_TOKENS = 450

_THOUGHT_CLOSED_RE = re.compile(
    r"<(?:thought|think)\b[^>]*>[\s\S]*?</(?:thought|think)>",
    re.IGNORECASE,
)
_THOUGHT_OPEN_RE = re.compile(r"<(?:thought|think)\b[^>]*>[\s\S]*$", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*([\s\S]*?)\s*```$")
_SUMMARY_PREFIX_RE = re.compile(
    r"^(?:前情交接摘要|交接摘要|前情摘要|对话摘要|摘要|总结)\s*[:：]\s*",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARIES = ("。", "！", "？", "；", ".", "!", "?", ";")

# Process-local monotonic synchronous invalidation counter per character_id.
# Bumped synchronously on invalidation entry/completion so any concurrent recall
# occurring during pre-LLM `await`s deterministically aborts upstream dispatch.
_MEM_INVALIDATION_GEN: dict[str, int] = {}


def get_mem_invalidation_gen(character_id: str) -> int:
    """Return the current process-local synchronous invalidation counter for `character_id`."""
    cid = str(character_id or "").strip()
    if not cid:
        return 0
    return _MEM_INVALIDATION_GEN.get(cid, 0)


def bump_mem_invalidation_gen(character_id: str) -> int:
    """Synchronously increment and return the in-process invalidation counter for `character_id`."""
    cid = str(character_id or "").strip()
    if not cid:
        return 0
    next_val = _MEM_INVALIDATION_GEN.get(cid, 0) + 1
    _MEM_INVALIDATION_GEN[cid] = next_val
    return next_val


def bridge_summary_config_key(character_id: str) -> str:
    """Return the `system_config` key storing the bridge summary for `character_id`."""
    return f"{BRIDGE_SUMMARY_KEY_PREFIX}{character_id}"


def bridge_invgen_config_key(character_id: str) -> str:
    """Return the `system_config` key storing the invalidation generation for `character_id`."""
    return f"{BRIDGE_INVGEN_KEY_PREFIX}{character_id}"


@dataclass(frozen=True, slots=True)
class WindowBridgeSummary:
    character_id: str
    summary: str
    upto_seq: int
    anchor_seq: int
    world_id: str
    input_epoch: int
    updated_at: str
    max_group_seq: int = 0
    revision: int = 1
    invalidation_gen: int = 0
    world_created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "character_id": self.character_id,
            "summary": self.summary,
            "upto_seq": self.upto_seq,
            "anchor_seq": self.anchor_seq,
            "world_id": self.world_id,
            "input_epoch": self.input_epoch,
            "updated_at": self.updated_at,
            "max_group_seq": self.max_group_seq,
            "revision": self.revision,
            "invalidation_gen": self.invalidation_gen,
            "world_created_at": self.world_created_at,
        }


def _parse_stored_bridge_summary(
    expected_character_id: str,
    raw_value_json: Any,
) -> WindowBridgeSummary | None:
    """Deserialize a stored `system_config` value_json into `WindowBridgeSummary` safely."""
    if raw_value_json is None:
        return None
    if isinstance(raw_value_json, dict):
        data = raw_value_json
    elif isinstance(raw_value_json, str):
        cleaned = raw_value_json.strip()
        if not cleaned:
            return None
        try:
            parsed = json.loads(cleaned)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Malformed JSON in bridge summary for character_id=%s: %s",
                expected_character_id,
                exc,
            )
            return None
        if not isinstance(parsed, dict):
            logger.warning(
                "Non-dict bridge summary payload for character_id=%s (type=%s)",
                expected_character_id,
                type(parsed).__name__,
            )
            return None
        data = parsed
    else:
        logger.warning(
            "Unexpected bridge summary storage type for character_id=%s (%s)",
            expected_character_id,
            type(raw_value_json).__name__,
        )
        return None

    stored_cid = str(data.get("character_id") or "").strip()
    if stored_cid and stored_cid != expected_character_id:
        logger.warning(
            "Bridge summary character_id mismatch (key=%s stored=%s); ignoring record",
            expected_character_id,
            stored_cid,
        )
        return None

    summary = str(data.get("summary") or "").strip()
    world_id = str(data.get("world_id") or "").strip()
    updated_at = str(data.get("updated_at") or "").strip()
    raw_world_created_at = data.get("world_created_at")
    world_created_at = (
        raw_world_created_at.strip()
        if isinstance(raw_world_created_at, str)
        else ""
    )

    try:
        raw_upto = data.get("upto_seq")
        raw_anchor = data.get("anchor_seq")
        raw_epoch = data.get("input_epoch", 0)
        if isinstance(raw_upto, bool) or isinstance(raw_anchor, bool) or isinstance(raw_epoch, bool):
            raise ValueError("boolean integer field")
        upto_seq = int(raw_upto)
        anchor_seq = int(raw_anchor)
        input_epoch = int(raw_epoch)

        # Legacy records lacking `max_group_seq` conservatively default to `max(0, upto_seq)`
        # so sleeping group-chat protection never fails open on pre-upgrade rows.
        if "max_group_seq" not in data or data.get("max_group_seq") is None:
            max_group_seq = max(0, upto_seq)
        else:
            raw_mgs = data.get("max_group_seq")
            if isinstance(raw_mgs, bool):
                raise ValueError("boolean max_group_seq")
            max_group_seq = int(raw_mgs)
            if max_group_seq < 0:
                raise ValueError("negative max_group_seq")

        if "revision" not in data or data.get("revision") is None:
            revision = 1
        else:
            raw_rev = data.get("revision")
            if isinstance(raw_rev, bool):
                raise ValueError("boolean revision")
            revision = int(raw_rev)
            if revision < 1:
                raise ValueError("non-positive revision")

        if "invalidation_gen" not in data or data.get("invalidation_gen") is None:
            invalidation_gen = 0
        else:
            raw_inv = data.get("invalidation_gen")
            if isinstance(raw_inv, bool):
                raise ValueError("boolean invalidation_gen")
            invalidation_gen = int(raw_inv)
            if invalidation_gen < 0:
                raise ValueError("negative invalidation_gen")
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Invalid integer metadata in bridge summary for character_id=%s: %s",
            expected_character_id,
            exc,
        )
        return None

    return WindowBridgeSummary(
        character_id=expected_character_id,
        summary=summary,
        upto_seq=upto_seq,
        anchor_seq=anchor_seq,
        world_id=world_id,
        input_epoch=input_epoch,
        updated_at=updated_at,
        max_group_seq=max_group_seq,
        revision=revision,
        invalidation_gen=invalidation_gen,
        world_created_at=world_created_at,
    )


async def read_bridge_invalidation_gen(db_or_conn: Any, character_id: str) -> int:
    """Read persisted bridge invalidation generation for `character_id` (0 if unset)."""
    cid = str(character_id or "").strip()
    if not cid:
        return 0
    key = bridge_invgen_config_key(cid)
    try:
        if hasattr(db_or_conn, "fetchone"):
            row = await db_or_conn.fetchone(
                "SELECT value_json FROM system_config WHERE key = ?",
                (key,),
            )
        else:
            async with db_or_conn.execute(
                "SELECT value_json FROM system_config WHERE key = ?",
                (key,),
            ) as cur:
                row = await cur.fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return 0
        raise

    if row is None or row["value_json"] is None:
        return 0
    try:
        parsed = json.loads(row["value_json"])
        if isinstance(parsed, bool):
            return 0
        return max(0, int(parsed))
    except (TypeError, ValueError):
        return 0


async def bump_bridge_invalidation_gen_in_conn(conn: Any, character_id: str) -> int | None:
    """Atomically increment `window_bridge_invgen:{character_id}` inside an active write tx."""
    cid = str(character_id or "").strip()
    if not cid:
        return None
    key = bridge_invgen_config_key(cid)
    try:
        current = await read_bridge_invalidation_gen(conn, cid)
        next_gen = current + 1
        now = utc_now_iso()
        await conn.execute(
            """
            INSERT INTO system_config (key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
              value_json = excluded.value_json,
              updated_at = excluded.updated_at
            """,
            (key, json.dumps(next_gen), now),
        )
        return next_gen
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            logger.debug(
                "system_config unavailable during bridge invgen bump for character_id=%s: %s",
                cid,
                exc,
            )
            return None
        raise


def _parse_metadata_dict(raw: Any) -> dict[str, Any] | None:
    """Safely deserialize a metadata dict or JSON string into a dict (or None)."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return None
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Ignored malformed metadata_json while checking message world ownership: %s",
                exc,
            )
    return None


def _iter_metadata_dicts(
    msg: dict[str, Any],
    *,
    db_metadata_json: Any = None,
    authoritative_db: bool = False,
) -> list[dict[str, Any]]:
    """Collect parsed metadata dicts from DB (exclusively if `authoritative_db=True`) or `msg`."""
    raw_sources: list[Any] = []
    if authoritative_db:
        if db_metadata_json is not None:
            raw_sources.append(db_metadata_json)
    else:
        if isinstance(msg, dict):
            if msg.get("metadata") is not None:
                raw_sources.append(msg.get("metadata"))
            if msg.get("metadata_json") is not None:
                raw_sources.append(msg.get("metadata_json"))
        if db_metadata_json is not None:
            raw_sources.append(db_metadata_json)

    dicts: list[dict[str, Any]] = []
    for raw in raw_sources:
        parsed = _parse_metadata_dict(raw)
        if parsed is not None:
            dicts.append(parsed)
    return dicts


def _has_non_empty_meta_field(meta: dict[str, Any], key: str) -> bool:
    raw = meta.get(key)
    if raw is None or isinstance(raw, bool):
        return False
    return bool(str(raw).strip())


def is_ordinary_shared_phone_message(
    *,
    channel: Any,
    room_key: Any,
    metadata: Any = None,
) -> bool:
    """Return True iff the message is an ordinary shared phone DM/group message
    (`phone:dm:*` or `phone:group`, NOT `phone:peer:*`) with NO explicit world_id
    and NO directed_scene_id in metadata. Its incidental `room_id` MUST NOT confer
    world ownership."""
    ch = str(channel or "").strip()
    if ch and ch != "phone":
        return False

    rk = str(room_key or "").strip()
    if not (rk == "phone:group" or rk.startswith("phone:dm:")):
        return False

    if metadata is None:
        return True
    if isinstance(metadata, dict):
        meta_dict: dict[str, Any] | None = metadata
    elif isinstance(metadata, str):
        cleaned = metadata.strip()
        if not cleaned or cleaned == "null":
            return True
        meta_dict = _parse_metadata_dict(cleaned)
        if meta_dict is None:
            return False
    else:
        return False

    if _has_non_empty_meta_field(meta_dict, "world_id"):
        return False
    if _has_non_empty_meta_field(meta_dict, "directed_scene_id"):
        return False
    return True


def _extract_metadata_world_ids(
    msg: dict[str, Any],
    *,
    db_metadata_json: Any = None,
    authoritative_db: bool = False,
) -> list[str]:
    """Extract any non-empty `world_id` strings declared in message metadata or DB `metadata_json`."""
    found: list[str] = []
    for meta_dict in _iter_metadata_dicts(
        msg,
        db_metadata_json=db_metadata_json,
        authoritative_db=authoritative_db,
    ):
        raw_wid = meta_dict.get("world_id")
        if isinstance(raw_wid, str) and raw_wid.strip():
            wid = raw_wid.strip()
            if wid not in found:
                found.append(wid)
    return found


def _extract_metadata_world_created_ats(
    msg: dict[str, Any],
    *,
    db_metadata_json: Any = None,
    authoritative_db: bool = False,
) -> list[str]:
    """Extract any non-empty `world_created_at` strings declared in message metadata or DB `metadata_json`."""
    found: list[str] = []
    for meta_dict in _iter_metadata_dicts(
        msg,
        db_metadata_json=db_metadata_json,
        authoritative_db=authoritative_db,
    ):
        raw_wca = meta_dict.get("world_created_at")
        if isinstance(raw_wca, str) and raw_wca.strip():
            wca = raw_wca.strip()
            if wca not in found:
                found.append(wca)
    return found


def _extract_directed_scene_ids(
    msg: dict[str, Any],
    *,
    db_metadata_json: Any = None,
    db_room_key: Any = None,
    authoritative_db: bool = False,
) -> list[str]:
    """Extract candidate `directed_scene_id` values from metadata or `phone:peer:{scene_id}` room_key."""
    scene_ids: list[str] = []

    def _add(raw_val: Any) -> None:
        if raw_val is None or isinstance(raw_val, bool):
            return
        cleaned = str(raw_val).strip()
        if cleaned and cleaned not in scene_ids:
            scene_ids.append(cleaned)

    for meta_dict in _iter_metadata_dicts(
        msg,
        db_metadata_json=db_metadata_json,
        authoritative_db=authoritative_db,
    ):
        _add(meta_dict.get("directed_scene_id"))

    rk_sources = (
        (db_room_key,)
        if authoritative_db
        else (db_room_key, msg.get("room_key") if isinstance(msg, dict) else None)
    )
    for raw_rk in rk_sources:
        if isinstance(raw_rk, str):
            cleaned_rk = raw_rk.strip()
            if cleaned_rk.startswith("phone:peer:"):
                _add(cleaned_rk[len("phone:peer:") :])

    return scene_ids


def _extract_room_ids_from_message(
    msg: dict[str, Any],
    *,
    db_room_id: Any = None,
    db_room_key: Any = None,
    authoritative_db: bool = False,
) -> list[str]:
    """Extract authoritative non-empty `room_id` FK values (never resolves mutable `room_key` slugs)."""
    _ = db_room_key  # Retained for signature compatibility; slugs are never resolved on read.
    room_ids: list[str] = []

    def _add(val: str) -> None:
        cleaned = val.strip()
        if cleaned and cleaned not in room_ids:
            room_ids.append(cleaned)

    rid_sources = (
        (db_room_id,)
        if authoritative_db
        else (db_room_id, msg.get("room_id") if isinstance(msg, dict) else None)
    )
    for raw_rid in rid_sources:
        if isinstance(raw_rid, str) and raw_rid.strip():
            _add(raw_rid)

    return room_ids


extract_directed_scene_ids = _extract_directed_scene_ids
extract_room_ids_from_message = _extract_room_ids_from_message


async def load_world_created_at(
    db_or_conn: Any,
    world_id: str,
) -> str:
    """Return `worlds.created_at` for `world_id`, or `""` if the world does not exist or table is unavailable."""
    wid = str(world_id or "").strip()
    if not wid:
        return ""
    sql = "SELECT created_at FROM worlds WHERE id = ?"
    try:
        if hasattr(db_or_conn, "fetchone"):
            row = await db_or_conn.fetchone(sql, (wid,))
        else:
            async with db_or_conn.execute(sql, (wid,)) as cur:
                row = await cur.fetchone()
    except sqlite3.OperationalError as exc:
        logger.debug("worlds.created_at lookup unavailable for world_id=%r: %s", wid, exc)
        return ""
    if row is None or row["created_at"] is None:
        return ""
    return str(row["created_at"]).strip()


async def load_directed_scene_world_map(
    db_or_conn: Any,
    scene_ids: Iterable[str],
) -> dict[str, str]:
    """Resolve `scene_id -> world_id` via `directed_scenes`."""
    unique_ids = sorted({str(sid).strip() for sid in scene_ids if sid and str(sid).strip()})
    if not unique_ids:
        return {}

    placeholders = ",".join("?" for _ in unique_ids)
    sql = f"SELECT scene_id, world_id FROM directed_scenes WHERE scene_id IN ({placeholders})"
    try:
        if hasattr(db_or_conn, "fetchall"):
            rows = list(await db_or_conn.fetchall(sql, tuple(unique_ids)))
        else:
            async with db_or_conn.execute(sql, tuple(unique_ids)) as cur:
                rows = list(await cur.fetchall())
    except sqlite3.OperationalError as exc:
        logger.debug("directed_scenes world lookup unavailable: %s", exc)
        return {}

    mapping: dict[str, str] = {}
    for row in rows:
        sid = str(row["scene_id"] or "").strip()
        wid = str(row["world_id"] or "").strip()
        if sid and wid:
            mapping[sid] = wid
    return mapping


async def load_room_world_map(
    db_or_conn: Any,
    room_ids: Iterable[str],
) -> dict[str, str]:
    """Resolve `room_id -> world_id` via `rooms JOIN town_places` (with fallback for minimal schemas)."""
    unique_ids = sorted({str(rid).strip() for rid in room_ids if rid and str(rid).strip()})
    if not unique_ids:
        return {}

    placeholders = ",".join("?" for _ in unique_ids)
    sql_join = f"""
        SELECT r.id AS room_id, tp.world_id AS world_id
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE r.id IN ({placeholders})
    """
    sql_direct = f"SELECT id AS room_id, world_id FROM rooms WHERE id IN ({placeholders})"

    async def _query(sql: str) -> list[Any]:
        if hasattr(db_or_conn, "fetchall"):
            return list(await db_or_conn.fetchall(sql, tuple(unique_ids)))
        async with db_or_conn.execute(sql, tuple(unique_ids)) as cur:
            return list(await cur.fetchall())

    rows: list[Any]
    try:
        rows = await _query(sql_join)
    except sqlite3.OperationalError:
        try:
            rows = await _query(sql_direct)
        except sqlite3.OperationalError as exc:
            logger.debug("rooms/town_places world lookup unavailable: %s", exc)
            return {}

    mapping: dict[str, str] = {}
    for row in rows:
        rid = str(row["room_id"] or "").strip()
        wid = str(row["world_id"] or "").strip()
        if rid and wid:
            mapping[rid] = wid
    return mapping


def check_message_world_ownership(
    msg: dict[str, Any],
    *,
    target_world_id: str,
    room_world_map: dict[str, str],
    scene_world_map: dict[str, str] | None = None,
    target_world_created_at: str = "",
    db_room_id: Any = None,
    db_room_key: Any = None,
    db_metadata_json: Any = None,
    db_channel: Any = None,
    authoritative_db: bool = False,
) -> tuple[bool, str]:
    """Fail-closed world provenance check for room, backstage, directed-scene, and metadata-tagged messages.

    Rules:
    0. Ordinary shared phone messages (`phone:dm:*` or `phone:group`, NOT `phone:peer:*`,
       with NO explicit `metadata.world_id` and NO `metadata.directed_scene_id`) are ALWAYS
       allowed across worlds — their incidental `room_id` MUST NOT confer world ownership.
    1. If `metadata.world_id` is present, it MUST equal `target_world_id`.
       If `metadata.world_created_at` is present and `target_world_created_at` is non-empty,
       it MUST equal `target_world_created_at` (prevents same-ID deleted/recreated world reuse).
    2. If `metadata.directed_scene_id` (or `phone:peer:*`) is present, `directed_scenes.world_id`
       is checked: cross-world is rejected; deleted/unknown scenes without matching `metadata.world_id`
       are fail-closed rejected.
    3. For world-scoped room/backstage messages (`channel in ('in_person', 'backstage')`,
       `room_key` starting with `'room:'` or `'backstage:'`, or non-empty `room_id`):
       - NEVER resolve mutable `room_key` slugs when `room_id` is NULL/empty (e.g. after room deletion
         `ON DELETE SET NULL`): without matching immutable `metadata.world_id`, immediately fail closed
         with `orphan_null_room_id`.
       - Only when the live `room_id` FK is non-empty, check `room_world_map[room_id] == target_world_id`.
    """
    target = str(target_world_id or "").strip()
    if not target:
        return True, ""

    target_wca = str(target_world_created_at or "").strip()
    scene_map = scene_world_map or {}

    raw_effective_rk = (
        db_room_key
        if authoritative_db
        else (db_room_key if db_room_key is not None else (msg.get("room_key") if isinstance(msg, dict) else None))
    )
    raw_effective_rid = (
        db_room_id
        if authoritative_db
        else (db_room_id if db_room_id is not None else (msg.get("room_id") if isinstance(msg, dict) else None))
    )
    raw_effective_ch = (
        db_channel
        if authoritative_db
        else (db_channel if db_channel is not None else (msg.get("channel") if isinstance(msg, dict) else None))
    )
    effective_rk = str(raw_effective_rk or "").strip()
    effective_rid = str(raw_effective_rid or "").strip()
    effective_ch = str(raw_effective_ch or "").strip()

    raw_meta_sources: list[Any] = []
    if authoritative_db:
        raw_meta_sources.append(db_metadata_json)
    else:
        if isinstance(msg, dict):
            if msg.get("metadata") is not None:
                raw_meta_sources.append(msg.get("metadata"))
            if msg.get("metadata_json") is not None:
                raw_meta_sources.append(msg.get("metadata_json"))
        if db_metadata_json is not None:
            raw_meta_sources.append(db_metadata_json)
        if not raw_meta_sources:
            raw_meta_sources.append(None)

    if all(
        is_ordinary_shared_phone_message(
            channel=effective_ch,
            room_key=effective_rk,
            metadata=meta_src,
        )
        for meta_src in raw_meta_sources
    ):
        return True, ""

    meta_world_ids = _extract_metadata_world_ids(
        msg,
        db_metadata_json=db_metadata_json,
        authoritative_db=authoritative_db,
    )
    for meta_wid in meta_world_ids:
        if meta_wid != target:
            return False, f"metadata.world_id={meta_wid!r}!=target_world_id={target!r}"

    meta_world_created_ats = _extract_metadata_world_created_ats(
        msg,
        db_metadata_json=db_metadata_json,
        authoritative_db=authoritative_db,
    )
    if target_wca and meta_world_created_ats:
        for meta_wca in meta_world_created_ats:
            if meta_wca != target_wca:
                return (
                    False,
                    f"metadata.world_created_at={meta_wca!r}!=target_world_created_at={target_wca!r}",
                )

    has_matching_meta_world = bool(meta_world_ids)

    scene_ids = _extract_directed_scene_ids(
        msg,
        db_metadata_json=db_metadata_json,
        db_room_key=db_room_key,
        authoritative_db=authoritative_db,
    )
    is_peer_phone = effective_rk.startswith("phone:peer:")
    if scene_ids or is_peer_phone:
        resolved_scene_matches = False
        for sid in scene_ids:
            scene_wid = scene_map.get(sid)
            if scene_wid:
                if scene_wid != target:
                    return False, f"directed_scene:{sid}.world_id={scene_wid!r}!=target_world_id={target!r}"
                resolved_scene_matches = True
        if not resolved_scene_matches and not has_matching_meta_world:
            return (
                False,
                f"orphan_directed_scene:{scene_ids or [effective_rk or '<empty>']} lacks metadata.world_id",
            )

    room_ids = _extract_room_ids_from_message(
        msg,
        db_room_id=db_room_id,
        db_room_key=db_room_key,
        authoritative_db=authoritative_db,
    )
    is_shared_phone_rk = effective_rk == "phone:group" or effective_rk.startswith("phone:dm:")
    is_room_scoped = bool(
        effective_rk.startswith(("room:", "backstage:"))
        or effective_ch in ("in_person", "backstage")
        or ((room_ids or effective_rid) and not is_shared_phone_rk)
    )
    if is_room_scoped:
        if not room_ids:
            if not has_matching_meta_world:
                return (
                    False,
                    f"orphan_null_room_id:{effective_rk or effective_ch or '<null>'}",
                )
        else:
            resolved_room_matches = False
            for rid in room_ids:
                room_wid = room_world_map.get(rid)
                if room_wid:
                    if room_wid != target:
                        return False, f"room:{rid}.world_id={room_wid!r}!=target_world_id={target!r}"
                    resolved_room_matches = True
            if not resolved_room_matches and not has_matching_meta_world:
                return (
                    False,
                    f"orphan_room:{room_ids} lacks metadata.world_id",
                )

    return True, ""


async def filter_messages_by_world_provenance(
    conn_or_db: Any,
    messages: list[dict[str, Any]],
    target_world_id: str,
    *,
    character_id: str = "",
    context: str = "history",
    target_world_created_at: str | None = None,
) -> list[dict[str, Any]]:
    """Filter messages strictly to `target_world_id` (preserving shared phone messages; fail-closed on orphans)."""
    if not messages:
        return []
    target = str(target_world_id or "").strip()
    if not target:
        return list(messages)

    effective_wca = (
        await load_world_created_at(conn_or_db, target)
        if target_world_created_at is None
        else str(target_world_created_at).strip()
    )

    all_room_ids: list[str] = []
    all_scene_ids: list[str] = []
    for msg in messages:
        if isinstance(msg, dict):
            all_room_ids.extend(_extract_room_ids_from_message(msg))
            all_scene_ids.extend(_extract_directed_scene_ids(msg))
    room_world_map = await load_room_world_map(conn_or_db, all_room_ids)
    scene_world_map = await load_directed_scene_world_map(conn_or_db, all_scene_ids)

    kept: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        ok, reason = check_message_world_ownership(
            msg,
            target_world_id=target,
            target_world_created_at=effective_wca,
            room_world_map=room_world_map,
            scene_world_map=scene_world_map,
        )
        if not ok:
            logger.info(
                "Dropped cross-world/orphan message (%s) id=%r seq=%r for character_id=%s (%s)",
                context,
                msg.get("id"),
                msg.get("seq"),
                character_id or "<unspecified>",
                reason,
            )
            continue
        kept.append(msg)
    return kept


async def filter_messages_for_world(
    db_or_conn: Any,
    messages: list[dict[str, Any]],
    *,
    target_world_id: str,
    character_id: str,
) -> list[dict[str, Any]]:
    """Filter out messages belonging to any world other than `target_world_id` (logging each drop)."""
    return await filter_messages_by_world_provenance(
        db_or_conn,
        messages,
        target_world_id,
        character_id=character_id,
        context="evicted",
    )


async def invalidate_bridge_summary_in_conn(
    conn: Any,
    character_id: str,
    *,
    recalled_min_seq: int | None = None,
) -> bool:
    """Atomically bump `window_bridge_invgen:{character_id}` and delete stale bridge summary if needed.

    Always increments both the process-local synchronous invalidation counter and
    `window_bridge_invgen:{character_id}` (even when the character is disabled
    or no bridge summary row exists yet) so in-flight compressions/merges cannot resurrect recalled
    history or dispatch recalled text to upstream LLMs.

    Deletes `window_bridge_summary:{character_id}` when:
    - `recalled_min_seq is None` (e.g., window anchor cleared or explicit forced invalidation), OR
    - Stored JSON is corrupted/unreadable, OR
    - `int(recalled_min_seq) <= stored.upto_seq` (the recalled message may be reflected in the summary).

    Returns True iff a bridge summary row was deleted.
    """
    cid = str(character_id or "").strip()
    if not cid:
        return False

    # Synchronously fence before any await inside this invalidation transaction.
    bump_mem_invalidation_gen(cid)

    new_inv_gen = await bump_bridge_invalidation_gen_in_conn(conn, cid)
    if new_inv_gen is None:
        return False

    cfg_key = bridge_summary_config_key(cid)
    try:
        async with conn.execute(
            "SELECT value_json FROM system_config WHERE key = ?",
            (cfg_key,),
        ) as cur:
            row = await cur.fetchone()
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            logger.debug(
                "system_config unavailable during bridge summary invalidation for character_id=%s: %s",
                cid,
                exc,
            )
            return False
        raise

    if row is None:
        bump_mem_invalidation_gen(cid)
        logger.debug(
            "Bumped bridge invalidation_gen=%d for character_id=%s (no stored summary row)",
            new_inv_gen,
            cid,
        )
        return False

    should_delete = False
    reason = ""
    if recalled_min_seq is None:
        should_delete = True
        reason = "unconditional_or_anchor_cleared"
    else:
        parsed = _parse_stored_bridge_summary(cid, row["value_json"])
        if parsed is None:
            should_delete = True
            reason = "corrupted_payload"
        elif int(recalled_min_seq) <= parsed.upto_seq:
            should_delete = True
            reason = f"recalled_min_seq({int(recalled_min_seq)})<=upto_seq({parsed.upto_seq})"
        else:
            logger.debug(
                "Kept bridge summary for character_id=%s (bumped invalidation_gen=%d): "
                "recalled_min_seq=%d > upto_seq=%d",
                cid,
                new_inv_gen,
                int(recalled_min_seq),
                parsed.upto_seq,
            )

    if not should_delete:
        bump_mem_invalidation_gen(cid)
        return False

    bump_mem_invalidation_gen(cid)
    cur = await conn.execute("DELETE FROM system_config WHERE key = ?", (cfg_key,))
    deleted = int(cur.rowcount or 0) > 0
    if deleted:
        logger.info(
            "Invalidated bridge summary for character_id=%s (%s, invalidation_gen=%d)",
            cid,
            reason,
            new_inv_gen,
        )
    return deleted


async def invalidate_bridge_summaries_for_world_in_conn(
    conn: Any,
    world_id: str,
) -> list[str]:
    """Atomically delete all `window_bridge_summary:*` rows belonging to `world_id`
    inside `conn`'s active transaction, and bump `window_bridge_invgen:*` (DB + in-memory
    `_MEM_INVALIDATION_GEN`) for all affected & existing characters so no stale summary
    or in-flight compression for `world_id` can survive deletion or same-ID recreation.
    Returns sorted list of character_ids whose summaries were deleted.
    """
    target_world_id = str(world_id or "").strip()
    if not target_world_id:
        return []

    # Synchronously fence any already-tracked characters before any await in this transaction.
    for tracked_cid in list(_MEM_INVALIDATION_GEN.keys()):
        bump_mem_invalidation_gen(tracked_cid)

    try:
        async with conn.execute(
            "SELECT key, value_json FROM system_config WHERE key LIKE ?",
            (f"{BRIDGE_SUMMARY_KEY_PREFIX}%",),
        ) as cur:
            summary_rows = list(await cur.fetchall())
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            logger.debug(
                "system_config unavailable during invalidate_bridge_summaries_for_world_in_conn(%r): %s",
                target_world_id,
                exc,
            )
            return []
        raise

    deleted_cids: set[str] = set()
    keys_to_delete: list[str] = []
    for row in summary_rows:
        cfg_key = str(row["key"] or "")
        if not cfg_key.startswith(BRIDGE_SUMMARY_KEY_PREFIX):
            continue
        cid = cfg_key[len(BRIDGE_SUMMARY_KEY_PREFIX) :].strip()
        if not cid:
            continue
        parsed = _parse_stored_bridge_summary(cid, row["value_json"])
        if parsed is not None and parsed.world_id == target_world_id:
            keys_to_delete.append(cfg_key)
            deleted_cids.add(cid)

    for cfg_key in keys_to_delete:
        await conn.execute("DELETE FROM system_config WHERE key = ?", (cfg_key,))

    existing_cids: set[str] = set()
    try:
        async with conn.execute("SELECT id FROM characters") as cur:
            for crow in await cur.fetchall():
                cid = str(crow["id"] or "").strip()
                if cid:
                    existing_cids.add(cid)
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise

    chars_to_bump = sorted(deleted_cids | existing_cids)
    for cid in chars_to_bump:
        bump_mem_invalidation_gen(cid)
        await bump_bridge_invalidation_gen_in_conn(conn, cid)
        bump_mem_invalidation_gen(cid)

    sorted_deleted = sorted(deleted_cids)
    logger.info(
        "Invalidated bridge summaries for world_id=%r: deleted_summaries=%s bumped_invgen_chars=%d",
        target_world_id,
        sorted_deleted,
        len(chars_to_bump),
    )
    return sorted_deleted


def _resolve_tz(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        logger.warning(
            "Invalid system_timezone %r in WindowBridgeSummaryService; falling back to Asia/Shanghai",
            tz_name,
        )
        return ZoneInfo("Asia/Shanghai")


def _format_local_timestamp(raw_iso: Any, tz: ZoneInfo) -> str:
    if not raw_iso:
        return "--:--"
    cleaned = str(raw_iso).strip()
    if not cleaned:
        return "--:--"
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(tz).strftime("%m-%d %H:%M")
    except ValueError:
        return "--:--"


def _format_channel_label(msg: dict[str, Any]) -> str:
    channel = str(msg.get("channel") or "").strip()
    room_key = str(msg.get("room_key") or "").strip()
    if channel == "phone" or room_key.startswith("phone:"):
        if room_key == "phone:group":
            return "手机群聊"
        if room_key.startswith("phone:dm:"):
            return "手机私聊"
        if room_key.startswith("phone:peer:"):
            return "同伴手机私聊"
        return "手机消息"
    if channel == "in_person" or room_key.startswith("room:"):
        room_name = str(msg.get("room_name") or "").strip()
        place_name = str(msg.get("place_name") or "").strip()
        if place_name and room_name:
            return f"面对面·{place_name}/{room_name}"
        if room_name:
            return f"面对面·{room_name}"
        return "面对面"
    return channel or "对话"


def _parse_attachments(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return []
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    return []


def _format_attachment_tags(attachments: list[dict[str, Any]]) -> list[str]:
    tags: list[str] = []
    for att in attachments:
        mime = str(att.get("mime") or att.get("mime_type") or "").strip().lower()
        filename = str(att.get("filename") or att.get("path") or "").strip().lower()
        is_animated = bool(att.get("is_animated"))
        if is_animated or "gif" in mime or filename.endswith(".gif"):
            tags.append("[动图]")
        else:
            tags.append("[图片]")
    return tags


def _replace_char_ids_with_names(text: str, char_name_map: dict[str, str]) -> str:
    if not text or not char_name_map:
        return text
    out = text
    for cid_key in sorted(char_name_map.keys(), key=len, reverse=True):
        if cid_key and cid_key in out:
            real_name = char_name_map[cid_key]
            if real_name and real_name != cid_key:
                out = re.sub(
                    rf"(?<![A-Za-z0-9_]){re.escape(cid_key)}(?![A-Za-z0-9_])",
                    real_name,
                    out,
                )
    return out


def _sanitize_and_clamp_summary(
    raw_text: str,
    char_name_map: dict[str, str],
    *,
    max_chars: int = BRIDGE_SUMMARY_MAX_CHARS,
) -> str:
    """Clean LLM output (strip thought blocks/fences/prefixes/char IDs) and enforce `<= max_chars`."""
    if not raw_text:
        return ""
    cleaned = _THOUGHT_CLOSED_RE.sub("", str(raw_text))
    if _THOUGHT_OPEN_RE.search(cleaned):
        logger.warning("Stripped unclosed <thought>/<think> tail from bridge summary LLM output")
        cleaned = _THOUGHT_OPEN_RE.sub("", cleaned)

    cleaned = cleaned.strip()
    fence_match = _CODE_FENCE_RE.fullmatch(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    cleaned = _SUMMARY_PREFIX_RE.sub("", cleaned).strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "“" and cleaned[-1] == "”")
    ):
        cleaned = cleaned[1:-1].strip()

    # Normalize multiline / excess whitespace into compact prose.
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    cleaned = "\n".join(line for line in lines if line).strip()
    cleaned = _replace_char_ids_with_names(cleaned, char_name_map).strip()

    if not cleaned:
        return ""

    if max_chars <= 0:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned

    # Prefer cutting cleanly at the last sentence boundary within budget if it preserves >= 60% content.
    window = cleaned[:max_chars]
    min_cut = int(max_chars * 0.6)
    best_end = -1
    for sep in _SENTENCE_BOUNDARIES:
        pos = window.rfind(sep)
        if pos >= min_cut:
            best_end = max(best_end, pos + 1)
    if best_end > 0:
        return window[:best_end].rstrip()

    if max_chars == 1:
        return window[:1]
    return window[: max_chars - 1].rstrip() + "…"


def _format_evicted_transcript(
    evicted_messages: list[dict[str, Any]],
    *,
    character_id: str,
    character_name: str,
    user_name: str,
    char_name_map: dict[str, str],
    tz: ZoneInfo,
    max_chars: int = BRIDGE_INPUT_MAX_CHARS,
) -> str:
    """Format evicted messages with timestamp/channel/sender/[图片]/[动图], bounded to `<= max_chars`."""
    lines: list[str] = []
    effective_user_name = (user_name or "").strip() or "你"

    for msg in evicted_messages:
        sender_type = str(msg.get("sender_type") or "").strip()
        sender_id = str(msg.get("sender_id") or "").strip()
        if sender_type == "user":
            speaker = effective_user_name
        elif sender_type == "system_event":
            speaker = "系统"
        elif sender_type == "character":
            speaker = (
                str(msg.get("sender_name") or "").strip()
                or char_name_map.get(sender_id)
                or (character_name if sender_id == character_id else "")
                or ("同伴" if sender_id.startswith("char_") else sender_id or "同伴")
            )
        else:
            speaker = str(msg.get("sender_name") or "").strip() or sender_id or "对话者"

        raw_content = " ".join(str(msg.get("content") or "").split())
        raw_content = _replace_char_ids_with_names(raw_content, char_name_map)
        att_tags = _format_attachment_tags(_parse_attachments(msg.get("attachments")))

        parts: list[str] = []
        if raw_content:
            parts.append(raw_content)
        if att_tags:
            parts.append(" ".join(att_tags))

        # Preserve video-share-only messages when content and attachments are empty.
        if not parts:
            meta = msg.get("metadata")
            if isinstance(meta, dict) and isinstance(meta.get("tv_share"), dict):
                share_title = str(meta["tv_share"].get("title") or "").strip()
                parts.append(f"[分享视频《{share_title}》]" if share_title else "[分享视频]")

        if not parts:
            continue

        ts_label = _format_local_timestamp(msg.get("created_at"), tz)
        ch_label = _format_channel_label(msg)
        lines.append(f"[{ts_label}][{ch_label}] {speaker}: {' '.join(parts)}")

    if not lines or max_chars <= 0:
        return ""

    full_text = "\n".join(lines)
    if len(full_text) <= max_chars:
        return full_text

    # Keep the newest (tail) evicted lines closest to the current window boundary.
    omitted_prefix = "[...更早滑出记录已省略...]\n"
    budget = max(0, max_chars - len(omitted_prefix))
    kept_reversed: list[str] = []
    used = 0
    for line in reversed(lines):
        extra = len(line) + (1 if kept_reversed else 0)
        if used + extra <= budget:
            kept_reversed.append(line)
            used += extra
        else:
            if not kept_reversed and budget > 1:
                kept_reversed.append(line[-(budget - 1) :])
            break

    if not kept_reversed:
        return full_text[-max_chars:]

    truncated = omitted_prefix + "\n".join(reversed(kept_reversed))
    if len(truncated) > max_chars:
        return truncated[-max_chars:]
    return truncated


class WindowBridgeSummaryService:
    """Async per-character stepped-window bridge summary manager with recall-race fencing."""

    def __init__(self, db: Database, llm_client: Any = None) -> None:
        self.db = db
        self.llm_client = llm_client
        self._char_locks: dict[str, asyncio.Lock] = {}
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._tasks_by_char: dict[str, set[asyncio.Task[Any]]] = {}
        self._tasks_by_world: dict[str, set[asyncio.Task[Any]]] = {}
        self._task_meta: dict[asyncio.Task[Any], tuple[str, str]] = {}
        self._in_flight_world_chars: dict[str, dict[str, int]] = {}
        self._task_refs: weakref.WeakSet[asyncio.Task[Any]] = weakref.WeakSet()
        self._shutting_down: bool = False

    def _get_char_lock(self, character_id: str) -> asyncio.Lock:
        lock = self._char_locks.get(character_id)
        if lock is None:
            lock = asyncio.Lock()
            self._char_locks[character_id] = lock
        return lock

    async def _is_enabled(self, conn: Any | None = None) -> bool:
        if conn is not None:
            try:
                async with conn.execute(
                    "SELECT value_json FROM system_config WHERE key = ?",
                    ("context_bridge_summary_enabled",),
                ) as cur:
                    row = await cur.fetchone()
                if row is None or row["value_json"] is None:
                    return True
                return parse_bool_config(json.loads(row["value_json"]), default=True)
            except (TypeError, ValueError, sqlite3.OperationalError):
                return True
        raw = await self.db.get_config("context_bridge_summary_enabled", True)
        return parse_bool_config(raw, default=True)

    async def _read_active_world_id(self, *, conn: Any | None = None) -> str:
        try:
            if conn is not None:
                async with conn.execute(
                    "SELECT value_json FROM system_config WHERE key = ?",
                    ("active_world_id",),
                ) as cur:
                    row = await cur.fetchone()
                if row is None or not row["value_json"]:
                    return BUILTIN_TIDE_TOWN_WORLD_ID
                parsed = json.loads(row["value_json"])
                if isinstance(parsed, str) and parsed.strip():
                    return parsed.strip()
                return BUILTIN_TIDE_TOWN_WORLD_ID
            raw = await self.db.get_config("active_world_id", BUILTIN_TIDE_TOWN_WORLD_ID)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
            return BUILTIN_TIDE_TOWN_WORLD_ID
        except (sqlite3.OperationalError, TypeError, ValueError):
            return BUILTIN_TIDE_TOWN_WORLD_ID

    async def _read_raw_summary_with_json(
        self,
        character_id: str,
        *,
        conn: Any | None = None,
    ) -> tuple[WindowBridgeSummary | None, str | None]:
        cid = str(character_id or "").strip()
        if not cid:
            return None, None
        cfg_key = bridge_summary_config_key(cid)
        try:
            if conn is not None:
                async with conn.execute(
                    "SELECT value_json FROM system_config WHERE key = ?",
                    (cfg_key,),
                ) as cur:
                    row = await cur.fetchone()
            else:
                row = await self.db.fetchone(
                    "SELECT value_json FROM system_config WHERE key = ?",
                    (cfg_key,),
                )
        except sqlite3.OperationalError as exc:
            logger.debug(
                "system_config unavailable reading bridge summary for character_id=%s: %s",
                cid,
                exc,
            )
            return None, None
        if row is None:
            return None, None
        raw_json = row["value_json"]
        raw_str = raw_json if isinstance(raw_json, str) else None
        return _parse_stored_bridge_summary(cid, raw_json), raw_str

    async def _read_raw_summary(
        self,
        character_id: str,
        *,
        conn: Any | None = None,
    ) -> WindowBridgeSummary | None:
        record, _ = await self._read_raw_summary_with_json(character_id, conn=conn)
        return record

    async def _read_input_epoch(self, character_id: str, *, conn: Any | None = None) -> int:
        sql = "SELECT input_epoch FROM character_states WHERE character_id = ?"
        if conn is not None:
            async with conn.execute(sql, (character_id,)) as cur:
                row = await cur.fetchone()
        else:
            row = await self.db.fetchone(sql, (character_id,))
        if row is None or row["input_epoch"] is None:
            return 0
        return int(row["input_epoch"])

    async def get_valid_summary(
        self,
        character_id: str,
        *,
        active_world_id: str,
        current_window_first_seq: int | None,
        current_room_key: str | None = None,
        unread_group_floor: int | None = None,
    ) -> WindowBridgeSummary | None:
        """Return the valid non-overlapping bridge summary for `(character_id, active_world_id)`."""
        cid = str(character_id or "").strip()
        world_id = str(active_world_id or "").strip()
        if not cid or not world_id:
            logger.debug(
                "Skipped bridge summary lookup due to empty identifier: character_id=%r world_id=%r",
                cid,
                world_id,
            )
            return None

        if not await self._is_enabled():
            logger.debug(
                "Skipped bridge summary lookup for character_id=%s: context_bridge_summary_enabled=False",
                cid,
            )
            return None

        record = await self._read_raw_summary(cid)
        if record is None:
            logger.debug("No stored bridge summary found for character_id=%s", cid)
            return None

        if not record.summary or not record.summary.strip():
            logger.debug("Ignored empty bridge summary for character_id=%s", cid)
            return None

        if record.upto_seq <= 0:
            logger.info(
                "Ignored bridge summary with invalid upto_seq=%d for character_id=%s",
                record.upto_seq,
                cid,
            )
            return None

        if record.world_id != world_id:
            logger.info(
                "Rejected cross-world bridge summary for character_id=%s: stored_world=%r active_world=%r",
                cid,
                record.world_id,
                world_id,
            )
            return None

        if record.world_created_at:
            current_world_created_at = await load_world_created_at(self.db, world_id)
            if not current_world_created_at or current_world_created_at != record.world_created_at:
                logger.info(
                    "Rejected bridge summary from stale world incarnation for character_id=%s: "
                    "world_id=%r stored_created_at=%r current_created_at=%r",
                    cid,
                    world_id,
                    record.world_created_at,
                    current_world_created_at or None,
                )
                return None

        if current_window_first_seq is not None and record.upto_seq >= int(current_window_first_seq):
            logger.info(
                "Rejected overlapping bridge summary for character_id=%s: upto_seq=%d >= window_first_seq=%d",
                cid,
                record.upto_seq,
                int(current_window_first_seq),
            )
            return None

        normalized_room_key = str(current_room_key or "").strip()
        if (
            normalized_room_key != "phone:group"
            and unread_group_floor is not None
            and not isinstance(unread_group_floor, bool)
        ):
            floor_val = int(unread_group_floor)
            if record.max_group_seq > floor_val:
                logger.info(
                    "Blocked bridge summary containing unread sleeping phone:group messages for "
                    "character_id=%s: max_group_seq=%d > unread_group_floor=%d (current_room_key=%r)",
                    cid,
                    record.max_group_seq,
                    floor_val,
                    normalized_room_key or None,
                )
                return None

        return record

    def cancel_in_flight_for_character(
        self,
        character_id: str,
        *,
        recalled_min_seq: int | None = None,
    ) -> int:
        """Cancel all in-flight compression tasks for `character_id` without opening a DB write tx."""
        cid = str(character_id or "").strip()
        if not cid:
            return 0
        bump_mem_invalidation_gen(cid)
        tasks = list(self._tasks_by_char.get(cid, ()))
        cancelled = 0
        for task in tasks:
            if not task.done():
                task.cancel()
                cancelled += 1
        if cancelled > 0:
            logger.info(
                "Cancelled %d in-flight bridge summary task(s) for character_id=%s (recalled_min_seq=%r)",
                cancelled,
                cid,
                recalled_min_seq,
            )
        return cancelled

    def cancel_in_flight_for_world(self, world_id: str) -> int:
        """Cancel all in-flight compression tasks targeting `world_id` and bump `_MEM_INVALIDATION_GEN`."""
        wid = str(world_id or "").strip()
        if not wid:
            return 0
        tasks = list(self._tasks_by_world.get(wid, ()))
        bumped_cids: set[str] = set(self._in_flight_world_chars.get(wid, {}).keys())
        cancelled = 0
        for task in tasks:
            meta = self._task_meta.get(task)
            if meta is not None and meta[0]:
                bumped_cids.add(meta[0])
            if not task.done():
                task.cancel()
                cancelled += 1
        for cid in sorted(bumped_cids):
            bump_mem_invalidation_gen(cid)
        if cancelled > 0 or bumped_cids:
            logger.info(
                "Cancelled %d in-flight bridge summary task(s) for world_id=%r (bumped_chars=%s)",
                cancelled,
                wid,
                sorted(bumped_cids),
            )
        return cancelled

    async def invalidate_if_recalled(
        self,
        character_id: str,
        *,
        recalled_min_seq: int | None = None,
        db_already_invalidated: bool = False,
    ) -> None:
        """Cancel in-flight tasks and (unless `db_already_invalidated=True`) invalidate stored summary in DB."""
        cid = str(character_id or "").strip()
        if not cid:
            return
        self.cancel_in_flight_for_character(cid, recalled_min_seq=recalled_min_seq)
        if db_already_invalidated:
            logger.debug(
                "Skipped duplicate DB bridge invalidation for character_id=%s (db_already_invalidated=True)",
                cid,
            )
            return
        async with self.db.write_transaction() as conn:
            await invalidate_bridge_summary_in_conn(
                conn,
                cid,
                recalled_min_seq=recalled_min_seq,
            )

    async def delete_for_character(self, character_id: str) -> None:
        """Cancel any scheduled compression tasks and delete persisted bridge summary & invgen for `character_id`."""
        cid = str(character_id or "").strip()
        if not cid:
            return

        self.cancel_in_flight_for_character(cid)

        async with self.db.write_transaction() as conn:
            try:
                await conn.execute(
                    "DELETE FROM system_config WHERE key IN (?, ?)",
                    (bridge_summary_config_key(cid), bridge_invgen_config_key(cid)),
                )
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc).lower():
                    logger.debug(
                        "system_config unavailable during delete_for_character(%s): %s",
                        cid,
                        exc,
                    )
                else:
                    raise

    def _on_task_done(self, character_id: str, world_id: str, task: asyncio.Task[Any]) -> None:
        self._active_tasks.discard(task)
        self._task_meta.pop(task, None)
        char_tasks = self._tasks_by_char.get(character_id)
        if char_tasks is not None:
            char_tasks.discard(task)
            if not char_tasks:
                self._tasks_by_char.pop(character_id, None)
        if world_id:
            world_tasks = self._tasks_by_world.get(world_id)
            if world_tasks is not None:
                world_tasks.discard(task)
                if not world_tasks:
                    self._tasks_by_world.pop(world_id, None)

    def schedule_step_compression(
        self,
        *,
        character_id: str,
        character_name: str,
        evicted_messages: list[dict[str, Any]],
        new_anchor_seq: int,
        active_world_id: str,
        user_name: str = "你",
    ) -> asyncio.Task[Any] | None:
        """Schedule non-blocking background compression for a stepped history slice."""
        cid = str(character_id or "").strip()
        if self._shutting_down:
            logger.debug(
                "Skipped scheduling bridge summary compression for character_id=%s: service shutting down",
                cid,
            )
            return None
        if not cid or not evicted_messages:
            logger.debug(
                "Skipped scheduling bridge summary compression: character_id=%r evicted_count=%d",
                cid,
                len(evicted_messages or ()),
            )
            return None
        if self.llm_client is None or not hasattr(self.llm_client, "complete"):
            logger.info(
                "Skipped scheduling bridge summary compression for character_id=%s: llm_client unavailable",
                cid,
            )
            return None

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning(
                "Skipped scheduling bridge summary compression for character_id=%s: no running event loop",
                cid,
            )
            return None

        evicted_snapshot = [dict(m) for m in evicted_messages if isinstance(m, dict)]
        if not evicted_snapshot:
            return None

        async def _runner() -> WindowBridgeSummary | None:
            try:
                return await self.compress_evicted_messages(
                    character_id=cid,
                    character_name=character_name,
                    evicted_messages=evicted_snapshot,
                    new_anchor_seq=new_anchor_seq,
                    active_world_id=active_world_id,
                    user_name=user_name,
                )
            except asyncio.CancelledError:
                logger.debug(
                    "Bridge summary compression task cancelled for character_id=%s new_anchor_seq=%d",
                    cid,
                    int(new_anchor_seq),
                )
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Background bridge summary compression failed for character_id=%s new_anchor_seq=%d: %r",
                    cid,
                    int(new_anchor_seq),
                    exc,
                )
                return None

        wid = str(active_world_id or "").strip()
        task: asyncio.Task[Any] = loop.create_task(
            _runner(),
            name=f"window-bridge-summary:{cid}:{int(new_anchor_seq)}",
        )
        self._active_tasks.add(task)
        self._tasks_by_char.setdefault(cid, set()).add(task)
        if wid:
            self._tasks_by_world.setdefault(wid, set()).add(task)
        self._task_meta[task] = (cid, wid)
        self._task_refs.add(task)
        task.add_done_callback(lambda done_task: self._on_task_done(cid, wid, done_task))
        return task

    async def compress_evicted_messages(
        self,
        *,
        character_id: str,
        character_name: str,
        evicted_messages: list[dict[str, Any]],
        new_anchor_seq: int,
        active_world_id: str,
        user_name: str = "你",
    ) -> WindowBridgeSummary | None:
        """Compress evicted window messages (merging same-world prior summary) with recall-race fencing."""
        cid = str(character_id or "").strip()
        world_id = str(active_world_id or "").strip()
        target_anchor_seq = int(new_anchor_seq)

        if not cid or not world_id:
            logger.debug(
                "Skipped bridge summary compression due to empty identifier: character_id=%r world_id=%r",
                cid,
                world_id,
            )
            return None

        if not await self._is_enabled():
            logger.info(
                "Skipped bridge summary compression for character_id=%s: context_bridge_summary_enabled=False",
                cid,
            )
            return None

        if self.llm_client is None or not hasattr(self.llm_client, "complete"):
            logger.info(
                "Skipped bridge summary compression for character_id=%s: llm_client is None",
                cid,
            )
            return None

        if not evicted_messages:
            logger.debug(
                "Skipped bridge summary compression for character_id=%s: evicted_messages is empty",
                cid,
            )
            return None

        # Strict per-character visibility & non-overlap pre-filter on evicted slice.
        candidate_messages: list[dict[str, Any]] = []
        for msg in evicted_messages:
            if not isinstance(msg, dict):
                continue
            if msg.get("recalled_at") is not None:
                logger.debug(
                    "Excluded recalled message id=%r from bridge summary for character_id=%s",
                    msg.get("id"),
                    cid,
                )
                continue
            vis = msg.get("visible_char_ids")
            if vis is not None:
                if not isinstance(vis, (list, tuple, set)) or cid not in vis:
                    logger.warning(
                        "Hard isolation dropped non-visible message id=%r during bridge summary for character_id=%s",
                        msg.get("id"),
                        cid,
                    )
                    continue
            raw_seq = msg.get("seq")
            if raw_seq is None or isinstance(raw_seq, bool):
                logger.warning(
                    "Dropped evicted message lacking valid seq (id=%r) for character_id=%s",
                    msg.get("id"),
                    cid,
                )
                continue
            try:
                seq_val = int(raw_seq)
            except (TypeError, ValueError):
                logger.warning(
                    "Dropped evicted message with unparseable seq=%r (id=%r) for character_id=%s",
                    raw_seq,
                    msg.get("id"),
                    cid,
                )
                continue
            if seq_val <= 0 or seq_val >= target_anchor_seq:
                logger.debug(
                    "Skipped out-of-range evicted message seq=%d (new_anchor_seq=%d) for character_id=%s",
                    seq_val,
                    target_anchor_seq,
                    cid,
                )
                continue
            candidate_messages.append(msg)

        if not candidate_messages:
            logger.info(
                "Skipped bridge summary compression for character_id=%s: no valid evicted messages before anchor_seq=%d",
                cid,
                target_anchor_seq,
            )
            return None

        world_chars = self._in_flight_world_chars.setdefault(world_id, {})
        world_chars[cid] = world_chars.get(cid, 0) + 1
        try:
            return await self._compress_evicted_messages_locked(
                cid=cid,
                character_name=character_name,
                candidate_messages=candidate_messages,
                target_anchor_seq=target_anchor_seq,
                world_id=world_id,
                user_name=user_name,
            )
        finally:
            wc = self._in_flight_world_chars.get(world_id)
            if wc is not None:
                rem = wc.get(cid, 0) - 1
                if rem <= 0:
                    wc.pop(cid, None)
                else:
                    wc[cid] = rem
                if not wc:
                    self._in_flight_world_chars.pop(world_id, None)

    async def _compress_evicted_messages_locked(
        self,
        *,
        cid: str,
        character_name: str,
        candidate_messages: list[dict[str, Any]],
        target_anchor_seq: int,
        world_id: str,
        user_name: str,
    ) -> WindowBridgeSummary | None:
        async with self._get_char_lock(cid):
            # Capture synchronous in-process invalidation generation immediately upon acquiring the
            # per-character lock so ANY concurrent recall during Step 1 (auxiliary reads) or Step 3
            # (authoritative DB snapshot) deterministically aborts before calling the upstream LLM.
            mem_gen_before = get_mem_invalidation_gen(cid)

            # Step 1 (Non-authoritative auxiliary reads BEFORE authoritative DB checks):
            # Putting toggle, character info, timezone, and character name map up front ensures ZERO
            # auxiliary `await`s occur between authoritative source-row verification and upstream LLM dispatch.
            if self._shutting_down or not await self._is_enabled():
                logger.info(
                    "Skipped bridge summary compression after lock wait for character_id=%s: disabled or shutting down",
                    cid,
                )
                return None

            char_row = await self.db.fetchone(
                "SELECT id, name FROM characters WHERE id = ?",
                (cid,),
            )
            if char_row is None:
                logger.info(
                    "Skipped bridge summary compression: character_id=%s no longer exists",
                    cid,
                )
                return None
            resolved_char_name = str(character_name or "").strip() or str(char_row["name"] or cid)

            tz_raw = await self.db.get_config("system_timezone", "Asia/Shanghai")
            tz = _resolve_tz(str(tz_raw or "Asia/Shanghai"))

            all_char_rows = await self.db.fetchall("SELECT id, name FROM characters")
            char_name_map: dict[str, str] = {
                str(r["id"]): str(r["name"] or "").strip()
                for r in all_char_rows
                if r["id"] and str(r["name"] or "").strip()
            }
            char_name_map.setdefault(cid, resolved_char_name)

            # Parse candidate IDs/seqs purely synchronously before the authoritative DB snapshot.
            id_backed_ids: list[int] = []
            idless_seqs: list[int] = []
            parsed_candidates: list[tuple[dict[str, Any], int | None, int]] = []
            for msg in candidate_messages:
                seq_val = int(msg["seq"])
                if "id" in msg and msg.get("id") is not None:
                    raw_mid = msg.get("id")
                    if isinstance(raw_mid, bool):
                        logger.warning(
                            "Dropped evicted message with boolean id=%r for character_id=%s",
                            raw_mid,
                            cid,
                        )
                        continue
                    try:
                        mid_val = int(raw_mid)
                    except (TypeError, ValueError):
                        logger.warning(
                            "Dropped evicted message with invalid id=%r for character_id=%s",
                            raw_mid,
                            cid,
                        )
                        continue
                    if mid_val <= 0:
                        logger.warning(
                            "Dropped evicted message with non-positive id=%d for character_id=%s",
                            mid_val,
                            cid,
                        )
                        continue
                    id_backed_ids.append(mid_val)
                    parsed_candidates.append((msg, mid_val, seq_val))
                else:
                    idless_seqs.append(seq_val)
                    parsed_candidates.append((msg, None, seq_val))

            if not parsed_candidates:
                logger.info(
                    "Skipped bridge summary compression for character_id=%s: 0 parseable candidates",
                    cid,
                )
                return None

            # Step 2 (Authoritative DB snapshot: active world + created_at, inv_gen, prior summary, source rows, world maps):
            pre_active_world = await self._read_active_world_id()
            if pre_active_world != world_id:
                logger.info(
                    "Skipped bridge summary compression for character_id=%s: "
                    "active_world_id already switched (%r != target %r)",
                    cid,
                    pre_active_world,
                    world_id,
                )
                return None

            active_world_created_at = await load_world_created_at(self.db, world_id)
            inv_gen_before = await read_bridge_invalidation_gen(self.db, cid)
            prev_record, prev_raw_json = await self._read_raw_summary_with_json(cid)

            db_rows_by_id: dict[int, Any] = {}
            if id_backed_ids:
                unique_ids = sorted(set(id_backed_ids))
                placeholders = ",".join("?" for _ in unique_ids)
                db_rows = await self.db.fetchall(
                    f"""
                    SELECT id, seq, channel, room_id, room_key, sender_type, sender_id,
                           visible_char_ids_json, content, attachments_json,
                           recalled_at, metadata_json, created_at
                    FROM timeline_messages
                    WHERE id IN ({placeholders})
                    """,
                    tuple(unique_ids),
                )
                db_rows_by_id = {int(r["id"]): r for r in db_rows}

            # P2-R2-03: Idless inputs MUST resolve to an authoritative DB row by unique `seq`.
            db_rows_by_seq: dict[int, Any] = {}
            if idless_seqs:
                unique_seqs = sorted(set(idless_seqs))
                seq_ph = ",".join("?" for _ in unique_seqs)
                seq_rows = await self.db.fetchall(
                    f"""
                    SELECT id, seq, channel, room_id, room_key, sender_type, sender_id,
                           visible_char_ids_json, content, attachments_json,
                           recalled_at, metadata_json, created_at
                    FROM timeline_messages
                    WHERE seq IN ({seq_ph})
                    """,
                    tuple(unique_seqs),
                )
                db_rows_by_seq = {int(r["seq"]): r for r in seq_rows}

            all_room_ids: list[str] = []
            all_scene_ids: list[str] = []
            for _msg, mid_val, seq_val in parsed_candidates:
                db_row = (
                    db_rows_by_id.get(mid_val)
                    if mid_val is not None
                    else db_rows_by_seq.get(seq_val)
                )
                if db_row is None:
                    continue
                all_room_ids.extend(
                    _extract_room_ids_from_message(
                        {},
                        db_room_id=db_row["room_id"],
                        db_room_key=db_row["room_key"],
                        authoritative_db=True,
                    )
                )
                all_scene_ids.extend(
                    _extract_directed_scene_ids(
                        {},
                        db_metadata_json=db_row["metadata_json"],
                        db_room_key=db_row["room_key"],
                        authoritative_db=True,
                    )
                )

            room_world_map = await load_room_world_map(self.db, all_room_ids)
            scene_world_map = await load_directed_scene_world_map(self.db, all_scene_ids)

            # Step 4 (PURELY SYNCHRONOUS validation & prompt assembly — ZERO `await` from here to LLM call!):
            validated_messages: list[dict[str, Any]] = []
            validated_id_seq: list[tuple[int, int]] = []
            seen_db_ids: set[int] = set()
            for msg, mid_val, seq_val in parsed_candidates:
                if mid_val is not None:
                    db_row = db_rows_by_id.get(mid_val)
                    if db_row is None:
                        logger.warning(
                            "Dropped non-existent evicted message id=%d (seq=%d) before bridge LLM call "
                            "for character_id=%s",
                            mid_val,
                            seq_val,
                            cid,
                        )
                        continue
                    if int(db_row["seq"]) != seq_val:
                        logger.warning(
                            "Dropped seq-mismatched evicted message id=%d (evicted_seq=%d db_seq=%d) "
                            "before bridge LLM call for character_id=%s",
                            mid_val,
                            seq_val,
                            int(db_row["seq"]),
                            cid,
                        )
                        continue
                else:
                    db_row = db_rows_by_seq.get(seq_val)
                    if db_row is None:
                        logger.warning(
                            "Dropped unverified idless evicted message seq=%d (missing in timeline_messages) "
                            "before bridge LLM call for character_id=%s",
                            seq_val,
                            cid,
                        )
                        continue
                    mid_val = int(db_row["id"])

                if mid_val in seen_db_ids:
                    continue

                if db_row["recalled_at"] is not None:
                    logger.info(
                        "Dropped recalled evicted message id=%d (seq=%d) before bridge LLM call "
                        "for character_id=%s",
                        mid_val,
                        seq_val,
                        cid,
                    )
                    continue
                try:
                    db_vis = json.loads(db_row["visible_char_ids_json"] or "[]")
                except (TypeError, ValueError):
                    db_vis = []
                if not isinstance(db_vis, list) or cid not in db_vis:
                    logger.warning(
                        "Hard isolation dropped DB-non-visible evicted message id=%d (seq=%d) "
                        "before bridge LLM call for character_id=%s",
                        mid_val,
                        seq_val,
                        cid,
                    )
                    continue

                world_ok, world_reason = check_message_world_ownership(
                    {},
                    target_world_id=world_id,
                    target_world_created_at=active_world_created_at,
                    room_world_map=room_world_map,
                    scene_world_map=scene_world_map,
                    db_room_id=db_row["room_id"],
                    db_room_key=db_row["room_key"],
                    db_metadata_json=db_row["metadata_json"],
                    db_channel=db_row["channel"],
                    authoritative_db=True,
                )
                if not world_ok:
                    logger.info(
                        "Dropped cross-world/orphan evicted message id=%d (seq=%d) before bridge LLM call "
                        "for character_id=%s (%s)",
                        mid_val,
                        seq_val,
                        cid,
                        world_reason,
                    )
                    continue

                clean_msg = dict(msg)
                clean_msg["id"] = mid_val
                clean_msg["seq"] = int(db_row["seq"])
                clean_msg["channel"] = str(db_row["channel"] or "")
                clean_msg["room_key"] = str(db_row["room_key"] or "")
                clean_msg["room_id"] = db_row["room_id"]
                clean_msg["sender_type"] = str(db_row["sender_type"] or "")
                clean_msg["sender_id"] = str(db_row["sender_id"] or "")
                clean_msg["visible_char_ids"] = db_vis
                clean_msg["content"] = str(db_row["content"] or "")
                clean_msg["attachments"] = _parse_attachments(db_row["attachments_json"])
                clean_msg["metadata"] = _parse_metadata_dict(db_row["metadata_json"])
                clean_msg["created_at"] = db_row["created_at"]
                seen_db_ids.add(mid_val)
                validated_messages.append(clean_msg)
                validated_id_seq.append((mid_val, int(db_row["seq"])))

            if not validated_messages:
                logger.info(
                    "Skipped bridge summary LLM call for character_id=%s: "
                    "0 valid messages remaining after DB/world re-verification",
                    cid,
                )
                return None

            validated_messages.sort(key=lambda m: int(m["seq"]))
            upto_seq = int(validated_messages[-1]["seq"])
            slice_max_group_seq = max(
                (
                    int(m["seq"])
                    for m in validated_messages
                    if str(m.get("room_key") or "").strip() == "phone:group"
                ),
                default=0,
            )

            merged_prior: WindowBridgeSummary | None = None
            merged_prior_raw_json: str | None = None
            prev_summary_text = ""
            if prev_record is not None and prev_record.summary:
                same_world_incarnation = prev_record.world_id == world_id and (
                    not prev_record.world_created_at
                    or (
                        bool(active_world_created_at)
                        and prev_record.world_created_at == active_world_created_at
                    )
                )
                if same_world_incarnation:
                    if prev_record.upto_seq >= upto_seq:
                        logger.info(
                            "Skipped stale bridge summary compression for character_id=%s: "
                            "stored upto_seq=%d >= candidate upto_seq=%d (world_id=%s)",
                            cid,
                            prev_record.upto_seq,
                            upto_seq,
                            world_id,
                        )
                        return None
                    merged_prior = prev_record
                    merged_prior_raw_json = prev_raw_json
                    prev_summary_text = prev_record.summary
                else:
                    logger.info(
                        "Ignoring prior bridge summary from world_id=%r (created_at=%r) when compressing "
                        "for active world_id=%r (created_at=%r) (character_id=%s)",
                        prev_record.world_id,
                        prev_record.world_created_at or None,
                        world_id,
                        active_world_created_at or None,
                        cid,
                    )

            merged_max_group_seq = (
                max(slice_max_group_seq, merged_prior.max_group_seq)
                if merged_prior is not None
                else slice_max_group_seq
            )

            effective_user_name = (user_name or "").strip() or "你"

            if prev_summary_text:
                prefix_block = (
                    f"【此前的前情交接摘要（待融合压缩）】\n{prev_summary_text}\n\n"
                    f"【本次滑出窗口的对话记录（仅「{resolved_char_name}」可见）】\n"
                )
            else:
                prefix_block = f"【本次滑出窗口的对话记录（仅「{resolved_char_name}」可见）】\n"
            suffix_block = (
                "\n\n请整合以上内容，输出一条简洁的第三人称事实前情交接摘要"
                f"（纯中文文本，严禁超过 {BRIDGE_SUMMARY_MAX_CHARS} 字）。"
            )
            transcript_budget = max(200, BRIDGE_INPUT_MAX_CHARS - len(prefix_block) - len(suffix_block))
            transcript_text = _format_evicted_transcript(
                validated_messages,
                character_id=cid,
                character_name=resolved_char_name,
                user_name=effective_user_name,
                char_name_map=char_name_map,
                tz=tz,
                max_chars=transcript_budget,
            )
            if not transcript_text:
                logger.info(
                    "Skipped bridge summary compression for character_id=%s: formatted evicted transcript is empty",
                    cid,
                )
                return None

            user_prompt = f"{prefix_block}{transcript_text}{suffix_block}"
            if len(user_prompt) > BRIDGE_INPUT_MAX_CHARS:
                user_prompt = user_prompt[:BRIDGE_INPUT_MAX_CHARS]

            system_prompt = (
                f"你是角色「{resolved_char_name}」的对话窗口前情交接摘要器。"
                f"请严格基于「{resolved_char_name}」亲历可见的记录，用简洁、客观的第三人称中文事实语句撰写前情交接摘要。\n"
                "必须保留：\n"
                "1. 当前正在进行的话题与背景；\n"
                "2. 刚刚发生的关键事件与决定；\n"
                "3. 双方此刻的情绪走向与氛围；\n"
                "4. 尚未完成的小约定、待答问题或悬念。\n"
                "严禁事项：\n"
                "- 严禁杜撰任何未在记录中出现的事实、细节或图片画面；\n"
                f"- 严禁混入非「{resolved_char_name}」可见视角或越界信息；\n"
                "- 严禁输出标题、项目符号、JSON、代码块、思考过程或开场白；\n"
                f"- 总长度必须严格控制在 320 字以内（绝对不得超过 {BRIDGE_SUMMARY_MAX_CHARS} 字），"
                f"人称使用真实姓名（如「{effective_user_name}」「{resolved_char_name}」），禁用内部 ID。"
            )

            # Step 5 (Final synchronous gate immediately before upstream LLM call — ZERO `await` gap):
            if self._shutting_down or get_mem_invalidation_gen(cid) != mem_gen_before:
                logger.info(
                    "Aborted bridge summary LLM call for character_id=%s: "
                    "concurrent invalidation or shutdown detected before upstream dispatch (mem_gen %d -> %d)",
                    cid,
                    mem_gen_before,
                    get_mem_invalidation_gen(cid),
                )
                return None

            try:
                llm_result = await asyncio.wait_for(
                    self.llm_client.complete(
                        purpose="utility_default",
                        system_prompt=system_prompt,
                        messages=[{"role": "user", "content": user_prompt}],
                        manifest={
                            "source": "window_bridge_summary",
                            "character_id": cid,
                            "world_id": world_id,
                            "evicted_count": len(validated_messages),
                            "upto_seq": upto_seq,
                            "new_anchor_seq": target_anchor_seq,
                        },
                        character_id=cid,
                        params={
                            "temperature": BRIDGE_LLM_TEMPERATURE,
                            "max_tokens": BRIDGE_LLM_MAX_TOKENS,
                            "disable_thinking": True,
                        },
                    ),
                    timeout=BRIDGE_LLM_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "Bridge summary LLM call timed out after %.1fs for character_id=%s (upto_seq=%d)",
                    BRIDGE_LLM_TIMEOUT_S,
                    cid,
                    upto_seq,
                )
                return None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Bridge summary LLM call failed for character_id=%s (upto_seq=%d): %r",
                    cid,
                    upto_seq,
                    exc,
                )
                return None

            raw_output = str(getattr(llm_result, "content", "") or "")
            summary_text = _sanitize_and_clamp_summary(
                raw_output,
                char_name_map,
                max_chars=BRIDGE_SUMMARY_MAX_CHARS,
            )
            if not summary_text:
                logger.warning(
                    "Bridge summary LLM returned empty content for character_id=%s (upto_seq=%d); keeping prior state",
                    cid,
                    upto_seq,
                )
                return None

            # Atomic pre-write CAS & recall-race fence verification & persistence.
            now = utc_now_iso()
            async with self.db.write_transaction() as conn:
                if not await self._is_enabled(conn=conn):
                    logger.info(
                        "Discarded bridge summary write for character_id=%s: disabled mid-flight",
                        cid,
                    )
                    return None

                async with conn.execute("SELECT 1 FROM characters WHERE id = ?", (cid,)) as cur:
                    if await cur.fetchone() is None:
                        logger.warning(
                            "Recall-race fence discarded bridge summary for character_id=%s: character deleted mid-flight",
                            cid,
                        )
                        return None

                # P1-02 + P1-R3-04: Verify active world & incarnation `created_at` did not change mid-flight.
                current_active_world = await self._read_active_world_id(conn=conn)
                if current_active_world != world_id:
                    logger.warning(
                        "World-switch fence discarded bridge summary for character_id=%s: "
                        "active_world_id changed %r -> %r",
                        cid,
                        world_id,
                        current_active_world,
                    )
                    return None

                current_world_created_at = await load_world_created_at(conn, world_id)
                if current_world_created_at != active_world_created_at:
                    logger.warning(
                        "World-incarnation fence discarded bridge summary for character_id=%s: "
                        "world_id=%r created_at changed %r -> %r",
                        cid,
                        world_id,
                        active_world_created_at or None,
                        current_world_created_at or None,
                    )
                    return None

                # P1-03 + P1-R2-03: Strict invalidation_gen & in-process mem_gen CAS.
                current_inv_gen = await read_bridge_invalidation_gen(conn, cid)
                if current_inv_gen != inv_gen_before or get_mem_invalidation_gen(cid) != mem_gen_before:
                    logger.warning(
                        "Recall-race fence discarded bridge summary for character_id=%s: "
                        "invalidation_gen %d -> %d, mem_gen %d -> %d",
                        cid,
                        inv_gen_before,
                        current_inv_gen,
                        mem_gen_before,
                        get_mem_invalidation_gen(cid),
                    )
                    return None

                anchor_ok = False
                observed_anchor: int | None = None
                try:
                    async with conn.execute(
                        "SELECT anchor_seq FROM character_window_anchors WHERE character_id = ?",
                        (cid,),
                    ) as cur:
                        anchor_row = await cur.fetchone()
                    if anchor_row is not None and anchor_row["anchor_seq"] is not None:
                        observed_anchor = int(anchor_row["anchor_seq"])
                        anchor_ok = observed_anchor >= target_anchor_seq
                except sqlite3.OperationalError as exc:
                    if "no such table" in str(exc).lower():
                        logger.debug(
                            "character_window_anchors table missing (legacy schema) during bridge write for %s",
                            cid,
                        )
                        anchor_ok = True
                    else:
                        raise

                if not anchor_ok:
                    logger.warning(
                        "Recall-race fence discarded bridge summary for character_id=%s: "
                        "anchor_seq=%r < new_anchor_seq=%d (anchor rolled back or cleared)",
                        cid,
                        observed_anchor,
                        target_anchor_seq,
                    )
                    return None

                # P1-06 + P1-R2-02 defense-in-depth: re-verify every evicted message row inside write tx,
                # reloading room_id, room_key, channel, metadata_json and re-running world provenance check.
                if validated_id_seq:
                    expected_seq_by_id = {mid: seq for mid, seq in validated_id_seq}
                    check_ids = sorted(expected_seq_by_id.keys())
                    placeholders = ",".join("?" for _ in check_ids)
                    async with conn.execute(
                        f"""
                        SELECT id, seq, channel, room_id, room_key,
                               visible_char_ids_json, recalled_at, metadata_json
                        FROM timeline_messages
                        WHERE id IN ({placeholders})
                        """,
                        tuple(check_ids),
                    ) as cur:
                        live_rows = await cur.fetchall()
                    live_by_id = {int(r["id"]): r for r in live_rows}
                    tx_room_ids: list[str] = []
                    tx_scene_ids: list[str] = []
                    for lrow in live_rows:
                        tx_room_ids.extend(
                            _extract_room_ids_from_message(
                                {},
                                db_room_id=lrow["room_id"],
                                db_room_key=lrow["room_key"],
                                authoritative_db=True,
                            )
                        )
                        tx_scene_ids.extend(
                            _extract_directed_scene_ids(
                                {},
                                db_metadata_json=lrow["metadata_json"],
                                db_room_key=lrow["room_key"],
                                authoritative_db=True,
                            )
                        )
                    tx_room_world_map = await load_room_world_map(conn, tx_room_ids)
                    tx_scene_world_map = await load_directed_scene_world_map(conn, tx_scene_ids)
                    invalid_reason = ""
                    for mid, exp_seq in expected_seq_by_id.items():
                        lrow = live_by_id.get(mid)
                        if lrow is None:
                            invalid_reason = f"message id={mid} missing"
                            break
                        if lrow["recalled_at"] is not None:
                            invalid_reason = f"message id={mid} recalled mid-flight"
                            break
                        if int(lrow["seq"]) != exp_seq:
                            invalid_reason = f"message id={mid} seq changed"
                            break
                        try:
                            lvis = json.loads(lrow["visible_char_ids_json"] or "[]")
                        except (TypeError, ValueError):
                            lvis = []
                        if not isinstance(lvis, list) or cid not in lvis:
                            invalid_reason = f"message id={mid} visibility revoked"
                            break
                        tx_world_ok, tx_world_reason = check_message_world_ownership(
                            {},
                            target_world_id=world_id,
                            target_world_created_at=current_world_created_at,
                            room_world_map=tx_room_world_map,
                            scene_world_map=tx_scene_world_map,
                            db_room_id=lrow["room_id"],
                            db_room_key=lrow["room_key"],
                            db_metadata_json=lrow["metadata_json"],
                            db_channel=lrow["channel"],
                            authoritative_db=True,
                        )
                        if not tx_world_ok:
                            invalid_reason = f"message id={mid} world provenance failed ({tx_world_reason})"
                            break
                    if invalid_reason:
                        logger.warning(
                            "Recall-race fence discarded bridge summary for character_id=%s: %s",
                            cid,
                            invalid_reason,
                        )
                        return None

                # P1-03 + P1-R3-04: Strict prior-summary revision/existence/incarnation CAS.
                latest_existing, latest_raw_json = await self._read_raw_summary_with_json(
                    cid,
                    conn=conn,
                )
                latest_is_same_incarnation = (
                    latest_existing is not None
                    and latest_existing.world_id == world_id
                    and (
                        not latest_existing.world_created_at
                        or (
                            bool(current_world_created_at)
                            and latest_existing.world_created_at == current_world_created_at
                        )
                    )
                )
                if merged_prior is not None:
                    if (
                        latest_existing is None
                        or latest_existing.world_id != merged_prior.world_id
                        or latest_existing.world_created_at != merged_prior.world_created_at
                        or latest_existing.revision != merged_prior.revision
                        or (merged_prior_raw_json is not None and latest_raw_json != merged_prior_raw_json)
                    ):
                        logger.warning(
                            "Recall-race fence CAS discarded bridge summary for character_id=%s: "
                            "prior summary (rev=%d) was deleted or modified mid-flight",
                            cid,
                            merged_prior.revision,
                        )
                        return None
                elif latest_is_same_incarnation and latest_raw_json != prev_raw_json:
                    logger.warning(
                        "Recall-race fence CAS discarded bridge summary for character_id=%s: "
                        "concurrent same-world summary (rev=%d) appeared mid-flight",
                        cid,
                        latest_existing.revision if latest_existing is not None else 0,
                    )
                    return None

                if (
                    latest_is_same_incarnation
                    and latest_existing is not None
                    and latest_existing.upto_seq >= upto_seq
                ):
                    logger.info(
                        "Skipped stale bridge summary commit for character_id=%s: "
                        "newer upto_seq=%d already stored (candidate=%d)",
                        cid,
                        latest_existing.upto_seq,
                        upto_seq,
                    )
                    return None

                # P2-02: Snapshot `input_epoch` for observability without rejecting ordinary new messages.
                current_epoch = await self._read_input_epoch(cid, conn=conn)
                next_revision = (merged_prior.revision + 1) if merged_prior is not None else 1
                record = WindowBridgeSummary(
                    character_id=cid,
                    summary=summary_text,
                    upto_seq=upto_seq,
                    anchor_seq=target_anchor_seq,
                    world_id=world_id,
                    input_epoch=current_epoch,
                    updated_at=now,
                    max_group_seq=merged_max_group_seq,
                    revision=next_revision,
                    invalidation_gen=inv_gen_before,
                    world_created_at=current_world_created_at,
                )
                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                      value_json = excluded.value_json,
                      updated_at = excluded.updated_at
                    """,
                    (
                        bridge_summary_config_key(cid),
                        json.dumps(record.to_dict(), ensure_ascii=False),
                        now,
                    ),
                )

            logger.info(
                "Persisted bridge summary for character_id=%s world_id=%s upto_seq=%d anchor_seq=%d "
                "max_group_seq=%d revision=%d inv_gen=%d chars=%d",
                cid,
                world_id,
                upto_seq,
                target_anchor_seq,
                merged_max_group_seq,
                next_revision,
                inv_gen_before,
                len(summary_text),
            )
            return record

    async def shutdown(self) -> None:
        """Cancel and cleanly await all tracked background compression tasks."""
        self._shutting_down = True
        tasks = list(self._active_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._active_tasks.clear()
        self._tasks_by_char.clear()
        self._tasks_by_world.clear()
        self._task_meta.clear()
        self._in_flight_world_chars.clear()
