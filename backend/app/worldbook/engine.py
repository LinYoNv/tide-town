"""Standalone Worldbook (Lorebook) engine — explicit, scope-filtered, cache-aware lore injection."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import aiosqlite

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.world.map_service import get_active_world_id

logger = logging.getLogger(__name__)

VALID_TRIGGER_MODES = frozenset({"constant", "keyword", "regex"})
VALID_SECONDARY_LOGICS = frozenset({"and_any", "and_all", "not_any"})
VALID_INSERTION_SLOTS = frozenset({"static_prefix", "dynamic_tail"})

DEFAULT_WORLDBOOK_MAX_CHARS = 2500
DEFAULT_SCAN_DEPTH = 6
MAX_SCAN_DEPTH = 200
DEFAULT_PRIORITY = 100
DEFAULT_RECURSION_DEPTH = 1
MAX_RECURSION_DEPTH_HARD_CAP = 2
DEFAULT_REGEX_TIMEOUT_S = 0.2
MAX_REGEX_PATTERN_LENGTH = 1000
MAX_NAME_LENGTH = 200

STANDARD_EXPORT_FORMAT = "private_rp_town_worldbook"
STANDARD_EXPORT_VERSION = 1

_SAFE_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_SLASH_REGEX_RE = re.compile(r"^/(.+)/([imsugIMSUG]*)$", re.DOTALL)

# Mapping for SillyTavern selectiveLogic numeric & string values.
_TAVERN_SELECTIVE_LOGIC_MAP: dict[Any, str] = {
    0: "and_any",
    1: "not_any",  # Tavern 1=NOT_ALL; closest supported exclusion mode is not_any (logged on import)
    2: "not_any",
    3: "and_all",
    "and_any": "and_any",
    "and_all": "and_all",
    "not_any": "not_any",
    "not_all": "not_any",
}


@dataclass
class WorldbookEvalResult:
    """Structured evaluation result with transparent hit & budget-drop attribution."""

    static_entries: list[dict[str, Any]] = field(default_factory=list)
    dynamic_entries: list[dict[str, Any]] = field(default_factory=list)
    static_text: str = ""
    dynamic_text: str = ""
    matched_entries: list[dict[str, Any]] = field(default_factory=list)
    dropped_items: list[dict[str, Any]] = field(default_factory=list)
    max_chars: int = DEFAULT_WORLDBOOK_MAX_CHARS
    used_chars: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "static_entries": self.static_entries,
            "dynamic_entries": self.dynamic_entries,
            "static_text": self.static_text,
            "dynamic_text": self.dynamic_text,
            "matched_entries": self.matched_entries,
            "dropped_items": self.dropped_items,
            "max_chars": self.max_chars,
            "used_chars": self.used_chars,
        }


def _parse_regex_pattern(raw_pattern: str) -> tuple[str, int]:
    """Parse either standard Python regex or JS-style `/pattern/flags` syntax."""
    slash_match = _SLASH_REGEX_RE.match(raw_pattern)
    if slash_match:
        body, flag_chars = slash_match.group(1), slash_match.group(2)
        flags = 0
        for ch in flag_chars:
            low = ch.lower()
            if low == "i":
                flags |= re.IGNORECASE
            elif low == "m":
                flags |= re.MULTILINE
            elif low == "s":
                flags |= re.DOTALL
            elif low == "u":
                flags |= re.UNICODE
            elif low == "g":
                # Global flag is common in JS/Tavern lorebooks; search() checks existence.
                continue
            else:
                raise re.error(f"unsupported regex flag: {ch!r}")
        return body, flags
    return raw_pattern, re.IGNORECASE


def _compile_regex_strict(raw_pattern: str) -> re.Pattern[str]:
    """Validate and compile regex pattern; raises AppError on syntax or length issues."""
    if not isinstance(raw_pattern, str) or raw_pattern == "":
        raise AppError("ERR_WORLDBOOK_INVALID_REGEX", "正则表达式不能为空", status_code=400)
    if len(raw_pattern) > MAX_REGEX_PATTERN_LENGTH:
        raise AppError(
            "ERR_WORLDBOOK_INVALID_REGEX",
            f"正则表达式长度超出上限（{MAX_REGEX_PATTERN_LENGTH} 字符）",
            status_code=400,
        )
    try:
        body, flags = _parse_regex_pattern(raw_pattern)
        return re.compile(body, flags)
    except re.error as exc:
        raise AppError(
            "ERR_WORLDBOOK_INVALID_REGEX",
            f"非法正则表达式 {raw_pattern!r}：{exc}",
            status_code=400,
            detail={"pattern": raw_pattern, "error": str(exc)},
        ) from exc


def _compile_regex_safe(raw_pattern: str, *, entry_id: str) -> re.Pattern[str] | None:
    """Safely compile a regex pattern at evaluation time; logs warning instead of raising."""
    if not isinstance(raw_pattern, str) or raw_pattern == "":
        return None
    if len(raw_pattern) > MAX_REGEX_PATTERN_LENGTH:
        logger.warning(
            "Worldbook entry %s skipped overlong regex pattern (%d chars)",
            entry_id,
            len(raw_pattern),
        )
        return None
    try:
        body, flags = _parse_regex_pattern(raw_pattern)
        return re.compile(body, flags)
    except re.error as exc:
        logger.warning(
            "Worldbook entry %s failed to compile regex %r: %s",
            entry_id,
            raw_pattern,
            exc,
        )
        return None


def _parse_quantifier_at(pattern: str, idx: int) -> tuple[bool, int]:
    """Inspect whether pattern[idx:] starts with an unbounded or large (>10) quantifier.

    Returns ``(is_large_quantifier, next_index_after_quantifier)``.
    """
    n = len(pattern)
    if idx >= n:
        return False, idx
    ch = pattern[idx]
    if ch in ("*", "+"):
        nxt = idx + 1
        if nxt < n and pattern[nxt] in ("?", "+"):
            nxt += 1
        return True, nxt
    if ch == "?":
        nxt = idx + 1
        if nxt < n and pattern[nxt] in ("?", "+"):
            nxt += 1
        return False, nxt
    if ch == "{":
        close = pattern.find("}", idx + 1)
        if close != -1:
            inner = pattern[idx + 1 : close]
            m = re.fullmatch(r"(\d*)(,)?(\d*)", inner)
            if m and (m.group(1) or m.group(3)):
                nxt = close + 1
                if nxt < n and pattern[nxt] in ("?", "+"):
                    nxt += 1
                has_comma = m.group(2) is not None
                upper_str = m.group(3)
                lower_val = int(m.group(1)) if m.group(1) else 0
                is_large = (has_comma and not upper_str) or (
                    bool(upper_str) and int(upper_str) > 10
                ) or (not has_comma and lower_val > 10)
                return is_large, nxt
    return False, idx


def _has_nested_quantifier(pattern: str) -> bool:
    """Detect catastrophic nested quantifiers such as ``(a+)+`` or ``(.+)*`` in O(N)."""
    # Stack tracks whether each currently open group contains a large/unbounded quantifier.
    stack: list[bool] = []
    in_char_class = False
    i = 0
    n = len(pattern)

    while i < n:
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if in_char_class:
            if ch == "]":
                in_char_class = False
            i += 1
            continue
        if ch == "[":
            in_char_class = True
            i += 1
            if i < n and pattern[i] == "^":
                i += 1
            if i < n and pattern[i] == "]":
                i += 1
            continue
        if ch == "(":
            stack.append(False)
            i += 1
            continue
        if ch == ")":
            inner_has_quant = stack.pop() if stack else False
            i += 1
            is_large, next_i = _parse_quantifier_at(pattern, i)
            if is_large and inner_has_quant:
                return True
            if stack and (inner_has_quant or is_large):
                stack[-1] = True
            i = next_i
            continue
        is_large, next_i = _parse_quantifier_at(pattern, i)
        if next_i > i:
            if is_large and stack:
                stack[-1] = True
            i = next_i
            continue
        i += 1

    return False


def _normalize_scope_id(value: Any, *, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise AppError(
            "ERR_WORLDBOOK_INVALID_SCOPE",
            f"字段 {field_name} 必须为字符串或 null",
            status_code=400,
        )
    cleaned = value.strip()
    return cleaned if cleaned else None


def _normalize_key_list(value: Any, *, field_name: str, allow_comma_string: bool = False) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        if not allow_comma_string:
            raise AppError(
                "ERR_WORLDBOOK_INVALID_FIELD",
                f"字段 {field_name} 必须为字符串数组",
                status_code=400,
            )
        raw_items = value.split(",")
    elif isinstance(value, list):
        raw_items = value
    else:
        raise AppError(
            "ERR_WORLDBOOK_INVALID_FIELD",
            f"字段 {field_name} 必须为字符串数组",
            status_code=400,
        )

    result: list[str] = []
    for item in raw_items:
        if not isinstance(item, str):
            raise AppError(
                "ERR_WORLDBOOK_INVALID_FIELD",
                f"字段 {field_name} 的每一项都必须是字符串",
                status_code=400,
            )
        candidate = item.strip() if allow_comma_string else item
        if candidate.strip() == "":
            continue
        result.append(candidate)
    return result


def _parse_int_field(
    value: Any,
    *,
    field_name: str,
    default: int,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise AppError(
            "ERR_WORLDBOOK_INVALID_FIELD",
            f"字段 {field_name} 必须为整数",
            status_code=400,
        )
    if min_value is not None and value < min_value:
        raise AppError(
            "ERR_WORLDBOOK_INVALID_FIELD",
            f"字段 {field_name} 不能小于 {min_value}",
            status_code=400,
        )
    if max_value is not None and value > max_value:
        raise AppError(
            "ERR_WORLDBOOK_INVALID_FIELD",
            f"字段 {field_name} 不能大于 {max_value}",
            status_code=400,
        )
    return value


def _parse_json_list(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if isinstance(x, str)]
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    return [str(x) for x in parsed if isinstance(x, str)]


def _row_to_entry(row: aiosqlite.Row | Mapping[str, Any]) -> dict[str, Any]:
    row_keys = row.keys() if hasattr(row, "keys") else ()
    raw_world_id = row["scope_world_id"] if "scope_world_id" in row_keys else None
    scope_world_id = raw_world_id.strip() if isinstance(raw_world_id, str) and raw_world_id.strip() else None
    return {
        "id": str(row["id"]),
        "name": str(row["name"]),
        "content": str(row["content"]),  # verbatim — never strip()
        "enabled": bool(row["enabled"]),
        "trigger_mode": str(row["trigger_mode"]),
        "keywords": _parse_json_list(row["keywords_json"]),
        "secondary_keys": _parse_json_list(row["secondary_keys_json"]),
        "secondary_logic": str(row["secondary_logic"]),
        "scan_depth": int(row["scan_depth"]),
        "insertion_slot": str(row["insertion_slot"]),
        "priority": int(row["priority"]),
        "scope_world_id": scope_world_id,
        "scope_character_id": row["scope_character_id"],
        "scope_place_id": row["scope_place_id"],
        "scope_room_id": row["scope_room_id"],
        "updated_at": str(row["updated_at"]),
    }


def _sanitize_import_id(raw_id: Any) -> str | None:
    if raw_id is None:
        return None
    text = str(raw_id).strip()
    if not text:
        return None
    if _SAFE_ENTRY_ID_RE.fullmatch(text):
        return text
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:80]
    return cleaned if cleaned and _SAFE_ENTRY_ID_RE.fullmatch(cleaned) else None


class WorldbookEngine:
    """Explicit Worldbook (Lorebook) CRUD, evaluation, recursion, budget & import/export engine."""

    def __init__(
        self,
        db: Database,
        settings: Settings | None = None,
        *,
        regex_timeout_s: float = DEFAULT_REGEX_TIMEOUT_S,
    ) -> None:
        self.db = db
        self.settings = settings
        self.regex_timeout_s = max(0.01, float(regex_timeout_s))

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    async def list_entries(
        self,
        *,
        scope_world_id: str | None = None,
        scope_character_id: str | None = None,
        scope_place_id: str | None = None,
        scope_room_id: str | None = None,
        enabled_only: bool = False,
        include_global: bool = False,
    ) -> list[dict[str, Any]]:
        """List worldbook entries ordered by priority ASC, id ASC."""
        clauses: list[str] = []
        params: list[Any] = []

        if enabled_only:
            clauses.append("enabled = 1")

        world_scope = _normalize_scope_id(scope_world_id, field_name="scope_world_id")
        char_scope = _normalize_scope_id(scope_character_id, field_name="scope_character_id")
        place_scope = _normalize_scope_id(scope_place_id, field_name="scope_place_id")
        room_scope = _normalize_scope_id(scope_room_id, field_name="scope_room_id")

        if world_scope is not None:
            if include_global:
                clauses.append("(scope_world_id IS NULL OR TRIM(scope_world_id) = '' OR scope_world_id = ?)")
            else:
                clauses.append("scope_world_id = ?")
            params.append(world_scope)

        if char_scope is not None:
            if include_global:
                clauses.append("(scope_character_id IS NULL OR scope_character_id = ?)")
            else:
                clauses.append("scope_character_id = ?")
            params.append(char_scope)

        if place_scope is not None:
            if include_global:
                clauses.append("(scope_place_id IS NULL OR scope_place_id = ?)")
            else:
                clauses.append("scope_place_id = ?")
            params.append(place_scope)

        if room_scope is not None:
            if include_global:
                clauses.append("(scope_room_id IS NULL OR scope_room_id = ?)")
            else:
                clauses.append("scope_room_id = ?")
            params.append(room_scope)

        sql = "SELECT * FROM worldbook_entries"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY priority ASC, id ASC"

        rows = await self.db.fetchall(sql, params)
        return [_row_to_entry(r) for r in rows]

    async def get_entry(self, entry_id: str) -> dict[str, Any]:
        """Fetch a single worldbook entry by ID or raise 404 AppError."""
        row = await self.db.fetchone(
            "SELECT * FROM worldbook_entries WHERE id = ?",
            (entry_id,),
        )
        if row is None:
            raise AppError(
                "ERR_WORLDBOOK_NOT_FOUND",
                f"世界书词条不存在：{entry_id}",
                status_code=404,
                detail={"id": entry_id},
            )
        return _row_to_entry(row)

    async def create_entry(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and create a new worldbook entry (preserving content verbatim)."""
        normalized = await self._validate_and_normalize_entry(payload, is_create=True)

        existing = await self.db.fetchone(
            "SELECT id FROM worldbook_entries WHERE id = ?",
            (normalized["id"],),
        )
        if existing is not None:
            raise AppError(
                "ERR_WORLDBOOK_DUPLICATE_ID",
                f"世界书词条 ID 已存在：{normalized['id']}",
                status_code=409,
                detail={"id": normalized["id"]},
            )

        now = utc_now_iso()
        await self.db.execute_write(
            """
            INSERT INTO worldbook_entries (
              id, name, content, enabled, trigger_mode,
              keywords_json, secondary_keys_json, secondary_logic,
              scan_depth, insertion_slot, priority,
              scope_world_id, scope_character_id, scope_place_id, scope_room_id, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                normalized["id"],
                normalized["name"],
                normalized["content"],
                1 if normalized["enabled"] else 0,
                normalized["trigger_mode"],
                json.dumps(normalized["keywords"], ensure_ascii=False),
                json.dumps(normalized["secondary_keys"], ensure_ascii=False),
                normalized["secondary_logic"],
                normalized["scan_depth"],
                normalized["insertion_slot"],
                normalized["priority"],
                normalized["scope_world_id"],
                normalized["scope_character_id"],
                normalized["scope_place_id"],
                normalized["scope_room_id"],
                now,
            ),
        )
        return await self.get_entry(normalized["id"])

    async def update_entry(self, entry_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Partially update an existing worldbook entry (preserving content verbatim)."""
        existing = await self.get_entry(entry_id)

        merged: dict[str, Any] = {
            "id": existing["id"],
            "name": payload["name"] if "name" in payload else existing["name"],
            "content": payload["content"] if "content" in payload else existing["content"],
            "enabled": payload["enabled"] if "enabled" in payload else existing["enabled"],
            "trigger_mode": (
                payload["trigger_mode"] if "trigger_mode" in payload else existing["trigger_mode"]
            ),
            "keywords": payload["keywords"] if "keywords" in payload else existing["keywords"],
            "secondary_keys": (
                payload["secondary_keys"]
                if "secondary_keys" in payload
                else existing["secondary_keys"]
            ),
            "secondary_logic": (
                payload["secondary_logic"]
                if "secondary_logic" in payload
                else existing["secondary_logic"]
            ),
            "scan_depth": payload["scan_depth"] if "scan_depth" in payload else existing["scan_depth"],
            "insertion_slot": (
                payload["insertion_slot"]
                if "insertion_slot" in payload
                else existing["insertion_slot"]
            ),
            "priority": payload["priority"] if "priority" in payload else existing["priority"],
            "scope_world_id": (
                payload["scope_world_id"]
                if "scope_world_id" in payload
                else existing["scope_world_id"]
            ),
            "scope_character_id": (
                payload["scope_character_id"]
                if "scope_character_id" in payload
                else existing["scope_character_id"]
            ),
            "scope_place_id": (
                payload["scope_place_id"]
                if "scope_place_id" in payload
                else existing["scope_place_id"]
            ),
            "scope_room_id": (
                payload["scope_room_id"]
                if "scope_room_id" in payload
                else existing["scope_room_id"]
            ),
        }

        normalized = await self._validate_and_normalize_entry(merged, is_create=False)
        now = utc_now_iso()
        await self.db.execute_write(
            """
            UPDATE worldbook_entries
            SET name = ?, content = ?, enabled = ?, trigger_mode = ?,
                keywords_json = ?, secondary_keys_json = ?, secondary_logic = ?,
                scan_depth = ?, insertion_slot = ?, priority = ?,
                scope_world_id = ?, scope_character_id = ?, scope_place_id = ?, scope_room_id = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                normalized["name"],
                normalized["content"],
                1 if normalized["enabled"] else 0,
                normalized["trigger_mode"],
                json.dumps(normalized["keywords"], ensure_ascii=False),
                json.dumps(normalized["secondary_keys"], ensure_ascii=False),
                normalized["secondary_logic"],
                normalized["scan_depth"],
                normalized["insertion_slot"],
                normalized["priority"],
                normalized["scope_world_id"],
                normalized["scope_character_id"],
                normalized["scope_place_id"],
                normalized["scope_room_id"],
                now,
                entry_id,
            ),
        )
        return await self.get_entry(entry_id)

    async def delete_entry(self, entry_id: str) -> dict[str, Any]:
        """Delete a worldbook entry by ID or raise 404 AppError."""
        await self.get_entry(entry_id)
        await self.db.execute_write(
            "DELETE FROM worldbook_entries WHERE id = ?",
            (entry_id,),
        )
        return {"deleted": True, "id": entry_id}

    # ------------------------------------------------------------------
    # Evaluation (3-level scope + 3 trigger modes + secondary + recursion + budget)
    # ------------------------------------------------------------------

    async def evaluate(
        self,
        messages: Sequence[str | Mapping[str, Any]],
        *,
        world_id: str | None = None,
        character_id: str | None = None,
        place_id: str | None = None,
        room_id: str | None = None,
        max_chars: int | None = None,
        recursion_enabled: bool = True,
        max_recursion_depth: int | None = None,
    ) -> WorldbookEvalResult:
        """Evaluate worldbook entries against recent messages & 4-level scope (world/char/place/room)."""
        effective_world_id = _normalize_scope_id(world_id, field_name="world_id") or await get_active_world_id(self.db)
        effective_char_id = _normalize_scope_id(character_id, field_name="character_id")
        effective_place_id = _normalize_scope_id(place_id, field_name="place_id")
        effective_room_id = _normalize_scope_id(room_id, field_name="room_id")

        # If caller supplied room_id without place_id, infer place_id from rooms table (scoped to active world).
        if effective_room_id is not None and effective_place_id is None:
            room_row = await self.db.fetchone(
                """
                SELECT r.place_id
                FROM rooms r
                JOIN town_places tp ON tp.id = r.place_id
                WHERE r.id = ? AND tp.world_id = ?
                """,
                (effective_room_id, effective_world_id),
            )
            if room_row is not None:
                effective_place_id = str(room_row["place_id"])

        # Resolve budget cap
        if max_chars is None:
            cfg_max = await self.db.get_config("worldbook_max_chars", DEFAULT_WORLDBOOK_MAX_CHARS)
            try:
                effective_max_chars = int(cfg_max)
            except (TypeError, ValueError):
                effective_max_chars = DEFAULT_WORLDBOOK_MAX_CHARS
        else:
            effective_max_chars = int(max_chars)
        if effective_max_chars < 0:
            raise AppError("ERR_WORLDBOOK_INVALID_BUDGET", "max_chars 不能为负数", status_code=400)

        # Resolve recursion depth (hard capped at 2)
        if not recursion_enabled:
            effective_recursion_depth = 0
        else:
            if max_recursion_depth is None:
                cfg_depth = await self.db.get_config(
                    "worldbook_max_recursion_depth", DEFAULT_RECURSION_DEPTH
                )
                try:
                    raw_depth = int(cfg_depth)
                except (TypeError, ValueError):
                    raw_depth = DEFAULT_RECURSION_DEPTH
            else:
                raw_depth = int(max_recursion_depth)
            effective_recursion_depth = max(0, min(raw_depth, MAX_RECURSION_DEPTH_HARD_CAP))

        # 1. Hard 4-level scope filter in SQL (active world + character + place + room)
        rows = await self.db.fetchall(
            """
            SELECT wb.*
            FROM worldbook_entries wb
            LEFT JOIN town_places tp_p ON tp_p.id = wb.scope_place_id
            LEFT JOIN rooms r_s ON r_s.id = wb.scope_room_id
            LEFT JOIN town_places tp_r ON tp_r.id = r_s.place_id
            WHERE wb.enabled = 1
              AND (wb.scope_world_id IS NULL OR TRIM(wb.scope_world_id) = '' OR wb.scope_world_id = ?)
              AND (wb.scope_character_id IS NULL OR wb.scope_character_id = ?)
              AND (wb.scope_place_id IS NULL OR (wb.scope_place_id = ? AND tp_p.world_id = ?))
              AND (wb.scope_room_id IS NULL OR (wb.scope_room_id = ? AND tp_r.world_id = ?))
            ORDER BY wb.priority ASC, wb.id ASC
            """,
            (
                effective_world_id,
                effective_char_id,
                effective_place_id,
                effective_world_id,
                effective_room_id,
                effective_world_id,
            ),
        )
        candidates = [_row_to_entry(r) for r in rows]
        if not candidates:
            return WorldbookEvalResult(max_chars=effective_max_chars, used_chars=0)

        # Normalize incoming messages
        msg_texts: list[str] = []
        for item in messages:
            if isinstance(item, Mapping):
                raw_text = item.get("content", "")
                msg_texts.append(raw_text if isinstance(raw_text, str) else str(raw_text or ""))
            elif isinstance(item, str):
                msg_texts.append(item)
            else:
                msg_texts.append(str(item))

        # 2. Depth-0 direct evaluation
        visited_ids: set[str] = set()
        triggered: list[tuple[dict[str, Any], str, int]] = []
        frontier: list[dict[str, Any]] = []
        scan_text_cache: dict[int, str] = {}

        def _get_scan_text(depth: int) -> str:
            if depth <= 0 or not msg_texts:
                return ""
            if depth not in scan_text_cache:
                scan_text_cache[depth] = "\n".join(msg_texts[-depth:])
            return scan_text_cache[depth]

        for entry in candidates:
            entry_id = entry["id"]
            mode = entry["trigger_mode"]
            if mode == "constant":
                visited_ids.add(entry_id)
                triggered.append((entry, "constant", 0))
                frontier.append(entry)
                continue

            scan_text = _get_scan_text(entry["scan_depth"])
            if not scan_text:
                continue

            hit = await self._match_entry(entry, primary_text=scan_text, secondary_text=scan_text)
            if hit is not None:
                visited_ids.add(entry_id)
                triggered.append((entry, hit, 0))
                frontier.append(entry)

        # 3. Recursive scanning with cycle prevention (`visited_ids`) and hard depth cap
        depth = 1
        while depth <= effective_recursion_depth and frontier:
            recursive_text = "\n".join(e["content"] for e in frontier if e["content"])
            if not recursive_text:
                break

            next_frontier: list[dict[str, Any]] = []
            for entry in candidates:
                entry_id = entry["id"]
                if entry_id in visited_ids:
                    continue
                if entry["trigger_mode"] == "constant":
                    continue

                base_scan = _get_scan_text(entry["scan_depth"])
                secondary_corpus = f"{base_scan}\n{recursive_text}" if base_scan else recursive_text
                hit = await self._match_entry(
                    entry,
                    primary_text=recursive_text,
                    secondary_text=secondary_corpus,
                )
                if hit is not None:
                    visited_ids.add(entry_id)
                    triggered.append((entry, hit, depth))
                    next_frontier.append(entry)

            frontier = next_frontier
            depth += 1

        # 4. Priority-based budget packing (decoupled from discovery order)
        # Smaller priority value = retained first; tie-break deterministically by id ASC.
        triggered.sort(key=lambda item: (item[0]["priority"], item[0]["id"]))

        kept_static: list[dict[str, Any]] = []
        kept_dynamic: list[dict[str, Any]] = []
        matched_entries: list[dict[str, Any]] = []
        dropped_items: list[dict[str, Any]] = []

        used_chars = 0
        slot_counts: dict[str, int] = {"static_prefix": 0, "dynamic_tail": 0}

        for entry, hit, rec_depth in triggered:
            content = entry["content"]
            chars = len(content)
            slot = entry["insertion_slot"]

            if chars > effective_max_chars:
                dropped_items.append(
                    {
                        "source": f"worldbook:{entry['id']}",
                        "id": entry["id"],
                        "name": entry["name"],
                        "reason": "oversize",
                        "chars": chars,
                        "priority": entry["priority"],
                        "insertion_slot": slot,
                    }
                )
                logger.info(
                    "Worldbook entry dropped (oversize): id=%s name=%r chars=%d max_chars=%d",
                    entry["id"],
                    entry["name"],
                    chars,
                    effective_max_chars,
                )
                continue

            sep = 1 if slot_counts.get(slot, 0) > 0 else 0
            if used_chars + sep + chars > effective_max_chars:
                dropped_items.append(
                    {
                        "source": f"worldbook:{entry['id']}",
                        "id": entry["id"],
                        "name": entry["name"],
                        "reason": "budget",
                        "chars": chars,
                        "priority": entry["priority"],
                        "insertion_slot": slot,
                    }
                )
                logger.info(
                    "Worldbook entry dropped (budget): id=%s name=%r chars=%d used=%d max_chars=%d",
                    entry["id"],
                    entry["name"],
                    chars,
                    used_chars,
                    effective_max_chars,
                )
                continue

            used_chars += sep + chars
            slot_counts[slot] = slot_counts.get(slot, 0) + 1

            selected_record = {
                "id": entry["id"],
                "name": entry["name"],
                "content": content,
                "trigger_mode": entry["trigger_mode"],
                "hit": hit,
                "insertion_slot": slot,
                "priority": entry["priority"],
                "recursion_depth": rec_depth,
                "chars": chars,
                "scope_world_id": entry["scope_world_id"],
                "scope_character_id": entry["scope_character_id"],
                "scope_place_id": entry["scope_place_id"],
                "scope_room_id": entry["scope_room_id"],
            }
            if slot == "static_prefix":
                kept_static.append(selected_record)
            else:
                kept_dynamic.append(selected_record)

            matched_entries.append(
                {
                    "id": entry["id"],
                    "name": entry["name"],
                    "trigger_mode": entry["trigger_mode"],
                    "hit": hit,
                    "insertion_slot": slot,
                    "recursion_depth": rec_depth,
                    "chars": chars,
                    "priority": entry["priority"],
                }
            )

        # 5. Deterministic output ordering: priority ASC, id ASC
        kept_static.sort(key=lambda e: (e["priority"], e["id"]))
        kept_dynamic.sort(key=lambda e: (e["priority"], e["id"]))
        matched_entries.sort(key=lambda e: (e["priority"], e["id"]))

        static_text = "\n".join(e["content"] for e in kept_static)
        dynamic_text = "\n".join(e["content"] for e in kept_dynamic)

        return WorldbookEvalResult(
            static_entries=kept_static,
            dynamic_entries=kept_dynamic,
            static_text=static_text,
            dynamic_text=dynamic_text,
            matched_entries=matched_entries,
            dropped_items=dropped_items,
            max_chars=effective_max_chars,
            used_chars=used_chars,
        )

    # ------------------------------------------------------------------
    # JSON Export & Import (standard + SillyTavern simplified Lorebook)
    # ------------------------------------------------------------------

    async def export_json(self) -> dict[str, Any]:
        """Export all worldbook entries in standard structured JSON format."""
        entries = await self.list_entries()
        exported_entries = [
            {
                "id": e["id"],
                "name": e["name"],
                "content": e["content"],
                "enabled": e["enabled"],
                "trigger_mode": e["trigger_mode"],
                "keywords": list(e["keywords"]),
                "secondary_keys": list(e["secondary_keys"]),
                "secondary_logic": e["secondary_logic"],
                "scan_depth": e["scan_depth"],
                "insertion_slot": e["insertion_slot"],
                "priority": e["priority"],
                "scope_world_id": e["scope_world_id"],
                "scope_character_id": e["scope_character_id"],
                "scope_place_id": e["scope_place_id"],
                "scope_room_id": e["scope_room_id"],
            }
            for e in entries
        ]
        return {
            "format": STANDARD_EXPORT_FORMAT,
            "version": STANDARD_EXPORT_VERSION,
            "exported_at": utc_now_iso(),
            "entries": exported_entries,
        }

    async def import_json(
        self,
        payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        replace: bool = False,
    ) -> dict[str, Any]:
        """Atomically import entries from standard JSON or simplified Tavern Lorebook format."""
        raw_items, source_format = self._extract_import_items(payload)

        normalized_entries: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        warnings: list[str] = []

        for idx, (raw_key, raw_item) in enumerate(raw_items):
            if not isinstance(raw_item, Mapping):
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_IMPORT",
                    f"第 {idx + 1} 条导入词条不是对象",
                    status_code=400,
                )

            if source_format == "tavern" and not self._is_standard_entry(raw_item):
                converted, item_warnings = self._convert_tavern_entry(
                    raw_item,
                    fallback_key=raw_key,
                    index=idx,
                )
                warnings.extend(item_warnings)
                if converted is None:
                    continue
                candidate_payload = converted
            else:
                candidate_payload = dict(raw_item)

            normalized = await self._validate_and_normalize_entry(
                candidate_payload,
                is_create=True,
                allow_duplicate_auto_id=seen_ids if source_format == "tavern" else None,
            )

            entry_id = normalized["id"]
            if entry_id in seen_ids:
                raise AppError(
                    "ERR_WORLDBOOK_DUPLICATE_ID",
                    f"导入数据中存在重复词条 ID：{entry_id}",
                    status_code=400,
                    detail={"id": entry_id},
                )
            seen_ids.add(entry_id)
            normalized_entries.append(normalized)

        now = utc_now_iso()
        created = 0
        updated = 0

        async with self.db.write_transaction() as conn:
            if replace:
                await conn.execute("DELETE FROM worldbook_entries")
                existing_ids: set[str] = set()
            else:
                async with conn.execute("SELECT id FROM worldbook_entries") as cur:
                    rows = await cur.fetchall()
                    existing_ids = {str(r["id"]) for r in rows}

            for item in normalized_entries:
                if item["id"] in existing_ids:
                    updated += 1
                else:
                    created += 1

                await conn.execute(
                    """
                    INSERT INTO worldbook_entries (
                      id, name, content, enabled, trigger_mode,
                      keywords_json, secondary_keys_json, secondary_logic,
                      scan_depth, insertion_slot, priority,
                      scope_world_id, scope_character_id, scope_place_id, scope_room_id, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                      name = excluded.name,
                      content = excluded.content,
                      enabled = excluded.enabled,
                      trigger_mode = excluded.trigger_mode,
                      keywords_json = excluded.keywords_json,
                      secondary_keys_json = excluded.secondary_keys_json,
                      secondary_logic = excluded.secondary_logic,
                      scan_depth = excluded.scan_depth,
                      insertion_slot = excluded.insertion_slot,
                      priority = excluded.priority,
                      scope_world_id = excluded.scope_world_id,
                      scope_character_id = excluded.scope_character_id,
                      scope_place_id = excluded.scope_place_id,
                      scope_room_id = excluded.scope_room_id,
                      updated_at = excluded.updated_at
                    """,
                    (
                        item["id"],
                        item["name"],
                        item["content"],
                        1 if item["enabled"] else 0,
                        item["trigger_mode"],
                        json.dumps(item["keywords"], ensure_ascii=False),
                        json.dumps(item["secondary_keys"], ensure_ascii=False),
                        item["secondary_logic"],
                        item["scan_depth"],
                        item["insertion_slot"],
                        item["priority"],
                        item["scope_world_id"],
                        item["scope_character_id"],
                        item["scope_place_id"],
                        item["scope_room_id"],
                        now,
                    ),
                )

        all_entries = await self.list_entries()
        imported_id_set = {e["id"] for e in normalized_entries}
        imported_entries = [e for e in all_entries if e["id"] in imported_id_set]

        return {
            "imported": len(normalized_entries),
            "created": created,
            "updated": updated,
            "replaced": replace,
            "source_format": source_format,
            "warnings": warnings,
            "entries": imported_entries,
        }

    # ------------------------------------------------------------------
    # Internal matching & validation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _run_regex_search(compiled: re.Pattern[str], text: str) -> re.Match[str] | None:
        return compiled.search(text)

    async def _match_regex_safe(
        self,
        raw_pattern: str,
        text: str,
        *,
        entry_id: str,
    ) -> str | None:
        compiled = _compile_regex_safe(raw_pattern, entry_id=entry_id)
        if compiled is None:
            return None
        if _has_nested_quantifier(compiled.pattern):
            logger.warning(
                "Worldbook entry %s skipped unsafe nested-quantifier regex %r",
                entry_id,
                raw_pattern,
            )
            return None
        try:
            match = await asyncio.wait_for(
                asyncio.to_thread(self._run_regex_search, compiled, text),
                timeout=self.regex_timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Worldbook entry %s regex match timed out after %.3fs: %r",
                entry_id,
                self.regex_timeout_s,
                raw_pattern,
            )
            return None
        except Exception as exc:
            logger.warning(
                "Worldbook entry %s regex match raised error for %r: %s",
                entry_id,
                raw_pattern,
                exc,
            )
            return None

        if match is None:
            return None
        matched_text = match.group(0)
        return matched_text if matched_text else raw_pattern

    async def _match_single_secondary_key(
        self,
        key: str,
        text: str,
        text_folded: str,
        *,
        entry_id: str,
    ) -> bool:
        if not key:
            return False
        if _SLASH_REGEX_RE.match(key):
            hit = await self._match_regex_safe(key, text, entry_id=entry_id)
            return hit is not None
        return key.casefold() in text_folded

    async def _match_entry(
        self,
        entry: Mapping[str, Any],
        *,
        primary_text: str,
        secondary_text: str,
    ) -> str | None:
        mode = entry["trigger_mode"]
        keywords: list[str] = entry["keywords"]
        entry_id = str(entry["id"])

        if not keywords:
            return None

        primary_hit: str | None = None
        if mode == "keyword":
            folded_text = primary_text.casefold()
            for kw in keywords:
                if kw and kw.casefold() in folded_text:
                    primary_hit = kw
                    break
        elif mode == "regex":
            for pattern in keywords:
                if not pattern:
                    continue
                hit = await self._match_regex_safe(pattern, primary_text, entry_id=entry_id)
                if hit is not None:
                    primary_hit = hit
                    break
        else:
            return None

        if primary_hit is None:
            return None

        secondary_keys: list[str] = entry["secondary_keys"]
        if not secondary_keys:
            return primary_hit

        logic = entry["secondary_logic"]
        sec_folded = secondary_text.casefold()

        if logic == "and_any":
            for sk in secondary_keys:
                if await self._match_single_secondary_key(
                    sk, secondary_text, sec_folded, entry_id=entry_id
                ):
                    return primary_hit
            return None

        if logic == "and_all":
            for sk in secondary_keys:
                if not await self._match_single_secondary_key(
                    sk, secondary_text, sec_folded, entry_id=entry_id
                ):
                    return None
            return primary_hit

        if logic == "not_any":
            for sk in secondary_keys:
                if await self._match_single_secondary_key(
                    sk, secondary_text, sec_folded, entry_id=entry_id
                ):
                    return None
            return primary_hit

        logger.warning("Worldbook entry %s has unknown secondary_logic=%r", entry_id, logic)
        return None

    async def _validate_and_normalize_entry(
        self,
        payload: Mapping[str, Any],
        *,
        is_create: bool,
        allow_duplicate_auto_id: set[str] | None = None,
    ) -> dict[str, Any]:
        # ID
        raw_id = payload.get("id")
        if raw_id is None or (isinstance(raw_id, str) and raw_id.strip() == ""):
            if not is_create:
                raise AppError("ERR_WORLDBOOK_INVALID_ID", "词条 ID 不能为空", status_code=400)
            entry_id = f"wb_{secrets.token_urlsafe(8)}"
            if allow_duplicate_auto_id is not None:
                while entry_id in allow_duplicate_auto_id:
                    entry_id = f"wb_{secrets.token_urlsafe(8)}"
        else:
            if not isinstance(raw_id, str):
                raise AppError("ERR_WORLDBOOK_INVALID_ID", "词条 ID 必须为字符串", status_code=400)
            entry_id = raw_id.strip()
            if not _SAFE_ENTRY_ID_RE.fullmatch(entry_id):
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_ID",
                    "词条 ID 仅允许 1~80 位字母、数字、下划线、点或连字符",
                    status_code=400,
                )

        # Name
        raw_name = payload.get("name")
        if not isinstance(raw_name, str) or raw_name.strip() == "":
            raise AppError("ERR_WORLDBOOK_INVALID_NAME", "词条名称不能为空", status_code=400)
        name = raw_name.strip()
        if len(name) > MAX_NAME_LENGTH:
            raise AppError(
                "ERR_WORLDBOOK_INVALID_NAME",
                f"词条名称不能超过 {MAX_NAME_LENGTH} 字",
                status_code=400,
            )

        # Content — CRITICAL: check blank with strip(), store verbatim without strip()!
        raw_content = payload.get("content")
        if not isinstance(raw_content, str) or raw_content.strip() == "":
            raise AppError("ERR_WORLDBOOK_INVALID_CONTENT", "词条内容不能为空", status_code=400)
        content = raw_content

        # Enabled
        raw_enabled = payload.get("enabled", True)
        if not isinstance(raw_enabled, bool):
            raise AppError("ERR_WORLDBOOK_INVALID_FIELD", "enabled 必须为布尔值", status_code=400)
        enabled = raw_enabled

        # Trigger mode
        raw_trigger_mode = payload.get("trigger_mode", "keyword")
        if not isinstance(raw_trigger_mode, str) or raw_trigger_mode not in VALID_TRIGGER_MODES:
            raise AppError(
                "ERR_WORLDBOOK_INVALID_TRIGGER_MODE",
                f"不支持的 trigger_mode：{raw_trigger_mode!r}（仅支持 constant / keyword / regex）",
                status_code=400,
            )
        trigger_mode = raw_trigger_mode

        # Secondary logic
        raw_sec_logic = payload.get("secondary_logic", "and_any")
        if not isinstance(raw_sec_logic, str) or raw_sec_logic not in VALID_SECONDARY_LOGICS:
            raise AppError(
                "ERR_WORLDBOOK_INVALID_SECONDARY_LOGIC",
                f"不支持的 secondary_logic：{raw_sec_logic!r}（仅支持 and_any / and_all / not_any）",
                status_code=400,
            )
        secondary_logic = raw_sec_logic

        # Insertion slot — defaults to static_prefix for constant entries, dynamic_tail otherwise
        raw_slot = payload.get("insertion_slot")
        if raw_slot is None:
            insertion_slot = "static_prefix" if trigger_mode == "constant" else "dynamic_tail"
        else:
            if not isinstance(raw_slot, str) or raw_slot not in VALID_INSERTION_SLOTS:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SLOT",
                    f"不支持的 insertion_slot：{raw_slot!r}（仅支持 static_prefix / dynamic_tail）",
                    status_code=400,
                )
            insertion_slot = raw_slot

        # Keywords & secondary keys
        keywords = _normalize_key_list(payload.get("keywords"), field_name="keywords")
        secondary_keys = _normalize_key_list(
            payload.get("secondary_keys"), field_name="secondary_keys"
        )

        # Validate regex syntax strictly on write
        if trigger_mode == "regex":
            for pattern in keywords:
                _compile_regex_strict(pattern)
        for sk in secondary_keys:
            if _SLASH_REGEX_RE.match(sk):
                _compile_regex_strict(sk)

        # Numeric settings
        scan_depth = _parse_int_field(
            payload.get("scan_depth"),
            field_name="scan_depth",
            default=DEFAULT_SCAN_DEPTH,
            min_value=1,
            max_value=MAX_SCAN_DEPTH,
        )
        priority = _parse_int_field(
            payload.get("priority"),
            field_name="priority",
            default=DEFAULT_PRIORITY,
            min_value=-100000,
            max_value=100000,
        )

        # Four-level scopes + FK existence check
        scope_world_id = _normalize_scope_id(
            payload.get("scope_world_id"), field_name="scope_world_id"
        )
        scope_character_id = _normalize_scope_id(
            payload.get("scope_character_id"), field_name="scope_character_id"
        )
        scope_place_id = _normalize_scope_id(
            payload.get("scope_place_id"), field_name="scope_place_id"
        )
        scope_room_id = _normalize_scope_id(
            payload.get("scope_room_id"), field_name="scope_room_id"
        )

        await self._validate_scopes_exist(
            scope_world_id=scope_world_id,
            scope_character_id=scope_character_id,
            scope_place_id=scope_place_id,
            scope_room_id=scope_room_id,
        )

        return {
            "id": entry_id,
            "name": name,
            "content": content,
            "enabled": enabled,
            "trigger_mode": trigger_mode,
            "keywords": keywords,
            "secondary_keys": secondary_keys,
            "secondary_logic": secondary_logic,
            "scan_depth": scan_depth,
            "insertion_slot": insertion_slot,
            "priority": priority,
            "scope_world_id": scope_world_id,
            "scope_character_id": scope_character_id,
            "scope_place_id": scope_place_id,
            "scope_room_id": scope_room_id,
        }

    async def _validate_scopes_exist(
        self,
        *,
        scope_world_id: str | None = None,
        scope_character_id: str | None,
        scope_place_id: str | None,
        scope_room_id: str | None,
    ) -> None:
        if scope_world_id is not None:
            wrow = await self.db.fetchone(
                "SELECT id FROM worlds WHERE id = ?", (scope_world_id,)
            )
            if wrow is None:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SCOPE",
                    f"作用域世界不存在：{scope_world_id}",
                    status_code=400,
                    detail={"scope_world_id": scope_world_id},
                )

        if scope_character_id is not None:
            row = await self.db.fetchone(
                "SELECT id FROM characters WHERE id = ?", (scope_character_id,)
            )
            if row is None:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SCOPE",
                    f"作用域角色不存在：{scope_character_id}",
                    status_code=400,
                    detail={"scope_character_id": scope_character_id},
                )

        if scope_place_id is not None:
            row = await self.db.fetchone(
                "SELECT id, world_id FROM town_places WHERE id = ?", (scope_place_id,)
            )
            if row is None:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SCOPE",
                    f"作用域地点不存在：{scope_place_id}",
                    status_code=400,
                    detail={"scope_place_id": scope_place_id},
                )
            if scope_world_id is not None and str(row["world_id"] or "") != scope_world_id:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SCOPE",
                    f"地点 {scope_place_id} 不属于世界 {scope_world_id}",
                    status_code=400,
                    detail={"scope_world_id": scope_world_id, "scope_place_id": scope_place_id},
                )

        if scope_room_id is not None:
            room_row = await self.db.fetchone(
                """
                SELECT r.id, r.place_id, tp.world_id
                FROM rooms r
                JOIN town_places tp ON tp.id = r.place_id
                WHERE r.id = ?
                """,
                (scope_room_id,),
            )
            if room_row is None:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SCOPE",
                    f"作用域房间不存在：{scope_room_id}",
                    status_code=400,
                    detail={"scope_room_id": scope_room_id},
                )
            if scope_place_id is not None and str(room_row["place_id"]) != scope_place_id:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SCOPE",
                    f"房间 {scope_room_id} 不属于地点 {scope_place_id}",
                    status_code=400,
                    detail={
                        "scope_place_id": scope_place_id,
                        "scope_room_id": scope_room_id,
                    },
                )
            if scope_world_id is not None and str(room_row["world_id"] or "") != scope_world_id:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SCOPE",
                    f"房间 {scope_room_id} 不属于世界 {scope_world_id}",
                    status_code=400,
                    detail={"scope_world_id": scope_world_id, "scope_room_id": scope_room_id},
                )

    @staticmethod
    def _is_standard_entry(item: Mapping[str, Any]) -> bool:
        return any(
            k in item
            for k in (
                "trigger_mode",
                "insertion_slot",
                "scope_world_id",
                "scope_character_id",
                "scope_place_id",
                "scope_room_id",
            )
        )

    @classmethod
    def _extract_import_items(
        cls,
        payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    ) -> tuple[list[tuple[str | None, Any]], str]:
        if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
            items = [(None, item) for item in payload]
            fmt = (
                "standard"
                if (not items or all(isinstance(i, Mapping) and cls._is_standard_entry(i) for _, i in items))
                else "tavern"
            )
            return items, fmt

        if not isinstance(payload, Mapping):
            raise AppError(
                "ERR_WORLDBOOK_INVALID_IMPORT",
                "导入数据必须为包含 entries 字段的 JSON 对象",
                status_code=400,
            )

        if "entries" not in payload:
            raise AppError(
                "ERR_WORLDBOOK_INVALID_IMPORT",
                "导入 JSON 缺少 entries 字段",
                status_code=400,
            )

        raw_entries = payload["entries"]
        if isinstance(raw_entries, dict):
            # Simplified SillyTavern Lorebook format: {"entries": {"0": {...}, "1": {...}}}
            def _sort_key(pair: tuple[Any, Any]) -> tuple[int, Any]:
                k = str(pair[0])
                return (0, int(k)) if k.isdigit() else (1, k)

            ordered = sorted(raw_entries.items(), key=_sort_key)
            return [(str(k), v) for k, v in ordered], "tavern"

        if isinstance(raw_entries, list):
            explicit_standard = payload.get("format") == STANDARD_EXPORT_FORMAT
            if explicit_standard:
                return [(None, item) for item in raw_entries], "standard"
            if raw_entries and all(
                isinstance(item, Mapping) and not cls._is_standard_entry(item)
                and any(tk in item for tk in ("key", "keysecondary", "comment", "constant", "disable", "uid"))
                for item in raw_entries
            ):
                return [(None, item) for item in raw_entries], "tavern"
            return [(None, item) for item in raw_entries], "standard"

        raise AppError(
            "ERR_WORLDBOOK_INVALID_IMPORT",
            "entries 字段必须为数组或字典",
            status_code=400,
        )

    @staticmethod
    def _convert_tavern_entry(
        raw: Mapping[str, Any],
        *,
        fallback_key: str | None,
        index: int,
    ) -> tuple[dict[str, Any] | None, list[str]]:
        """Map a simplified SillyTavern Lorebook entry dict onto native fields."""
        warnings: list[str] = []

        # Content verbatim check
        raw_content = raw.get("content")
        if raw_content is None or (isinstance(raw_content, str) and raw_content.strip() == ""):
            disabled = bool(raw.get("disable", raw.get("disabled", False)))
            if disabled:
                label = raw.get("comment") or raw.get("name") or fallback_key or str(index)
                msg = f"跳过已禁用的空内容酒馆词条：{label}"
                logger.info("Worldbook tavern import: %s", msg)
                warnings.append(msg)
                return None, warnings
            raise AppError(
                "ERR_WORLDBOOK_INVALID_CONTENT",
                f"第 {index + 1} 条酒馆词条内容不能为空",
                status_code=400,
            )

        keywords = _normalize_key_list(
            raw.get("keywords", raw.get("key", raw.get("keys"))),
            field_name="key",
            allow_comma_string=True,
        )

        # In SillyTavern, selective=False explicitly disables secondary keys.
        if raw.get("selective") is False:
            secondary_keys: list[str] = []
        else:
            secondary_keys = _normalize_key_list(
                raw.get(
                    "secondary_keys",
                    raw.get("keysecondary", raw.get("secondary_keywords")),
                ),
                field_name="keysecondary",
                allow_comma_string=True,
            )

        # Enabled / disable flag
        if "enabled" in raw:
            enabled = bool(raw["enabled"])
        elif "disable" in raw:
            enabled = not bool(raw["disable"])
        elif "disabled" in raw:
            enabled = not bool(raw["disabled"])
        else:
            enabled = True

        # Trigger mode
        if "trigger_mode" in raw:
            trigger_mode = raw["trigger_mode"]
        elif bool(raw.get("constant", False)):
            trigger_mode = "constant"
        elif bool(raw.get("use_regex", raw.get("useRegex", False))):
            trigger_mode = "regex"
        else:
            trigger_mode = "keyword"

        # Secondary logic
        if "secondary_logic" in raw:
            secondary_logic = raw["secondary_logic"]
        elif "selectiveLogic" in raw and raw["selectiveLogic"] is not None:
            raw_logic = raw["selectiveLogic"]
            lookup_key = raw_logic.lower() if isinstance(raw_logic, str) else raw_logic
            if lookup_key not in _TAVERN_SELECTIVE_LOGIC_MAP:
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_SECONDARY_LOGIC",
                    f"不支持的酒馆 selectiveLogic：{raw_logic!r}",
                    status_code=400,
                )
            secondary_logic = _TAVERN_SELECTIVE_LOGIC_MAP[lookup_key]
            if lookup_key in (1, "not_all"):
                msg = f"酒馆词条 {fallback_key or index} 的 selectiveLogic=NOT_ALL 已兼容映射为 not_any"
                logger.info("Worldbook tavern import: %s", msg)
                warnings.append(msg)
        else:
            secondary_logic = "and_any"

        # Priority (Tavern uses `order`)
        raw_priority = raw.get("priority", raw.get("order", DEFAULT_PRIORITY))
        if isinstance(raw_priority, float) and raw_priority.is_integer():
            raw_priority = int(raw_priority)

        # Scan depth
        raw_scan_depth = raw.get("scan_depth", raw.get("scanDepth"))
        if raw_scan_depth is None:
            scan_depth = DEFAULT_SCAN_DEPTH
        else:
            if isinstance(raw_scan_depth, bool) or not isinstance(raw_scan_depth, int):
                raise AppError(
                    "ERR_WORLDBOOK_INVALID_FIELD",
                    "scanDepth 必须为整数",
                    status_code=400,
                )
            scan_depth = max(1, min(raw_scan_depth, MAX_SCAN_DEPTH))

        # Insertion slot
        if "insertion_slot" in raw:
            insertion_slot = raw["insertion_slot"]
        else:
            insertion_slot = "static_prefix" if trigger_mode == "constant" else "dynamic_tail"

        # ID & Name
        uid_val = raw.get("id")
        if uid_val is None:
            if raw.get("uid") is not None:
                uid_val = f"tavern_{raw['uid']}"
            elif fallback_key is not None:
                uid_val = f"tavern_{fallback_key}"
        sanitized_id = _sanitize_import_id(uid_val)

        raw_name = raw.get("name") or raw.get("comment") or raw.get("title")
        if isinstance(raw_name, str) and raw_name.strip():
            name = raw_name.strip()
        elif keywords:
            name = keywords[0][:MAX_NAME_LENGTH]
        else:
            name = f"导入词条 {fallback_key or (index + 1)}"

        return (
            {
                "id": sanitized_id,
                "name": name,
                "content": raw_content,  # verbatim!
                "enabled": enabled,
                "trigger_mode": trigger_mode,
                "keywords": keywords,
                "secondary_keys": secondary_keys,
                "secondary_logic": secondary_logic,
                "scan_depth": scan_depth,
                "insertion_slot": insertion_slot,
                "priority": raw_priority,
                "scope_world_id": raw.get("scope_world_id"),
                "scope_character_id": raw.get("scope_character_id"),
                "scope_place_id": raw.get("scope_place_id"),
                "scope_room_id": raw.get("scope_room_id"),
            },
            warnings,
        )
