from __future__ import annotations

import asyncio
import inspect
import json
import logging
import math
import os
import re
import secrets
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Body, Depends, Query, Request, Response
from pydantic import BaseModel, ConfigDict

from app.auth.deps import get_container, require_auth
from app.auth.service import AuthSessionInfo
from app.chat.assist_service import (
    CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH,
    CHAT_ASSIST_PRESET_IDS,
    CHAT_ASSIST_PRESET_ORDER,
    DEFAULT_CHAT_ASSIST_PRESET,
)
from app.config import APP_VERSION, AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_META, BUILTIN_TIDE_TOWN_WORLD_ID, DEFAULT_SYSTEM_CONFIG
from app.llm.route_registry import DECISION_PURPOSES, RETRIEVAL_PURPOSES
from app.world import weather_service
from app.world.calendar_context import get_calendar_context, get_local_now, solar_to_lunar
from app.world.map_service import get_active_world_id, resolve_room_bg_url
from app.world.rest_gate import (
    WAKEUP_PENDING_SCOPE_PREFIX,
    is_sleep_gate_enabled,
    parse_bool_config,
)
from app.world.state_service import format_mood_whisper
from app.world.user_assets import (
    USER_APPEARANCE_TAGS_MAX_CHARS,
    USER_ASSET_MAX_BYTES,
    build_user_asset_url,
    etag_matches,
    extract_user_appearance_tags,
    format_http_etag,
    gc_unreferenced_user_assets_async,
    load_user_asset,
    normalize_etag,
    save_user_asset,
)
from app.world.wardrobe_assets import format_outfit_one_line
from app.world.wardrobe_store import parse_current_outfit_json

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["system"])

PUBLIC_CONFIG_KEYS: tuple[str, ...] = (
    "active_world_id",
    "active_world",
    "system_timezone",
    "user_persona",
    "town_world_prompt",
    "user_room_id",
    "history_max_turns",
    "history_max_chars",
    "context_bridge_summary_enabled",
    "context_max_input_tokens",
    "worldbook_max_chars",
    "vision_recent_turns",
    "phone_debounce_enabled",
    "phone_debounce_ms",
    "phone_casual_mode",
    "aether_filter_english_cot",
    "trace_max_rows",
    "trace_max_bytes",
    "sleep_gate_enabled",
    "multi_char_reply_mode",
    "air_max_bot_chain",
    "air_allow_banter",
    "air_followup_mode",
    "important_dates",
    "holiday_overrides",
    "chat_assist_prompt_preset",
    "chat_assist_custom_prompt",
)
_PUBLIC_CONFIG_KEY_SET = frozenset(PUBLIC_CONFIG_KEYS)
_READONLY_PUBLIC_CONFIG_KEYS = frozenset({"active_world_id", "active_world"})
_WRITABLE_CONFIG_KEY_SET = _PUBLIC_CONFIG_KEY_SET - _READONLY_PUBLIC_CONFIG_KEYS

_CONFIG_DEFAULTS: dict[str, Any] = {
    **DEFAULT_SYSTEM_CONFIG,
    "worldbook_max_chars": 2500,
    "important_dates": [],
    "holiday_overrides": {},
    "chat_assist_prompt_preset": DEFAULT_CHAT_ASSIST_PRESET,
    "chat_assist_custom_prompt": "",
}

_DATE_STR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VALID_HOLIDAY_DAY_TYPES = frozenset({"workday", "weekend", "holiday"})
_MAX_IMPORTANT_DATES = 100
_MAX_HOLIDAY_OVERRIDES = 200
_SOLAR_MONTH_MAX_DAY: dict[int, int] = {
    1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30,
    7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31,
}

_INT_LIMITS: dict[str, tuple[int, int]] = {
    "history_max_turns": (1, 200),
    "history_max_chars": (500, 200_000),
    "worldbook_max_chars": (500, 100_000),
    "vision_recent_turns": (0, 20),
    "phone_debounce_ms": (200, 10_000),
    "trace_max_rows": (10, 5_000),
    "trace_max_bytes": (1 * 1024 * 1024, 500 * 1024 * 1024),
    "air_max_bot_chain": (0, 4),
}

_BOOL_KEYS = frozenset(
    {
        "context_bridge_summary_enabled",
        "phone_debounce_enabled",
        "phone_casual_mode",
        "aether_filter_english_cot",
        "sleep_gate_enabled",
        "air_allow_banter",
    }
)
_USER_PERSONA_ALLOWED_UPDATE_KEYS = frozenset({"name", "description", "appearance_tags"})
_SAFE_GEN_ASSET_ID_RE = re.compile(r"^gen_[A-Za-z0-9_-]{8,48}\Z")
_GEN_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
}


class RoomUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None


class MoveUserRequest(BaseModel):
    room_id: str


class UserExtractTagsRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    overwrite_tags: bool = True


class FridgeNoteCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    ttl_hours: int = 24


FRIDGE_NOTES_CONFIG_KEY = "fridge_notes_json"
FRIDGE_NOTES_MAX_COUNT = 3
FRIDGE_NOTE_MAX_CHARS = 120
FRIDGE_NOTE_ALLOWED_TTL_HOURS = frozenset({24, 48})


def _row_to_room(
    row: Any,
    settings: Settings | None = None,
    *,
    world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID,
) -> dict[str, Any]:
    room_id = str(row["id"])
    raw_bg = row["bg_image_url"]
    bg_url = (
        resolve_room_bg_url(settings, room_id, raw_bg, world_id=world_id)
        if settings is not None
        else raw_bg
    )
    return {
        "id": room_id,
        "place_id": str(row["place_id"]),
        "name": str(row["name"]),
        "description": str(row["description"]),
        "room_x": float(row["room_x"]),
        "room_y": float(row["room_y"]),
        "bg_image_url": bg_url,
        "icon": row["icon"],
        "sort_order": int(row["sort_order"]),
        "enabled": bool(row["enabled"]),
    }


def _row_to_place(row: Any) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "name": str(row["name"]),
        "description": str(row["description"]),
        "category": str(row["category"]),
        "map_x": float(row["map_x"]),
        "map_y": float(row["map_y"]),
        "cover_image_url": row["cover_image_url"],
        "icon": row["icon"],
        "sort_order": int(row["sort_order"]),
        "enabled": bool(row["enabled"]),
    }


def _serialize_user_persona(raw: Any) -> dict[str, Any]:
    """Serialize stored ``user_persona`` for public responses without breaking legacy exact-dict contracts.

    Preserves ``name`` and ``description`` verbatim (never strips whitespace). Omits optional
    ``appearance_tags`` and ``ref_image_*`` fields when absent/empty.
    """
    default_persona = _CONFIG_DEFAULTS["user_persona"]
    if not isinstance(raw, dict):
        return {
            "name": str(default_persona.get("name", "你")),
            "description": str(default_persona.get("description", "")),
        }

    name = raw.get("name")
    description = raw.get("description")
    result: dict[str, Any] = {
        "name": name if isinstance(name, str) else str(default_persona.get("name", "你")),
        "description": description if isinstance(description, str) else str(default_persona.get("description", "")),
    }

    raw_tags = raw.get("appearance_tags")
    if isinstance(raw_tags, str) and raw_tags.strip():
        result["appearance_tags"] = raw_tags.strip()

    raw_asset_id = raw.get("ref_image_asset_id")
    asset_id = raw_asset_id.strip() if isinstance(raw_asset_id, str) and raw_asset_id.strip() else ""
    if asset_id:
        raw_etag = raw.get("ref_image_etag")
        clean_etag = normalize_etag(raw_etag) if isinstance(raw_etag, str) else ""
        result["ref_image_asset_id"] = asset_id
        result["ref_image_etag"] = clean_etag or None
        result["ref_image_url"] = build_user_asset_url(asset_id, clean_etag or None)
    return result


def _normalize_stored_user_persona(raw: Any) -> dict[str, Any]:
    """Normalize stored ``user_persona`` dict for persistence while preserving verbatim text."""
    default_persona = _CONFIG_DEFAULTS["user_persona"]
    if not isinstance(raw, dict):
        return {
            "name": str(default_persona.get("name", "你")),
            "description": str(default_persona.get("description", "")),
        }

    name = raw.get("name")
    description = raw.get("description")
    stored: dict[str, Any] = {
        "name": name if isinstance(name, str) else str(default_persona.get("name", "你")),
        "description": description if isinstance(description, str) else str(default_persona.get("description", "")),
    }

    raw_tags = raw.get("appearance_tags")
    if isinstance(raw_tags, str) and raw_tags.strip():
        stored["appearance_tags"] = raw_tags.strip()

    raw_asset_id = raw.get("ref_image_asset_id")
    if isinstance(raw_asset_id, str) and raw_asset_id.strip():
        stored["ref_image_asset_id"] = raw_asset_id.strip()
        raw_etag = raw.get("ref_image_etag")
        clean_etag = normalize_etag(raw_etag) if isinstance(raw_etag, str) else ""
        if clean_etag:
            stored["ref_image_etag"] = clean_etag
    return stored


def _preserve_user_persona_ref_fields(target: dict[str, Any], source: dict[str, Any]) -> None:
    """Carry forward server-managed ``ref_image_asset_id`` / ``ref_image_etag`` from ``source``."""
    target.pop("ref_image_asset_id", None)
    target.pop("ref_image_etag", None)
    target.pop("ref_image_url", None)
    raw_asset_id = source.get("ref_image_asset_id")
    if isinstance(raw_asset_id, str) and raw_asset_id.strip():
        target["ref_image_asset_id"] = raw_asset_id.strip()
        raw_etag = source.get("ref_image_etag")
        clean_etag = normalize_etag(raw_etag) if isinstance(raw_etag, str) else ""
        if clean_etag:
            target["ref_image_etag"] = clean_etag


async def _read_user_persona_tx(conn: Any) -> dict[str, Any]:
    async with conn.execute("SELECT value_json FROM system_config WHERE key = 'user_persona'") as cur:
        row = await cur.fetchone()
    if row is None or not row[0]:
        return _normalize_stored_user_persona(DEFAULT_SYSTEM_CONFIG["user_persona"])
    try:
        parsed = json.loads(row[0])
    except (TypeError, ValueError):
        logger.warning("Malformed user_persona JSON in system_config; resetting to default shape")
        parsed = DEFAULT_SYSTEM_CONFIG["user_persona"]
    return _normalize_stored_user_persona(parsed)


async def _write_user_persona_tx(conn: Any, persona: dict[str, Any], now: str | None = None) -> dict[str, Any]:
    normalized = _normalize_stored_user_persona(persona)
    ts = now or utc_now_iso()
    await conn.execute(
        """
        INSERT INTO system_config (key, value_json, updated_at)
        VALUES ('user_persona', ?, ?)
        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
        """,
        (json.dumps(normalized, ensure_ascii=False), ts),
    )
    return normalized


def _parse_bool_flag(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if not low:
            return default
        if low in ("true", "1", "yes", "y", "on", "是"):
            return True
        if low in ("false", "0", "no", "n", "off", "否"):
            return False
    return default


async def _read_generated_image_bytes(request: Request, container: Any, asset_id: str) -> tuple[bytes, str]:
    """Validate a ``generated_images`` asset ID and read its bytes safely."""
    clean_id = asset_id.strip() if isinstance(asset_id, str) else ""
    if not clean_id or not _SAFE_GEN_ASSET_ID_RE.fullmatch(clean_id):
        logger.warning("Rejected invalid generated_image_id for user reference image: %r", asset_id)
        raise AppError(
            "ERR_INVALID_IMAGE_ASSET_ID",
            "无效的生图资产 ID",
            status_code=400,
            detail={"generated_image_id": clean_id},
        )

    img_svc = getattr(request.app.state, "image_gen_service", None) or getattr(container, "image_gen_service", None)
    if img_svc is not None:
        read_fn = getattr(img_svc, "read_asset_bytes", None)
        if callable(read_fn):
            res = read_fn(clean_id)
            resolved = await res if inspect.isawaitable(res) else res
            if isinstance(resolved, tuple) and len(resolved) >= 2 and resolved[0]:
                return bytes(resolved[0]), str(resolved[1] or "image/png")
        else:
            load_fn = getattr(img_svc, "load_asset", None)
            if callable(load_fn):
                try:
                    loaded = load_fn(clean_id)
                    loaded = await loaded if inspect.isawaitable(loaded) else loaded
                    if isinstance(loaded, tuple) and len(loaded) >= 2 and loaded[0]:
                        return bytes(loaded[0]), str(loaded[1] or "image/png")
                except AppError as exc:
                    if exc.status_code != 404:
                        raise

    # Direct DB-verified read from generated_images when no stub/service returned bytes.
    row = await container.db.fetchone(
        "SELECT id, file_ext, mime FROM generated_images WHERE id = ?",
        (clean_id,),
    )
    if row is not None:
        ext = str(row["file_ext"] or "png").strip().lower().lstrip(".")
        if ext == "jpeg":
            ext = "jpg"
        if ext in _GEN_EXT_TO_MIME:
            gen_dir = Path(container.settings.generated_images_dir)
            if gen_dir.exists() and not gen_dir.is_symlink() and gen_dir.is_dir():
                resolved_root = gen_dir.resolve()
                raw_cand = gen_dir / f"{clean_id}.{ext}"
                if not raw_cand.is_symlink() and raw_cand.exists():
                    try:
                        resolved_cand = raw_cand.resolve()
                        resolved_cand.relative_to(resolved_root)
                    except (OSError, ValueError):
                        logger.warning("Rejected out-of-root generated image path for %s", clean_id)
                    else:
                        if resolved_cand.parent == resolved_root and resolved_cand.is_file():
                            raw = resolved_cand.read_bytes()
                            if raw:
                                mime = str(row["mime"] or _GEN_EXT_TO_MIME.get(ext, "image/png"))
                                return raw, mime

    raise AppError(
        "ERR_IMAGE_ASSET_NOT_FOUND",
        f"生图记录不存在或图片文件已被清理：{clean_id}",
        status_code=404,
        detail={"generated_image_id": clean_id},
    )


async def _extract_and_persist_user_tags(
    *,
    container: Any,
    asset_id: str,
    image_bytes: bytes,
    mime_type: str,
    persona_snapshot: dict[str, Any],
) -> tuple[dict[str, Any], str | None, str | None]:
    """Run vision extraction for the protagonist and persist ``appearance_tags`` on success.

    Never raises to fail caller upload/extract requests; returns ``(persona, extracted_tags, extract_error)``.
    """
    if container.llm_client is None:
        logger.info("Skipped user appearance_tags extraction for asset=%s: llm_client is None", asset_id)
        return (
            persona_snapshot,
            None,
            "尚未配置可用于识图的视觉模型，已保留当前资料，可手动填写英文外貌特征词。",
        )

    try:
        tags = await extract_user_appearance_tags(
            image_bytes,
            mime_type=mime_type,
            llm_client=container.llm_client,
            user_name=str(persona_snapshot.get("name") or ""),
            user_description=str(persona_snapshot.get("description") or ""),
            raise_on_error=True,
        )
    except AppError as exc:
        logger.warning(
            "User appearance_tags extraction failed for asset=%s (code=%s): %s",
            asset_id,
            exc.code,
            exc.message,
        )
        return persona_snapshot, None, exc.message or "自动提取外貌特征词失败，可手动填写英文外貌标签。"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Unexpected error extracting user appearance_tags for asset=%s: %s", asset_id, exc)
        return persona_snapshot, None, "自动提取外貌特征词失败，可手动填写英文外貌标签。"

    if not tags:
        logger.warning("User appearance_tags extraction returned empty tags for asset=%s", asset_id)
        return persona_snapshot, None, "未能从参考图中识别出有效英文外貌特征词，可手动填写。"

    async with container.db.write_transaction() as conn:
        latest = await _read_user_persona_tx(conn)
        if latest.get("ref_image_asset_id") != asset_id:
            logger.info(
                "Skipped persisting extracted user appearance_tags for superseded asset=%s (current=%r)",
                asset_id,
                latest.get("ref_image_asset_id"),
            )
            return latest, None, None
        latest["appearance_tags"] = tags
        persisted = await _write_user_persona_tx(conn, latest)
    return persisted, tags, None


async def _load_active_world_summary(db: Database) -> tuple[str, dict[str, Any], str]:
    """Return (active_world_id, active_world_summary_dict, world_prompt)."""
    fallback_summary: dict[str, Any] = {
        "id": BUILTIN_TIDE_TOWN_WORLD_ID,
        "name": str(BUILTIN_TIDE_TOWN_META.get("name") or "潮汐小镇"),
        "badge_char": str(BUILTIN_TIDE_TOWN_META.get("badge_char") or "潮"),
        "subtitle": str(BUILTIN_TIDE_TOWN_META.get("subtitle") or ""),
        "genre_style": str(BUILTIN_TIDE_TOWN_META.get("genre_style") or "slice_of_life"),
        "theme_key": str(BUILTIN_TIDE_TOWN_META.get("theme_key") or "warm_paper"),
        "visual_style_prompt": "",
        "home_place_id": BUILTIN_TIDE_TOWN_META.get("home_place_id"),
        "default_spawn_room_id": BUILTIN_TIDE_TOWN_META.get("default_spawn_room_id"),
        "user_bedroom_room_id": BUILTIN_TIDE_TOWN_META.get("user_bedroom_room_id"),
        "is_builtin": True,
    }
    try:
        active_wid = await get_active_world_id(db)
        row = await db.fetchone(
            """
            SELECT id, name, badge_char, subtitle, genre_style, theme_key,
                   world_prompt, visual_style_prompt, home_place_id,
                   default_spawn_room_id, user_bedroom_room_id, is_builtin
            FROM worlds
            WHERE id = ?
            """,
            (active_wid,),
        )
        if row is None and active_wid != BUILTIN_TIDE_TOWN_WORLD_ID:
            row = await db.fetchone(
                """
                SELECT id, name, badge_char, subtitle, genre_style, theme_key,
                       world_prompt, visual_style_prompt, home_place_id,
                       default_spawn_room_id, user_bedroom_room_id, is_builtin
                FROM worlds
                WHERE id = ?
                """,
                (BUILTIN_TIDE_TOWN_WORLD_ID,),
            )
        if row is not None:
            summary = {
                "id": str(row["id"]),
                "name": str(row["name"] or fallback_summary["name"]),
                "badge_char": str(row["badge_char"] or fallback_summary["badge_char"]),
                "subtitle": str(row["subtitle"] or ""),
                "genre_style": str(row["genre_style"] or "slice_of_life"),
                "theme_key": str(row["theme_key"] or "warm_paper"),
                "visual_style_prompt": str(row["visual_style_prompt"] or ""),
                "home_place_id": row["home_place_id"],
                "default_spawn_room_id": row["default_spawn_room_id"],
                "user_bedroom_room_id": row["user_bedroom_room_id"],
                "is_builtin": bool(row["is_builtin"]),
            }
            return str(row["id"]), summary, str(row["world_prompt"] or "")
    except Exception:  # noqa: BLE001
        return BUILTIN_TIDE_TOWN_WORLD_ID, fallback_summary, ""
    return BUILTIN_TIDE_TOWN_WORLD_ID, fallback_summary, ""


async def _load_public_config(db: Database) -> dict[str, Any]:
    stored_keys = [k for k in PUBLIC_CONFIG_KEYS if k != "active_world"]
    placeholders = ",".join("?" for _ in stored_keys)
    rows = await db.fetchall(
        f"SELECT key, value_json FROM system_config WHERE key IN ({placeholders})",
        stored_keys,
    )
    stored = {str(r["key"]): json.loads(r["value_json"]) for r in rows}
    active_wid, active_world_summary, world_prompt = await _load_active_world_summary(db)
    config = {
        key: stored.get(key, _CONFIG_DEFAULTS.get(key))
        for key in PUBLIC_CONFIG_KEYS
    }
    config["active_world_id"] = active_wid
    config["active_world"] = active_world_summary
    if "town_world_prompt" not in stored and world_prompt:
        config["town_world_prompt"] = world_prompt
    config["user_persona"] = _serialize_user_persona(config.get("user_persona"))
    config["context_bridge_summary_enabled"] = parse_bool_config(
        config.get("context_bridge_summary_enabled"), default=True
    )
    config["phone_casual_mode"] = parse_bool_config(config.get("phone_casual_mode"), default=True)
    config["sleep_gate_enabled"] = parse_bool_config(config.get("sleep_gate_enabled"), default=False)
    return config


def _validate_iso_date(raw: Any, field_label: str) -> str:
    if not isinstance(raw, str) or not _DATE_STR_RE.fullmatch(raw.strip()):
        raise AppError("ERR_INVALID_CONFIG", f"{field_label} 必须为 YYYY-MM-DD 日期格式", status_code=400)
    cleaned = raw.strip()
    try:
        date.fromisoformat(cleaned)
    except ValueError as exc:
        raise AppError("ERR_INVALID_CONFIG", f"{field_label} 不是有效日期: {cleaned}", status_code=400) from exc
    return cleaned


def _validate_important_dates(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise AppError("ERR_INVALID_CONFIG", "important_dates 必须为纪念日列表", status_code=400)
    if len(value) > _MAX_IMPORTANT_DATES:
        raise AppError(
            "ERR_INVALID_CONFIG",
            f"important_dates 最多支持 {_MAX_IMPORTANT_DATES} 条纪念日",
            status_code=400,
        )

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(value):
        if not isinstance(item, dict):
            raise AppError("ERR_INVALID_CONFIG", f"important_dates[{idx}] 必须为对象", status_code=400)

        raw_title = item.get("title") if item.get("title") is not None else item.get("name")
        if not isinstance(raw_title, str) or not raw_title.strip() or len(raw_title.strip()) > 64:
            raise AppError(
                "ERR_INVALID_CONFIG",
                f"important_dates[{idx}].title 必须为 1~64 字的非空字符串",
                status_code=400,
            )
        title = raw_title.strip()

        if "is_lunar" in item and item["is_lunar"] is not None:
            if not isinstance(item["is_lunar"], bool):
                raise AppError("ERR_INVALID_CONFIG", f"important_dates[{idx}].is_lunar 必须为布尔值", status_code=400)
            is_lunar = item["is_lunar"]
        else:
            cal_raw = str(item.get("calendar") or "solar").strip().lower()
            if cal_raw not in ("solar", "lunar"):
                raise AppError("ERR_INVALID_CONFIG", f"important_dates[{idx}].calendar 仅支持 solar 或 lunar", status_code=400)
            is_lunar = cal_raw == "lunar"

        month = item.get("month")
        day = item.get("day")
        if (month is None or day is None) and isinstance(item.get("date"), str):
            parts = item["date"].strip().split("-")
            try:
                if len(parts) == 3:
                    month, day = int(parts[1]), int(parts[2])
                elif len(parts) == 2:
                    month, day = int(parts[0]), int(parts[1])
            except ValueError:
                pass

        if isinstance(month, bool) or not isinstance(month, int) or not (1 <= month <= 12):
            raise AppError("ERR_INVALID_CONFIG", f"important_dates[{idx}].month 必须为 1~12 的整数", status_code=400)
        max_day = 30 if is_lunar else _SOLAR_MONTH_MAX_DAY[month]
        if isinstance(day, bool) or not isinstance(day, int) or not (1 <= day <= max_day):
            raise AppError(
                "ERR_INVALID_CONFIG",
                f"important_dates[{idx}].day 必须为 1~{max_day} 的整数",
                status_code=400,
            )

        raw_id = item.get("id")
        if raw_id is not None and str(raw_id).strip():
            if not isinstance(raw_id, str) or len(raw_id.strip()) > 64:
                raise AppError("ERR_INVALID_CONFIG", f"important_dates[{idx}].id 长度不能超过 64 字符", status_code=400)
            entry_id = raw_id.strip()
        else:
            entry_id = f"date_{secrets.token_hex(6)}"
        if entry_id in seen_ids:
            entry_id = f"{entry_id[:52]}_{idx}"
        seen_ids.add(entry_id)

        raw_note = item.get("note", "")
        if raw_note is None:
            note = ""
        elif not isinstance(raw_note, str) or len(raw_note) > 200:
            raise AppError("ERR_INVALID_CONFIG", f"important_dates[{idx}].note 不能超过 200 字符", status_code=400)
        else:
            note = raw_note

        # Store both {title, is_lunar} and legacy {name, calendar} so CalendarContextService matches automatically.
        normalized.append(
            {
                "id": entry_id,
                "title": title,
                "name": title,
                "month": month,
                "day": day,
                "is_lunar": is_lunar,
                "calendar": "lunar" if is_lunar else "solar",
                "note": note,
            }
        )
    return normalized


def _validate_holiday_overrides(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise AppError("ERR_INVALID_CONFIG", "holiday_overrides 必须为 JSON 对象", status_code=400)
    if len(value) > _MAX_HOLIDAY_OVERRIDES:
        raise AppError(
            "ERR_INVALID_CONFIG",
            f"holiday_overrides 最多支持 {_MAX_HOLIDAY_OVERRIDES} 条覆盖项",
            status_code=400,
        )

    cleaned: dict[str, Any] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise AppError("ERR_INVALID_CONFIG", "holiday_overrides 键必须为字符串", status_code=400)
        key = k.strip()
        if key in ("holidays", "workdays"):
            if not isinstance(v, list) or len(v) > _MAX_HOLIDAY_OVERRIDES:
                raise AppError("ERR_INVALID_CONFIG", f"holiday_overrides.{key} 必须为日期字符串数组", status_code=400)
            cleaned[key] = [_validate_iso_date(d, f"holiday_overrides.{key}") for d in v]
            continue

        date_key = _validate_iso_date(key, "holiday_overrides 日期键")
        if isinstance(v, str):
            if v not in _VALID_HOLIDAY_DAY_TYPES:
                raise AppError(
                    "ERR_INVALID_CONFIG",
                    f"holiday_overrides[{date_key}] 仅支持 workday / weekend / holiday",
                    status_code=400,
                )
            cleaned[date_key] = v
        elif isinstance(v, dict):
            dt_val = v.get("day_type")
            if not isinstance(dt_val, str) or dt_val not in _VALID_HOLIDAY_DAY_TYPES:
                raise AppError(
                    "ERR_INVALID_CONFIG",
                    f"holiday_overrides[{date_key}].day_type 仅支持 workday / weekend / holiday",
                    status_code=400,
                )
            entry: dict[str, Any] = {"day_type": dt_val}
            if v.get("name") is not None:
                if not isinstance(v["name"], str) or len(v["name"].strip()) > 64:
                    raise AppError("ERR_INVALID_CONFIG", f"holiday_overrides[{date_key}].name 须为 <=64 字字符串", status_code=400)
                if v["name"].strip():
                    entry["name"] = v["name"].strip()
            cleaned[date_key] = entry
        else:
            raise AppError(
                "ERR_INVALID_CONFIG",
                f"holiday_overrides[{date_key}] 必须为日期类型字符串或包含 day_type 的对象",
                status_code=400,
            )
    return cleaned


async def _validate_config_entry(db: Database, key: str, value: Any) -> Any:
    if key == "system_timezone":
        if not isinstance(value, str) or not value.strip():
            raise AppError("ERR_INVALID_CONFIG", "system_timezone 必须为非空时区字符串", status_code=400)
        tz_name = value.strip()
        try:
            ZoneInfo(tz_name)
        except (ZoneInfoNotFoundError, KeyError, ValueError) as exc:
            raise AppError("ERR_INVALID_CONFIG", f"无效的时区: {tz_name}", status_code=400) from exc
        return tz_name

    if key == "user_persona":
        if not isinstance(value, dict):
            raise AppError("ERR_INVALID_CONFIG", "user_persona 必须为包含 name 与 description 的对象", status_code=400)
        unknown_fields = set(value.keys()) - _USER_PERSONA_ALLOWED_UPDATE_KEYS
        if unknown_fields:
            logger.warning("Rejected unsupported/read-only user_persona fields: %s", sorted(unknown_fields))
            raise AppError(
                "ERR_INVALID_CONFIG",
                f"user_persona 包含不支持或只读的字段: {sorted(unknown_fields)}",
                status_code=422,
                detail={"unsupported_fields": sorted(unknown_fields)},
            )
        current_raw = await db.get_config("user_persona", DEFAULT_SYSTEM_CONFIG["user_persona"])
        current = _normalize_stored_user_persona(current_raw)
        name = value.get("name", current.get("name", "你"))
        description = value.get("description", current.get("description", ""))
        if not isinstance(name, str) or not name.strip() or len(name) > 64:
            raise AppError("ERR_INVALID_CONFIG", "user_persona.name 必须为 1~64 字的非空字符串", status_code=400)
        if not isinstance(description, str) or len(description) > 10_000:
            raise AppError("ERR_INVALID_CONFIG", "user_persona.description 必须为不超过 10000 字的字符串", status_code=400)

        if "appearance_tags" in value:
            raw_tags = value["appearance_tags"]
            if not isinstance(raw_tags, str):
                raise AppError("ERR_INVALID_CONFIG", "user_persona.appearance_tags 必须为字符串", status_code=422)
            next_tags = raw_tags.strip()
            if len(next_tags) > USER_APPEARANCE_TAGS_MAX_CHARS:
                raise AppError(
                    "ERR_INVALID_CONFIG",
                    f"user_persona.appearance_tags 长度不能超过 {USER_APPEARANCE_TAGS_MAX_CHARS} 字符",
                    status_code=422,
                    detail={"max_length": USER_APPEARANCE_TAGS_MAX_CHARS, "actual_length": len(next_tags)},
                )
        else:
            existing_tags = current.get("appearance_tags")
            next_tags = existing_tags.strip() if isinstance(existing_tags, str) else ""

        # Preserve raw user text without stripping whitespace, and carry forward server-managed ref_image_* fields.
        updated_persona: dict[str, Any] = {"name": name, "description": description}
        if next_tags:
            updated_persona["appearance_tags"] = next_tags
        _preserve_user_persona_ref_fields(updated_persona, current)
        return updated_persona

    if key == "town_world_prompt":
        if not isinstance(value, str) or len(value) > 20_000:
            raise AppError("ERR_INVALID_CONFIG", "town_world_prompt 必须为不超过 20000 字的字符串", status_code=400)
        # Preserve raw user prompt text without stripping whitespace.
        return value

    if key == "user_room_id":
        if not isinstance(value, str) or not value.strip():
            raise AppError("ERR_INVALID_CONFIG", "user_room_id 必须为非空字符串", status_code=400)
        active_wid = await get_active_world_id(db)
        room = await db.fetchone(
            """
            SELECT r.id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id = ? AND r.enabled = 1 AND tp.world_id = ?
            """,
            (value, active_wid),
        )
        if room is None:
            raise AppError("ERR_ROOM_NOT_FOUND", f"房间不存在、未启用或不属于当前世界: {value}", status_code=404)
        return value

    if key in _BOOL_KEYS:
        if not isinstance(value, bool):
            raise AppError("ERR_INVALID_CONFIG", f"{key} 必须为布尔值", status_code=400)
        return value

    if key == "multi_char_reply_mode":
        if not isinstance(value, str) or value not in ("parallel", "serial"):
            raise AppError(
                "ERR_INVALID_CONFIG",
                "multi_char_reply_mode 必须为 'parallel' 或 'serial'",
                status_code=400,
                detail={"key": key, "allowed": ["parallel", "serial"]},
            )
        return value

    if key == "air_followup_mode":
        if not isinstance(value, str) or value not in ("judge", "rule"):
            raise AppError(
                "ERR_INVALID_CONFIG",
                "air_followup_mode 必须为 'judge' 或 'rule'",
                status_code=400,
                detail={"key": key, "allowed": ["judge", "rule"]},
            )
        return value

    if key == "important_dates":
        return _validate_important_dates(value)

    if key == "holiday_overrides":
        return _validate_holiday_overrides(value)

    if key == "chat_assist_prompt_preset":
        if not isinstance(value, str) or value not in CHAT_ASSIST_PRESET_IDS:
            raise AppError(
                "ERR_INVALID_CONFIG",
                f"chat_assist_prompt_preset 必须为合法预设值: {', '.join(CHAT_ASSIST_PRESET_ORDER)}",
                status_code=400,
                detail={"key": key, "allowed": list(CHAT_ASSIST_PRESET_ORDER)},
            )
        return value

    if key == "chat_assist_custom_prompt":
        if not isinstance(value, str) or len(value) > CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH:
            raise AppError(
                "ERR_INVALID_CONFIG",
                f"chat_assist_custom_prompt 必须为不超过 {CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH} 字符的字符串",
                status_code=400,
                detail={
                    "key": key,
                    "max_length": CHAT_ASSIST_CUSTOM_PROMPT_MAX_LENGTH,
                    "actual_length": len(value) if isinstance(value, str) else None,
                },
            )
        # Preserve raw user custom prompt text without calling .strip().
        return value

    if key == "context_max_input_tokens":
        if isinstance(value, bool) or not isinstance(value, int):
            raise AppError(
                "ERR_INVALID_CONFIG",
                "context_max_input_tokens 必须为整数（允许 0 表示关闭硬裁剪，或 4000..1000000）",
                status_code=400,
                detail={"key": key, "min": 4000, "max": 1_000_000, "allow_zero": True},
            )
        if value != 0 and not (4000 <= value <= 1_000_000):
            raise AppError(
                "ERR_INVALID_CONFIG",
                "context_max_input_tokens 必须为 0（关闭硬裁剪）或 4000..1000000 范围内的整数",
                status_code=400,
                detail={"key": key, "min": 4000, "max": 1_000_000, "allow_zero": True},
            )
        return value

    if key in _INT_LIMITS:
        low, high = _INT_LIMITS[key]
        if isinstance(value, bool) or not isinstance(value, int) or not (low <= value <= high):
            raise AppError(
                "ERR_INVALID_CONFIG",
                f"{key} 必须为 {low}..{high} 范围内的整数",
                status_code=400,
                detail={"key": key, "min": low, "max": high},
            )
        return value

    raise AppError("ERR_INVALID_CONFIG", f"不支持的配置项: {key}", status_code=400)


@router.get("/system/config")
async def get_system_config(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return whitelisted non-sensitive system configuration (never exposes secrets/hashes)."""
    container = get_container(request)
    return await _load_public_config(container.db)


@router.put("/system/config")
@router.patch("/system/config")
async def update_system_config(
    payload: dict[str, Any],
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Validate and atomically persist updates to whitelisted system configuration keys."""
    if not isinstance(payload, dict) or not payload:
        raise AppError("ERR_INVALID_CONFIG", "请求体必须为非空 JSON 对象", status_code=400)

    disallowed = sorted(set(payload.keys()) - _WRITABLE_CONFIG_KEY_SET)
    if disallowed:
        logger.warning("Rejected system config update for non-whitelisted keys: %s", disallowed)
        raise AppError(
            "ERR_INVALID_CONFIG",
            f"包含不允许修改的配置项: {', '.join(disallowed)}",
            status_code=400,
            detail={"disallowed_keys": disallowed},
        )

    container = get_container(request)
    validated: dict[str, Any] = {}
    for key, value in payload.items():
        validated[key] = await _validate_config_entry(container.db, key, value)

    now = utc_now_iso()
    prev_sleep_gate: bool | None = None
    cleared_wakeup_pending = 0
    async with container.db.write_transaction() as conn:
        if "sleep_gate_enabled" in validated:
            prev_sleep_gate = await is_sleep_gate_enabled(conn, default=False)
        if "user_persona" in validated and isinstance(validated["user_persona"], dict):
            latest_persona = await _read_user_persona_tx(conn)
            _preserve_user_persona_ref_fields(validated["user_persona"], latest_persona)
            raw_persona_patch = payload.get("user_persona")
            if isinstance(raw_persona_patch, dict):
                if "name" not in raw_persona_patch and isinstance(latest_persona.get("name"), str):
                    validated["user_persona"]["name"] = latest_persona["name"]
                if "description" not in raw_persona_patch and isinstance(latest_persona.get("description"), str):
                    validated["user_persona"]["description"] = latest_persona["description"]
                if "appearance_tags" not in raw_persona_patch:
                    latest_tags = latest_persona.get("appearance_tags")
                    if isinstance(latest_tags, str) and latest_tags.strip():
                        validated["user_persona"]["appearance_tags"] = latest_tags.strip()
                    else:
                        validated["user_persona"].pop("appearance_tags", None)
        for key, value in validated.items():
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now),
            )
        if "sleep_gate_enabled" in validated and not bool(validated["sleep_gate_enabled"]):
            cur = await conn.execute(
                """
                DELETE FROM character_read_cursors
                WHERE substr(scope_key, 1, ?) = ?
                """,
                (len(WAKEUP_PENDING_SCOPE_PREFIX), WAKEUP_PENDING_SCOPE_PREFIX),
            )
            cleared_wakeup_pending = max(0, int(cur.rowcount or 0))
        if "town_world_prompt" in validated:
            active_wid = await get_active_world_id(conn)
            await conn.execute(
                "UPDATE worlds SET world_prompt = ?, updated_at = ? WHERE id = ?",
                (validated["town_world_prompt"], now, active_wid),
            )

    if "sleep_gate_enabled" in validated and not bool(validated["sleep_gate_enabled"]):
        logger.info(
            "sleep_gate_enabled disabled (%s -> False); cleared %d residual wakeup_pending cursor(s)",
            prev_sleep_gate,
            cleared_wakeup_pending,
        )

    return await _load_public_config(container.db)


@router.get("/system/user-persona/assets/{asset_id}")
@router.head("/system/user-persona/assets/{asset_id}", include_in_schema=False)
async def get_user_persona_asset(
    asset_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> Response:
    """Serve protagonist reference image with strict ID/path validation, ETag/304, and nosniff."""
    container = get_container(request)
    raw, media_type, bare_etag = load_user_asset(container.settings.user_assets_dir, asset_id)
    http_etag = format_http_etag(bare_etag)
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": http_etag,
        "X-Content-Type-Options": "nosniff",
    }
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and etag_matches(if_none_match, http_etag):
        return Response(status_code=304, headers=headers)
    if request.method == "HEAD":
        return Response(
            status_code=200,
            media_type=media_type,
            headers={**headers, "Content-Length": str(len(raw))},
        )
    return Response(content=raw, media_type=media_type, headers=headers)


@router.post("/system/user-persona/reference-image")
async def upload_or_select_user_reference_image(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Bind protagonist reference image via multipart upload or generated_image_id JSON, then optionally extract tags."""
    container = get_container(request)
    content_type = (request.headers.get("content-type") or "").lower()
    raw_bytes: bytes | None = None
    filename = "reference.png"
    generated_image_id: str | None = None
    extract_tags = True
    overwrite_tags = False

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            raw_bytes = await upload.read(USER_ASSET_MAX_BYTES + 1)
            filename = getattr(upload, "filename", None) or "reference.png"
        raw_gid = form.get("generated_image_id")
        if isinstance(raw_gid, str) and raw_gid.strip():
            generated_image_id = raw_gid.strip()
        extract_tags = _parse_bool_flag(form.get("extract_tags"), default=True)
        overwrite_tags = _parse_bool_flag(form.get("overwrite_tags"), default=False)
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise AppError(
                "ERR_INVALID_JSON",
                "主角参考图请求必须为 multipart/form-data 上传或合法 JSON 对象",
                status_code=400,
            ) from exc
        if not isinstance(body, dict):
            raise AppError("ERR_INVALID_JSON", "主角参考图请求体必须为 JSON 对象", status_code=400)
        raw_gid = body.get("generated_image_id")
        generated_image_id = raw_gid.strip() if isinstance(raw_gid, str) and raw_gid.strip() else None
        extract_tags = _parse_bool_flag(body.get("extract_tags"), default=True)
        overwrite_tags = _parse_bool_flag(body.get("overwrite_tags"), default=False)

    if raw_bytes is None:
        if not generated_image_id:
            raise AppError("ERR_INVALID_INPUT", "请上传参考图文件或提供 generated_image_id", status_code=400)
        raw_bytes, resolved_mime = await _read_generated_image_bytes(request, container, generated_image_id)
        ext = "jpg" if "jpeg" in resolved_mime else ("webp" if "webp" in resolved_mime else "png")
        filename = f"{generated_image_id}.{ext}"

    saved = save_user_asset(container.settings.user_assets_dir, raw_bytes, filename=filename)

    try:
        async with container.db.write_transaction() as conn:
            persona = await _read_user_persona_tx(conn)
            persona["ref_image_asset_id"] = saved.asset_id
            persona["ref_image_etag"] = saved.etag
            persisted = await _write_user_persona_tx(conn, persona)
    except Exception:
        await gc_unreferenced_user_assets_async(container.db, container.settings.user_assets_dir)
        raise

    existing_tags = str(persisted.get("appearance_tags") or "").strip()
    extracted_tags: str | None = None
    extract_error: str | None = None
    if extract_tags and (overwrite_tags or not existing_tags):
        persisted, extracted_tags, extract_error = await _extract_and_persist_user_tags(
            container=container,
            asset_id=saved.asset_id,
            image_bytes=raw_bytes,
            mime_type=saved.mime_type,
            persona_snapshot=persisted,
        )
    else:
        logger.info(
            "Skipped auto extraction of user appearance_tags on upload (extract_tags=%s, overwrite_tags=%s, has_existing_tags=%s)",
            extract_tags,
            overwrite_tags,
            bool(existing_tags),
        )

    await gc_unreferenced_user_assets_async(container.db, container.settings.user_assets_dir)
    return {
        "user_persona": _serialize_user_persona(persisted),
        "extracted_tags": extracted_tags,
        "extract_error": extract_error,
    }


@router.post("/system/user-persona/extract-tags")
async def extract_user_persona_appearance_tags_endpoint(
    request: Request,
    body: UserExtractTagsRequest | None = Body(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Re-extract protagonist ``appearance_tags`` from the currently bound user reference image."""
    container = get_container(request)
    req_body = body or UserExtractTagsRequest()
    current_raw = await container.db.get_config("user_persona", DEFAULT_SYSTEM_CONFIG["user_persona"])
    current = _normalize_stored_user_persona(current_raw)

    asset_id = str(current.get("ref_image_asset_id") or "").strip()
    if not asset_id:
        raise AppError(
            "ERR_NO_REFERENCE_IMAGE",
            "尚未设置主角参考图，请先上传参考图后再提取外貌特征词",
            status_code=400,
        )

    try:
        raw_bytes, mime_type, _bare_etag = load_user_asset(container.settings.user_assets_dir, asset_id)
    except AppError as exc:
        if exc.status_code == 404:
            raise AppError(
                "ERR_NO_REFERENCE_IMAGE",
                "主角参考图文件不存在或已被清理，请重新上传参考图",
                status_code=400,
            ) from exc
        raise

    existing_tags = str(current.get("appearance_tags") or "").strip()
    if not req_body.overwrite_tags and existing_tags:
        logger.info("Skipped re-extracting user appearance_tags: overwrite_tags=False and existing tags present")
        return {
            "user_persona": _serialize_user_persona(current),
            "extracted_tags": None,
            "extract_error": None,
        }

    persisted, extracted_tags, extract_error = await _extract_and_persist_user_tags(
        container=container,
        asset_id=asset_id,
        image_bytes=raw_bytes,
        mime_type=mime_type,
        persona_snapshot=current,
    )
    return {
        "user_persona": _serialize_user_persona(persisted),
        "extracted_tags": extracted_tags,
        "extract_error": extract_error,
    }


@router.delete("/system/user-persona/reference-image")
async def delete_user_reference_image(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Clear protagonist reference image metadata while preserving name/description/appearance_tags, then GC."""
    container = get_container(request)
    async with container.db.write_transaction() as conn:
        persona = await _read_user_persona_tx(conn)
        persona.pop("ref_image_asset_id", None)
        persona.pop("ref_image_etag", None)
        persona.pop("ref_image_url", None)
        persisted = await _write_user_persona_tx(conn, persona)

    await gc_unreferenced_user_assets_async(container.db, container.settings.user_assets_dir)
    return {
        "user_persona": _serialize_user_persona(persisted),
    }


@router.get("/places")
async def list_places(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return all enabled town places with their nested enabled rooms and current user_room_id."""
    container = get_container(request)
    active_wid = await get_active_world_id(container.db)
    place_rows = await container.db.fetchall(
        """
        SELECT id, name, description, category, map_x, map_y, cover_image_url, icon, sort_order, enabled
        FROM town_places
        WHERE enabled = 1 AND world_id = ?
        ORDER BY sort_order ASC, id ASC
        """,
        (active_wid,),
    )
    room_rows = await container.db.fetchall(
        """
        SELECT r.id, r.place_id, r.name, r.description, r.room_x, r.room_y, r.bg_image_url, r.icon, r.sort_order, r.enabled
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE r.enabled = 1 AND tp.enabled = 1 AND tp.world_id = ?
        ORDER BY r.sort_order ASC, r.id ASC
        """,
        (active_wid,),
    )

    rooms_by_place: dict[str, list[dict[str, Any]]] = {}
    for r in room_rows:
        room_dict = _row_to_room(r, container.settings, world_id=active_wid)
        rooms_by_place.setdefault(room_dict["place_id"], []).append(room_dict)

    places = []
    for p in place_rows:
        place_dict = _row_to_place(p)
        place_dict["rooms"] = rooms_by_place.get(place_dict["id"], [])
        places.append(place_dict)

    user_room_id = await container.db.get_config("user_room_id", DEFAULT_SYSTEM_CONFIG["user_room_id"])
    return {
        "user_room_id": user_room_id,
        "places": places,
    }


@router.put("/rooms/{room_id}")
async def update_room(
    room_id: str,
    body: RoomUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Update room name and/or description for three-layer scene configuration."""
    if body.name is None and body.description is None:
        raise AppError("ERR_INVALID_ROOM", "至少需要提供 name 或 description 之一", status_code=400)

    container = get_container(request)
    existing = await container.db.fetchone(
        """
        SELECT id, place_id, name, description, room_x, room_y, bg_image_url, icon, sort_order, enabled
        FROM rooms
        WHERE id = ?
        """,
        (room_id,),
    )
    if existing is None:
        raise AppError("ERR_ROOM_NOT_FOUND", f"房间不存在: {room_id}", status_code=404)

    new_name = str(existing["name"])
    if body.name is not None:
        if not body.name.strip() or len(body.name.strip()) > 64:
            raise AppError("ERR_INVALID_ROOM", "房间名称必须为 1~64 字的非空字符串", status_code=400)
        new_name = body.name.strip()

    new_description = str(existing["description"])
    if body.description is not None:
        if len(body.description) > 4_000:
            raise AppError("ERR_INVALID_ROOM", "房间环境描述不能超过 4000 字", status_code=400)
        # Preserve original scene description without stripping whitespace.
        new_description = body.description

    await container.db.execute_write(
        "UPDATE rooms SET name = ?, description = ? WHERE id = ?",
        (new_name, new_description, room_id),
    )

    updated = await container.db.fetchone(
        """
        SELECT r.id, r.place_id, r.name, r.description, r.room_x, r.room_y, r.bg_image_url, r.icon, r.sort_order, r.enabled,
               tp.world_id AS world_id
        FROM rooms r
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE r.id = ?
        """,
        (room_id,),
    )
    assert updated is not None
    room_wid = str(updated["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
    return _row_to_room(updated, container.settings, world_id=room_wid)


@router.post("/map/move-user")
async def move_user(
    body: MoveUserRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Move the user instantaneously to a valid enabled room in the active world and persist ``user_room_id``."""
    container = get_container(request)
    active_wid = await get_active_world_id(container.db)
    room_row = await container.db.fetchone(
        """
        SELECT r.id, r.place_id, r.name, r.description, r.room_x, r.room_y, r.bg_image_url, r.icon, r.sort_order, r.enabled
        FROM rooms r
        JOIN town_places tp ON tp.id = r.place_id
        WHERE r.id = ? AND r.enabled = 1 AND tp.world_id = ?
        """,
        (body.room_id, active_wid),
    )
    if room_row is None:
        raise AppError("ERR_ROOM_NOT_FOUND", f"目标房间不存在、未启用或不属于当前世界: {body.room_id}", status_code=404)

    place_row = await container.db.fetchone(
        """
        SELECT id, name, description, category, map_x, map_y, cover_image_url, icon, sort_order, enabled
        FROM town_places
        WHERE id = ? AND enabled = 1 AND world_id = ?
        """,
        (room_row["place_id"], active_wid),
    )
    if place_row is None:
        raise AppError("ERR_PLACE_NOT_FOUND", "目标房间所属地点不存在、未启用或不属于当前世界", status_code=404)

    await container.db.set_config("user_room_id", body.room_id)
    return {
        "user_room_id": body.room_id,
        "room": _row_to_room(room_row, container.settings, world_id=active_wid),
        "place": _row_to_place(place_row),
    }


def _compute_upcoming_dates(
    today: date,
    important_dates: list[dict[str, Any]],
    window_days: int = 30,
) -> list[dict[str, Any]]:
    """Compute countdowns for solar & lunar anniversaries occurring within [0, window_days]."""
    if not important_dates:
        return []

    day_table: list[tuple[int, date, Any]] = [
        (offset, today + timedelta(days=offset), solar_to_lunar(today + timedelta(days=offset)))
        for offset in range(0, window_days + 1)
    ]
    upcoming: list[dict[str, Any]] = []
    for item in important_dates:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("name") or "").strip()
        month, day = item.get("month"), item.get("day")
        if (month is None or day is None) and isinstance(item.get("date"), str):
            parts = item["date"].strip().split("-")
            try:
                if len(parts) == 3:
                    month, day = int(parts[1]), int(parts[2])
                elif len(parts) == 2:
                    month, day = int(parts[0]), int(parts[1])
            except ValueError:
                continue
        if not title or isinstance(month, bool) or isinstance(day, bool) or not isinstance(month, int) or not isinstance(day, int):
            continue
        is_lunar = bool(item["is_lunar"]) if "is_lunar" in item else (str(item.get("calendar") or "").lower() == "lunar")

        for offset, cand_date, cand_lunar in day_table:
            matched = (
                cand_lunar is not None and not cand_lunar.is_leap and cand_lunar.month == month and cand_lunar.day == day
                if is_lunar
                else (cand_date.month == month and cand_date.day == day)
            )
            if matched:
                upcoming.append(
                    {
                        "id": str(item.get("id") or ""),
                        "title": title,
                        "month": month,
                        "day": day,
                        "is_lunar": is_lunar,
                        "note": str(item.get("note") or ""),
                        "target_date": cand_date.isoformat(),
                        "days_until": offset,
                        "is_today": offset == 0,
                    }
                )
                break

    upcoming.sort(key=lambda x: (int(x["days_until"]), str(x["title"])))
    return upcoming


def _count_backstage_episodes(rows: list[Any]) -> tuple[int, str | None]:
    trace_ids: set[str] = set()
    null_sessions = 0
    prev_room: str | None = None
    prev_dt: datetime | None = None
    latest_at: str | None = None
    for row in rows:
        ts = str(row["created_at"] or "")
        if ts and (latest_at is None or ts > latest_at):
            latest_at = ts
        tid = str(row["trace_id"] or "").strip()
        if tid:
            trace_ids.add(tid)
            continue
        room_key = str(row["room_key"] or "")
        try:
            cur_dt = datetime.fromisoformat(ts.replace("Z", "+00:00")) if ts else None
        except ValueError:
            cur_dt = None
        if prev_room is None or room_key != prev_room or cur_dt is None or prev_dt is None or abs((cur_dt - prev_dt).total_seconds()) > 300:
            null_sessions += 1
        prev_room, prev_dt = room_key, cur_dt
    return len(trace_ids) + null_sessions, latest_at


def _extract_weather_text(val: Any) -> str:
    if isinstance(val, dict):
        return str(val.get("weather") or val.get("text") or "").strip()
    return str(val or "").strip()


async def _resolve_digest_weather(db: Database, target_iso: str, *, is_today: bool) -> dict[str, Any]:
    view = await weather_service.get_effective_weather_view(db, local_date=target_iso) if is_today else {}
    text = view.get("text")
    if view.get("mode") not in ("real", "override"):
        weather_by_date = await db.get_config("town_weather_by_date", {})
        text = _extract_weather_text(weather_by_date.get(target_iso)) if isinstance(weather_by_date, dict) else ""
        if not text and is_today:
            text = _extract_weather_text(await db.get_config("town_weather", ""))
    return {
        "weather": text or "",
        "weather_mode": view.get("mode", "virtual"),
        "weather_code": view.get("weather_code"),
        "weather_is_day": view.get("is_day"),
        "weather_condition": view.get("condition"),
        "weather_temp_c": view.get("temperature_c"),
        "weather_feels_like_c": view.get("feels_like_c"),
    }


@router.get("/town/digest")
async def get_town_digest(
    request: Request,
    date_str: str | None = Query(default=None, alias="date"),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Read-only daily morning digest: calendar/lunar/upcoming dates, weather, diary/backstage badges, character cards."""
    container = get_container(request)
    db = container.db

    tz_name = str(await db.get_config("system_timezone", container.settings.system_timezone) or "Asia/Shanghai")
    local_now = get_local_now(tz_name)
    tz = local_now.tzinfo or timezone(timedelta(hours=8))
    if date_str is not None and date_str.strip():
        target_iso = _validate_iso_date(date_str, "date")
        target_d = date.fromisoformat(target_iso)
        local_dt = datetime(target_d.year, target_d.month, target_d.day, 12, 0, tzinfo=tz)
    else:
        local_dt = local_now
        target_d = local_now.date()
        target_iso = target_d.isoformat()

    important_raw = await db.get_config("important_dates", [])
    important_dates = important_raw if isinstance(important_raw, list) else []
    holiday_raw = await db.get_config("holiday_overrides", {})
    holiday_overrides = holiday_raw if isinstance(holiday_raw, dict) else {}

    cal_ctx = get_calendar_context(local_dt, important_dates=important_dates, holiday_overrides=holiday_overrides)
    upcoming_dates = _compute_upcoming_dates(target_d, important_dates, window_days=30)
    weather = await _resolve_digest_weather(db, target_iso, is_today=(target_iso == local_now.date().isoformat()))

    day_start = datetime(target_d.year, target_d.month, target_d.day, tzinfo=tz)
    day_start_utc = day_start.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    day_end_utc = (day_start + timedelta(days=1)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    diary_row = await db.fetchone(
        """
        SELECT COUNT(*) AS cnt, MAX(created_at) AS latest_at FROM memories
        WHERE tier = 'diary' AND status = 'active'
          AND (diary_date = ? OR (diary_date IS NULL AND created_at >= ? AND created_at < ?))
        """,
        (target_iso, day_start_utc, day_end_utc),
    )
    diary_count = int(diary_row["cnt"]) if diary_row is not None else 0
    latest_diary_at = str(diary_row["latest_at"]) if (diary_row is not None and diary_row["latest_at"]) else None

    backstage_rows = await db.fetchall(
        """
        SELECT trace_id, room_key, created_at FROM timeline_messages
        WHERE channel = 'backstage' AND recalled_at IS NULL AND created_at >= ? AND created_at < ?
        ORDER BY seq ASC
        """,
        (day_start_utc, day_end_utc),
    )
    backstage_count, latest_backstage_at = _count_backstage_episodes(backstage_rows)

    char_rows = await db.fetchall(
        """
        SELECT c.id, c.name, c.avatar_url,
               cs.room_id, cs.activity_text, cs.sleep_state, cs.current_outfit_json,
               cs.mood_joy, cs.mood_anger, cs.mood_sorrow, cs.mood_fear, cs.conditions_json,
               r.name AS room_name, r.place_id AS place_id, tp.name AS place_name
        FROM characters c
        LEFT JOIN character_states cs ON cs.character_id = c.id
        LEFT JOIN rooms r ON r.id = cs.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE c.enabled = 1
        ORDER BY c.sort_order ASC, c.id ASC
        """
    )
    raw_outfit_map = await db.get_config("daily_outfit_by_char_date", {})
    outfit_fallback_map = raw_outfit_map if isinstance(raw_outfit_map, dict) else {}

    transit_service = getattr(container, "transit_service", None)
    characters: list[dict[str, Any]] = []
    for row in char_rows:
        cid = str(row["id"])
        outfit = parse_current_outfit_json(row["current_outfit_json"])
        outfit_summary = format_outfit_one_line(outfit, max_chars=80) if outfit else ""
        if not outfit_summary:
            raw_fb = outfit_fallback_map.get(f"{cid}:{target_iso}")
            outfit_summary = str(raw_fb).strip() if isinstance(raw_fb, str) else ""
        characters.append(
            {
                "id": cid, "name": str(row["name"]), "avatar_url": row["avatar_url"],
                "room_id": row["room_id"], "room_name": row["room_name"],
                "place_id": row["place_id"], "place_name": row["place_name"],
                "activity_text": str(row["activity_text"] or ""),
                "sleep_state": str(row["sleep_state"] or "awake"),
                "current_outfit": outfit, "outfit_summary": outfit_summary,
                "mood_whisper": format_mood_whisper(row),
                "transit": transit_service.get_transit(cid) if transit_service is not None else None,
            }
        )

    return {
        "local_date": cal_ctx["local_date"], "weekday_cn": cal_ctx["weekday_cn"],
        "day_type": cal_ctx["day_type"], "lunar_text": cal_ctx["lunar_text"],
        "solar_term": cal_ctx["solar_term"], "festival": cal_ctx["festival"],
        "season": cal_ctx["season"], "brief_tag": cal_ctx["brief_tag"],
        "important_events": cal_ctx["important_events"], "upcoming_dates": upcoming_dates,
        **weather, "diary_count_today": diary_count, "latest_diary_at": latest_diary_at,
        "backstage_count_today": backstage_count, "backstage_message_count_today": len(backstage_rows),
        "latest_backstage_at": latest_backstage_at, "characters": characters,
    }


# ---------------------------------------------------------------------------
# C1 Storage Visibility, C3 Readiness & LLM Stats, D5 Fridge Notes
# ---------------------------------------------------------------------------


def _scan_dir_stats(directory: Path) -> tuple[bool, int, int]:
    """Recursively count regular non-symlink files and total bytes inside a directory."""
    if not directory.exists() or directory.is_symlink() or not directory.is_dir():
        return False, 0, 0

    file_count = 0
    total_bytes = 0
    stack: list[Path] = [directory]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            file_count += 1
                            total_bytes += max(0, int(st.st_size))
                    except OSError as exc:
                        logger.warning("Skipped unreadable storage entry %s: %s", entry.path, exc)
        except OSError as exc:
            logger.warning("Skipped unreadable storage directory %s: %s", current, exc)
    return True, file_count, total_bytes


def _safe_file_size(path: Path) -> int:
    try:
        if path.exists() and not path.is_symlink() and path.is_file():
            return max(0, int(path.stat().st_size))
    except OSError as exc:
        logger.warning("Failed reading size of %s: %s", path, exc)
    return 0


def _collect_storage_snapshot(settings: Settings) -> dict[str, Any]:
    db_size = _safe_file_size(settings.db_path)
    wal_size = _safe_file_size(settings.data_dir / f"{settings.db_path.name}-wal")

    dir_specs: tuple[tuple[str, Path], ...] = (
        ("uploads", settings.uploads_dir),
        ("map-assets", settings.map_assets_dir),
        ("wardrobe-assets", settings.wardrobe_assets_dir),
        ("generated-images", settings.generated_images_dir),
        ("character-assets", settings.character_assets_dir),
        ("user-assets", settings.user_assets_dir),
        ("audio", settings.audio_dir),
        ("tv-cache", settings.tv_cache_dir),
        ("releases", settings.releases_dir),
    )

    media_dirs: list[dict[str, Any]] = []
    media_total_bytes = 0
    for name, path in dir_specs:
        exists, file_count, size_bytes = _scan_dir_stats(path)
        media_total_bytes += size_bytes
        media_dirs.append(
            {
                "name": name,
                "exists": exists,
                "file_count": file_count,
                "bytes": size_bytes,
            }
        )

    return {
        "db_size_bytes": db_size,
        "wal_size_bytes": wal_size,
        "media_dirs": media_dirs,
        "total_bytes": db_size + wal_size + media_total_bytes,
    }


def _is_scheduler_running(request: Request, container: Any) -> bool:
    if bool(getattr(request.app.state, "scheduler_disabled", False)):
        return False
    bg = getattr(container, "background_life", None)
    if bg is None:
        return False
    running_attr = getattr(bg, "is_running", None)
    if callable(running_attr):
        try:
            return bool(running_attr())
        except Exception:  # noqa: BLE001
            return False
    if isinstance(running_attr, bool):
        return running_attr
    task = getattr(bg, "_task", None)
    return bool(task is not None and callable(getattr(task, "done", None)) and not task.done())


@router.get("/system/storage-status")
async def get_system_storage_status(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Read-only ops overview of SQLite DB/WAL size, per-directory media usage, scheduler state, and version."""
    container = get_container(request)
    snapshot = await asyncio.to_thread(_collect_storage_snapshot, container.settings)
    return {
        **snapshot,
        "scheduler_running": _is_scheduler_running(request, container),
        "app_version": APP_VERSION,
    }


@router.get("/system/readiness")
async def get_system_readiness(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Read-only 3-step onboarding readiness check: chat_main route, active characters, and non-default password."""
    container = get_container(request)
    db = container.db

    chat_main_row = await db.fetchone(
        """
        SELECT mr.provider_id, mr.model_id, mr.provider_key_id, pk.enabled AS key_enabled
        FROM model_routes mr
        JOIN providers p ON p.id = mr.provider_id
        LEFT JOIN provider_keys pk ON pk.id = mr.provider_key_id
        WHERE mr.purpose = 'chat_main'
          AND mr.provider_id IS NOT NULL
          AND mr.model_id IS NOT NULL
          AND TRIM(mr.model_id) != ''
          AND p.enabled = 1
        LIMIT 1
        """
    )
    has_chat_main = bool(
        chat_main_row is not None
        and (
            chat_main_row["provider_key_id"] is None
            or chat_main_row["key_enabled"] is None
            or bool(chat_main_row["key_enabled"])
        )
    )

    char_row = await db.fetchone("SELECT COUNT(*) AS cnt FROM characters WHERE enabled = 1")
    active_character_count = int(char_row["cnt"]) if char_row is not None else 0

    auth_service = getattr(container, "auth_service", None)
    is_default_password = (
        bool(await auth_service.is_default_password())
        if auth_service is not None and callable(getattr(auth_service, "is_default_password", None))
        else False
    )

    ready = bool(has_chat_main and active_character_count > 0 and not is_default_password)
    return {
        "has_chat_main": has_chat_main,
        "active_character_count": active_character_count,
        "is_default_password": is_default_password,
        "ready": ready,
    }


def _safe_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value >= 0:
            return int(value)
        return None
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
            if math.isfinite(parsed) and parsed >= 0:
                return int(parsed)
        except ValueError:
            return None
    return None


def _safe_nonneg_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) and fval >= 0.0 else None
    if isinstance(value, str):
        try:
            fval = float(value.strip())
            return fval if math.isfinite(fval) and fval >= 0.0 else None
        except ValueError:
            return None
    return None


def _extract_trace_metrics(raw_meta: Any) -> tuple[float | None, int, int, int]:
    """Safely parse wire_response_meta JSON -> (latency_ms, prompt_tokens, completion_tokens, cached_tokens)."""
    meta: dict[str, Any] | None = None
    if isinstance(raw_meta, dict):
        meta = raw_meta
    elif isinstance(raw_meta, str) and raw_meta.strip():
        try:
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                meta = parsed
        except (TypeError, ValueError):
            return None, 0, 0, 0
    if not meta:
        return None, 0, 0, 0

    latency_ms = _safe_nonneg_float(meta.get("latency_ms"))

    usage = meta.get("usage")
    if not isinstance(usage, dict):
        return latency_ms, 0, 0, 0

    raw_usage = usage.get("raw") if isinstance(usage.get("raw"), dict) else {}

    prompt_tokens = 0
    for cand in (
        usage.get("prompt_tokens"),
        usage.get("input_tokens"),
        raw_usage.get("promptTokenCount"),
    ):
        val = _safe_nonneg_int(cand)
        if val is not None:
            prompt_tokens = val
            break

    completion_tokens = 0
    for cand in (
        usage.get("completion_tokens"),
        usage.get("output_tokens"),
        raw_usage.get("candidatesTokenCount"),
    ):
        val = _safe_nonneg_int(cand)
        if val is not None:
            completion_tokens = val
            break

    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    input_details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
    cached_tokens = 0
    for cand in (
        prompt_details.get("cached_tokens"),
        input_details.get("cached_tokens"),
        usage.get("cached_tokens"),
        usage.get("prompt_cache_hit_tokens"),
        usage.get("cache_read_input_tokens"),
        raw_usage.get("cachedContentTokenCount"),
        usage.get("cachedContentTokenCount"),
    ):
        val = _safe_nonneg_int(cand)
        if val is not None:
            cached_tokens = val
            break

    return latency_ms, prompt_tokens, completion_tokens, cached_tokens


def _classify_trace_mode(purpose: str, raw_manifest: Any) -> str:
    """Classify a trace row into one of ``'chat'``, ``'decision'``, or ``'retrieval'``."""
    manifest_mode = ""
    if isinstance(raw_manifest, dict):
        manifest_mode = str(raw_manifest.get("mode") or "").strip().lower()
    elif isinstance(raw_manifest, str) and raw_manifest.strip():
        try:
            parsed = json.loads(raw_manifest)
            if isinstance(parsed, dict):
                manifest_mode = str(parsed.get("mode") or "").strip().lower()
        except (TypeError, ValueError):
            manifest_mode = ""

    if manifest_mode == "decision" or purpose in DECISION_PURPOSES:
        return "decision"
    if manifest_mode == "retrieval" or purpose in RETRIEVAL_PURPOSES:
        return "retrieval"
    return "chat"


def _finalize_llm_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    lat_count = int(bucket["latency_count"])
    avg_latency_ms = round(bucket["latency_sum"] / lat_count, 1) if lat_count > 0 else 0.0
    prompt_tokens = int(bucket["prompt_tokens"])
    cached_tokens = int(bucket["cached_tokens"])
    cache_hit_ratio = round(min(1.0, cached_tokens / prompt_tokens), 4) if prompt_tokens > 0 else 0.0
    return {
        "call_count": int(bucket["call_count"]),
        "error_count": int(bucket["error_count"]),
        "aborted_count": int(bucket["aborted_count"]),
        "avg_latency_ms": avg_latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": int(bucket["completion_tokens"]),
        "cached_tokens": cached_tokens,
        "cache_hit_ratio": cache_hit_ratio,
    }


@router.get("/system/llm-stats")
async def get_system_llm_stats(
    request: Request,
    hours: int = Query(default=24, ge=1, le=168),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Aggregate read-only per-route and total LLM call statistics from llm_call_traces (zero new tables)."""
    container = get_container(request)
    since_dt = datetime.now(timezone.utc) - timedelta(hours=hours)
    since_iso = since_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    raw_max_rows = await container.db.get_config("trace_max_rows", container.settings.trace_max_rows)
    if isinstance(raw_max_rows, bool):
        trace_max_rows = max(1, int(container.settings.trace_max_rows))
    else:
        try:
            trace_max_rows = max(1, int(raw_max_rows))
        except (TypeError, ValueError):
            trace_max_rows = max(1, int(container.settings.trace_max_rows))

    raw_max_bytes = await container.db.get_config("trace_max_bytes", container.settings.trace_max_bytes)
    if isinstance(raw_max_bytes, bool):
        trace_max_bytes = max(1, int(container.settings.trace_max_bytes))
    else:
        try:
            trace_max_bytes = max(1, int(raw_max_bytes))
        except (TypeError, ValueError):
            trace_max_bytes = max(1, int(container.settings.trace_max_bytes))

    retention_row = await container.db.fetchone(
        """
        SELECT
          COUNT(*) AS total_rows,
          COALESCE(
            SUM(
              LENGTH(CAST(manifest_json AS BLOB))
              + LENGTH(CAST(wire_request_json AS BLOB))
              + LENGTH(CAST(wire_response_meta AS BLOB))
            ),
            0
          ) AS total_bytes,
          MIN(created_at) AS oldest_created_at
        FROM llm_call_traces
        """
    )
    retained_trace_count = int(retention_row["total_rows"] or 0) if retention_row is not None else 0
    retained_trace_bytes = int(retention_row["total_bytes"] or 0) if retention_row is not None else 0
    oldest_retained_at = (
        str(retention_row["oldest_created_at"])
        if (retention_row is not None and retention_row["oldest_created_at"])
        else None
    )
    oldest_dt = _parse_utc_iso(oldest_retained_at)
    at_retention_limit = (
        retained_trace_count >= trace_max_rows
        or retained_trace_bytes >= trace_max_bytes
    )
    may_be_truncated = bool(
        at_retention_limit
        and retained_trace_count > 0
        and (oldest_dt is None or oldest_dt >= since_dt)
    )

    rows = await container.db.fetchall(
        """
        SELECT purpose, status, manifest_json, wire_response_meta
        FROM llm_call_traces
        WHERE created_at >= ?
        """,
        (since_iso,),
    )

    def _new_bucket() -> dict[str, Any]:
        return {
            "call_count": 0,
            "error_count": 0,
            "aborted_count": 0,
            "latency_sum": 0.0,
            "latency_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
        }

    total_bucket = _new_bucket()
    by_route: dict[str, dict[str, Any]] = {}
    by_mode: dict[str, dict[str, Any]] = {
        "chat": _new_bucket(),
        "decision": _new_bucket(),
        "retrieval": _new_bucket(),
    }

    for row in rows:
        route_name = str(row["purpose"] or "unknown")
        status = str(row["status"] or "")
        mode_key = _classify_trace_mode(route_name, row["manifest_json"])
        latency_ms, prompt_tokens, completion_tokens, cached_tokens = _extract_trace_metrics(
            row["wire_response_meta"]
        )
        route_bucket = by_route.setdefault(route_name, _new_bucket())
        mode_bucket = by_mode[mode_key]
        for bucket in (total_bucket, route_bucket, mode_bucket):
            bucket["call_count"] += 1
            if status == "error":
                bucket["error_count"] += 1
            elif status == "aborted":
                bucket["aborted_count"] += 1
            if status != "aborted" and latency_ms is not None:
                bucket["latency_sum"] += latency_ms
                bucket["latency_count"] += 1
            bucket["prompt_tokens"] += prompt_tokens
            bucket["completion_tokens"] += completion_tokens
            bucket["cached_tokens"] += cached_tokens

    routes_out = [
        {"route_name": route_name, **_finalize_llm_bucket(bucket)}
        for route_name, bucket in sorted(
            by_route.items(),
            key=lambda kv: (-int(kv[1]["call_count"]), kv[0]),
        )
    ]
    by_mode_out = {mode_name: _finalize_llm_bucket(bucket) for mode_name, bucket in by_mode.items()}
    total_out = _finalize_llm_bucket(total_bucket)
    # Prevent 0-cache decision/retrieval traffic from diluting overall KV-cache hit rate.
    total_out["cache_hit_ratio"] = by_mode_out["chat"]["cache_hit_ratio"]

    return {
        "hours": hours,
        "since": since_iso,
        "retained_trace_count": retained_trace_count,
        "trace_max_rows": trace_max_rows,
        "may_be_truncated": may_be_truncated,
        "oldest_retained_at": oldest_retained_at,
        "total": total_out,
        "routes": routes_out,
        "by_mode": by_mode_out,
    }


def _parse_utc_iso(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _filter_active_fridge_notes(raw: Any, now_utc: datetime) -> tuple[list[dict[str, Any]], bool]:
    """Filter non-expired fridge notes without altering verbatim note text; returns (active_notes, mutated)."""
    if raw is None:
        return [], False
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            logger.warning("Malformed fridge_notes_json in system_config; resetting to empty list")
            return [], True
    else:
        parsed = raw

    if not isinstance(parsed, list):
        logger.warning("Non-list fridge_notes_json in system_config; resetting to empty list")
        return [], True

    active: list[dict[str, Any]] = []
    mutated = False
    for item in parsed:
        if not isinstance(item, dict):
            mutated = True
            continue
        note_id = item.get("id")
        text = item.get("text")
        expires_at = item.get("expires_at")
        created_at = item.get("created_at")
        ttl_hours = item.get("ttl_hours", 24)
        exp_dt = _parse_utc_iso(expires_at)
        if (
            not isinstance(note_id, str)
            or not note_id.strip()
            or not isinstance(text, str)
            or not text.strip()
            or exp_dt is None
        ):
            mutated = True
            continue
        if exp_dt <= now_utc:
            mutated = True
            continue
        active.append(
            {
                "id": note_id.strip(),
                "text": text,  # Preserve verbatim original text!
                "ttl_hours": int(ttl_hours) if isinstance(ttl_hours, int) and not isinstance(ttl_hours, bool) else 24,
                "created_at": str(created_at or ""),
                "expires_at": str(expires_at),
            }
        )
    return active, mutated


async def _read_fridge_notes_tx(conn: Any, now_utc: datetime) -> tuple[list[dict[str, Any]], bool]:
    async with conn.execute(
        "SELECT value_json FROM system_config WHERE key = ?",
        (FRIDGE_NOTES_CONFIG_KEY,),
    ) as cur:
        row = await cur.fetchone()
    if row is None or not row[0]:
        return [], False
    return _filter_active_fridge_notes(row[0], now_utc)


async def _write_fridge_notes_tx(conn: Any, notes: list[dict[str, Any]], now_iso: str) -> None:
    await conn.execute(
        """
        INSERT INTO system_config (key, value_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
        """,
        (FRIDGE_NOTES_CONFIG_KEY, json.dumps(notes, ensure_ascii=False), now_iso),
    )


@router.get("/system/fridge-notes")
async def list_fridge_notes(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return active non-expired living-room fridge notes, pruning expired items automatically."""
    container = get_container(request)
    now_utc = datetime.now(timezone.utc)
    raw = await container.db.get_config(FRIDGE_NOTES_CONFIG_KEY, [])
    active, mutated = _filter_active_fridge_notes(raw, now_utc)
    if mutated:
        now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        async with container.db.write_transaction() as conn:
            active, tx_mutated = await _read_fridge_notes_tx(conn, now_utc)
            if tx_mutated:
                await _write_fridge_notes_tx(conn, active, now_iso)
    return {
        "notes": active,
        "max_count": FRIDGE_NOTES_MAX_COUNT,
    }


@router.post("/system/fridge-notes", status_code=201)
async def create_fridge_note(
    body: FridgeNoteCreateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Stick a new living-room fridge note (max 3 active, <= 120 chars, 24h or 48h TTL, preserves verbatim text)."""
    if not isinstance(body.text, str) or not body.text.strip():
        raise AppError("ERR_INVALID_FRIDGE_NOTE", "冰箱贴内容不能为空", status_code=400)
    if len(body.text) > FRIDGE_NOTE_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_FRIDGE_NOTE",
            f"冰箱贴内容不能超过 {FRIDGE_NOTE_MAX_CHARS} 字",
            status_code=400,
            detail={"max_chars": FRIDGE_NOTE_MAX_CHARS, "actual_chars": len(body.text)},
        )
    if isinstance(body.ttl_hours, bool) or body.ttl_hours not in FRIDGE_NOTE_ALLOWED_TTL_HOURS:
        raise AppError(
            "ERR_INVALID_FRIDGE_NOTE",
            "冰箱贴保留时长仅支持 24 或 48 小时",
            status_code=400,
            detail={"allowed_ttl_hours": sorted(FRIDGE_NOTE_ALLOWED_TTL_HOURS)},
        )

    container = get_container(request)
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    expires_iso = (now_utc + timedelta(hours=body.ttl_hours)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    new_note: dict[str, Any] = {
        "id": f"fn_{secrets.token_hex(6)}",
        "text": body.text,  # Verbatim text, never strip()!
        "ttl_hours": body.ttl_hours,
        "created_at": now_iso,
        "expires_at": expires_iso,
    }

    async with container.db.write_transaction() as conn:
        active, mutated = await _read_fridge_notes_tx(conn, now_utc)
        if len(active) >= FRIDGE_NOTES_MAX_COUNT:
            if mutated:
                await _write_fridge_notes_tx(conn, active, now_iso)
            logger.info("Rejected new fridge note: active limit reached (%d/%d)", len(active), FRIDGE_NOTES_MAX_COUNT)
            raise AppError(
                "ERR_FRIDGE_NOTES_FULL",
                f"冰箱门上最多同时贴 {FRIDGE_NOTES_MAX_COUNT} 张便签，请先撕掉一张旧便签",
                status_code=400,
                detail={"max_count": FRIDGE_NOTES_MAX_COUNT, "active_count": len(active)},
            )
        active.append(new_note)
        await _write_fridge_notes_tx(conn, active, now_iso)

    return {
        "note": new_note,
        "notes": active,
        "max_count": FRIDGE_NOTES_MAX_COUNT,
    }


@router.delete("/system/fridge-notes/{note_id}")
async def delete_fridge_note(
    note_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Tear down a living-room fridge note by ID."""
    clean_id = note_id.strip()
    if not clean_id:
        raise AppError("ERR_FRIDGE_NOTE_NOT_FOUND", "便签 ID 不能为空", status_code=404)

    container = get_container(request)
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    found = False
    remaining: list[dict[str, Any]] = []
    async with container.db.write_transaction() as conn:
        active, mutated = await _read_fridge_notes_tx(conn, now_utc)
        for item in active:
            if item["id"] == clean_id:
                found = True
            else:
                remaining.append(item)
        if found or mutated:
            await _write_fridge_notes_tx(conn, remaining, now_iso)

    if not found:
        raise AppError(
            "ERR_FRIDGE_NOTE_NOT_FOUND",
            f"冰箱贴不存在或已过期：{clean_id}",
            status_code=404,
            detail={"note_id": clean_id},
        )

    return {
        "ok": True,
        "deleted_id": clean_id,
        "notes": remaining,
        "max_count": FRIDGE_NOTES_MAX_COUNT,
    }
