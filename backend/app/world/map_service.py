"""Two-level town map service, place/room CRUD, map asset storage, and user movement."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import re
import secrets
import sqlite3
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.chat.timeline_service import detect_image_magic
from app.config import AppError, Settings
from app.db.crypto import atomic_write_bytes
from app.db.database import Database, utc_now_iso
from app.db.migrations import (
    BUILTIN_TIDE_TOWN_META,
    BUILTIN_TIDE_TOWN_WORLD_ID,
    DEFAULT_FALLBACK_FLOORS,
    DEFAULT_PLACE_FLOORS,
    DEFAULT_SYSTEM_CONFIG,
)
from app.world.state_service import format_mood_whisper

logger = logging.getLogger(__name__)

MAP_ASSET_MAX_BYTES = 15 * 1024 * 1024

ALLOWED_PLACE_CATEGORIES = frozenset(
    {
        "residential",
        "commercial",
        "outdoor",
        "public",
        "academy",
        "fantasy",
        "scifi",
        "landmark",
        "secret",
        "custom",
    }
)
_PLACE_CATEGORY_SLUG_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
ALLOWED_ROOM_ROLES = frozenset(
    {
        "general",
        "living",
        "kitchen",
        "bath",
        "user_bedroom",
        "char_bedroom",
        "public",
        "private_excluded",
    }
)
ALLOWED_ASSET_ROLES = frozenset(
    {"town_bg", "town_bg_night", "place_cover", "room_bg", "place_floorplan"}
)
ALLOWED_TIME_OVERRIDES = frozenset({"morning", "afternoon", "dusk", "night"})

PRESET_TOWN_BG_DAY_ID = "town-overview-afternoon"
PRESET_TOWN_BG_NIGHT_ID = "town-overview-night"
PRESET_TOWN_BG_IDS = frozenset({PRESET_TOWN_BG_DAY_ID, PRESET_TOWN_BG_NIGHT_ID})
DEFAULT_MAP_ASSETS_PRESET_DIR = Path(__file__).resolve().parents[2] / "assets" / "map-defaults"

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_WORLD_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_ASSET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,128}$")
_SAFE_INNER_STEM_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SAFE_ASSET_CHAR_RE = re.compile(r"^[A-Za-z0-9_.-]{1,220}$")
_FLOOR_ID_RE = re.compile(r"^[a-z0-9_-]{1,24}$")
_MAX_PLACE_FLOORS = 20
_UNSET: Any = object()

_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}

DEFAULT_TOWN_MAP_CONFIG: dict[str, Any] = {
    "bg_asset_id": None,
    "bg_image_url": None,
    "bg_night_asset_id": None,
    "bg_night_image_url": None,
    "time_of_day_override": None,
    "day_prompt": "",
    "night_prompt": "",
}

_PLACE_UPDATE_KEYS = frozenset(
    {
        "name",
        "description",
        "category",
        "map_x",
        "map_y",
        "cover_image_url",
        "cover_prompt",
        "icon",
        "sort_order",
        "enabled",
    }
)

_ROOM_UPDATE_KEYS = frozenset(
    {
        "place_id",
        "floor_id",
        "name",
        "description",
        "room_x",
        "room_y",
        "bg_image_url",
        "bg_prompt",
        "room_role",
        "auto_schedule_excluded",
        "icon",
        "sort_order",
        "enabled",
    }
)


async def get_active_world_id(conn: Any = None) -> str:
    """Resolve currently active world_id from Database or aiosqlite connection (defaults to 'tide_town')."""
    if conn is None:
        return BUILTIN_TIDE_TOWN_WORLD_ID
    try:
        if hasattr(conn, "get_config"):
            raw = await conn.get_config("active_world_id", BUILTIN_TIDE_TOWN_WORLD_ID)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
            return BUILTIN_TIDE_TOWN_WORLD_ID
        async with conn.execute(
            "SELECT value_json FROM system_config WHERE key = 'active_world_id'"
        ) as cur:
            row = await cur.fetchone()
        if row is None or not row["value_json"]:
            return BUILTIN_TIDE_TOWN_WORLD_ID
        parsed = json.loads(row["value_json"])
        if isinstance(parsed, str) and parsed.strip():
            return parsed.strip()
    except (sqlite3.OperationalError, ValueError, TypeError):
        return BUILTIN_TIDE_TOWN_WORLD_ID
    return BUILTIN_TIDE_TOWN_WORLD_ID


def encode_world_asset_id(world_id: str, filename_or_stem: str) -> str:
    """Encode an external single-segment asset_id isolated per world (keeping tide_town legacy-compatible)."""
    if world_id == BUILTIN_TIDE_TOWN_WORLD_ID:
        return filename_or_stem
    return f"w_{world_id}__{filename_or_stem}"


def _validate_world_id_safe(world_id: str) -> str:
    if (
        not isinstance(world_id, str)
        or not _WORLD_ID_RE.fullmatch(world_id)
        or "__" in world_id
        or world_id in (".", "..")
    ):
        raise AppError(
            "ERR_INVALID_WORLD_ID",
            "世界 ID 仅支持字母、数字、单下划线与短横线（1~64 位，且不能包含双下划线）",
            status_code=400,
            detail={"world_id": world_id},
        )
    return world_id


def _world_asset_dir(settings: Settings, world_id: str) -> Path:
    """Resolve the storage directory for a world's assets (flat map-assets/ for tide_town, subdir for custom worlds)."""
    if world_id == BUILTIN_TIDE_TOWN_WORLD_ID:
        return settings.map_assets_dir
    clean_wid = _validate_world_id_safe(world_id)
    root = settings.map_assets_dir.resolve()
    target = (root / clean_wid).resolve()
    if target.parent != root:
        raise AppError("ERR_INVALID_WORLD_ID", "非法的世界资产目录路径", status_code=400)
    return target


def _parse_safe_asset_id(asset_id: str) -> tuple[str | None, str, str | None] | None:
    """Validate single-segment asset identifier (legacy or `w_{world_id}__{filename}`), blocking path traversal.

    Returns ``(scoped_world_id, stem, exact_ext)`` or ``None`` if invalid.
    """
    if not isinstance(asset_id, str) or not asset_id:
        return None
    if "/" in asset_id or "\\" in asset_id or ".." in asset_id or "\x00" in asset_id:
        return None
    if not _SAFE_ASSET_CHAR_RE.fullmatch(asset_id):
        return None

    if asset_id.startswith("w_") and "__" in asset_id[2:]:
        raw_wid, raw_inner = asset_id[2:].split("__", 1)
        if not raw_wid or not _WORLD_ID_RE.fullmatch(raw_wid) or "__" in raw_wid or raw_wid in (".", ".."):
            return None
        if not raw_inner:
            return None
        if "." in raw_inner:
            parts = raw_inner.split(".")
            if len(parts) != 2:
                return None
            stem, ext_raw = parts
            ext = ext_raw.lower()
            if ext not in _EXT_TO_MIME or not _SAFE_INNER_STEM_RE.fullmatch(stem):
                return None
            return raw_wid, stem, ext
        if not _SAFE_INNER_STEM_RE.fullmatch(raw_inner):
            return None
        return raw_wid, raw_inner, None

    if "." in asset_id:
        parts = asset_id.split(".")
        if len(parts) != 2:
            return None
        stem, ext_raw = parts
        ext = ext_raw.lower()
        if ext not in _EXT_TO_MIME or not _SAFE_ASSET_ID_RE.fullmatch(stem):
            return None
        return None, stem, ext
    if not _SAFE_ASSET_ID_RE.fullmatch(asset_id):
        return None
    return None, asset_id, None


def _extract_asset_id_from_url(url: str | None) -> str | None:
    if not isinstance(url, str) or not url.strip():
        return None
    prefix = "/api/map/assets/"
    cleaned = url.strip()
    if not cleaned.startswith(prefix):
        return None
    rest = cleaned[len(prefix) :].split("?", 1)[0].split("#", 1)[0].strip()
    return rest or None


def _find_asset_in_dir(
    base_dir: Path,
    stem: str,
    *,
    exact_ext: str | None = None,
) -> tuple[Path, str, str] | None:
    """Safely locate `<stem>.<ext>` inside a single directory without allowing path escapes."""
    if not base_dir.is_dir():
        return None
    root = base_dir.resolve()
    if exact_ext is not None:
        exts_to_check = [(exact_ext, _EXT_TO_MIME[exact_ext])]
    else:
        exts_to_check = list(_EXT_TO_MIME.items())
    for ext, mime in exts_to_check:
        candidate = (root / f"{stem}.{ext}").resolve()
        if candidate.parent == root and candidate.is_file():
            return candidate, ext, mime
    return None


def _floorplan_asset_stem(place_id: str, floor_id: str) -> str:
    return f"floorplan_{place_id}_{floor_id}"


def _default_raw_floors_for_place(
    place_id: str,
    *,
    world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID,
) -> list[dict[str, Any]]:
    if world_id == BUILTIN_TIDE_TOWN_WORLD_ID:
        template = DEFAULT_PLACE_FLOORS.get(place_id, DEFAULT_FALLBACK_FLOORS)
    else:
        template = DEFAULT_FALLBACK_FLOORS
    return [dict(item) for item in template]


def _parse_raw_floors_json(
    place_id: str,
    raw: Any,
    *,
    world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID,
) -> list[dict[str, Any]]:
    """Parse persisted town_places.floors_json into a clean, deduplicated, sorted list."""
    parsed: Any = None
    if isinstance(raw, list):
        parsed = raw
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned and cleaned != "[]":
            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError:
                logger.warning(
                    "Malformed floors_json for place_id=%s; falling back to default floors",
                    place_id,
                )
                parsed = None
    elif raw is not None:
        logger.warning(
            "Unexpected floors_json type=%s for place_id=%s; falling back to default floors",
            type(raw).__name__,
            place_id,
        )

    if not isinstance(parsed, list) or not parsed:
        return _default_raw_floors_for_place(place_id, world_id=world_id)

    normalized: list[tuple[int, int, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            logger.warning("Skipping non-dict floor entry at index=%d for place_id=%s", idx, place_id)
            continue
        raw_id = item.get("id")
        if not isinstance(raw_id, str):
            logger.warning("Skipping floor with non-string id at index=%d for place_id=%s", idx, place_id)
            continue
        fid = raw_id.strip().lower()
        if not _FLOOR_ID_RE.fullmatch(fid) or fid in seen_ids:
            logger.warning("Skipping invalid/duplicate floor id=%r for place_id=%s", raw_id, place_id)
            continue
        seen_ids.add(fid)

        raw_name = item.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else fid.upper()
        raw_sort = item.get("sort_order")
        sort_order = raw_sort if isinstance(raw_sort, int) and not isinstance(raw_sort, bool) else idx + 1
        entry: dict[str, Any] = {
            "id": fid,
            "name": name,
            "sort_order": sort_order,
            "bg_cleared": bool(item.get("bg_cleared", False)),
        }
        custom_etag = item.get("custom_etag")
        if isinstance(custom_etag, str) and custom_etag.strip():
            entry["custom_etag"] = custom_etag.strip()
        fp_prompt = item.get("floorplan_prompt")
        if isinstance(fp_prompt, str) and fp_prompt:
            entry["floorplan_prompt"] = fp_prompt
        normalized.append((sort_order, idx, entry))

    if not normalized:
        return _default_raw_floors_for_place(place_id, world_id=world_id)

    normalized.sort(key=lambda pair: (pair[0], pair[1]))
    return [entry for _, _, entry in normalized]


def _find_floorplan_assets(
    settings: Settings, world_id: str, stem: str,
) -> tuple[tuple[Path, str, str] | None, tuple[Path, str, str] | None]:
    """Return custom and preset files independently of the selected view."""
    if not _SAFE_INNER_STEM_RE.fullmatch(stem):
        return None, None
    if world_id == BUILTIN_TIDE_TOWN_WORLD_ID:
        custom = _find_asset_in_dir(settings.map_assets_dir, stem) or _find_asset_in_dir(
            settings.map_assets_dir / BUILTIN_TIDE_TOWN_WORLD_ID, stem
        )
        return custom, _find_asset_in_dir(DEFAULT_MAP_ASSETS_PRESET_DIR, stem)
    try:
        return _find_asset_in_dir(_world_asset_dir(settings, world_id), stem), None
    except AppError:
        return None, None


def _resolve_place_floors(
    settings: Settings,
    place_id: str,
    raw_floors_json: Any,
    *,
    world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID,
) -> list[dict[str, Any]]:
    """Resolve explicit three-state floorplan metadata (custom / preset / svg) isolated per world."""
    raw_floors = _parse_raw_floors_json(place_id, raw_floors_json, world_id=world_id)
    resolved: list[dict[str, Any]] = []
    for item in raw_floors:
        floor_id = str(item["id"])
        bg_cleared = bool(item.get("bg_cleared", False))
        stem = _floorplan_asset_stem(place_id, floor_id)

        custom_found, preset_found = _find_floorplan_assets(settings, world_id, stem)
        has_preset = preset_found is not None
        if custom_found is not None and not bg_cleared:
            custom_path, custom_ext, _ = custom_found
            ver = item.get("custom_etag")
            if not isinstance(ver, str) or not ver:
                try:
                    st = custom_path.stat()
                    ver = f"{st.st_size:x}-{st.st_mtime_ns:x}"
                except OSError:
                    ver = "1"
            bg_mode = "custom"
            asset_ref = encode_world_asset_id(world_id, f"{stem}.{custom_ext}")
            image_url: str | None = f"/api/map/assets/{asset_ref}?v={ver}"
        elif bg_cleared:
            bg_mode = "svg"
            image_url = None
        elif preset_found is not None:
            _, preset_ext, _ = preset_found
            bg_mode = "preset"
            image_url = f"/api/map/assets/{stem}.{preset_ext}"
        else:
            bg_mode = "svg"
            image_url = None

        resolved.append(
            {
                "id": floor_id,
                "name": str(item["name"]),
                "sort_order": int(item["sort_order"]),
                "image_url": image_url,
                "has_preset": has_preset,
                "has_custom": custom_found is not None,
                "bg_mode": bg_mode,
                "bg_cleared": bg_cleared,
                "floorplan_prompt": str(item.get("floorplan_prompt") or ""),
            }
        )
    return resolved


def _resolve_room_floor_id(
    raw_floor_id: Any,
    place_floors: list[dict[str, Any]] | None = None,
) -> str:
    """Resolve room floor_id, safely falling back to the place's first floor (or '1f') if missing/orphan."""
    candidate = raw_floor_id.strip().lower() if isinstance(raw_floor_id, str) else ""
    if place_floors:
        valid_ids = {str(f["id"]) for f in place_floors}
        if candidate and candidate in valid_ids:
            return candidate
        return str(place_floors[0]["id"])
    return candidate or "1f"


def _validate_floor_id(raw_floor_id: Any, *, normalize: bool = False) -> str:
    if not isinstance(raw_floor_id, str):
        raise AppError(
            "ERR_INVALID_FLOOR",
            "楼层 ID 必须为字符串",
            status_code=400,
            detail={"floor_id": raw_floor_id},
        )
    fid = raw_floor_id.strip().lower() if normalize else raw_floor_id
    if not _FLOOR_ID_RE.fullmatch(fid):
        raise AppError(
            "ERR_INVALID_FLOOR",
            "楼层 ID 仅支持小写字母、数字、下划线与短横线（1~24 位）",
            status_code=400,
            detail={"floor_id": raw_floor_id},
        )
    return fid


def _generate_next_floor_id(used_ids: set[str]) -> str:
    for n in range(1, 100):
        cand = f"{n}f"
        if cand not in used_ids:
            return cand
    n = 1
    while True:
        cand = f"f{n}"
        if cand not in used_ids:
            return cand
        n += 1


def _row_to_place(row: Any, settings: Settings | None = None) -> dict[str, Any]:
    keys = row.keys()
    pid = str(row["id"])
    raw_floors = row["floors_json"] if "floors_json" in keys else "[]"
    world_id = str(row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID) if "world_id" in keys else BUILTIN_TIDE_TOWN_WORLD_ID
    cover_prompt = str(row["cover_prompt"] or "") if "cover_prompt" in keys else ""
    place: dict[str, Any] = {
        "id": pid,
        "world_id": world_id,
        "name": str(row["name"]),
        "description": str(row["description"]),
        "category": str(row["category"]),
        "map_x": float(row["map_x"]),
        "map_y": float(row["map_y"]),
        "cover_image_url": row["cover_image_url"],
        "cover_prompt": cover_prompt,
        "icon": row["icon"],
        "sort_order": int(row["sort_order"]),
        "enabled": bool(row["enabled"]),
    }
    if settings is not None:
        place["floors"] = _resolve_place_floors(settings, pid, raw_floors, world_id=world_id)
    return place


def _find_map_asset_file(
    settings: Settings,
    asset_id: str,
    *,
    include_presets: bool = False,
) -> tuple[Path, str] | None:
    """Safely locate `<asset_id>` in per-world map_assets_dir (and Tide Town presets only when eligible)."""
    parsed = _parse_safe_asset_id(asset_id)
    if parsed is None:
        return None
    scoped_world_id, stem, exact_ext = parsed

    search_dirs: list[Path] = []
    if scoped_world_id is not None:
        root = settings.map_assets_dir.resolve()
        world_dir = (root / scoped_world_id).resolve()
        if world_dir.parent != root:
            return None
        search_dirs.append(world_dir)
        if scoped_world_id == BUILTIN_TIDE_TOWN_WORLD_ID:
            search_dirs.append(settings.map_assets_dir)
            if include_presets and not stem.startswith("map_"):
                search_dirs.append(DEFAULT_MAP_ASSETS_PRESET_DIR)
    else:
        search_dirs.append(settings.map_assets_dir)
        search_dirs.append(settings.map_assets_dir / BUILTIN_TIDE_TOWN_WORLD_ID)
        if include_presets and not stem.startswith("map_"):
            search_dirs.append(DEFAULT_MAP_ASSETS_PRESET_DIR)

    for base_dir in search_dirs:
        found = _find_asset_in_dir(base_dir, stem, exact_ext=exact_ext)
        if found is not None:
            candidate, _, mime = found
            return candidate, mime
    return None


def _resolve_bg_mode(effective: dict[str, Any], *, bg_cleared: bool) -> str:
    """Derive explicit three-state town background mode: 'svg' | 'preset' | 'custom'."""
    day_id = effective.get("bg_asset_id")
    day_url = effective.get("bg_image_url")
    night_id = effective.get("bg_night_asset_id")
    night_url = effective.get("bg_night_image_url")

    has_day = bool(day_id or day_url)
    has_night = bool(night_id or night_url)
    if bg_cleared or (not has_day and not has_night):
        return "svg"

    has_custom = (
        (has_day and (not isinstance(day_id, str) or day_id not in PRESET_TOWN_BG_IDS))
        or (has_night and (not isinstance(night_id, str) or night_id not in PRESET_TOWN_BG_IDS))
    )
    has_preset_active = (
        (isinstance(day_id, str) and day_id in PRESET_TOWN_BG_IDS)
        or (isinstance(night_id, str) and night_id in PRESET_TOWN_BG_IDS)
    )
    if has_preset_active and not has_custom:
        return "preset"
    return "custom"


def resolve_room_bg_url(
    settings: Settings,
    room_id: str,
    persisted_bg_url: str | None,
    *,
    world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID,
) -> str | None:
    """Resolve room background URL with strict world isolation (only tide_town falls back to built-in presets)."""
    if persisted_bg_url is not None:
        return persisted_bg_url or None
    if world_id == BUILTIN_TIDE_TOWN_WORLD_ID:
        preset_id = f"room_{room_id}"
        if _find_map_asset_file(settings, preset_id, include_presets=True) is not None:
            return f"/api/map/assets/{preset_id}"
        return None
    scoped_id = encode_world_asset_id(world_id, f"room_{room_id}")
    if _find_map_asset_file(settings, scoped_id, include_presets=False) is not None:
        return f"/api/map/assets/{scoped_id}"
    return None


def _row_to_room(
    row: Any,
    place_floors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    keys = row.keys()
    raw_floor_id = row["floor_id"] if "floor_id" in keys else "1f"
    room_role = str(row["room_role"] or "general") if "room_role" in keys else "general"
    auto_excluded = bool(row["auto_schedule_excluded"]) if "auto_schedule_excluded" in keys else False
    bg_prompt = str(row["bg_prompt"] or "") if "bg_prompt" in keys else ""
    return {
        "id": str(row["id"]),
        "place_id": str(row["place_id"]),
        "floor_id": _resolve_room_floor_id(raw_floor_id, place_floors),
        "name": str(row["name"]),
        "description": str(row["description"]),
        "room_role": room_role,
        "auto_schedule_excluded": auto_excluded,
        "room_x": float(row["room_x"]),
        "room_y": float(row["room_y"]),
        "bg_image_url": row["bg_image_url"],
        "bg_prompt": bg_prompt,
        "icon": row["icon"],
        "sort_order": int(row["sort_order"]),
        "enabled": bool(row["enabled"]),
    }


def _parse_json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        logger.warning("Malformed JSON list in character_states.conditions_json")
        return []


def _parse_current_outfit_json(raw: Any) -> dict[str, Any] | None:
    """O(1) parse of character_states.current_outfit_json; returns None when empty."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        obj = raw
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned or cleaned == "{}":
            return None
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("Malformed JSON in character_states.current_outfit_json")
            return None
        if not isinstance(parsed, dict):
            return None
        obj = parsed
    else:
        return None

    name = str(obj.get("name") or obj.get("outfit_name") or "")
    description = str(obj.get("description") or obj.get("outfit_description") or "")
    wardrobe_item_id = obj.get("wardrobe_item_id")
    if not isinstance(wardrobe_item_id, str) or not wardrobe_item_id.strip():
        wardrobe_item_id = None
    image_asset_id = obj.get("image_asset_id")
    if not isinstance(image_asset_id, str) or not image_asset_id.strip():
        image_asset_id = None
    image_etag = obj.get("image_etag")
    if not isinstance(image_etag, str) or not image_etag.strip():
        image_etag = None
    image_url = obj.get("image_url")
    if not isinstance(image_url, str) or not image_url.strip():
        if image_asset_id:
            clean_etag = image_etag.strip().strip('"') if image_etag else ""
            image_url = (
                f"/api/wardrobe/assets/{image_asset_id}?v={clean_etag}"
                if clean_etag
                else f"/api/wardrobe/assets/{image_asset_id}"
            )
        else:
            image_url = None

    if not any((name, description, wardrobe_item_id, image_asset_id, image_url)):
        return None

    return {
        "local_date": str(obj.get("local_date") or ""),
        "wardrobe_item_id": wardrobe_item_id,
        "name": name,
        "category": str(obj.get("category") or "outdoor"),
        "description": description,
        "visual_tags": str(obj.get("visual_tags") or ""),
        "accessories_text": str(obj.get("accessories_text") or ""),
        "state_note": str(obj.get("state_note") or ""),
        "image_asset_id": image_asset_id,
        "image_etag": image_etag,
        "image_url": image_url,
        "source": str(obj.get("source") or "daily_gen"),
        "locked_by_user": bool(obj.get("locked_by_user", False)),
        "updated_at": str(obj.get("updated_at") or ""),
    }


def _fallback_outfit_from_daily_map(
    char_id: str,
    daily_outfit_map: dict[str, Any] | None,
    local_date: str | None,
) -> dict[str, Any] | None:
    if not daily_outfit_map or not local_date:
        return None
    raw_desc = daily_outfit_map.get(f"{char_id}:{local_date}")
    if not isinstance(raw_desc, str) or not raw_desc.strip():
        return None
    return {
        "local_date": local_date,
        "wardrobe_item_id": None,
        "name": "",
        "category": "outdoor",
        "description": raw_desc,
        "visual_tags": "",
        "accessories_text": "",
        "state_note": "",
        "image_asset_id": None,
        "image_etag": None,
        "image_url": None,
        "source": "daily_gen",
        "locked_by_user": False,
        "updated_at": "",
    }


def _validate_id(raw_id: str, label: str, code: str) -> str:
    if not isinstance(raw_id, str) or not _SAFE_ID_RE.fullmatch(raw_id):
        raise AppError(
            code,
            f"{label} ID 仅支持字母、数字、下划线与短横线（1~64 位）",
            status_code=400,
            detail={"id": raw_id},
        )
    return raw_id


def _validate_name(value: Any, label: str, code: str) -> str:
    if not isinstance(value, str):
        raise AppError(code, f"{label}名称必须为字符串", status_code=400)
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 64:
        raise AppError(code, f"{label}名称必须为 1~64 字的非空字符串", status_code=400)
    return cleaned


def _validate_description(value: Any, label: str, code: str) -> str:
    if not isinstance(value, str):
        raise AppError(code, f"{label}描述必须为字符串", status_code=400)
    if len(value) > 4_000:
        raise AppError(code, f"{label}描述不能超过 4000 字", status_code=400)
    # Preserve raw scene description without stripping user whitespace.
    return value


def _validate_coord(value: Any, field_name: str, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AppError(code, f"{field_name} 必须为 0~100 范围内的数值", status_code=400)
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 100.0):
        raise AppError(
            code,
            f"{field_name} 必须在 0~100 范围内",
            status_code=400,
            detail={"field": field_name, "value": value},
        )
    return fval


def _validate_optional_str(value: Any, field_name: str, code: str, *, max_len: int = 512) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > max_len:
        raise AppError(
            code,
            f"{field_name} 必须为不超过 {max_len} 字符的字符串或空值",
            status_code=400,
        )
    return value


def _validate_int(value: Any, field_name: str, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AppError(code, f"{field_name} 必须为整数", status_code=400)
    return value


def _validate_bool(value: Any, field_name: str, code: str) -> bool:
    if not isinstance(value, bool):
        raise AppError(code, f"{field_name} 必须为布尔值", status_code=400)
    return value


def _validate_place_category(value: Any) -> str:
    if not isinstance(value, str):
        raise AppError("ERR_INVALID_PLACE", "地点类别必须为字符串", status_code=400)
    cat = value.strip()
    if cat in ALLOWED_PLACE_CATEGORIES or bool(_PLACE_CATEGORY_SLUG_RE.fullmatch(cat)):
        return cat
    raise AppError(
        "ERR_INVALID_PLACE",
        f"不支持的地点类别：{value}（允许预设类别或 1~32 位小写 slug）",
        status_code=400,
        detail={"allowed": sorted(ALLOWED_PLACE_CATEGORIES)},
    )


def _validate_room_role(value: Any) -> str:
    if not isinstance(value, str) or value.strip() not in ALLOWED_ROOM_ROLES:
        raise AppError(
            "ERR_INVALID_ROOM",
            f"不支持的房间角色：{value}",
            status_code=400,
            detail={"allowed": sorted(ALLOWED_ROOM_ROLES)},
        )
    return value.strip()


def _validate_prompt_text(value: Any, field_name: str, code: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > 4_000:
        raise AppError(
            code,
            f"{field_name} 必须为不超过 4000 字符的字符串",
            status_code=400,
        )
    return value


def _validate_image_upload(filename: str, content_bytes: bytes, *, role: str) -> tuple[str, str]:
    """Validate non-empty image bytes, 15 MB limit, and magic bytes, returning (mime, ext)."""
    if not content_bytes:
        logger.warning("Rejected empty map asset upload: filename=%r role=%s", filename, role)
        raise AppError(
            "ERR_INVALID_IMAGE",
            "图片文件为空",
            status_code=400,
            detail={"filename": filename},
        )

    if len(content_bytes) > MAP_ASSET_MAX_BYTES:
        logger.warning(
            "Rejected oversized map asset upload: filename=%r bytes=%d max=%d",
            filename,
            len(content_bytes),
            MAP_ASSET_MAX_BYTES,
        )
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"图片体积超过上限（最大 {MAP_ASSET_MAX_BYTES // (1024 * 1024)} MB）",
            status_code=400,
            detail={"filename": filename, "bytes": len(content_bytes), "max_bytes": MAP_ASSET_MAX_BYTES},
        )

    detected = detect_image_magic(content_bytes)
    if detected is None:
        head_hex = content_bytes[:12].hex()
        logger.warning(
            "Rejected invalid map asset magic bytes: filename=%r bytes=%d head=%s",
            filename,
            len(content_bytes),
            head_hex,
        )
        raise AppError(
            "ERR_INVALID_IMAGE",
            "不支持的图片格式或文件已损坏（仅支持 PNG/JPEG/WEBP/GIF）",
            status_code=400,
            detail={"filename": filename},
        )
    return detected


class MapService:
    """Domain service for the two-level town map (town_places -> rooms) and map assets."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        ws_hub: Any = None,
        transit_service: Any = None,
        tv_service: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.ws_hub = ws_hub
        self.transit_service = transit_service
        self.tv_service = tv_service
        self._last_user_enter: tuple[str, float] | None = None
        self._user_move_listeners: list[Callable[[str | None, str], Any]] = []
        # Serializes "disk write/delete + map_config read-modify-write" for town bg & floorplan assets,
        # so concurrent uploads and deletes can neither lose updates nor delete freshly uploaded files.
        self._asset_mutation_lock = asyncio.Lock()

    def add_user_move_listener(self, listener: Callable[[str | None, str], Any]) -> Callable[[], None]:
        """Register an async/sync listener invoked after user moves to a different room; returns unregister fn."""
        if listener not in self._user_move_listeners:
            self._user_move_listeners.append(listener)

        def _unregister() -> None:
            with suppress(ValueError):
                self._user_move_listeners.remove(listener)

        return _unregister

    def remove_user_move_listener(self, listener: Callable[[str | None, str], Any]) -> None:
        """Unregister a previously registered user move listener if present."""
        with suppress(ValueError):
            self._user_move_listeners.remove(listener)

    async def _notify_user_move_listeners(self, old_room_id: str | None, new_room_id: str) -> None:
        listeners = list(self._user_move_listeners)
        if not listeners:
            return
        for listener in listeners:
            try:
                res = listener(old_room_id, new_room_id)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "MapService user_move_listener %r failed (%s -> %s): %r",
                    listener,
                    old_room_id,
                    new_room_id,
                    exc,
                )

    def get_recent_user_entry(self, room_id: str, window_seconds: int = 180) -> float | None:
        """Return UTC epoch timestamp of the user's latest room switch into ``room_id`` if within ``window_seconds``."""
        if not room_id or window_seconds <= 0 or self._last_user_enter is None:
            return None
        recorded_room_id, entered_ts = self._last_user_enter
        if recorded_room_id != room_id:
            return None
        age = time.time() - float(entered_ts)
        if -1.0 <= age <= float(window_seconds):
            return float(entered_ts)
        return None

    async def _notify_tv_room_removed(self, world_id: str, room_id: str) -> None:
        if self.tv_service is None:
            return
        hook = getattr(self.tv_service, "on_room_removed", None)
        if not callable(hook):
            return
        try:
            res = hook(world_id, room_id)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "MapService tv_service.on_room_removed failed (world_id=%s, room_id=%s): %r",
                world_id,
                room_id,
                exc,
            )

    async def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.ws_hub is None:
            return
        try:
            await self.ws_hub.broadcast(event_type, payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MapService failed to broadcast event=%s: %r", event_type, exc)

    async def get_active_world_id(self, conn: Any | None = None) -> str:
        return await get_active_world_id(conn if conn is not None else self.db)

    def _has_disk_asset(
        self,
        asset_id: str,
        *,
        world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID,
    ) -> bool:
        """Check safely whether `<asset_id>.<ext>` exists in that world's assets (presets ONLY for tide_town)."""
        return (
            _find_map_asset_file(
                self.settings,
                asset_id,
                include_presets=(world_id == BUILTIN_TIDE_TOWN_WORLD_ID),
            )
            is not None
        )

    @staticmethod
    def _is_uploaded_asset_id(asset_id: str) -> bool:
        """Only auto-generated uploaded assets (`map_*` or `w_<wid>__map_*`) may be garbage-collected."""
        if not isinstance(asset_id, str):
            return False
        if asset_id.startswith("map_"):
            return True
        if asset_id.startswith("w_") and "__" in asset_id[2:]:
            _, inner = asset_id[2:].split("__", 1)
            return inner.startswith("map_")
        return False

    def _resolve_room_bg_url(
        self,
        room_id: str,
        persisted_bg_url: str | None,
        *,
        world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID,
    ) -> str | None:
        """Resolve room background URL isolated per world (presets ONLY for tide_town)."""
        return resolve_room_bg_url(self.settings, room_id, persisted_bg_url, world_id=world_id)

    async def _load_world_summary(self, world_id: str) -> dict[str, Any]:
        row = await self.db.fetchone(
            """
            SELECT id, name, badge_char, subtitle, theme_key, genre_style,
                   visual_style_prompt, home_place_id, default_spawn_room_id,
                   user_bedroom_room_id, is_builtin
            FROM worlds
            WHERE id = ?
            """,
            (world_id,),
        )
        if row is not None:
            return {
                "id": str(row["id"]),
                "name": str(row["name"]),
                "badge_char": str(row["badge_char"] or "潮"),
                "subtitle": str(row["subtitle"] or ""),
                "theme_key": str(row["theme_key"] or "warm_paper"),
                "genre_style": str(row["genre_style"] or "slice_of_life"),
                "visual_style_prompt": str(row["visual_style_prompt"] or ""),
                "home_place_id": row["home_place_id"],
                "default_spawn_room_id": row["default_spawn_room_id"],
                "user_bedroom_room_id": row["user_bedroom_room_id"],
                "is_builtin": bool(row["is_builtin"]),
            }
        return {
            "id": BUILTIN_TIDE_TOWN_META["id"],
            "name": BUILTIN_TIDE_TOWN_META["name"],
            "badge_char": BUILTIN_TIDE_TOWN_META["badge_char"],
            "subtitle": BUILTIN_TIDE_TOWN_META["subtitle"],
            "theme_key": BUILTIN_TIDE_TOWN_META["theme_key"],
            "genre_style": BUILTIN_TIDE_TOWN_META["genre_style"],
            "visual_style_prompt": "",
            "home_place_id": BUILTIN_TIDE_TOWN_META["home_place_id"],
            "default_spawn_room_id": BUILTIN_TIDE_TOWN_META["default_spawn_room_id"],
            "user_bedroom_room_id": BUILTIN_TIDE_TOWN_META["user_bedroom_room_id"],
            "is_builtin": True,
        }

    async def _load_raw_map_config(
        self,
        *,
        world_id: str | None = None,
        conn: Any | None = None,
    ) -> dict[str, Any]:
        """Load raw persisted map_config for a world (syncing with system_config.town_map_config for active world).

        Isolation: every writer (including ``WorldService.switch_world``, which updates
        ``active_world_id`` and ``town_map_config`` in two steps) runs inside
        ``db.write_transaction()``, which holds ``db._write_lock`` and shares ONE aiosqlite
        connection with all readers. A plain ``db.fetchall`` therefore sees uncommitted
        mid-transaction state (e.g. the new ``active_world_id`` paired with the previous
        world's ``town_map_config`` mirror). When ``conn`` is None we take ``db._write_lock``
        around the snapshot so readers are strictly mutually exclusive with any open write
        transaction. Callers already inside a ``write_transaction()`` MUST pass ``conn``
        (re-entering ``_write_lock`` on the same connection would deadlock).
        """
        _target_wid, merged = await self._load_raw_map_config_snapshot(world_id=world_id, conn=conn)
        return merged

    async def _load_raw_map_config_snapshot(
        self,
        *,
        world_id: str | None = None,
        conn: Any | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Resolve ``target_wid`` + the raw map_config snapshot in ONE isolation unit.

        The default world id (``world_id=None``) is resolved from the SAME committed snapshot
        that the config is read from, never in a separate lock-free step: reading
        ``active_world_id`` outside ``db._write_lock`` could observe the uncommitted value of a
        world-switch transaction that later rolls back.
        """
        if conn is None:
            async with self.db._write_lock:
                return await self._read_raw_map_config_snapshot(
                    world_id=world_id, conn=self.db.conn
                )
        return await self._read_raw_map_config_snapshot(world_id=world_id, conn=conn)

    async def _read_raw_map_config_snapshot(
        self,
        *,
        world_id: str | None,
        conn: Any,
    ) -> tuple[str, dict[str, Any]]:
        """Read ``(target_wid, map_config)`` off ``conn`` (caller guarantees isolation)."""
        merged: dict[str, Any] = {**DEFAULT_TOWN_MAP_CONFIG, "bg_cleared": False}

        # Snapshot active_world_id + town_map_config in a single SELECT so the active mirror can
        # never be paired with a different active world id than the one it was written for.
        async with conn.execute(
            "SELECT key, value_json FROM system_config WHERE key IN ('active_world_id', 'town_map_config')"
        ) as cur:
            config_rows = list(await cur.fetchall())
        # Sentinel: a system_config.town_map_config row that exists but is unparseable must NOT be
        # mistaken for "no row", otherwise the stale worlds.map_config_json would silently win.
        _MALFORMED: Any = object()
        config_values: dict[str, Any] = {}
        for row in config_rows:
            try:
                config_values[str(row["key"])] = json.loads(row["value_json"])
            except (TypeError, ValueError):
                logger.warning("Malformed system_config row key=%r while loading map_config", row["key"])
                config_values[str(row["key"])] = _MALFORMED
        snapshot_active = config_values.get("active_world_id")
        active_wid = snapshot_active.strip() if isinstance(snapshot_active, str) else ""
        if not active_wid:
            active_wid = BUILTIN_TIDE_TOWN_WORLD_ID
        target_wid = world_id or active_wid

        async with conn.execute(
            "SELECT map_config_json FROM worlds WHERE id = ?",
            (target_wid,),
        ) as cur:
            world_row = await cur.fetchone()
        if world_row is not None and world_row["map_config_json"]:
            try:
                parsed = json.loads(world_row["map_config_json"])
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, dict):
                for key in DEFAULT_TOWN_MAP_CONFIG:
                    if key in parsed:
                        merged[key] = parsed[key]
                if "bg_cleared" in parsed:
                    merged["bg_cleared"] = bool(parsed["bg_cleared"])

        if target_wid == active_wid:
            raw = config_values.get("town_map_config", _MALFORMED)
            if isinstance(raw, dict):
                for key in DEFAULT_TOWN_MAP_CONFIG:
                    if key in raw:
                        merged[key] = raw[key]
                if "bg_cleared" in raw:
                    merged["bg_cleared"] = bool(raw["bg_cleared"])
            elif raw is not _MALFORMED:
                # Mirror row absent: worlds.map_config_json is the only source (already merged above).
                logger.debug(
                    "system_config.town_map_config missing for active world=%s; using worlds.map_config_json",
                    target_wid,
                )
        return target_wid, merged

    async def _save_raw_map_config(
        self,
        raw_config: dict[str, Any],
        *,
        world_id: str | None = None,
        conn: Any | None = None,
    ) -> None:
        """Persist raw map_config to worlds.map_config_json and (if active) system_config.town_map_config.

        ``conn`` given: write inside the caller's ``write_transaction()``. Otherwise open one here.
        """
        now = utc_now_iso()
        payload = json.dumps(raw_config, ensure_ascii=False)
        if conn is None:
            async with self.db.write_transaction() as tx_conn:
                await self._write_raw_map_config(
                    tx_conn, payload=payload, now=now, world_id=world_id
                )
            return
        await self._write_raw_map_config(conn, payload=payload, now=now, world_id=world_id)

    async def _write_raw_map_config(
        self,
        conn: Any,
        *,
        payload: str,
        now: str,
        world_id: str | None,
    ) -> None:
        # Resolve the active world inside the same transaction so a concurrent world switch
        # cannot make world A's config land in world B's active mirror (or vice versa).
        active_wid = await get_active_world_id(conn)
        target_wid = world_id or active_wid
        await conn.execute(
            "UPDATE worlds SET map_config_json = ?, updated_at = ? WHERE id = ?",
            (payload, now, target_wid),
        )
        if target_wid == active_wid:
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('town_map_config', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (payload, now),
            )

    async def get_map_config(self, *, world_id: str | None = None) -> dict[str, Any]:
        """Load effective map_config with explicit three-state fields isolated per world."""
        # Resolve the default world id inside the same isolation unit as the config snapshot.
        target_wid, raw = await self._load_raw_map_config_snapshot(world_id=world_id)
        is_tide_town = target_wid == BUILTIN_TIDE_TOWN_WORLD_ID
        effective: dict[str, Any] = {key: raw.get(key) for key in DEFAULT_TOWN_MAP_CONFIG}
        effective["day_prompt"] = str(effective.get("day_prompt") or "")
        effective["night_prompt"] = str(effective.get("night_prompt") or "")
        bg_cleared = bool(raw.get("bg_cleared", False))

        if is_tide_town:
            has_day_preset = self._has_disk_asset(PRESET_TOWN_BG_DAY_ID, world_id=target_wid)
            has_night_preset = self._has_disk_asset(PRESET_TOWN_BG_NIGHT_ID, world_id=target_wid)
        else:
            has_day_preset = False
            has_night_preset = False
        has_preset_bg = has_day_preset or has_night_preset

        # Validate stored references before masking them for the SVG view.
        effective["has_custom_bg"] = False
        for prefix in ("bg", "bg_night"):
            asset_id = raw.get(f"{prefix}_asset_id")
            if not isinstance(asset_id, str):
                continue
            if not self._has_disk_asset(asset_id, world_id=target_wid):
                effective[f"{prefix}_asset_id"] = None
                effective[f"{prefix}_image_url"] = None
            elif asset_id not in PRESET_TOWN_BG_IDS:
                effective["has_custom_bg"] = True

        if bg_cleared:
            effective["bg_asset_id"] = None
            effective["bg_image_url"] = None
            effective["bg_night_asset_id"] = None
            effective["bg_night_image_url"] = None
        elif is_tide_town:
            # Auto-discover built-in/preset NAI day & night backgrounds ONLY for tide_town
            if effective["bg_asset_id"] is None and not effective["bg_image_url"]:
                if has_day_preset:
                    effective["bg_asset_id"] = PRESET_TOWN_BG_DAY_ID
                    effective["bg_image_url"] = f"/api/map/assets/{PRESET_TOWN_BG_DAY_ID}"
                    if (
                        effective["bg_night_asset_id"] is None
                        and not effective["bg_night_image_url"]
                        and has_night_preset
                    ):
                        effective["bg_night_asset_id"] = PRESET_TOWN_BG_NIGHT_ID
                        effective["bg_night_image_url"] = f"/api/map/assets/{PRESET_TOWN_BG_NIGHT_ID}"
                elif (
                    effective["bg_night_asset_id"] is None
                    and not effective["bg_night_image_url"]
                    and has_night_preset
                ):
                    effective["bg_night_asset_id"] = PRESET_TOWN_BG_NIGHT_ID
                    effective["bg_night_image_url"] = f"/api/map/assets/{PRESET_TOWN_BG_NIGHT_ID}"

        effective["bg_cleared"] = bg_cleared
        effective["has_preset_bg"] = has_preset_bg
        effective["bg_mode"] = _resolve_bg_mode(effective, bg_cleared=bg_cleared)
        return effective

    async def update_map_config(
        self,
        *,
        time_of_day_override: Any = _UNSET,
        day_prompt: Any = _UNSET,
        night_prompt: Any = _UNSET,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """Update configurable map display options (time_of_day_override, day_prompt, night_prompt) and sync world."""
        if time_of_day_override is not _UNSET:
            if time_of_day_override is not None and time_of_day_override not in ALLOWED_TIME_OVERRIDES:
                raise AppError(
                    "ERR_INVALID_MAP_CONFIG",
                    f"不支持的天色覆盖值：{time_of_day_override}",
                    status_code=400,
                    detail={"allowed": sorted(ALLOWED_TIME_OVERRIDES)},
                )

        validated_day_prompt: Any = _UNSET
        if day_prompt is not _UNSET:
            validated_day_prompt = _validate_prompt_text(day_prompt, "day_prompt", "ERR_INVALID_MAP_CONFIG")
        validated_night_prompt: Any = _UNSET
        if night_prompt is not _UNSET:
            validated_night_prompt = _validate_prompt_text(
                night_prompt, "night_prompt", "ERR_INVALID_MAP_CONFIG"
            )

        # Read-modify-write of map_config must be serialized with asset uploads/deletes, otherwise
        # a concurrent upload's newly bound asset_id (or a detached-asset cleanup) gets clobbered.
        # Lock order (repo-wide, strictly acyclic): _asset_mutation_lock -> db._write_lock.
        async with self._asset_mutation_lock:
            async with self.db.write_transaction() as conn:
                target_wid, raw_config = await self._load_raw_map_config_snapshot(
                    world_id=world_id, conn=conn
                )
                if time_of_day_override is not _UNSET:
                    raw_config["time_of_day_override"] = time_of_day_override
                if validated_day_prompt is not _UNSET:
                    raw_config["day_prompt"] = validated_day_prompt
                if validated_night_prompt is not _UNSET:
                    raw_config["night_prompt"] = validated_night_prompt
                await self._save_raw_map_config(raw_config, world_id=target_wid, conn=conn)

        effective = await self.get_map_config(world_id=target_wid)
        await self._broadcast(
            "map.updated",
            {"action": "config_updated", "world_id": target_wid, "map_config": effective},
        )
        return effective

    async def _load_daily_outfit_fallback(self) -> tuple[dict[str, Any], str]:
        tz_name = str(
            await self.db.get_config("system_timezone", self.settings.system_timezone)
            or "Asia/Shanghai"
        )
        try:
            tz = ZoneInfo(tz_name)
        except ZoneInfoNotFoundError:
            tz = ZoneInfo("Asia/Shanghai")
        local_date = datetime.now(timezone.utc).astimezone(tz).strftime("%Y-%m-%d")
        raw_map = await self.db.get_config("daily_outfit_by_char_date", {})
        return (raw_map if isinstance(raw_map, dict) else {}), local_date

    async def get_town_map(self, *, world_id: str | None = None) -> dict[str, Any]:
        """L1 overview for active (or specified) world: user position, world summary, map config, places & characters."""
        target_wid = world_id or await self.get_active_world_id()
        user_room_id = await self.db.get_config("user_room_id", DEFAULT_SYSTEM_CONFIG["user_room_id"])
        map_config = await self.get_map_config(world_id=target_wid)
        world_summary = await self._load_world_summary(target_wid)

        place_rows = await self.db.fetchall(
            """
            SELECT id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled, floors_json
            FROM town_places
            WHERE enabled = 1 AND world_id = ?
            ORDER BY sort_order ASC, id ASC
            """,
            (target_wid,),
        )
        room_rows = await self.db.fetchall(
            """
            SELECT r.id, r.place_id, r.floor_id, r.name, r.description,
                   r.room_role, r.auto_schedule_excluded, r.room_x, r.room_y,
                   r.bg_image_url, r.bg_prompt, r.icon, r.sort_order, r.enabled
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.enabled = 1 AND tp.enabled = 1 AND tp.world_id = ?
            ORDER BY r.sort_order ASC, r.id ASC
            """,
            (target_wid,),
        )
        char_rows = await self.db.fetchall(
            """
            SELECT c.id, c.name, c.avatar_url,
                   cs.room_id, r.name AS room_name, r.place_id,
                   cs.activity_text, cs.sleep_state, cs.current_outfit_json,
                   cs.mood_joy, cs.mood_anger, cs.mood_sorrow, cs.mood_fear,
                   cs.conditions_json
            FROM characters c
            JOIN character_states cs ON cs.character_id = c.id
            JOIN rooms r ON r.id = cs.room_id AND r.enabled = 1
            JOIN town_places tp ON tp.id = r.place_id AND tp.enabled = 1 AND tp.world_id = ?
            WHERE c.enabled = 1
            ORDER BY c.sort_order ASC, c.id ASC
            """,
            (target_wid,),
        )

        places_by_id_floors: dict[str, list[dict[str, Any]]] = {}
        serialized_places: list[dict[str, Any]] = []
        for p_row in place_rows:
            place = _row_to_place(p_row, self.settings)
            places_by_id_floors[place["id"]] = place["floors"]
            serialized_places.append(place)

        rooms_by_place: dict[str, list[dict[str, Any]]] = {}
        for row in room_rows:
            place_id = str(row["place_id"])
            room_id = str(row["id"])
            place_floors = places_by_id_floors.get(place_id)
            rooms_by_place.setdefault(place_id, []).append(
                {
                    "id": room_id,
                    "place_id": place_id,
                    "floor_id": _resolve_room_floor_id(row["floor_id"], place_floors),
                    "name": str(row["name"]),
                    "room_role": str(row["room_role"] or "general"),
                    "auto_schedule_excluded": bool(row["auto_schedule_excluded"]),
                    "icon": row["icon"],
                    "room_x": float(row["room_x"]),
                    "room_y": float(row["room_y"]),
                    "bg_image_url": self._resolve_room_bg_url(room_id, row["bg_image_url"], world_id=target_wid),
                    "bg_prompt": str(row["bg_prompt"] or ""),
                    "sort_order": int(row["sort_order"]),
                }
            )

        parsed_outfits = [_parse_current_outfit_json(row["current_outfit_json"]) for row in char_rows]
        daily_outfit_map: dict[str, Any] | None = None
        local_date: str | None = None
        if any(o is None for o in parsed_outfits):
            daily_outfit_map, local_date = await self._load_daily_outfit_fallback()

        chars_by_place: dict[str, list[dict[str, Any]]] = {}
        for row, current_outfit in zip(char_rows, parsed_outfits):
            place_id = str(row["place_id"])
            char_id = str(row["id"])
            if current_outfit is None:
                current_outfit = _fallback_outfit_from_daily_map(char_id, daily_outfit_map, local_date)
            chars_by_place.setdefault(place_id, []).append(
                {
                    "id": char_id,
                    "name": str(row["name"]),
                    "avatar_url": row["avatar_url"],
                    "room_id": str(row["room_id"]),
                    "room_name": str(row["room_name"]),
                    "activity_text": str(row["activity_text"] or ""),
                    "sleep_state": str(row["sleep_state"] or "awake"),
                    "mood_whisper": format_mood_whisper(row),
                    "current_outfit": current_outfit,
                    "transit": self.transit_service.get_transit(char_id) if self.transit_service else None,
                }
            )

        places: list[dict[str, Any]] = []
        for place in serialized_places:
            pid = place["id"]
            place_rooms = rooms_by_place.get(pid, [])
            place["rooms"] = place_rooms
            place["room_count"] = len(place_rooms)
            place["characters"] = chars_by_place.get(pid, [])
            places.append(place)

        return {
            "user_room_id": user_room_id,
            "map_config": map_config,
            "world": world_summary,
            "places": places,
        }

    async def get_place_detail(
        self,
        place_id: str,
        *,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """L2 place detail: place info (with resolved floors), user_room_id, and enabled rooms with character states."""
        target_wid = world_id or await self.get_active_world_id()
        place_row = await self.db.fetchone(
            """
            SELECT id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled, floors_json
            FROM town_places
            WHERE id = ? AND enabled = 1 AND world_id = ?
            """,
            (place_id, target_wid),
        )
        if place_row is None:
            raise AppError(
                "ERR_PLACE_NOT_FOUND",
                f"地点不存在或未启用：{place_id}",
                status_code=404,
                detail={"place_id": place_id},
            )

        room_rows = await self.db.fetchall(
            """
            SELECT id, place_id, floor_id, name, description,
                   room_role, auto_schedule_excluded, room_x, room_y,
                   bg_image_url, bg_prompt, icon, sort_order, enabled
            FROM rooms
            WHERE place_id = ? AND enabled = 1
            ORDER BY sort_order ASC, id ASC
            """,
            (place_id,),
        )

        char_rows = await self.db.fetchall(
            """
            SELECT c.id, c.name, c.avatar_url,
                   cs.room_id, cs.activity_text, cs.activity_basis,
                   cs.sleep_state, cs.energy, cs.conditions_json,
                   cs.mood_joy, cs.mood_anger, cs.mood_sorrow, cs.mood_fear,
                   cs.current_outfit_json
            FROM characters c
            JOIN character_states cs ON cs.character_id = c.id
            JOIN rooms r ON r.id = cs.room_id AND r.enabled = 1
            WHERE c.enabled = 1 AND r.place_id = ?
            ORDER BY c.sort_order ASC, c.id ASC
            """,
            (place_id,),
        )

        parsed_outfits = [_parse_current_outfit_json(row["current_outfit_json"]) for row in char_rows]
        daily_outfit_map: dict[str, Any] | None = None
        local_date: str | None = None
        if any(o is None for o in parsed_outfits):
            daily_outfit_map, local_date = await self._load_daily_outfit_fallback()

        chars_by_room: dict[str, list[dict[str, Any]]] = {}
        for row, current_outfit in zip(char_rows, parsed_outfits):
            rid = str(row["room_id"])
            char_id = str(row["id"])
            if current_outfit is None:
                current_outfit = _fallback_outfit_from_daily_map(char_id, daily_outfit_map, local_date)
            chars_by_room.setdefault(rid, []).append(
                {
                    "id": char_id,
                    "name": str(row["name"]),
                    "avatar_url": row["avatar_url"],
                    "activity_text": str(row["activity_text"] or ""),
                    "activity_basis": str(row["activity_basis"] or "planned"),
                    "sleep_state": str(row["sleep_state"] or "awake"),
                    "energy": int(row["energy"]) if row["energy"] is not None else 80,
                    "conditions": _parse_json_list(row["conditions_json"]),
                    "mood_whisper": format_mood_whisper(row),
                    "current_outfit": current_outfit,
                    "transit": self.transit_service.get_transit(char_id) if self.transit_service else None,
                }
            )

        place = _row_to_place(place_row, self.settings)
        place_wid = place["world_id"]
        place_floors = place["floors"]

        rooms: list[dict[str, Any]] = []
        for r_row in room_rows:
            room = _row_to_room(r_row, place_floors)
            room["bg_image_url"] = self._resolve_room_bg_url(room["id"], room["bg_image_url"], world_id=place_wid)
            room["characters"] = chars_by_room.get(room["id"], [])
            rooms.append(room)

        user_room_id = await self.db.get_config("user_room_id", DEFAULT_SYSTEM_CONFIG["user_room_id"])
        return {
            "place": place,
            "user_room_id": user_room_id,
            "rooms": rooms,
        }

    async def list_places(
        self,
        *,
        include_disabled: bool = False,
        world_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List places belonging to the active (or specified) world."""
        target_wid = world_id or await self.get_active_world_id()
        enabled_clause = "" if include_disabled else "AND enabled = 1"
        place_rows = await self.db.fetchall(
            f"""
            SELECT id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled, floors_json
            FROM town_places
            WHERE world_id = ? {enabled_clause}
            ORDER BY sort_order ASC, id ASC
            """,
            (target_wid,),
        )
        return [_row_to_place(p_row, self.settings) for p_row in place_rows]

    async def list_places_with_rooms(
        self,
        *,
        include_disabled: bool = False,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """List places with full nested rooms and resolved floors scoped to the active (or specified) world."""
        target_wid = world_id or await self.get_active_world_id()
        enabled_tp_clause = "" if include_disabled else "AND tp.enabled = 1"
        enabled_rm_clause = "" if include_disabled else "AND r.enabled = 1"
        place_rows = await self.db.fetchall(
            f"""
            SELECT tp.id, tp.world_id, tp.name, tp.description, tp.category, tp.map_x, tp.map_y,
                   tp.cover_image_url, tp.cover_prompt, tp.icon, tp.sort_order, tp.enabled, tp.floors_json
            FROM town_places tp
            WHERE tp.world_id = ? {enabled_tp_clause}
            ORDER BY tp.sort_order ASC, tp.id ASC
            """,
            (target_wid,),
        )
        room_rows = await self.db.fetchall(
            f"""
            SELECT r.id, r.place_id, r.floor_id, r.name, r.description,
                   r.room_role, r.auto_schedule_excluded, r.room_x, r.room_y,
                   r.bg_image_url, r.bg_prompt, r.icon, r.sort_order, r.enabled
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE tp.world_id = ? {enabled_tp_clause} {enabled_rm_clause}
            ORDER BY r.sort_order ASC, r.id ASC
            """,
            (target_wid,),
        )

        places: list[dict[str, Any]] = []
        floors_by_place: dict[str, list[dict[str, Any]]] = {}
        for p_row in place_rows:
            place = _row_to_place(p_row, self.settings)
            floors_by_place[place["id"]] = place["floors"]
            places.append(place)

        rooms_by_place: dict[str, list[dict[str, Any]]] = {}
        for r_row in room_rows:
            pid = str(r_row["place_id"])
            room = _row_to_room(r_row, floors_by_place.get(pid))
            room["bg_image_url"] = self._resolve_room_bg_url(room["id"], room["bg_image_url"], world_id=target_wid)
            rooms_by_place.setdefault(pid, []).append(room)

        for place in places:
            place["rooms"] = rooms_by_place.get(place["id"], [])

        user_room_id = await self.db.get_config("user_room_id", DEFAULT_SYSTEM_CONFIG["user_room_id"])
        return {
            "world_id": target_wid,
            "user_room_id": user_room_id,
            "places": places,
        }

    async def create_place(
        self,
        *,
        name: str,
        description: str = "",
        category: str = "residential",
        map_x: float = 50.0,
        map_y: float = 50.0,
        cover_image_url: str | None = None,
        cover_prompt: str = "",
        icon: str | None = None,
        sort_order: int | None = None,
        enabled: bool = True,
        place_id: str | None = None,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new first-level place bound to active (or specified) world."""
        clean_name = _validate_name(name, "地点", "ERR_INVALID_PLACE")
        clean_desc = _validate_description(description, "地点", "ERR_INVALID_PLACE")
        clean_category = _validate_place_category(category)
        clean_x = _validate_coord(map_x, "map_x", "ERR_INVALID_PLACE")
        clean_y = _validate_coord(map_y, "map_y", "ERR_INVALID_PLACE")
        clean_cover = _validate_optional_str(cover_image_url, "cover_image_url", "ERR_INVALID_PLACE")
        clean_cover_prompt = _validate_prompt_text(cover_prompt, "cover_prompt", "ERR_INVALID_PLACE")
        clean_icon = _validate_optional_str(icon, "icon", "ERR_INVALID_PLACE", max_len=64)
        clean_enabled = _validate_bool(enabled, "enabled", "ERR_INVALID_PLACE")

        target_wid = _validate_world_id_safe(world_id) if world_id is not None else await self.get_active_world_id()

        if place_id is not None:
            pid = _validate_id(place_id, "地点", "ERR_INVALID_PLACE")
        else:
            pid = f"place_{secrets.token_urlsafe(6)}"

        now = utc_now_iso()
        async with self.db.write_transaction() as conn:
            async with conn.execute("SELECT id FROM worlds WHERE id = ?", (target_wid,)) as cur:
                if await cur.fetchone() is None:
                    raise AppError(
                        "ERR_WORLD_NOT_FOUND",
                        f"所属世界不存在：{target_wid}",
                        status_code=404,
                        detail={"world_id": target_wid},
                    )

            async with conn.execute("SELECT id FROM town_places WHERE id = ?", (pid,)) as cur:
                if await cur.fetchone() is not None:
                    raise AppError(
                        "ERR_PLACE_EXISTS",
                        f"地点 ID 已存在：{pid}",
                        status_code=409,
                        detail={"place_id": pid},
                    )

            if sort_order is None:
                async with conn.execute(
                    "SELECT COALESCE(MAX(sort_order), 0) + 1 AS nxt FROM town_places WHERE world_id = ?",
                    (target_wid,),
                ) as cur:
                    row = await cur.fetchone()
                    clean_sort = int(row["nxt"]) if row is not None else 1
            else:
                clean_sort = _validate_int(sort_order, "sort_order", "ERR_INVALID_PLACE")

            default_floors_json = json.dumps(
                _default_raw_floors_for_place(pid, world_id=target_wid),
                ensure_ascii=False,
            )
            await conn.execute(
                """
                INSERT INTO town_places
                  (id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled, created_at, floors_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    target_wid,
                    clean_name,
                    clean_desc,
                    clean_category,
                    clean_x,
                    clean_y,
                    clean_cover,
                    clean_cover_prompt,
                    clean_icon,
                    clean_sort,
                    1 if clean_enabled else 0,
                    now,
                    default_floors_json,
                ),
            )

        created_row = await self.db.fetchone(
            """
            SELECT id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled, floors_json
            FROM town_places WHERE id = ?
            """,
            (pid,),
        )
        assert created_row is not None
        place = _row_to_place(created_row, self.settings)
        await self._broadcast(
            "map.updated",
            {"action": "place_created", "world_id": target_wid, "place_id": pid, "place": place},
        )
        return place

    async def update_place(
        self,
        place_id: str,
        updates: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Update mutable fields of an existing town place."""
        merged = {**(updates or {}), **kwargs}
        if not merged:
            raise AppError("ERR_INVALID_PLACE", "至少需要提供一个可更新字段", status_code=400)

        unknown = sorted(set(merged.keys()) - _PLACE_UPDATE_KEYS)
        if unknown:
            raise AppError(
                "ERR_INVALID_PLACE",
                f"包含不支持的地点字段：{', '.join(unknown)}",
                status_code=400,
                detail={"unknown_fields": unknown},
            )

        existing = await self.db.fetchone(
            """
            SELECT id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled
            FROM town_places WHERE id = ?
            """,
            (place_id,),
        )
        if existing is None:
            raise AppError(
                "ERR_PLACE_NOT_FOUND",
                f"地点不存在：{place_id}",
                status_code=404,
                detail={"place_id": place_id},
            )

        validated: dict[str, Any] = {}
        if "name" in merged:
            validated["name"] = _validate_name(merged["name"], "地点", "ERR_INVALID_PLACE")
        if "description" in merged:
            validated["description"] = _validate_description(merged["description"], "地点", "ERR_INVALID_PLACE")
        if "category" in merged:
            validated["category"] = _validate_place_category(merged["category"])
        if "map_x" in merged:
            validated["map_x"] = _validate_coord(merged["map_x"], "map_x", "ERR_INVALID_PLACE")
        if "map_y" in merged:
            validated["map_y"] = _validate_coord(merged["map_y"], "map_y", "ERR_INVALID_PLACE")
        if "cover_image_url" in merged:
            validated["cover_image_url"] = _validate_optional_str(
                merged["cover_image_url"], "cover_image_url", "ERR_INVALID_PLACE"
            )
        if "cover_prompt" in merged:
            validated["cover_prompt"] = _validate_prompt_text(
                merged["cover_prompt"], "cover_prompt", "ERR_INVALID_PLACE"
            )
        if "icon" in merged:
            validated["icon"] = _validate_optional_str(
                merged["icon"], "icon", "ERR_INVALID_PLACE", max_len=64
            )
        if "sort_order" in merged:
            validated["sort_order"] = _validate_int(merged["sort_order"], "sort_order", "ERR_INVALID_PLACE")
        if "enabled" in merged:
            validated["enabled"] = 1 if _validate_bool(merged["enabled"], "enabled", "ERR_INVALID_PLACE") else 0

        set_clause = ", ".join(f"{col} = ?" for col in validated)
        params = [*validated.values(), place_id]
        await self.db.execute_write(
            f"UPDATE town_places SET {set_clause} WHERE id = ?",
            params,
        )

        updated_row = await self.db.fetchone(
            """
            SELECT id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled, floors_json
            FROM town_places WHERE id = ?
            """,
            (place_id,),
        )
        assert updated_row is not None
        place = _row_to_place(updated_row, self.settings)
        if validated.get("enabled") == 0 and self.tv_service is not None:
            place_rooms = await self.db.fetchall("SELECT id FROM rooms WHERE place_id = ?", (place_id,))
            for pr in place_rooms:
                await self._notify_tv_room_removed(place["world_id"], str(pr["id"]))
        await self._broadcast(
            "map.updated",
            {"action": "place_updated", "world_id": place["world_id"], "place_id": place_id, "place": place},
        )
        return place

    async def update_place_floors(
        self,
        place_id: str,
        floors: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Update a place's floor definitions, preserving floorplan_prompt and auto-migrating rooms off deleted floors."""
        if not isinstance(floors, list) or not floors:
            raise AppError(
                "ERR_INVALID_FLOORS",
                "每个地点至少保留 1 个楼层",
                status_code=400,
            )
        if len(floors) > _MAX_PLACE_FLOORS:
            raise AppError(
                "ERR_INVALID_FLOORS",
                f"单个地点最多支持 {_MAX_PLACE_FLOORS} 个楼层",
                status_code=400,
                detail={"max_floors": _MAX_PLACE_FLOORS},
            )

        deleted_floor_ids: set[str] = set()
        migrated_room_count = 0
        persisted_json = "[]"
        place_wid = BUILTIN_TIDE_TOWN_WORLD_ID

        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT id, world_id, floors_json FROM town_places WHERE id = ?",
                (place_id,),
            ) as cur:
                place_row = await cur.fetchone()
            if place_row is None:
                raise AppError(
                    "ERR_PLACE_NOT_FOUND",
                    f"地点不存在：{place_id}",
                    status_code=404,
                    detail={"place_id": place_id},
                )
            place_wid = str(place_row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
            existing_floors = _parse_raw_floors_json(place_id, place_row["floors_json"], world_id=place_wid)
            existing_by_id: dict[str, dict[str, Any]] = {str(f["id"]): f for f in existing_floors}

            # First pass: validate structure & collect explicit IDs to avoid collisions when auto-generating
            explicit_ids: set[str] = set()
            staged: list[tuple[int, int, str | None, str, Any]] = []
            for idx, item in enumerate(floors):
                if not isinstance(item, dict):
                    raise AppError("ERR_INVALID_FLOORS", "楼层项必须为对象", status_code=400)
                clean_name = _validate_name(item.get("name"), "楼层", "ERR_INVALID_FLOORS")

                raw_sort = item.get("sort_order")
                if raw_sort is None:
                    clean_sort = idx + 1
                else:
                    clean_sort = _validate_int(raw_sort, "sort_order", "ERR_INVALID_FLOORS")

                raw_id = item.get("id")
                clean_fid: str | None = None
                if raw_id is not None:
                    if not isinstance(raw_id, str):
                        raise AppError("ERR_INVALID_FLOOR", "楼层 ID 必须为字符串", status_code=400)
                    stripped_id = raw_id.strip()
                    if stripped_id:
                        clean_fid = _validate_floor_id(stripped_id, normalize=True)
                        if clean_fid in explicit_ids:
                            raise AppError(
                                "ERR_INVALID_FLOORS",
                                f"楼层 ID 不能重复：{clean_fid}",
                                status_code=400,
                                detail={"floor_id": clean_fid},
                            )
                        explicit_ids.add(clean_fid)

                raw_prompt: Any = _UNSET
                if "floorplan_prompt" in item and item["floorplan_prompt"] is not None:
                    raw_prompt = _validate_prompt_text(
                        item["floorplan_prompt"], "floorplan_prompt", "ERR_INVALID_FLOORS"
                    )

                staged.append((clean_sort, idx, clean_fid, clean_name, raw_prompt))

            # Second pass: assign unique auto-generated IDs for missing IDs & preserve bg_cleared/custom_etag/prompt
            used_ids = set(explicit_ids)
            ordered_entries: list[tuple[int, int, dict[str, Any]]] = []
            for clean_sort, idx, clean_fid, clean_name, raw_prompt in staged:
                if clean_fid is None:
                    clean_fid = _generate_next_floor_id(used_ids)
                    used_ids.add(clean_fid)
                prev = existing_by_id.get(clean_fid)
                entry: dict[str, Any] = {
                    "id": clean_fid,
                    "name": clean_name,
                    "sort_order": clean_sort,
                    "bg_cleared": bool(prev.get("bg_cleared", False)) if prev is not None else False,
                }
                if prev is not None and isinstance(prev.get("custom_etag"), str) and prev["custom_etag"]:
                    entry["custom_etag"] = prev["custom_etag"]
                if raw_prompt is not _UNSET:
                    if raw_prompt:
                        entry["floorplan_prompt"] = raw_prompt
                elif prev is not None and isinstance(prev.get("floorplan_prompt"), str) and prev["floorplan_prompt"]:
                    entry["floorplan_prompt"] = prev["floorplan_prompt"]
                ordered_entries.append((clean_sort, idx, entry))

            ordered_entries.sort(key=lambda pair: (pair[0], pair[1]))
            persisted_floors = [entry for _, _, entry in ordered_entries]
            new_floor_ids = {str(f["id"]) for f in persisted_floors}
            first_floor_id = str(persisted_floors[0]["id"])
            deleted_floor_ids = set(existing_by_id.keys()) - new_floor_ids

            # Migrate any room whose floor was removed (or invalid) onto the first remaining floor
            placeholders = ",".join("?" for _ in new_floor_ids)
            cur = await conn.execute(
                f"""
                UPDATE rooms
                SET floor_id = ?
                WHERE place_id = ? AND (floor_id IS NULL OR floor_id NOT IN ({placeholders}))
                """,
                (first_floor_id, place_id, *sorted(new_floor_ids)),
            )
            migrated_room_count = max(0, int(cur.rowcount or 0))
            if migrated_room_count > 0:
                logger.info(
                    "Migrated %d room(s) in place_id=%s from deleted floors %s to floor_id=%s",
                    migrated_room_count,
                    place_id,
                    sorted(deleted_floor_ids),
                    first_floor_id,
                )

            persisted_json = json.dumps(persisted_floors, ensure_ascii=False)
            await conn.execute(
                "UPDATE town_places SET floors_json = ? WHERE id = ?",
                (persisted_json, place_id),
            )

        for removed_fid in deleted_floor_ids:
            self._remove_floorplan_custom_files(place_id, removed_fid, world_id=place_wid)

        resolved_floors = _resolve_place_floors(self.settings, place_id, persisted_json, world_id=place_wid)
        await self._broadcast(
            "map.updated",
            {
                "action": "floors_updated",
                "world_id": place_wid,
                "place_id": place_id,
                "floors": resolved_floors,
                "migrated_room_count": migrated_room_count,
            },
        )
        return resolved_floors

    async def delete_place(self, place_id: str) -> dict[str, Any]:
        """Delete a town place (cascading to rooms), clean custom floorplans/cover, and keep user_room_id consistent."""
        now = utc_now_iso()
        floor_ids_to_clean: list[str] = []
        place_wid = BUILTIN_TIDE_TOWN_WORLD_ID
        old_cover_asset: str | None = None
        old_room_assets: list[str] = []
        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT id, world_id, floors_json, cover_image_url FROM town_places WHERE id = ?",
                (place_id,),
            ) as cur:
                existing = await cur.fetchone()
                if existing is None:
                    raise AppError(
                        "ERR_PLACE_NOT_FOUND",
                        f"地点不存在：{place_id}",
                        status_code=404,
                        detail={"place_id": place_id},
                    )
                place_wid = str(existing["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
                old_cover_asset = _extract_asset_id_from_url(existing["cover_image_url"])
                floor_ids_to_clean = [
                    str(f["id"])
                    for f in _parse_raw_floors_json(place_id, existing["floors_json"], world_id=place_wid)
                ]

            async with conn.execute("SELECT id, bg_image_url FROM rooms WHERE place_id = ?", (place_id,)) as cur:
                r_rows = await cur.fetchall()
                deleted_room_ids = {str(r["id"]) for r in r_rows}
                for r in r_rows:
                    aid = _extract_asset_id_from_url(r["bg_image_url"])
                    if aid:
                        old_room_assets.append(aid)

            await conn.execute("DELETE FROM town_places WHERE id = ?", (place_id,))

            await self._repair_user_room_if_deleted(conn, deleted_room_ids, now)

        for fid in floor_ids_to_clean:
            self._remove_floorplan_custom_files(place_id, fid, world_id=place_wid)
        if old_cover_asset:
            await self._cleanup_unreferenced_asset(old_cover_asset)
        for aid in old_room_assets:
            await self._cleanup_unreferenced_asset(aid)
        for deleted_rid in deleted_room_ids:
            await self._notify_tv_room_removed(place_wid, deleted_rid)

        await self._broadcast(
            "map.updated",
            {"action": "place_deleted", "world_id": place_wid, "place_id": place_id},
        )
        return {"deleted": True, "id": place_id}

    async def list_rooms(
        self,
        *,
        place_id: str | None = None,
        include_disabled: bool = False,
        world_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List rooms scoped to active (or specified) world, optionally filtered by place_id and enabled flag."""
        target_wid = world_id or await self.get_active_world_id()
        clauses: list[str] = ["tp.world_id = ?"]
        params: list[Any] = [target_wid]
        if place_id is not None:
            clauses.append("r.place_id = ?")
            params.append(place_id)
        if not include_disabled:
            clauses.append("r.enabled = 1")
            clauses.append("tp.enabled = 1")

        where_sql = f"WHERE {' AND '.join(clauses)}"
        rows = await self.db.fetchall(
            f"""
            SELECT r.id, r.place_id, r.floor_id, r.name, r.description,
                   r.room_role, r.auto_schedule_excluded, r.room_x, r.room_y,
                   r.bg_image_url, r.bg_prompt, r.icon, r.sort_order, r.enabled
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            {where_sql}
            ORDER BY r.sort_order ASC, r.id ASC
            """,
            params,
        )
        place_ids = sorted({str(r["place_id"]) for r in rows})
        floors_by_place: dict[str, list[dict[str, Any]]] = {}
        if place_ids:
            placeholders = ",".join("?" for _ in place_ids)
            p_rows = await self.db.fetchall(
                f"SELECT id, world_id, floors_json FROM town_places WHERE id IN ({placeholders})",
                place_ids,
            )
            for p_row in p_rows:
                pid = str(p_row["id"])
                p_wid = str(p_row["world_id"] or target_wid)
                floors_by_place[pid] = _resolve_place_floors(
                    self.settings, pid, p_row["floors_json"], world_id=p_wid
                )

        result_rooms: list[dict[str, Any]] = []
        for r in rows:
            pid = str(r["place_id"])
            room = _row_to_room(r, floors_by_place.get(pid))
            room["bg_image_url"] = self._resolve_room_bg_url(room["id"], room["bg_image_url"], world_id=target_wid)
            result_rooms.append(room)
        return result_rooms

    async def create_room(
        self,
        *,
        place_id: str,
        name: str,
        description: str = "",
        room_x: float = 50.0,
        room_y: float = 50.0,
        bg_image_url: str | None = None,
        bg_prompt: str = "",
        room_role: str = "general",
        auto_schedule_excluded: bool = False,
        icon: str | None = None,
        sort_order: int | None = None,
        enabled: bool = True,
        room_id: str | None = None,
        floor_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new second-level room under an existing town place."""
        clean_name = _validate_name(name, "房间", "ERR_INVALID_ROOM")
        clean_desc = _validate_description(description, "房间", "ERR_INVALID_ROOM")
        clean_x = _validate_coord(room_x, "room_x", "ERR_INVALID_ROOM")
        clean_y = _validate_coord(room_y, "room_y", "ERR_INVALID_ROOM")
        clean_bg = _validate_optional_str(bg_image_url, "bg_image_url", "ERR_INVALID_ROOM")
        clean_bg_prompt = _validate_prompt_text(bg_prompt, "bg_prompt", "ERR_INVALID_ROOM")
        clean_role = _validate_room_role(room_role)
        clean_excluded = _validate_bool(auto_schedule_excluded, "auto_schedule_excluded", "ERR_INVALID_ROOM")
        clean_icon = _validate_optional_str(icon, "icon", "ERR_INVALID_ROOM", max_len=64)
        clean_enabled = _validate_bool(enabled, "enabled", "ERR_INVALID_ROOM")

        if room_id is not None:
            rid = _validate_id(room_id, "房间", "ERR_INVALID_ROOM")
        else:
            rid = f"room_{secrets.token_urlsafe(6)}"

        now = utc_now_iso()
        place_floors: list[dict[str, Any]] = []
        place_wid = BUILTIN_TIDE_TOWN_WORLD_ID
        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT id, world_id, floors_json FROM town_places WHERE id = ?",
                (place_id,),
            ) as cur:
                place_row = await cur.fetchone()
                if place_row is None:
                    raise AppError(
                        "ERR_PLACE_NOT_FOUND",
                        f"所属地点不存在：{place_id}",
                        status_code=404,
                        detail={"place_id": place_id},
                    )
            place_wid = str(place_row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
            place_floors = _resolve_place_floors(
                self.settings, place_id, place_row["floors_json"], world_id=place_wid
            )
            valid_floor_ids = [str(f["id"]) for f in place_floors]

            if floor_id is None or (isinstance(floor_id, str) and not floor_id.strip()):
                clean_floor_id = valid_floor_ids[0]
            else:
                clean_floor_id = _validate_floor_id(floor_id, normalize=True)
                if clean_floor_id not in valid_floor_ids:
                    raise AppError(
                        "ERR_INVALID_FLOOR",
                        f"目标楼层不存在于该地点：{floor_id}",
                        status_code=400,
                        detail={
                            "place_id": place_id,
                            "floor_id": floor_id,
                            "valid_floor_ids": valid_floor_ids,
                        },
                    )

            async with conn.execute("SELECT id FROM rooms WHERE id = ?", (rid,)) as cur:
                if await cur.fetchone() is not None:
                    raise AppError(
                        "ERR_ROOM_EXISTS",
                        f"房间 ID 已存在：{rid}",
                        status_code=409,
                        detail={"room_id": rid},
                    )

            if sort_order is None:
                async with conn.execute(
                    "SELECT COALESCE(MAX(sort_order), 0) + 1 AS nxt FROM rooms WHERE place_id = ?",
                    (place_id,),
                ) as cur:
                    row = await cur.fetchone()
                    clean_sort = int(row["nxt"]) if row is not None else 1
            else:
                clean_sort = _validate_int(sort_order, "sort_order", "ERR_INVALID_ROOM")

            await conn.execute(
                """
                INSERT INTO rooms
                  (id, place_id, name, description, room_x, room_y, bg_image_url, icon,
                   sort_order, enabled, created_at, floor_id, room_role, auto_schedule_excluded, bg_prompt)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    place_id,
                    clean_name,
                    clean_desc,
                    clean_x,
                    clean_y,
                    clean_bg,
                    clean_icon,
                    clean_sort,
                    1 if clean_enabled else 0,
                    now,
                    clean_floor_id,
                    clean_role,
                    1 if clean_excluded else 0,
                    clean_bg_prompt,
                ),
            )

        created_row = await self.db.fetchone(
            """
            SELECT id, place_id, floor_id, name, description, room_role, auto_schedule_excluded,
                   room_x, room_y, bg_image_url, bg_prompt, icon, sort_order, enabled
            FROM rooms WHERE id = ?
            """,
            (rid,),
        )
        assert created_row is not None
        room = _row_to_room(created_row, place_floors)
        room["bg_image_url"] = self._resolve_room_bg_url(room["id"], room["bg_image_url"], world_id=place_wid)
        await self._broadcast(
            "map.updated",
            {"action": "room_created", "world_id": place_wid, "room_id": rid, "place_id": place_id, "room": room},
        )
        return room

    async def update_room(
        self,
        room_id: str,
        updates: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Update mutable fields of an existing room."""
        merged = {**(updates or {}), **kwargs}
        if not merged:
            raise AppError("ERR_INVALID_ROOM", "至少需要提供一个可更新字段", status_code=400)

        unknown = sorted(set(merged.keys()) - _ROOM_UPDATE_KEYS)
        if unknown:
            raise AppError(
                "ERR_INVALID_ROOM",
                f"包含不支持的房间字段：{', '.join(unknown)}",
                status_code=400,
                detail={"unknown_fields": unknown},
            )

        existing = await self.db.fetchone(
            """
            SELECT id, place_id, floor_id, name, description, room_role, auto_schedule_excluded,
                   room_x, room_y, bg_image_url, bg_prompt, icon, sort_order, enabled
            FROM rooms WHERE id = ?
            """,
            (room_id,),
        )
        if existing is None:
            raise AppError(
                "ERR_ROOM_NOT_FOUND",
                f"房间不存在：{room_id}",
                status_code=404,
                detail={"room_id": room_id},
            )

        validated: dict[str, Any] = {}
        target_place_id = str(existing["place_id"])
        target_place_row: Any = None
        if "place_id" in merged:
            pid = merged["place_id"]
            if not isinstance(pid, str) or not pid.strip():
                raise AppError("ERR_INVALID_ROOM", "place_id 必须为非空字符串", status_code=400)
            target_place_row = await self.db.fetchone(
                "SELECT id, world_id, floors_json FROM town_places WHERE id = ?",
                (pid,),
            )
            if target_place_row is None:
                raise AppError(
                    "ERR_PLACE_NOT_FOUND",
                    f"目标所属地点不存在：{pid}",
                    status_code=404,
                    detail={"place_id": pid},
                )
            validated["place_id"] = pid
            target_place_id = pid

        if target_place_row is None:
            target_place_row = await self.db.fetchone(
                "SELECT id, world_id, floors_json FROM town_places WHERE id = ?",
                (target_place_id,),
            )
        target_wid = (
            str(target_place_row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
            if target_place_row is not None
            else BUILTIN_TIDE_TOWN_WORLD_ID
        )
        target_floors = _resolve_place_floors(
            self.settings,
            target_place_id,
            target_place_row["floors_json"] if target_place_row is not None else "[]",
            world_id=target_wid,
        )
        valid_floor_ids = [str(f["id"]) for f in target_floors]

        if "floor_id" in merged:
            raw_fid = merged["floor_id"]
            if raw_fid is None:
                raise AppError("ERR_INVALID_FLOOR", "floor_id 必须为非空字符串", status_code=400)
            clean_fid = _validate_floor_id(raw_fid, normalize=True)
            if clean_fid not in valid_floor_ids:
                raise AppError(
                    "ERR_INVALID_FLOOR",
                    f"目标楼层不存在于该地点：{raw_fid}",
                    status_code=400,
                    detail={
                        "place_id": target_place_id,
                        "floor_id": raw_fid,
                        "valid_floor_ids": valid_floor_ids,
                    },
                )
            validated["floor_id"] = clean_fid
        elif "place_id" in validated:
            # Keep room assigned to a valid floor when moved to another place
            current_fid = str(existing["floor_id"] or "").strip().lower()
            if current_fid not in valid_floor_ids:
                validated["floor_id"] = valid_floor_ids[0]

        if "name" in merged:
            validated["name"] = _validate_name(merged["name"], "房间", "ERR_INVALID_ROOM")
        if "description" in merged:
            validated["description"] = _validate_description(merged["description"], "房间", "ERR_INVALID_ROOM")
        if "room_role" in merged:
            validated["room_role"] = _validate_room_role(merged["room_role"])
        if "auto_schedule_excluded" in merged:
            validated["auto_schedule_excluded"] = (
                1 if _validate_bool(merged["auto_schedule_excluded"], "auto_schedule_excluded", "ERR_INVALID_ROOM") else 0
            )
        if "room_x" in merged:
            validated["room_x"] = _validate_coord(merged["room_x"], "room_x", "ERR_INVALID_ROOM")
        if "room_y" in merged:
            validated["room_y"] = _validate_coord(merged["room_y"], "room_y", "ERR_INVALID_ROOM")
        if "bg_image_url" in merged:
            validated["bg_image_url"] = _validate_optional_str(
                merged["bg_image_url"], "bg_image_url", "ERR_INVALID_ROOM"
            )
        if "bg_prompt" in merged:
            validated["bg_prompt"] = _validate_prompt_text(
                merged["bg_prompt"], "bg_prompt", "ERR_INVALID_ROOM"
            )
        if "icon" in merged:
            validated["icon"] = _validate_optional_str(
                merged["icon"], "icon", "ERR_INVALID_ROOM", max_len=64
            )
        if "sort_order" in merged:
            validated["sort_order"] = _validate_int(merged["sort_order"], "sort_order", "ERR_INVALID_ROOM")
        if "enabled" in merged:
            validated["enabled"] = 1 if _validate_bool(merged["enabled"], "enabled", "ERR_INVALID_ROOM") else 0

        set_clause = ", ".join(f"{col} = ?" for col in validated)
        params = [*validated.values(), room_id]
        await self.db.execute_write(
            f"UPDATE rooms SET {set_clause} WHERE id = ?",
            params,
        )

        updated_row = await self.db.fetchone(
            """
            SELECT id, place_id, floor_id, name, description, room_role, auto_schedule_excluded,
                   room_x, room_y, bg_image_url, bg_prompt, icon, sort_order, enabled
            FROM rooms WHERE id = ?
            """,
            (room_id,),
        )
        assert updated_row is not None
        room = _row_to_room(updated_row, target_floors)
        room["bg_image_url"] = self._resolve_room_bg_url(room["id"], room["bg_image_url"], world_id=target_wid)
        if validated.get("enabled") == 0:
            await self._notify_tv_room_removed(target_wid, room_id)
        await self._broadcast(
            "map.updated",
            {"action": "room_updated", "world_id": target_wid, "room_id": room_id, "place_id": room["place_id"], "room": room},
        )
        return room

    async def delete_room(self, room_id: str) -> dict[str, Any]:
        """Delete a room and repair user_room_id if it pointed to the removed room."""
        now = utc_now_iso()
        old_bg_asset: str | None = None
        place_wid = BUILTIN_TIDE_TOWN_WORLD_ID
        async with self.db.write_transaction() as conn:
            async with conn.execute(
                """
                SELECT r.id, r.place_id, r.bg_image_url, tp.world_id
                FROM rooms r
                JOIN town_places tp ON tp.id = r.place_id
                WHERE r.id = ?
                """,
                (room_id,),
            ) as cur:
                existing = await cur.fetchone()
                if existing is None:
                    raise AppError(
                        "ERR_ROOM_NOT_FOUND",
                        f"房间不存在：{room_id}",
                        status_code=404,
                        detail={"room_id": room_id},
                    )
                place_id = str(existing["place_id"])
                place_wid = str(existing["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
                old_bg_asset = _extract_asset_id_from_url(existing["bg_image_url"])

            await conn.execute("DELETE FROM rooms WHERE id = ?", (room_id,))
            await self._repair_user_room_if_deleted(conn, {room_id}, now)

        if old_bg_asset:
            await self._cleanup_unreferenced_asset(old_bg_asset)

        await self._notify_tv_room_removed(place_wid, room_id)

        await self._broadcast(
            "map.updated",
            {"action": "room_deleted", "world_id": place_wid, "room_id": room_id, "place_id": place_id},
        )
        return {"deleted": True, "id": room_id}

    async def save_map_asset(
        self,
        filename: str,
        content_bytes: bytes,
        role: str = "town_bg",
        target_id: str | None = None,
        floor_id: str | None = None,
        *,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate image magic bytes & 15 MB limit, persist into world-isolated dir, bind target, and broadcast."""
        if role not in ALLOWED_ASSET_ROLES:
            raise AppError(
                "ERR_INVALID_ASSET_ROLE",
                f"不支持的地图资产类型：{role}",
                status_code=400,
                detail={"allowed": sorted(ALLOWED_ASSET_ROLES)},
            )

        if role == "place_floorplan":
            if not target_id:
                raise AppError(
                    "ERR_INVALID_ASSET_TARGET",
                    "上传室内平面图时必须指定 target_id（地点 ID）",
                    status_code=400,
                )
            eff_floor_id = floor_id.strip().lower() if isinstance(floor_id, str) and floor_id.strip() else None
            if eff_floor_id is None:
                p_row = await self.db.fetchone(
                    "SELECT id, world_id, floors_json FROM town_places WHERE id = ?",
                    (target_id,),
                )
                if p_row is None:
                    raise AppError("ERR_PLACE_NOT_FOUND", f"目标地点不存在：{target_id}", status_code=404)
                p_wid = str(p_row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
                place_floors = _parse_raw_floors_json(target_id, p_row["floors_json"], world_id=p_wid)
                valid_ids = [str(f["id"]) for f in place_floors]
                eff_floor_id = "1f" if "1f" in valid_ids else valid_ids[0]
            return await self.save_floorplan_asset(
                place_id=target_id,
                floor_id=eff_floor_id,
                raw_bytes=content_bytes,
                filename=filename,
                world_id=world_id,
            )

        target_wid: str
        old_target_asset_to_gc: str | None = None
        # For town_bg / town_bg_night the default world id must be resolved INSIDE
        # db._write_lock (below), never lock-free here.
        is_town_bg = role in ("town_bg", "town_bg_night")
        if role == "place_cover":
            if not target_id:
                raise AppError("ERR_INVALID_ASSET_TARGET", "上传地点封面时必须指定 target_id", status_code=400)
            row = await self.db.fetchone(
                "SELECT id, world_id, cover_image_url FROM town_places WHERE id = ?",
                (target_id,),
            )
            if row is None:
                raise AppError("ERR_PLACE_NOT_FOUND", f"目标地点不存在：{target_id}", status_code=404)
            target_wid = str(row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
            if world_id is not None and world_id != target_wid:
                raise AppError(
                    "ERR_PLACE_NOT_FOUND",
                    f"目标地点 {target_id} 不属于世界 {world_id}",
                    status_code=404,
                )
            old_target_asset_to_gc = _extract_asset_id_from_url(row["cover_image_url"])
        elif role == "room_bg":
            if not target_id:
                raise AppError("ERR_INVALID_ASSET_TARGET", "上传房间背景时必须指定 target_id", status_code=400)
            row = await self.db.fetchone(
                """
                SELECT r.id, r.bg_image_url, tp.world_id
                FROM rooms r
                JOIN town_places tp ON tp.id = r.place_id
                WHERE r.id = ?
                """,
                (target_id,),
            )
            if row is None:
                raise AppError("ERR_ROOM_NOT_FOUND", f"目标房间不存在：{target_id}", status_code=404)
            target_wid = str(row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
            if world_id is not None and world_id != target_wid:
                raise AppError(
                    "ERR_ROOM_NOT_FOUND",
                    f"目标房间 {target_id} 不属于世界 {world_id}",
                    status_code=404,
                )
            old_target_asset_to_gc = _extract_asset_id_from_url(row["bg_image_url"])
        else:
            if world_id is not None:
                target_wid = _validate_world_id_safe(world_id)
                wrow = await self.db.fetchone("SELECT id FROM worlds WHERE id = ?", (target_wid,))
                if wrow is None:
                    raise AppError("ERR_WORLD_NOT_FOUND", f"目标世界不存在：{target_wid}", status_code=404)
            else:
                target_wid = ""

        mime, ext = _validate_image_upload(filename, content_bytes, role=role)
        sha256 = hashlib.sha256(content_bytes).hexdigest()
        etag = f'"{sha256}"'
        raw_stem = f"map_{secrets.token_urlsafe(12)}"

        def _resolve_bg_paths(wid: str) -> tuple[str, str, Path]:
            """Derive (asset_id, asset_url, file_path) from the resolved world id."""
            resolved_asset_id = encode_world_asset_id(wid, raw_stem)
            dir_ = _world_asset_dir(self.settings, wid)
            dir_.mkdir(parents=True, exist_ok=True)
            path_ = (dir_.resolve() / f"{raw_stem}.{ext}").resolve()
            if path_.parent != dir_.resolve():
                raise AppError("ERR_INVALID_ASSET_TARGET", "非法的地图资产路径", status_code=400)
            return resolved_asset_id, f"/api/map/assets/{resolved_asset_id}", path_

        if not is_town_bg:
            asset_id, asset_url, file_path = _resolve_bg_paths(target_wid)
        else:
            # Resolved inside the transaction below so the default world id comes from the
            # committed snapshot (never from an uncommitted world-switch transaction).
            asset_id, asset_url, file_path = "", "", Path()

        old_asset_id_to_gc: str | None = old_target_asset_to_gc
        if is_town_bg:
            async with self._asset_mutation_lock:
                prefix = "bg" if role == "town_bg" else "bg_night"
                async with self.db.write_transaction() as conn:
                    if not target_wid:
                        # Resolve the committed default world id inside db._write_lock, then
                        # derive asset_id / file paths from it.
                        target_wid = world_id or await self.get_active_world_id(conn)
                    asset_id, asset_url, file_path = _resolve_bg_paths(target_wid)
                    atomic_write_bytes(file_path, content_bytes, mode=0o600)
                    raw_config = await self._load_raw_map_config(world_id=target_wid, conn=conn)
                    prev = raw_config.get(f"{prefix}_asset_id")
                    if isinstance(prev, str) and prev != asset_id:
                        old_asset_id_to_gc = prev
                    raw_config[f"{prefix}_asset_id"] = asset_id
                    raw_config[f"{prefix}_image_url"] = asset_url
                    raw_config["bg_cleared"] = False
                    await self._save_raw_map_config(raw_config, world_id=target_wid, conn=conn)
                # GC runs after the transaction commits (it only reads, and must not re-enter
                # db._write_lock); it stays inside _asset_mutation_lock.
                if old_asset_id_to_gc and old_asset_id_to_gc != asset_id:
                    await self._cleanup_unreferenced_asset(old_asset_id_to_gc)
        else:
            atomic_write_bytes(file_path, content_bytes, mode=0o600)
            if role == "place_cover":
                await self.db.execute_write(
                    "UPDATE town_places SET cover_image_url = ? WHERE id = ?",
                    (asset_url, target_id),
                )
            elif role == "room_bg":
                await self.db.execute_write(
                    "UPDATE rooms SET bg_image_url = ? WHERE id = ?",
                    (asset_url, target_id),
                )
            if old_asset_id_to_gc and old_asset_id_to_gc != asset_id:
                await self._cleanup_unreferenced_asset(old_asset_id_to_gc)

        result: dict[str, Any] = {
            "asset_id": asset_id,
            "url": asset_url,
            "role": role,
            "world_id": target_wid,
            "target_id": target_id,
            "mime": mime,
            "bytes": len(content_bytes),
            "sha256": sha256,
            "etag": etag,
        }
        if role in ("town_bg", "town_bg_night"):
            result["map_config"] = await self.get_map_config(world_id=target_wid)
        await self._broadcast("map.updated", {"action": "asset_updated", **result})
        return result

    async def save_floorplan_asset(
        self,
        place_id: str,
        floor_id: str,
        raw_bytes: bytes,
        filename: str,
        *,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """Save a custom floorplan image for (place_id, floor_id) inside that place's world asset directory."""
        clean_place_id = _validate_id(place_id, "地点", "ERR_INVALID_PLACE")
        clean_floor_id = _validate_floor_id(floor_id, normalize=True)

        place_row = await self.db.fetchone(
            "SELECT id, world_id, floors_json FROM town_places WHERE id = ?",
            (clean_place_id,),
        )
        if place_row is None:
            raise AppError(
                "ERR_PLACE_NOT_FOUND",
                f"目标地点不存在：{clean_place_id}",
                status_code=404,
                detail={"place_id": clean_place_id},
            )
        target_wid = str(place_row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
        if world_id is not None and world_id != target_wid:
            raise AppError(
                "ERR_PLACE_NOT_FOUND",
                f"目标地点 {clean_place_id} 不属于世界 {world_id}",
                status_code=404,
            )

        existing_floors = _parse_raw_floors_json(clean_place_id, place_row["floors_json"], world_id=target_wid)
        if not any(str(f["id"]) == clean_floor_id for f in existing_floors):
            raise AppError(
                "ERR_FLOOR_NOT_FOUND",
                f"目标楼层不存在：{clean_place_id}/{clean_floor_id}",
                status_code=404,
                detail={"place_id": clean_place_id, "floor_id": clean_floor_id},
            )

        mime, ext = _validate_image_upload(filename, raw_bytes, role="place_floorplan")
        stem = _floorplan_asset_stem(clean_place_id, clean_floor_id)
        if not _SAFE_INNER_STEM_RE.fullmatch(stem):
            raise AppError(
                "ERR_INVALID_ASSET_TARGET",
                "平面图资产标识超出安全长度限制",
                status_code=400,
                detail={"place_id": clean_place_id, "floor_id": clean_floor_id},
            )

        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        etag = f'"{sha256}"'
        short_etag = sha256[:12]

        dest_dir = _world_asset_dir(self.settings, target_wid)
        dest_dir.mkdir(parents=True, exist_ok=True)
        assets_root = dest_dir.resolve()
        file_path = (assets_root / f"{stem}.{ext}").resolve()
        if file_path.parent != assets_root:
            raise AppError("ERR_INVALID_ASSET_TARGET", "非法的平面图资产路径", status_code=400)

        persisted_json = "[]"
        async with self._asset_mutation_lock:
            atomic_write_bytes(file_path, raw_bytes, mode=0o600)
            self._remove_floorplan_custom_files(clean_place_id, clean_floor_id, world_id=target_wid, keep_ext=ext)

            async with self.db.write_transaction() as conn:
                async with conn.execute(
                    "SELECT floors_json FROM town_places WHERE id = ?",
                    (clean_place_id,),
                ) as cur:
                    fresh_row = await cur.fetchone()
                if fresh_row is None:
                    raise AppError("ERR_PLACE_NOT_FOUND", f"目标地点不存在：{clean_place_id}", status_code=404)
                raw_floors = _parse_raw_floors_json(clean_place_id, fresh_row["floors_json"], world_id=target_wid)
                matched = False
                for f in raw_floors:
                    if str(f["id"]) == clean_floor_id:
                        f["bg_cleared"] = False
                        f["custom_etag"] = short_etag
                        matched = True
                        break
                if not matched:
                    raise AppError(
                        "ERR_FLOOR_NOT_FOUND",
                        f"目标楼层不存在：{clean_place_id}/{clean_floor_id}",
                        status_code=404,
                        detail={"place_id": clean_place_id, "floor_id": clean_floor_id},
                    )
                persisted_json = json.dumps(raw_floors, ensure_ascii=False)
                await conn.execute(
                    "UPDATE town_places SET floors_json = ? WHERE id = ?",
                    (persisted_json, clean_place_id),
                )

        resolved_floors = _resolve_place_floors(self.settings, clean_place_id, persisted_json, world_id=target_wid)
        updated_floor = next(f for f in resolved_floors if f["id"] == clean_floor_id)
        asset_id = encode_world_asset_id(target_wid, f"{stem}.{ext}")
        result: dict[str, Any] = {
            "asset_id": asset_id,
            "url": updated_floor["image_url"],
            "image_url": updated_floor["image_url"],
            "role": "place_floorplan",
            "world_id": target_wid,
            "target_id": clean_place_id,
            "place_id": clean_place_id,
            "floor_id": clean_floor_id,
            "mime": mime,
            "bytes": len(raw_bytes),
            "sha256": sha256,
            "etag": etag,
            "bg_mode": updated_floor["bg_mode"],
            "bg_cleared": updated_floor["bg_cleared"],
            "has_preset": updated_floor["has_preset"],
            "has_custom": updated_floor["has_custom"],
            "floor": updated_floor,
            "floors": resolved_floors,
        }
        await self._broadcast(
            "map.updated",
            {
                "action": "floorplan_updated",
                "world_id": target_wid,
                "place_id": clean_place_id,
                "floor_id": clean_floor_id,
                "image_url": updated_floor["image_url"],
                "floor": updated_floor,
                "floors": resolved_floors,
            },
        )
        return result

    async def clear_floorplan_asset(
        self, place_id: str, floor_id: str, *, delete_custom: bool = False,
    ) -> dict[str, Any]:
        return await self._set_floorplan_view(place_id, floor_id, cleared=True, delete_custom=delete_custom)

    async def restore_preset_floorplan(
        self, place_id: str, floor_id: str, *, delete_custom: bool = False,
    ) -> dict[str, Any]:
        return await self._set_floorplan_view(place_id, floor_id, cleared=False, delete_custom=delete_custom)

    async def _set_floorplan_view(
        self, place_id: str, floor_id: str, *, cleared: bool, delete_custom: bool,
    ) -> dict[str, Any]:
        """Switch views without discarding the custom file or its cache key unless requested."""
        clean_place_id = _validate_id(place_id, "地点", "ERR_INVALID_PLACE")
        clean_floor_id = _validate_floor_id(floor_id, normalize=True)

        async with self._asset_mutation_lock:
            async with self.db.write_transaction() as conn:
                async with conn.execute(
                    "SELECT world_id, floors_json FROM town_places WHERE id = ?",
                    (clean_place_id,),
                ) as cur:
                    place_row = await cur.fetchone()
                if place_row is None:
                    raise AppError(
                        "ERR_PLACE_NOT_FOUND",
                        f"目标地点不存在：{clean_place_id}",
                        status_code=404,
                        detail={"place_id": clean_place_id},
                    )
                target_wid = str(place_row["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
                raw_floors = _parse_raw_floors_json(clean_place_id, place_row["floors_json"], world_id=target_wid)
                target_entry = next((f for f in raw_floors if str(f["id"]) == clean_floor_id), None)
                if target_entry is None:
                    raise AppError(
                        "ERR_FLOOR_NOT_FOUND",
                        f"目标楼层不存在：{clean_place_id}/{clean_floor_id}",
                        status_code=404,
                        detail={"place_id": clean_place_id, "floor_id": clean_floor_id},
                    )
                if not cleared:
                    stem = _floorplan_asset_stem(clean_place_id, clean_floor_id)
                    custom, preset = _find_floorplan_assets(self.settings, target_wid, stem)
                    if preset is None and (delete_custom or custom is None):
                        raise AppError(
                            "ERR_FLOORPLAN_PRESET_NOT_FOUND",
                            f"该楼层没有可恢复的平面图：{clean_place_id}/{clean_floor_id}",
                            status_code=404,
                            detail={"place_id": clean_place_id, "floor_id": clean_floor_id},
                        )
                target_entry["bg_cleared"] = cleared
                if delete_custom:
                    target_entry.pop("custom_etag", None)
                persisted_json = json.dumps(raw_floors, ensure_ascii=False)
                await conn.execute(
                    "UPDATE town_places SET floors_json = ? WHERE id = ?",
                    (persisted_json, clean_place_id),
                )

            if delete_custom:
                self._remove_floorplan_custom_files(clean_place_id, clean_floor_id, world_id=target_wid)

        resolved_floors = _resolve_place_floors(self.settings, clean_place_id, persisted_json, world_id=target_wid)
        updated_floor = next(f for f in resolved_floors if f["id"] == clean_floor_id)
        await self._broadcast(
            "map.updated",
            {
                "action": "floorplan_cleared" if cleared else "floorplan_restored",
                "world_id": target_wid,
                "place_id": clean_place_id,
                "floor_id": clean_floor_id,
                "floor": updated_floor,
                "floors": resolved_floors,
            },
        )
        return {
            ("cleared" if cleared else "restored"): True,
            "place_id": clean_place_id,
            "floor_id": clean_floor_id,
            "bg_mode": updated_floor["bg_mode"],
            "bg_cleared": updated_floor["bg_cleared"],
            "has_preset": updated_floor["has_preset"],
            "has_custom": updated_floor["has_custom"],
            "image_url": updated_floor["image_url"],
            "floor": updated_floor,
            "floors": resolved_floors,
        }

    async def clear_place_cover(self, place_id: str) -> dict[str, Any]:
        """Clear a single place's cover image and GC its uploaded file if unreferenced."""
        existing = await self.db.fetchone(
            "SELECT id, world_id, cover_image_url FROM town_places WHERE id = ?",
            (place_id,),
        )
        if existing is None:
            raise AppError(
                "ERR_PLACE_NOT_FOUND",
                f"地点不存在：{place_id}",
                status_code=404,
                detail={"place_id": place_id},
            )
        old_asset_id = _extract_asset_id_from_url(existing["cover_image_url"])
        await self.db.execute_write(
            "UPDATE town_places SET cover_image_url = NULL WHERE id = ?",
            (place_id,),
        )
        if old_asset_id:
            await self._cleanup_unreferenced_asset(old_asset_id)

        updated_row = await self.db.fetchone(
            """
            SELECT id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled, floors_json
            FROM town_places WHERE id = ?
            """,
            (place_id,),
        )
        assert updated_row is not None
        place = _row_to_place(updated_row, self.settings)
        await self._broadcast(
            "map.updated",
            {
                "action": "place_cover_cleared",
                "world_id": place["world_id"],
                "place_id": place_id,
                "place": place,
            },
        )
        return {"cleared": True, "place_id": place_id, "place": place}

    async def clear_room_bg(self, room_id: str) -> dict[str, Any]:
        """Clear a single room's background image (blocking preset auto-discovery) and GC uploaded file."""
        existing = await self.db.fetchone(
            """
            SELECT r.id, r.place_id, r.bg_image_url, tp.world_id, tp.floors_json
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.id = ?
            """,
            (room_id,),
        )
        if existing is None:
            raise AppError(
                "ERR_ROOM_NOT_FOUND",
                f"房间不存在：{room_id}",
                status_code=404,
                detail={"room_id": room_id},
            )
        old_asset_id = _extract_asset_id_from_url(existing["bg_image_url"])
        target_wid = str(existing["world_id"] or BUILTIN_TIDE_TOWN_WORLD_ID)
        # Empty string marks explicitly cleared so Tide Town rooms do not silently fall back to built-in PNG presets.
        await self.db.execute_write(
            "UPDATE rooms SET bg_image_url = '' WHERE id = ?",
            (room_id,),
        )
        if old_asset_id:
            await self._cleanup_unreferenced_asset(old_asset_id)

        updated_row = await self.db.fetchone(
            """
            SELECT id, place_id, floor_id, name, description, room_role, auto_schedule_excluded,
                   room_x, room_y, bg_image_url, bg_prompt, icon, sort_order, enabled
            FROM rooms WHERE id = ?
            """,
            (room_id,),
        )
        assert updated_row is not None
        place_floors = _resolve_place_floors(
            self.settings, str(existing["place_id"]), existing["floors_json"], world_id=target_wid
        )
        room = _row_to_room(updated_row, place_floors)
        room["bg_image_url"] = self._resolve_room_bg_url(room["id"], room["bg_image_url"], world_id=target_wid)
        await self._broadcast(
            "map.updated",
            {
                "action": "room_bg_cleared",
                "world_id": target_wid,
                "room_id": room_id,
                "place_id": room["place_id"],
                "room": room,
            },
        )
        return {"cleared": True, "room_id": room_id, "room": room}

    async def clear_town_bg(
        self, *, world_id: str | None = None, delete_custom: bool = False,
    ) -> dict[str, Any]:
        return await self._set_town_bg_view(world_id=world_id, cleared=True, delete_custom=delete_custom)

    async def restore_preset_town_bg(
        self, *, world_id: str | None = None, delete_custom: bool = False,
    ) -> dict[str, Any]:
        return await self._set_town_bg_view(world_id=world_id, cleared=False, delete_custom=delete_custom)

    async def _set_town_bg_view(
        self, *, world_id: str | None, cleared: bool, delete_custom: bool,
    ) -> dict[str, Any]:
        """Keep day/night bindings while hidden; only collect explicitly detached assets."""
        async with self._asset_mutation_lock:
            async with self.db.write_transaction() as conn:
                target_wid, raw_config = await self._load_raw_map_config_snapshot(
                    world_id=world_id, conn=conn
                )
                raw_config["bg_cleared"] = cleared
                detached: set[str] = set()
                if delete_custom:
                    for prefix in ("bg", "bg_night"):
                        asset_id = raw_config.get(f"{prefix}_asset_id")
                        if isinstance(asset_id, str) and asset_id not in PRESET_TOWN_BG_IDS:
                            detached.add(asset_id)
                        raw_config[f"{prefix}_asset_id"] = None
                        raw_config[f"{prefix}_image_url"] = None
                await self._save_raw_map_config(raw_config, world_id=target_wid, conn=conn)
            for asset_id in detached:
                await self._cleanup_unreferenced_asset(asset_id)

        effective = await self.get_map_config(world_id=target_wid)
        action = "town_bg_cleared" if cleared else "town_bg_restored"
        await self._broadcast(
            "map.updated",
            {"action": action, "world_id": target_wid, "map_config": effective},
        )
        return {
            ("cleared" if cleared else "restored"): True,
            "bg_mode": effective["bg_mode"],
            "bg_cleared": effective["bg_cleared"],
            "has_preset_bg": effective["has_preset_bg"],
            "has_custom_bg": effective["has_custom_bg"],
            "map_config": effective,
        }

    def load_map_asset(self, asset_id: str) -> tuple[bytes, str, str]:
        """Safely read asset_id from map_assets_dir (or built-in presets), returning (bytes, media_type, etag)."""
        if _parse_safe_asset_id(asset_id) is None:
            logger.warning("Rejected unsafe map asset_id=%r", asset_id)
            raise AppError(
                "ERR_MAP_ASSET_NOT_FOUND",
                "无效的地图资产标识",
                status_code=404,
                detail={"asset_id": asset_id},
            )

        found = _find_map_asset_file(self.settings, asset_id, include_presets=True)
        if found is not None:
            candidate, mime = found
            try:
                raw = candidate.read_bytes()
            except OSError as exc:
                raise AppError(
                    "ERR_MAP_ASSET_READ_FAILED",
                    f"读取地图资产失败：{asset_id}",
                    status_code=500,
                ) from exc
            etag = f'"{hashlib.sha256(raw).hexdigest()}"'
            return raw, mime, etag

        raise AppError(
            "ERR_MAP_ASSET_NOT_FOUND",
            "地图资产不存在或已被清理",
            status_code=404,
            detail={"asset_id": asset_id},
        )

    def resolve_map_asset(self, asset_id: str) -> tuple[Path, str, str]:
        """Safely resolve asset_id from map_assets_dir (or built-in presets) to (file_path, media_type, etag)."""
        if _parse_safe_asset_id(asset_id) is None:
            logger.warning("Rejected unsafe map asset_id=%r", asset_id)
            raise AppError(
                "ERR_MAP_ASSET_NOT_FOUND",
                "无效的地图资产标识",
                status_code=404,
                detail={"asset_id": asset_id},
            )

        found = _find_map_asset_file(self.settings, asset_id, include_presets=True)
        if found is not None:
            candidate, mime = found
            try:
                raw = candidate.read_bytes()
            except OSError as exc:
                raise AppError(
                    "ERR_MAP_ASSET_READ_FAILED",
                    f"读取地图资产失败：{asset_id}",
                    status_code=500,
                ) from exc
            etag = f'"{hashlib.sha256(raw).hexdigest()}"'
            return candidate, mime, etag

        raise AppError(
            "ERR_MAP_ASSET_NOT_FOUND",
            "地图资产不存在或已被清理",
            status_code=404,
            detail={"asset_id": asset_id},
        )

    async def move_user(
        self,
        room_id: str,
        *,
        source: str = "manual",
        companion_char_ids: list[str] | None = None,
        companion_names: list[str] | None = None,
        reason: str | None = None,
        expected_from_room_id: str | None = None,
    ) -> dict[str, Any]:
        """Instantaneously move the user to an enabled room in the active world, persist user_room_id, and broadcast.

        When ``expected_from_room_id`` is provided, checks and updates ``system_config.user_room_id``
        atomically inside a single SQLite write transaction (CAS). On mismatch, aborts without mutating
        state, updating ``_last_user_enter``, broadcasting ``user.moved``, or notifying listeners.
        """
        active_wid = await self.get_active_world_id()
        room_row = await self.db.fetchone(
            """
            SELECT id, place_id, floor_id, name, description, room_role, auto_schedule_excluded,
                   room_x, room_y, bg_image_url, bg_prompt, icon, sort_order, enabled
            FROM rooms
            WHERE id = ? AND enabled = 1
            """,
            (room_id,),
        )
        if room_row is None:
            raise AppError(
                "ERR_ROOM_NOT_FOUND",
                f"目标房间不存在或未启用：{room_id}",
                status_code=404,
                detail={"room_id": room_id},
            )

        place_row = await self.db.fetchone(
            """
            SELECT id, world_id, name, description, category, map_x, map_y,
                   cover_image_url, cover_prompt, icon, sort_order, enabled, floors_json
            FROM town_places
            WHERE id = ? AND enabled = 1 AND world_id = ?
            """,
            (room_row["place_id"], active_wid),
        )
        if place_row is None:
            raise AppError(
                "ERR_PLACE_NOT_FOUND",
                "目标房间所属地点不存在、未启用或不属于当前世界",
                status_code=404,
                detail={"place_id": str(room_row["place_id"]), "world_id": active_wid},
            )

        clean_source = str(source or "manual").strip() or "manual"
        expected_room = (
            expected_from_room_id.strip() if expected_from_room_id is not None else None
        )
        prev_room_id: str | None = None
        cas_skipped_reason: str | None = None
        now_iso = utc_now_iso()
        payload_json = json.dumps(room_id, ensure_ascii=False)

        async with self.db.write_transaction() as conn:
            async with conn.execute(
                "SELECT value_json FROM system_config WHERE key = 'user_room_id'"
            ) as cur:
                cfg_row = await cur.fetchone()
            if cfg_row is not None and cfg_row["value_json"]:
                try:
                    prev_raw = json.loads(cfg_row["value_json"])
                except (TypeError, ValueError):
                    logger.warning("Malformed user_room_id JSON in system_config during move_user")
                    prev_raw = None
                if isinstance(prev_raw, str) and prev_raw.strip():
                    prev_room_id = prev_raw.strip()

            if expected_room is not None and prev_room_id != expected_room:
                cas_skipped_reason = (
                    "already_in_target_room"
                    if prev_room_id == room_id
                    else "user_moved_elsewhere"
                )
            else:
                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES ('user_room_id', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (payload_json, now_iso),
                )

        if cas_skipped_reason is not None:
            logger.info(
                "move_user aborted by expected_from_room_id CAS mismatch: "
                "expected=%r actual=%r target=%r source=%r skipped_reason=%r",
                expected_room,
                prev_room_id,
                room_id,
                clean_source,
                cas_skipped_reason,
            )
            return {
                "user_room_id": prev_room_id,
                "moved": False,
                "skipped_reason": cas_skipped_reason,
                "room": None,
                "place": None,
            }

        if prev_room_id != room_id:
            self._last_user_enter = (room_id, time.time())

        place = _row_to_place(place_row, self.settings)
        room = _row_to_room(room_row, place["floors"])
        room["bg_image_url"] = self._resolve_room_bg_url(room["id"], room["bg_image_url"], world_id=active_wid)
        ws_payload: dict[str, Any] = {
            "from_room_id": prev_room_id,
            "to_room_id": room_id,
            "user_room_id": room_id,
            "world_id": active_wid,
            "room": room,
            "place": place,
            "source": clean_source,
        }
        clean_companion_ids = [
            str(cid).strip()
            for cid in (companion_char_ids or ())
            if str(cid or "").strip()
        ]
        if clean_companion_ids:
            ws_payload["companion_char_ids"] = clean_companion_ids
        clean_companion_names = [
            str(cname).strip()
            for cname in (companion_names or ())
            if str(cname or "").strip()
        ]
        if clean_companion_names:
            ws_payload["companion_names"] = clean_companion_names
        clean_reason = str(reason).strip() if isinstance(reason, str) and reason.strip() else ""
        if clean_reason:
            ws_payload["reason"] = clean_reason
        await self._broadcast("user.moved", ws_payload)
        if prev_room_id != room_id:
            await self._notify_user_move_listeners(prev_room_id, room_id)
        return {
            "user_room_id": room_id,
            "moved": True,
            "room": room,
            "place": place,
        }

    async def _cleanup_unreferenced_asset(self, asset_id: str) -> None:
        parsed = _parse_safe_asset_id(asset_id)
        if not self._is_uploaded_asset_id(asset_id) or parsed is None:
            return
        scoped_wid, _, _ = parsed
        check_wid = scoped_wid or BUILTIN_TIDE_TOWN_WORLD_ID
        raw_config = await self._load_raw_map_config(world_id=check_wid)
        if raw_config.get("bg_asset_id") == asset_id or raw_config.get("bg_night_asset_id") == asset_id:
            return
        asset_url = f"/api/map/assets/{asset_id}"
        place_ref = await self.db.fetchone(
            "SELECT id FROM town_places WHERE cover_image_url = ? LIMIT 1",
            (asset_url,),
        )
        room_ref = await self.db.fetchone(
            "SELECT id FROM rooms WHERE bg_image_url = ? LIMIT 1",
            (asset_url,),
        )
        if place_ref is None and room_ref is None:
            self._remove_asset_files(asset_id)

    def _remove_asset_files(self, asset_id: str) -> None:
        parsed = _parse_safe_asset_id(asset_id)
        if parsed is None:
            return
        scoped_wid, stem, _ = parsed
        if scoped_wid is not None:
            try:
                base_dir = _world_asset_dir(self.settings, scoped_wid)
            except AppError:
                return
            dirs_to_check = [base_dir]
            if scoped_wid == BUILTIN_TIDE_TOWN_WORLD_ID:
                dirs_to_check.append(self.settings.map_assets_dir / BUILTIN_TIDE_TOWN_WORLD_ID)
        else:
            dirs_to_check = [self.settings.map_assets_dir]

        for base_dir in dirs_to_check:
            if not base_dir.is_dir():
                continue
            assets_root = base_dir.resolve()
            for ext in _EXT_TO_MIME:
                candidate = (assets_root / f"{stem}.{ext}").resolve()
                if candidate.parent == assets_root and candidate.is_file():
                    try:
                        candidate.unlink()
                    except OSError as exc:
                        logger.warning("Failed to remove old map asset file %s: %r", candidate, exc)

    def _remove_floorplan_custom_files(
        self,
        place_id: str,
        floor_id: str,
        *,
        world_id: str = BUILTIN_TIDE_TOWN_WORLD_ID,
        keep_ext: str | None = None,
    ) -> None:
        """Delete custom floorplan files inside that world's map_assets dir only (never touches built-in presets)."""
        stem = _floorplan_asset_stem(place_id, floor_id)
        if not _SAFE_INNER_STEM_RE.fullmatch(stem):
            return
        try:
            dirs_to_check = [_world_asset_dir(self.settings, world_id)]
        except AppError:
            return
        if world_id == BUILTIN_TIDE_TOWN_WORLD_ID:
            dirs_to_check.append(self.settings.map_assets_dir / BUILTIN_TIDE_TOWN_WORLD_ID)

        for base_dir in dirs_to_check:
            if not base_dir.is_dir():
                continue
            assets_root = base_dir.resolve()
            for ext in _EXT_TO_MIME:
                if keep_ext is not None and ext == keep_ext:
                    continue
                candidate = (assets_root / f"{stem}.{ext}").resolve()
                if candidate.parent == assets_root and candidate.is_file():
                    try:
                        candidate.unlink()
                    except OSError as exc:
                        logger.warning("Failed to remove custom floorplan file %s: %r", candidate, exc)

    async def _repair_user_room_if_deleted(
        self,
        conn: Any,
        deleted_room_ids: set[str],
        now: str,
    ) -> None:
        if not deleted_room_ids:
            return
        if self._last_user_enter is not None and self._last_user_enter[0] in deleted_room_ids:
            self._last_user_enter = None
        async with conn.execute("SELECT value_json FROM system_config WHERE key = 'user_room_id'") as cur:
            row = await cur.fetchone()
        if row is None:
            return
        try:
            current_room_id = json.loads(row["value_json"])
        except json.JSONDecodeError:
            return
        if current_room_id not in deleted_room_ids:
            return

        active_wid = await get_active_world_id(conn)
        async with conn.execute(
            """
            SELECT r.id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            WHERE r.enabled = 1 AND tp.enabled = 1 AND tp.world_id = ?
            ORDER BY tp.sort_order ASC, r.sort_order ASC, r.id ASC
            LIMIT 1
            """,
            (active_wid,),
        ) as cur:
            fallback = await cur.fetchone()
        next_room_id = str(fallback["id"]) if fallback is not None else None
        await conn.execute(
            """
            INSERT INTO system_config (key, value_json, updated_at)
            VALUES ('user_room_id', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (json.dumps(next_room_id, ensure_ascii=False), now),
        )
