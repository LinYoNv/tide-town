"""Multi-world management service, atomic world switching, and standard world-pack import/export."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import inspect
import io
import json
import logging
import math
import re
import secrets
import shutil
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.chat import window_summary as _window_summary_mod
from app.chat.timeline_service import detect_image_magic
from app.chat.window_summary import invalidate_bridge_summaries_for_world_in_conn
from app.config import AppError, Settings
from app.db.crypto import atomic_write_bytes
from app.db.database import Database, bump_world_switch_generation, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID
from app.world.map_service import (
    ALLOWED_PLACE_CATEGORIES,
    ALLOWED_TIME_OVERRIDES,
    DEFAULT_TOWN_MAP_CONFIG,
    MAP_ASSET_MAX_BYTES,
    MapService,
    _FLOOR_ID_RE,
    _MAX_PLACE_FLOORS,
    _PLACE_CATEGORY_SLUG_RE,
    _SAFE_ID_RE,
    _extract_asset_id_from_url,
    _floorplan_asset_stem,
    _validate_world_id_safe,
    _world_asset_dir,
    encode_world_asset_id,
    get_active_world_id,
)

logger = logging.getLogger(__name__)

ALLOWED_THEME_KEYS: tuple[str, ...] = (
    "warm_paper",
    "cyber_neon",
    "ink_wash",
    "starry_academy",
    "gothic_crimson",
)
_ALLOWED_THEME_KEY_SET = frozenset(ALLOWED_THEME_KEYS)

ALLOWED_ROOM_ROLES: tuple[str, ...] = (
    "general",
    "living",
    "kitchen",
    "bath",
    "user_bedroom",
    "char_bedroom",
    "public",
    "private_excluded",
)
_ALLOWED_ROOM_ROLE_SET = frozenset(ALLOWED_ROOM_ROLES)

WORLD_PACK_FORMAT = "tide-town-world-pack"
WORLD_PACK_SCHEMA_VERSION = 1

ZIP_MAX_FILES = 60
ZIP_MAX_TOTAL_BYTES = 64 * 1024 * 1024  # 64 MiB decompressed total ceiling
SINGLE_IMAGE_MAX_BYTES = MAP_ASSET_MAX_BYTES  # 15 MiB per image
MANIFEST_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB manifest ceiling
MAX_PACK_PLACES = 50
MAX_PACK_ROOMS = 300
MAX_PACK_WORLDBOOK_ENTRIES = 200
MAX_WORLD_PROMPT_CHARS = 20_000
RECOMMENDED_WORLD_PROMPT_CHARS = 1_200

_ZIP_READ_CHUNK_SIZE = 64 * 1024
_ZIP_MAGIC_PREFIXES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")
_DATA_URI_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$", re.DOTALL)
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_VALID_WB_TRIGGER_MODES = frozenset({"constant", "keyword", "regex"})
_VALID_WB_SECONDARY_LOGICS = frozenset({"and_any", "and_all", "not_any"})
_VALID_WB_INSERTION_SLOTS = frozenset({"static_prefix", "dynamic_tail"})

_WORLD_MUTABLE_FIELDS = frozenset(
    {
        "name",
        "badge_char",
        "subtitle",
        "genre_style",
        "theme_key",
        "world_prompt",
        "visual_style_prompt",
        "map_negative_prompt",
        "map_config",
        "default_spawn_room_id",
        "user_bedroom_room_id",
        "home_place_id",
        "rules",
        "sort_order",
    }
)


def _safe_json_loads(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return default
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, type(default)) else default
    except (TypeError, ValueError):
        return default


def _normalize_zip_rel_path(raw_name: str) -> str | None:
    """Normalize a ZIP entry path and block Zip Slip (absolute paths, drive letters, `..`, NUL)."""
    if not isinstance(raw_name, str) or not raw_name or "\x00" in raw_name:
        return None
    normalized = raw_name.replace("\\", "/")
    if normalized.startswith("/") or _WIN_DRIVE_RE.match(normalized):
        return None
    parts = [p for p in normalized.split("/") if p and p != "."]
    if not parts:
        return None
    if any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    unix_mode = (info.external_attr >> 16) & 0o170000
    return unix_mode == 0o120000


def unpack_world_pack_zip(raw_zip: bytes) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Safely unpack a world-pack ZIP archive (manifest.json + assets/*) with strict anti-Zip-Slip & bomb defenses."""
    if not raw_zip or not raw_zip.startswith(_ZIP_MAGIC_PREFIXES):
        raise AppError(
            "ERR_WORLD_PACK_BAD_ZIP",
            "上传的 ZIP 文件格式无效",
            status_code=400,
        )

    entries: dict[str, bytes] = {}
    total_decompressed = 0
    file_count = 0

    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            infos = zf.infolist()
            for info in infos:
                if info.is_dir():
                    continue
                if _is_zip_symlink(info):
                    logger.warning("Rejected world-pack ZIP containing symlink entry: %r", info.filename)
                    raise AppError(
                        "ERR_WORLD_PACK_UNSAFE_ZIP",
                        f"ZIP 压缩包不允许包含符号链接：{info.filename}",
                        status_code=400,
                    )

                norm_path = _normalize_zip_rel_path(info.filename)
                if norm_path is None:
                    logger.warning("Rejected world-pack ZIP unsafe path (Zip Slip defense): %r", info.filename)
                    raise AppError(
                        "ERR_WORLD_PACK_UNSAFE_ZIP",
                        f"ZIP 压缩包包含非法路径（禁止绝对路径或 ..）：{info.filename}",
                        status_code=400,
                    )

                # Ignore macOS Archive Utility metadata sidecars
                if norm_path.startswith("__MACOSX/") or norm_path.endswith("/.DS_Store") or norm_path == ".DS_Store":
                    continue

                file_count += 1
                if file_count > ZIP_MAX_FILES:
                    logger.warning("Rejected world-pack ZIP with >%d files", ZIP_MAX_FILES)
                    raise AppError(
                        "ERR_WORLD_PACK_ZIP_LIMIT",
                        f"ZIP 压缩包文件数超过安全上限（最多 {ZIP_MAX_FILES} 个文件）",
                        status_code=400,
                        detail={"max_files": ZIP_MAX_FILES},
                    )

                if info.file_size > ZIP_MAX_TOTAL_BYTES or (total_decompressed + info.file_size) > ZIP_MAX_TOTAL_BYTES:
                    logger.warning(
                        "Rejected world-pack ZIP exceeding declared decompressed ceiling (declared=%d, total=%d)",
                        info.file_size,
                        total_decompressed,
                    )
                    raise AppError(
                        "ERR_WORLD_PACK_ZIP_LIMIT",
                        f"ZIP 解压总大小超过安全上限（最大 {ZIP_MAX_TOTAL_BYTES // (1024 * 1024)} MiB）",
                        status_code=400,
                        detail={"max_total_bytes": ZIP_MAX_TOTAL_BYTES},
                    )

                chunks: list[bytes] = []
                entry_len = 0
                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(_ZIP_READ_CHUNK_SIZE)
                        if not chunk:
                            break
                        entry_len += len(chunk)
                        total_decompressed += len(chunk)
                        if total_decompressed > ZIP_MAX_TOTAL_BYTES:
                            logger.warning(
                                "Aborted world-pack ZIP stream exceeding decompressed ceiling (%d > %d)",
                                total_decompressed,
                                ZIP_MAX_TOTAL_BYTES,
                            )
                            raise AppError(
                                "ERR_WORLD_PACK_ZIP_LIMIT",
                                f"ZIP 实际解压总大小超过安全上限（最大 {ZIP_MAX_TOTAL_BYTES // (1024 * 1024)} MiB）",
                                status_code=400,
                                detail={"max_total_bytes": ZIP_MAX_TOTAL_BYTES},
                            )
                        chunks.append(chunk)

                entries[norm_path] = b"".join(chunks)
    except AppError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError, EOFError) as exc:
        logger.warning("Failed to unpack world-pack ZIP: %s", type(exc).__name__)
        raise AppError(
            "ERR_WORLD_PACK_BAD_ZIP",
            f"ZIP 压缩包损坏或无法解压（{type(exc).__name__}）",
            status_code=400,
        ) from exc

    if not entries:
        raise AppError("ERR_WORLD_PACK_BAD_ZIP", "ZIP 压缩包为空", status_code=400)

    # Support either root manifest.json or a single wrapper folder (<folder>/manifest.json)
    prefix = ""
    if "manifest.json" not in entries:
        top_folders = {p.split("/", 1)[0] for p in entries if "/" in p}
        if len(top_folders) == 1:
            candidate_prefix = f"{next(iter(top_folders))}/"
            if f"{candidate_prefix}manifest.json" in entries:
                prefix = candidate_prefix

    manifest_key = f"{prefix}manifest.json"
    if manifest_key not in entries:
        raise AppError(
            "ERR_WORLD_PACK_MISSING_MANIFEST",
            "ZIP 压缩包缺少根目录 manifest.json",
            status_code=400,
        )

    manifest_bytes = entries[manifest_key]
    if len(manifest_bytes) > MANIFEST_MAX_BYTES:
        raise AppError(
            "ERR_WORLD_PACK_INVALID",
            f"manifest.json 体积超过上限（最大 {MANIFEST_MAX_BYTES // (1024 * 1024)} MiB）",
            status_code=400,
        )

    try:
        manifest_obj = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AppError(
            "ERR_WORLD_PACK_INVALID",
            f"manifest.json 不是有效的 UTF-8 JSON：{exc}",
            status_code=400,
        ) from exc

    if not isinstance(manifest_obj, dict):
        raise AppError(
            "ERR_WORLD_PACK_INVALID",
            "manifest.json 顶层必须为 JSON 对象",
            status_code=400,
        )

    asset_files: dict[str, bytes] = {}
    for path, raw_bytes in entries.items():
        if path == manifest_key:
            continue
        rel = path[len(prefix) :] if prefix and path.startswith(prefix) else path
        if len(raw_bytes) > SINGLE_IMAGE_MAX_BYTES:
            raise AppError(
                "ERR_INVALID_IMAGE",
                f"资产文件体积超过单图上限（最大 {SINGLE_IMAGE_MAX_BYTES // (1024 * 1024)} MiB）：{rel}",
                status_code=400,
                detail={"path": rel, "bytes": len(raw_bytes), "max_bytes": SINGLE_IMAGE_MAX_BYTES},
            )
        if detect_image_magic(raw_bytes) is None:
            logger.warning("Rejected non-image asset inside world-pack ZIP: %r", rel)
            raise AppError(
                "ERR_INVALID_IMAGE",
                f"ZIP 中包含非支持图片格式的资产文件（仅支持 PNG/JPEG/WEBP/GIF）：{rel}",
                status_code=400,
                detail={"path": rel},
            )
        asset_files[rel] = raw_bytes

    return manifest_obj, asset_files


def _build_remapped_id(world_id: str, orig_id: str, used_ids: set[str]) -> str:
    """Create a collision-free remapped ID `{world_id}__{orig_id}` safely truncated to <= 64 chars."""
    base = f"{world_id}__{orig_id}"
    if len(base) <= 64 and base not in used_ids:
        used_ids.add(base)
        return base

    digest = hashlib.sha1(f"{world_id}:{orig_id}".encode("utf-8")).hexdigest()[:6]
    if len(base) > 64:
        # Preserve readable world_id__orig prefix + deterministic 6-char hash
        max_prefix = 64 - 1 - len(digest)
        candidate = f"{base[:max_prefix]}_{digest}"
    else:
        candidate = base

    suffix = 2
    final = candidate
    while final in used_ids:
        tail = f"_{suffix}"
        final = f"{candidate[: 64 - len(tail)]}{tail}"
        suffix += 1
    used_ids.add(final)
    return final


def get_world_pack_schema() -> dict[str, Any]:
    """Return machine-readable JSON Schema, allowed enums, limits, and a minimal runnable example."""
    minimal_example: dict[str, Any] = {
        "format": WORLD_PACK_FORMAT,
        "schema_version": WORLD_PACK_SCHEMA_VERSION,
        "world": {
            "id": "star_academy",
            "name": "星轨学院",
            "badge_char": "星",
            "subtitle": "云端悬浮的魔法与星象学府",
            "genre_style": "fantasy_academy",
            "theme_key": "starry_academy",
            "world_prompt": (
                "故事发生在悬浮于云海之上的「星轨学院」。这里有星辉宿舍、天文观测塔与星雾图书馆，"
                "日常节奏舒缓明澈，角色们在星象观测、魔药研习与日常陪伴中共同生活。"
            ),
            "visual_style_prompt": (
                "hand-painted watercolor architectural illustration, starry night academy floating in clouds, "
                "warm lantern light, crisp detail, clean composition"
            ),
            "map_negative_prompt": "modern cars, skyscrapers, neon billboards",
            "home_place_id": "dormitory",
            "default_spawn_room_id": "dorm_lounge",
            "user_bedroom_room_id": "dorm_my_room",
        },
        "overview": {
            "day_asset": None,
            "night_asset": None,
            "day_prompt": (
                "top-down aerial bird's-eye map illustration of a floating starry magic academy on cloud islands, "
                "daylight, stone bridges, dormitory tower, observatory dome, watercolor style, no humans, no text"
            ),
            "night_prompt": (
                "top-down aerial bird's-eye map illustration of a floating starry magic academy at night, "
                "glowing golden lantern windows, deep indigo starry sky, watercolor style, no humans, no text"
            ),
        },
        "places": [
            {
                "id": "dormitory",
                "name": "星辉宿舍",
                "description": "面向云海的石木双层宿舍，壁炉与落地窗常年亮着暖灯。",
                "category": "residential",
                "map_x": 24.0,
                "map_y": 32.0,
                "icon": "home",
                "sort_order": 1,
                "enabled": True,
                "cover_asset": None,
                "cover_prompt": "",
                "floors": [
                    {
                        "id": "1f",
                        "name": "一楼 · 公共区",
                        "sort_order": 1,
                        "floorplan_asset": None,
                        "floorplan_prompt": (
                            "2D top-down architectural cutaway floorplan of a cozy magic academy dormitory ground floor, "
                            "fireplace lounge and tea kitchen, watercolor blueprint, no humans, no text"
                        ),
                    },
                    {
                        "id": "2f",
                        "name": "二楼 · 寝室区",
                        "sort_order": 2,
                        "floorplan_asset": None,
                        "floorplan_prompt": (
                            "2D top-down architectural cutaway floorplan of a magic academy dormitory second floor, "
                            "three cozy private bedrooms with wooden corridor, watercolor blueprint, no humans, no text"
                        ),
                    },
                ],
                "rooms": [
                    {
                        "id": "dorm_lounge",
                        "floor_id": "1f",
                        "name": "壁炉休息室",
                        "description": "铺着星图地毯的公共起居室，长桌旁摆着红茶与手札。",
                        "room_role": "living",
                        "auto_schedule_excluded": False,
                        "room_x": 32.0,
                        "room_y": 50.0,
                        "icon": "sofa",
                        "sort_order": 1,
                        "enabled": True,
                        "bg_asset": None,
                        "bg_prompt": (
                            "cozy magic academy dormitory lounge interior, warm fireplace, starry carpet, "
                            "arched window overlooking clouds, watercolor illustration, no humans, no text"
                        ),
                    },
                    {
                        "id": "dorm_my_room",
                        "floor_id": "2f",
                        "name": "我的寝室",
                        "description": "属于你的独立寝室，窗台摆着黄铜星盘与书桌。",
                        "room_role": "user_bedroom",
                        "auto_schedule_excluded": False,
                        "room_x": 30.0,
                        "room_y": 35.0,
                        "icon": "bed",
                        "sort_order": 2,
                        "enabled": True,
                        "bg_asset": None,
                        "bg_prompt": (
                            "peaceful magic academy student bedroom interior, wooden desk by arched window, "
                            "brass astrolabe, warm lamp light, watercolor illustration, no humans, no text"
                        ),
                    },
                    {
                        "id": "dorm_char_room_1",
                        "floor_id": "2f",
                        "name": "东翼寝室",
                        "description": "采光极好的独立寝室，飘窗挂着风铃与星砂瓶。",
                        "room_role": "char_bedroom",
                        "auto_schedule_excluded": False,
                        "room_x": 70.0,
                        "room_y": 35.0,
                        "icon": "bed-double",
                        "sort_order": 3,
                        "enabled": True,
                        "bg_asset": None,
                        "bg_prompt": (
                            "sunlit magic academy private bedroom interior, bay window with glass star jars, "
                            "neat wooden bed and bookshelf, watercolor illustration, no humans, no text"
                        ),
                    },
                ],
            },
            {
                "id": "observatory",
                "name": "天文观测塔",
                "description": "学院最高处的圆顶观测台，夜里能清晰看见双月与流星雨。",
                "category": "academy",
                "map_x": 76.0,
                "map_y": 42.0,
                "icon": "sparkles",
                "sort_order": 2,
                "enabled": True,
                "cover_asset": None,
                "cover_prompt": "",
                "floors": [
                    {
                        "id": "1f",
                        "name": "观测穹顶层",
                        "sort_order": 1,
                        "floorplan_asset": None,
                        "floorplan_prompt": (
                            "2D top-down architectural cutaway floorplan of a circular astronomical observatory dome, "
                            "brass telescope deck and star chart table, watercolor blueprint, no humans, no text"
                        ),
                    }
                ],
                "rooms": [
                    {
                        "id": "observatory_dome",
                        "floor_id": "1f",
                        "name": "星象穹顶",
                        "description": "架着巨型黄铜望远镜的圆形观测台，星图在穹顶缓缓旋转。",
                        "room_role": "public",
                        "auto_schedule_excluded": False,
                        "room_x": 50.0,
                        "room_y": 48.0,
                        "icon": "telescope",
                        "sort_order": 1,
                        "enabled": True,
                        "bg_asset": None,
                        "bg_prompt": (
                            "grand fantasy astronomical observatory dome interior, brass telescope, "
                            "glowing celestial charts, open sky dome, watercolor illustration, no humans, no text"
                        ),
                    }
                ],
            },
        ],
        "worldbook_entries": [
            {
                "id": "wb_star_calendar",
                "name": "星轨学院日常守则",
                "content": "学院以星钟报时，晚间观测塔向全体师生开放，宿舍二楼寝室保持各自隐私。",
                "enabled": True,
                "trigger_mode": "constant",
                "keywords": [],
                "secondary_keys": [],
                "secondary_logic": "and_any",
                "scan_depth": 6,
                "insertion_slot": "static_prefix",
                "priority": 100,
                "scope_place_id": None,
                "scope_room_id": None,
            }
        ],
    }

    json_schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Tide Town World Pack (v1)",
        "type": "object",
        "required": ["format", "schema_version", "world", "places"],
        "properties": {
            "format": {"type": "string", "const": WORLD_PACK_FORMAT},
            "schema_version": {"type": "integer", "const": WORLD_PACK_SCHEMA_VERSION},
            "world": {
                "type": "object",
                "required": ["id", "name"],
                "properties": {
                    "id": {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,64}$", "description": "唯一英文 slug，不含双下划线 __"},
                    "name": {"type": "string", "minLength": 1, "maxLength": 64},
                    "badge_char": {"type": "string", "minLength": 1, "maxLength": 2, "default": "潮"},
                    "subtitle": {"type": "string", "maxLength": 120, "default": ""},
                    "genre_style": {"type": "string", "maxLength": 64, "default": "slice_of_life"},
                    "theme_key": {"type": "string", "enum": list(ALLOWED_THEME_KEYS), "default": "warm_paper"},
                    "world_prompt": {
                        "type": "string",
                        "maxLength": MAX_WORLD_PROMPT_CHARS,
                        "description": f"世界观设定文本，建议 300~1000 字以适配默认 {RECOMMENDED_WORLD_PROMPT_CHARS} 字槽位",
                    },
                    "visual_style_prompt": {"type": "string", "maxLength": 4000, "default": ""},
                    "map_negative_prompt": {"type": "string", "maxLength": 4000, "default": ""},
                    "home_place_id": {"type": ["string", "null"], "default": None},
                    "default_spawn_room_id": {"type": ["string", "null"], "default": None},
                    "user_bedroom_room_id": {"type": ["string", "null"], "default": None},
                    "time_of_day_override": {
                        "type": ["string", "null"],
                        "enum": [*sorted(ALLOWED_TIME_OVERRIDES), None],
                        "default": None,
                    },
                    "rules": {"type": "object", "default": {}},
                },
            },
            "overview": {
                "type": "object",
                "properties": {
                    "day_asset": {"type": ["string", "null"], "description": "相对路径 assets/... 或 data:image/...;base64,..."},
                    "night_asset": {"type": ["string", "null"], "description": "相对路径 assets/... 或 data:image/...;base64,..."},
                    "day_prompt": {"type": "string", "maxLength": 4000},
                    "night_prompt": {"type": "string", "maxLength": 4000},
                },
            },
            "places": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_PACK_PLACES,
                "items": {
                    "type": "object",
                    "required": ["id", "name"],
                    "properties": {
                        "id": {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,64}$"},
                        "name": {"type": "string", "minLength": 1, "maxLength": 64},
                        "description": {"type": "string", "maxLength": 4000, "default": ""},
                        "category": {
                            "type": "string",
                            "description": "推荐预设分类或 1~32 位小写 slug",
                            "examples": sorted(ALLOWED_PLACE_CATEGORIES),
                        },
                        "map_x": {"type": "number", "minimum": 0, "maximum": 100, "default": 50.0},
                        "map_y": {"type": "number", "minimum": 0, "maximum": 100, "default": 50.0},
                        "icon": {"type": ["string", "null"], "maxLength": 64},
                        "sort_order": {"type": "integer"},
                        "enabled": {"type": "boolean", "default": True},
                        "cover_asset": {"type": ["string", "null"]},
                        "cover_prompt": {"type": "string", "maxLength": 4000, "default": ""},
                        "floors": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": _MAX_PLACE_FLOORS,
                            "items": {
                                "type": "object",
                                "required": ["id", "name"],
                                "properties": {
                                    "id": {"type": "string", "pattern": "^[a-z0-9_-]{1,24}$"},
                                    "name": {"type": "string", "minLength": 1, "maxLength": 64},
                                    "sort_order": {"type": "integer"},
                                    "floorplan_asset": {"type": ["string", "null"]},
                                    "floorplan_prompt": {"type": "string", "maxLength": 4000, "default": ""},
                                },
                            },
                        },
                        "rooms": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["id", "name"],
                                "properties": {
                                    "id": {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,64}$"},
                                    "floor_id": {"type": "string", "pattern": "^[a-z0-9_-]{1,24}$"},
                                    "name": {"type": "string", "minLength": 1, "maxLength": 64},
                                    "description": {"type": "string", "maxLength": 4000, "default": ""},
                                    "room_role": {"type": "string", "enum": list(ALLOWED_ROOM_ROLES), "default": "general"},
                                    "auto_schedule_excluded": {"type": "boolean", "default": False},
                                    "room_x": {"type": "number", "minimum": 0, "maximum": 100, "default": 50.0},
                                    "room_y": {"type": "number", "minimum": 0, "maximum": 100, "default": 50.0},
                                    "icon": {"type": ["string", "null"], "maxLength": 64},
                                    "sort_order": {"type": "integer"},
                                    "enabled": {"type": "boolean", "default": True},
                                    "bg_asset": {"type": ["string", "null"]},
                                    "bg_prompt": {"type": "string", "maxLength": 4000, "default": ""},
                                },
                            },
                        },
                    },
                },
            },
            "worldbook_entries": {
                "type": "array",
                "maxItems": MAX_PACK_WORLDBOOK_ENTRIES,
                "items": {
                    "type": "object",
                    "required": ["name", "content"],
                    "properties": {
                        "id": {"type": ["string", "null"]},
                        "name": {"type": "string", "minLength": 1, "maxLength": 200},
                        "content": {"type": "string", "minLength": 1},
                        "enabled": {"type": "boolean", "default": True},
                        "trigger_mode": {"type": "string", "enum": sorted(_VALID_WB_TRIGGER_MODES), "default": "keyword"},
                        "keywords": {"type": "array", "items": {"type": "string"}},
                        "secondary_keys": {"type": "array", "items": {"type": "string"}},
                        "secondary_logic": {"type": "string", "enum": sorted(_VALID_WB_SECONDARY_LOGICS), "default": "and_any"},
                        "scan_depth": {"type": "integer", "minimum": 1, "maximum": 200, "default": 6},
                        "insertion_slot": {"type": "string", "enum": sorted(_VALID_WB_INSERTION_SLOTS)},
                        "priority": {"type": "integer", "minimum": -100000, "maximum": 100000, "default": 100},
                        "scope_place_id": {"type": ["string", "null"]},
                        "scope_room_id": {"type": ["string", "null"]},
                    },
                },
            },
        },
    }

    return {
        "format": WORLD_PACK_FORMAT,
        "schema_version": WORLD_PACK_SCHEMA_VERSION,
        "enums": {
            "theme_keys": list(ALLOWED_THEME_KEYS),
            "place_categories": sorted(ALLOWED_PLACE_CATEGORIES),
            "room_roles": list(ALLOWED_ROOM_ROLES),
            "time_of_day_overrides": sorted(ALLOWED_TIME_OVERRIDES),
            "trigger_modes": sorted(_VALID_WB_TRIGGER_MODES),
            "secondary_logics": sorted(_VALID_WB_SECONDARY_LOGICS),
            "insertion_slots": sorted(_VALID_WB_INSERTION_SLOTS),
        },
        "limits": {
            "max_zip_files": ZIP_MAX_FILES,
            "max_zip_total_bytes": ZIP_MAX_TOTAL_BYTES,
            "max_single_image_bytes": SINGLE_IMAGE_MAX_BYTES,
            "max_places": MAX_PACK_PLACES,
            "max_floors_per_place": _MAX_PLACE_FLOORS,
            "max_rooms": MAX_PACK_ROOMS,
            "max_worldbook_entries": MAX_PACK_WORLDBOOK_ENTRIES,
            "max_world_prompt_chars": MAX_WORLD_PROMPT_CHARS,
            "recommended_world_prompt_chars": RECOMMENDED_WORLD_PROMPT_CHARS,
        },
        "json_schema": json_schema,
        "example": minimal_example,
    }


def _resolve_pack_asset(
    ref: Any,
    *,
    field_path: str,
    asset_files: dict[str, bytes] | None,
    errors: list[dict[str, str]],
) -> tuple[bytes, str, str] | None:
    """Resolve an inline base64 data URI or ZIP-relative `assets/*` path into validated (bytes, mime, ext)."""
    if ref is None:
        return None
    if isinstance(ref, str) and not ref.strip():
        return None
    if not isinstance(ref, str):
        errors.append({"path": field_path, "message": "资产引用必须为字符串路径、data URI 或 null"})
        return None

    cleaned = ref.strip()
    if cleaned.startswith("data:"):
        m = _DATA_URI_RE.fullmatch(cleaned)
        if m is None:
            errors.append({"path": field_path, "message": "无效的图片 data URI（需符合 data:image/...;base64,...）"})
            return None
        b64_payload = re.sub(r"\s+", "", m.group(1))
        try:
            raw = base64.b64decode(b64_payload, validate=True)
        except (binascii.Error, ValueError):
            errors.append({"path": field_path, "message": "图片 base64 解码失败"})
            return None
        if not raw:
            errors.append({"path": field_path, "message": "内联图片数据为空"})
            return None
        if len(raw) > SINGLE_IMAGE_MAX_BYTES:
            errors.append(
                {
                    "path": field_path,
                    "message": f"单张图片超过上限（最大 {SINGLE_IMAGE_MAX_BYTES // (1024 * 1024)} MiB）",
                }
            )
            return None
        detected = detect_image_magic(raw)
        if detected is None:
            errors.append({"path": field_path, "message": "内联图片格式无效（仅支持 PNG/JPEG/WEBP/GIF）"})
            return None
        return raw, detected[0], detected[1]

    norm = _normalize_zip_rel_path(cleaned)
    if norm is None:
        errors.append({"path": field_path, "message": f"非法的资产相对路径（禁止绝对路径或 ..）：{cleaned}"})
        return None

    raw_bytes = (asset_files or {}).get(norm)
    if raw_bytes is None:
        errors.append({"path": field_path, "message": f"引用的资产文件未在上传包中找到：{norm}"})
        return None
    if not raw_bytes:
        errors.append({"path": field_path, "message": f"资产文件为空：{norm}"})
        return None
    if len(raw_bytes) > SINGLE_IMAGE_MAX_BYTES:
        errors.append(
            {
                "path": field_path,
                "message": f"资产文件超过单图上限（最大 {SINGLE_IMAGE_MAX_BYTES // (1024 * 1024)} MiB）：{norm}",
            }
        )
        return None
    detected = detect_image_magic(raw_bytes)
    if detected is None:
        errors.append({"path": field_path, "message": f"资产文件不是合法图片（仅支持 PNG/JPEG/WEBP/GIF）：{norm}"})
        return None
    return raw_bytes, detected[0], detected[1]


def _validate_world_name(value: Any) -> str:
    if not isinstance(value, str):
        raise AppError("ERR_INVALID_WORLD", "世界名称必须为字符串", status_code=400)
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 64:
        raise AppError("ERR_INVALID_WORLD", "世界名称必须为 1~64 字的非空字符串", status_code=400)
    return cleaned


def _validate_badge_char(value: Any, fallback_name: str = "潮") -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return fallback_name.strip()[0] if fallback_name.strip() else "潮"
    if not isinstance(value, str):
        raise AppError("ERR_INVALID_WORLD", "徽章字符 badge_char 必须为字符串", status_code=400)
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 2:
        raise AppError("ERR_INVALID_WORLD", "徽章字符 badge_char 必须为 1~2 个字符", status_code=400)
    return cleaned


def _validate_theme_key(value: Any) -> str:
    if not isinstance(value, str) or value.strip() not in _ALLOWED_THEME_KEY_SET:
        raise AppError(
            "ERR_INVALID_WORLD",
            f"不支持的主题皮肤 theme_key：{value}",
            status_code=400,
            detail={"allowed": list(ALLOWED_THEME_KEYS)},
        )
    return value.strip()


def _validate_text_field(value: Any, field_name: str, *, max_len: int, strip: bool = False) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise AppError("ERR_INVALID_WORLD", f"{field_name} 必须为字符串", status_code=400)
    out = value.strip() if strip else value
    if len(out) > max_len:
        raise AppError("ERR_INVALID_WORLD", f"{field_name} 长度不能超过 {max_len} 字符", status_code=400)
    return out


_TIMELINE_SEQ_HWM_CONFIG_KEY = "timeline_seq_hwm"


def _is_ordinary_shared_phone_row(
    *,
    channel: Any,
    room_key: Any,
    metadata_json: Any,
) -> bool:
    """Return True iff the row is an ordinary shared phone DM/group message without world/scene provenance."""
    shared_fn = getattr(_window_summary_mod, "is_ordinary_shared_phone_message", None)
    if callable(shared_fn):
        return bool(shared_fn(channel=channel, room_key=room_key, metadata=metadata_json))
    ch = str(channel or "").strip()
    if ch and ch != "phone":
        return False
    rk = str(room_key or "").strip()
    if rk != "phone:group" and not rk.startswith("phone:dm:"):
        return False
    if metadata_json is None:
        return True
    if isinstance(metadata_json, str):
        cleaned = metadata_json.strip()
        if not cleaned or cleaned == "null":
            return True
        try:
            parsed = json.loads(cleaned)
        except (TypeError, ValueError):
            return False
    elif isinstance(metadata_json, dict):
        parsed = metadata_json
    else:
        return False
    if not isinstance(parsed, dict):
        return False
    if str(parsed.get("world_id") or "").strip():
        return False
    if str(parsed.get("directed_scene_id") or "").strip():
        return False
    return True


async def _sync_timeline_seq_hwm_fallback_in_conn(conn: Any) -> int:
    """Lock monotonic `system_config['timeline_seq_hwm']` inside `conn` before deleting timeline rows."""
    persisted_hwm = 0
    try:
        async with conn.execute(
            "SELECT value_json FROM system_config WHERE key = ?",
            (_TIMELINE_SEQ_HWM_CONFIG_KEY,),
        ) as cur:
            row = await cur.fetchone()
        if row is not None and row["value_json"] is not None:
            parsed = json.loads(row["value_json"])
            if not isinstance(parsed, bool):
                persisted_hwm = max(0, int(parsed))
    except (sqlite3.OperationalError, TypeError, ValueError):
        persisted_hwm = 0

    candidates = [persisted_hwm]
    for sql in (
        "SELECT COALESCE(MAX(seq), 0) AS v FROM timeline_messages",
        "SELECT COALESCE(MAX(last_seen_seq), 0) AS v FROM character_read_cursors",
        "SELECT COALESCE(MAX(anchor_seq), 0) AS v FROM character_window_anchors",
    ):
        try:
            async with conn.execute(sql) as cur:
                r = await cur.fetchone()
            if r is not None and r["v"] is not None:
                candidates.append(max(0, int(r["v"])))
        except (sqlite3.OperationalError, TypeError, ValueError):
            pass

    try:
        async with conn.execute(
            "SELECT value_json FROM system_config WHERE key = 'phone_read_cursors'"
        ) as cur:
            crow = await cur.fetchone()
        if crow is not None and crow["value_json"]:
            parsed_cursors = json.loads(crow["value_json"])
            if isinstance(parsed_cursors, dict):
                for val in parsed_cursors.values():
                    if not isinstance(val, bool):
                        try:
                            candidates.append(max(0, int(val)))
                        except (TypeError, ValueError):
                            pass
    except (sqlite3.OperationalError, TypeError, ValueError):
        pass

    hwm = max(candidates)
    if hwm > persisted_hwm:
        try:
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                  value_json = excluded.value_json,
                  updated_at = excluded.updated_at
                """,
                (_TIMELINE_SEQ_HWM_CONFIG_KEY, json.dumps(hwm), utc_now_iso()),
            )
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc).lower():
                raise
    return hwm


async def _cleanup_deleted_world_timeline_messages_in_conn(
    conn: Any,
    world_id: str,
    *,
    db: Any = None,
) -> int:
    """Delete timeline_messages strictly owned by `world_id` before cascading places/scenes.

    - Locks monotonic `timeline_seq_hwm` BEFORE deleting rows so `MAX(seq)` can never regress.
    - Preserves all ordinary shared phone messages (`phone:dm:*` / `phone:group` without explicit
      `world_id` or `directed_scene_id`), even when their incidental `room_id` points into `world_id`
      (relying on FK `ON DELETE SET NULL` to clear `room_id` while retaining the message, bookmarks,
      and reply references).
    """
    wid = str(world_id or "").strip()
    if not wid:
        return 0

    # P1-R4-04: Lock monotonic timeline_seq_hwm BEFORE physically deleting rows.
    sync_hwm_fn = getattr(db, "sync_timeline_seq_hwm_in_conn", None) if db is not None else None
    if callable(sync_hwm_fn):
        await sync_hwm_fn(conn)
    else:
        await _sync_timeline_seq_hwm_fallback_in_conn(conn)

    target_msg_ids: set[int] = set()
    scene_ids: set[str] = set()

    # 1. Directed scenes belonging to `world_id`: peer phone messages & linked report messages.
    try:
        async with conn.execute(
            "SELECT scene_id, report_message_id FROM directed_scenes WHERE world_id = ?",
            (wid,),
        ) as cur:
            scene_rows = await cur.fetchall()
        for srow in scene_rows:
            sid = str(srow["scene_id"] or "").strip()
            if sid:
                scene_ids.add(sid)
            if srow["report_message_id"] is not None:
                target_msg_ids.add(int(srow["report_message_id"]))

        async with conn.execute(
            """
            SELECT id FROM timeline_messages
            WHERE room_key IN (
              SELECT 'phone:peer:' || scene_id
              FROM directed_scenes
              WHERE world_id = ?
            )
            """,
            (wid,),
        ) as cur:
            for mrow in await cur.fetchall():
                target_msg_ids.add(int(mrow["id"]))
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            logger.debug(
                "directed_scenes table unavailable during delete_world(%s): err_type=%s",
                wid,
                type(exc).__name__,
            )
        else:
            raise

    # 2. World-owned room / backstage messages currently bound to rooms belonging to `world_id`.
    #    P1-R4-01: Ordinary shared phone messages (`phone:dm:*` / `phone:group` without world/scene
    #    provenance) MUST NOT be deleted even when their incidental `room_id` points into `world_id`.
    preserved_shared_phone_count = 0
    try:
        async with conn.execute(
            """
            SELECT id, channel, room_key, metadata_json
            FROM timeline_messages
            WHERE room_id IN (
              SELECT r.id
              FROM rooms r
              JOIN town_places tp ON tp.id = r.place_id
              WHERE tp.world_id = ?
            )
            """,
            (wid,),
        ) as cur:
            for mrow in await cur.fetchall():
                if _is_ordinary_shared_phone_row(
                    channel=mrow["channel"],
                    room_key=mrow["room_key"],
                    metadata_json=mrow["metadata_json"],
                ):
                    preserved_shared_phone_count += 1
                    continue
                row_ch = str(mrow["channel"] or "").strip()
                row_rk = str(mrow["room_key"] or "").strip()
                if row_ch in ("in_person", "backstage") or row_rk.startswith(("room:", "backstage:")):
                    target_msg_ids.add(int(mrow["id"]))
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise

    if preserved_shared_phone_count > 0:
        logger.info(
            "Preserved %d ordinary shared phone message(s) with incidental room_id during delete_world(%s) "
            "(room_id will be nulled via FK ON DELETE SET NULL)",
            preserved_shared_phone_count,
            wid,
        )

    # 3. Messages carrying immutable `metadata.world_id == world_id` (or referencing a deleted scene
    #    belonging to `world_id`), including previously orphaned rooms/scenes and world-scoped reports.
    try:
        async with conn.execute(
            "SELECT id, metadata_json FROM timeline_messages WHERE metadata_json IS NOT NULL"
        ) as cur:
            meta_rows = await cur.fetchall()
        for mrow in meta_rows:
            raw_meta = mrow["metadata_json"]
            if not isinstance(raw_meta, str) or not raw_meta.strip():
                continue
            try:
                parsed = json.loads(raw_meta)
            except (TypeError, ValueError):
                continue
            if not isinstance(parsed, dict):
                continue
            meta_wid = str(parsed.get("world_id") or "").strip()
            meta_sid = str(parsed.get("directed_scene_id") or "").strip()
            if meta_wid == wid or (scene_ids and meta_sid in scene_ids):
                target_msg_ids.add(int(mrow["id"]))
    except sqlite3.OperationalError as exc:
        if "no such table" not in str(exc).lower():
            raise

    if not target_msg_ids:
        return 0

    deleted_total = 0
    sorted_ids = sorted(target_msg_ids)
    batch_size = 500
    for idx in range(0, len(sorted_ids), batch_size):
        chunk = sorted_ids[idx : idx + batch_size]
        placeholders = ",".join("?" for _ in chunk)
        cur = await conn.execute(
            f"DELETE FROM timeline_messages WHERE id IN ({placeholders})",
            tuple(chunk),
        )
        deleted_total += int(cur.rowcount or 0)

    if deleted_total > 0:
        logger.info(
            "Cleaned up %d world-owned timeline_messages row(s) during delete_world(%s)",
            deleted_total,
            wid,
        )
    return deleted_total


class WorldService:
    """Domain service for multi-world CRUD, atomic activation, and standard world-pack import/export."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        *,
        map_service: MapService | None = None,
        ws_hub: Any = None,
        transit_service: Any = None,
        tv_service: Any = None,
        directed_scene_service: Any = None,
        window_bridge_summary_service: Any = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.ws_hub = ws_hub
        self.transit_service = transit_service
        self.tv_service = tv_service
        self.directed_scene_service = directed_scene_service
        self.window_bridge_summary_service = window_bridge_summary_service
        self._activate_lock = asyncio.Lock()
        self.map_service = map_service or MapService(
            db=db,
            settings=settings,
            ws_hub=ws_hub,
            transit_service=transit_service,
            tv_service=tv_service,
        )

    async def _cancel_bridge_summaries_for_world(self, world_id: str) -> None:
        svc = getattr(self, "window_bridge_summary_service", None)
        if svc is None:
            return
        cancel_fn = getattr(svc, "cancel_in_flight_for_world", None)
        if not callable(cancel_fn):
            return
        try:
            res = cancel_fn(world_id)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "WorldService window_bridge_summary_service.cancel_in_flight_for_world failed (world_id=%s): err_type=%s",
                world_id,
                type(exc).__name__,
            )

    async def _cancel_directed_scenes_for_world(self, world_id: str, *, reason: str) -> None:
        svc = getattr(self, "directed_scene_service", None)
        if svc is None:
            return
        cancel_fn = getattr(svc, "cancel_scenes_for_world", None)
        if not callable(cancel_fn):
            return
        try:
            res = cancel_fn(world_id, reason=reason)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "WorldService directed_scene_service.cancel_scenes_for_world failed (world_id=%s, reason=%s): err_type=%s",
                world_id,
                reason,
                type(exc).__name__,
            )

    async def _notify_tv_world_switched(self, new_world_id: str) -> None:
        if self.tv_service is None:
            return
        hook = getattr(self.tv_service, "on_world_switched", None)
        if not callable(hook):
            return
        try:
            res = hook(new_world_id)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "WorldService tv_service.on_world_switched failed (world_id=%s): err_type=%s",
                new_world_id,
                type(exc).__name__,
            )

    @staticmethod
    def get_world_pack_schema() -> dict[str, Any]:
        return get_world_pack_schema()

    async def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.ws_hub is None:
            return
        try:
            res = self.ws_hub.broadcast(event_type, payload)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "WorldService failed to broadcast event=%s: err_type=%s",
                event_type,
                type(exc).__name__,
            )

    async def _serialize_world_row(
        self,
        row: Any,
        *,
        active_world_id: str,
        place_count: int = 0,
        room_count: int = 0,
        include_places: bool = False,
    ) -> dict[str, Any]:
        wid = str(row["id"])
        effective_map_config = await self.map_service.get_map_config(world_id=wid)
        rules = _safe_json_loads(row["rules_json"], {})
        data: dict[str, Any] = {
            "id": wid,
            "name": str(row["name"]),
            "badge_char": str(row["badge_char"] or "潮"),
            "subtitle": str(row["subtitle"] or ""),
            "genre_style": str(row["genre_style"] or "slice_of_life"),
            "theme_key": str(row["theme_key"] or "warm_paper"),
            "world_prompt": str(row["world_prompt"] or ""),
            "visual_style_prompt": str(row["visual_style_prompt"] or ""),
            "map_negative_prompt": str(row["map_negative_prompt"] or ""),
            "map_config": effective_map_config,
            "default_spawn_room_id": row["default_spawn_room_id"],
            "user_bedroom_room_id": row["user_bedroom_room_id"],
            "home_place_id": row["home_place_id"],
            "rules": rules,
            "is_builtin": bool(row["is_builtin"]),
            "is_active": wid == active_world_id,
            "sort_order": int(row["sort_order"]),
            "place_count": int(place_count),
            "room_count": int(room_count),
            "created_at": str(row["created_at"] or ""),
            "updated_at": str(row["updated_at"] or ""),
        }
        if include_places:
            places_payload = await self.map_service.list_places_with_rooms(
                include_disabled=True,
                world_id=wid,
            )
            data["places"] = places_payload["places"]
            data["place_count"] = len(places_payload["places"])
            data["room_count"] = sum(len(p.get("rooms", [])) for p in places_payload["places"])
        return data

    async def list_worlds(self) -> list[dict[str, Any]]:
        """List all worlds with place/room counts and active indicator."""
        active_wid = await get_active_world_id(self.db)
        rows = await self.db.fetchall(
            """
            SELECT id, name, badge_char, subtitle, genre_style, theme_key,
                   world_prompt, visual_style_prompt, map_negative_prompt, map_config_json,
                   default_spawn_room_id, user_bedroom_room_id, home_place_id,
                   rules_json, is_builtin, sort_order, created_at, updated_at
            FROM worlds
            ORDER BY is_builtin DESC, sort_order ASC, created_at ASC, id ASC
            """
        )
        count_rows = await self.db.fetchall(
            """
            SELECT tp.world_id,
                   COUNT(DISTINCT tp.id) AS place_count,
                   COUNT(DISTINCT r.id) AS room_count
            FROM town_places tp
            LEFT JOIN rooms r ON r.place_id = tp.id
            GROUP BY tp.world_id
            """
        )
        counts_by_wid = {
            str(c["world_id"]): (int(c["place_count"]), int(c["room_count"]))
            for c in count_rows
        }

        result: list[dict[str, Any]] = []
        for row in rows:
            wid = str(row["id"])
            p_cnt, r_cnt = counts_by_wid.get(wid, (0, 0))
            result.append(
                await self._serialize_world_row(
                    row,
                    active_world_id=active_wid,
                    place_count=p_cnt,
                    room_count=r_cnt,
                    include_places=False,
                )
            )
        return result

    async def get_world(self, world_id: str, *, include_places: bool = True) -> dict[str, Any]:
        """Fetch a single world with resolved map_config and (by default) nested places/floors/rooms."""
        row = await self.db.fetchone(
            """
            SELECT id, name, badge_char, subtitle, genre_style, theme_key,
                   world_prompt, visual_style_prompt, map_negative_prompt, map_config_json,
                   default_spawn_room_id, user_bedroom_room_id, home_place_id,
                   rules_json, is_builtin, sort_order, created_at, updated_at
            FROM worlds
            WHERE id = ?
            """,
            (world_id,),
        )
        if row is None:
            raise AppError(
                "ERR_WORLD_NOT_FOUND",
                f"世界不存在：{world_id}",
                status_code=404,
                detail={"world_id": world_id},
            )
        active_wid = await get_active_world_id(self.db)
        p_cnt, r_cnt = 0, 0
        if not include_places:
            c_row = await self.db.fetchone(
                """
                SELECT COUNT(DISTINCT tp.id) AS place_count,
                       COUNT(DISTINCT r.id) AS room_count
                FROM town_places tp
                LEFT JOIN rooms r ON r.place_id = tp.id
                WHERE tp.world_id = ?
                """,
                (world_id,),
            )
            if c_row is not None:
                p_cnt = int(c_row["place_count"] or 0)
                r_cnt = int(c_row["room_count"] or 0)

        return await self._serialize_world_row(
            row,
            active_world_id=active_wid,
            place_count=p_cnt,
            room_count=r_cnt,
            include_places=include_places,
        )

    async def get_active_world(self, *, include_places: bool = True) -> dict[str, Any]:
        """Return the currently active world (falling back to built-in tide_town if config is stale)."""
        active_wid = await get_active_world_id(self.db)
        try:
            return await self.get_world(active_wid, include_places=include_places)
        except AppError as exc:
            if exc.status_code == 404 and active_wid != BUILTIN_TIDE_TOWN_WORLD_ID:
                logger.warning(
                    "Active world_id=%r missing in worlds table; falling back to %r",
                    active_wid,
                    BUILTIN_TIDE_TOWN_WORLD_ID,
                )
                return await self.get_world(BUILTIN_TIDE_TOWN_WORLD_ID, include_places=include_places)
            raise

    async def create_world(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a new custom world entry."""
        if not isinstance(payload, dict):
            raise AppError("ERR_INVALID_WORLD", "请求体必须为 JSON 对象", status_code=400)

        raw_id = payload.get("id")
        if raw_id is not None and str(raw_id).strip():
            wid = _validate_world_id_safe(str(raw_id).strip())
        else:
            wid = f"world_{secrets.token_hex(4)}"

        clean_name = _validate_world_name(payload.get("name"))
        clean_badge = _validate_badge_char(payload.get("badge_char"), fallback_name=clean_name)
        clean_subtitle = _validate_text_field(payload.get("subtitle", ""), "subtitle", max_len=120, strip=True)
        clean_genre = _validate_text_field(
            payload.get("genre_style", "slice_of_life") or "slice_of_life",
            "genre_style",
            max_len=64,
            strip=True,
        )
        clean_theme = _validate_theme_key(payload.get("theme_key", "warm_paper"))
        # Preserve raw world_prompt verbatim without stripping user formatting
        clean_world_prompt = _validate_text_field(
            payload.get("world_prompt", ""),
            "world_prompt",
            max_len=MAX_WORLD_PROMPT_CHARS,
            strip=False,
        )
        clean_visual_prompt = _validate_text_field(
            payload.get("visual_style_prompt", ""),
            "visual_style_prompt",
            max_len=4_000,
            strip=False,
        )
        clean_neg_prompt = _validate_text_field(
            payload.get("map_negative_prompt", ""),
            "map_negative_prompt",
            max_len=4_000,
            strip=False,
        )

        raw_map_config = payload.get("map_config")
        if raw_map_config is None:
            map_cfg: dict[str, Any] = {}
        elif isinstance(raw_map_config, dict):
            map_cfg = dict(raw_map_config)
            if map_cfg.get("time_of_day_override") is not None and map_cfg["time_of_day_override"] not in ALLOWED_TIME_OVERRIDES:
                raise AppError(
                    "ERR_INVALID_WORLD",
                    f"不支持的天色覆盖值：{map_cfg['time_of_day_override']}",
                    status_code=400,
                )
        else:
            raise AppError("ERR_INVALID_WORLD", "map_config 必须为 JSON 对象", status_code=400)

        raw_rules = payload.get("rules")
        if raw_rules is None:
            rules_obj: dict[str, Any] = {}
        elif isinstance(raw_rules, dict):
            rules_obj = dict(raw_rules)
        else:
            raise AppError("ERR_INVALID_WORLD", "rules 必须为 JSON 对象", status_code=400)

        def _opt_ref(key: str) -> str | None:
            v = payload.get(key)
            if v is None:
                return None
            if not isinstance(v, str):
                raise AppError("ERR_INVALID_WORLD", f"{key} 必须为字符串或空值", status_code=400)
            s = v.strip()
            return s or None

        default_spawn = _opt_ref("default_spawn_room_id")
        user_bedroom = _opt_ref("user_bedroom_room_id")
        home_place = _opt_ref("home_place_id")

        raw_sort = payload.get("sort_order")
        if raw_sort is not None and (isinstance(raw_sort, bool) or not isinstance(raw_sort, int)):
            raise AppError("ERR_INVALID_WORLD", "sort_order 必须为整数", status_code=400)

        now = utc_now_iso()
        async with self.db.write_transaction() as conn:
            async with conn.execute("SELECT id FROM worlds WHERE id = ?", (wid,)) as cur:
                if await cur.fetchone() is not None:
                    raise AppError(
                        "ERR_WORLD_EXISTS",
                        f"世界 ID 已存在：{wid}",
                        status_code=409,
                        detail={"world_id": wid},
                    )

            if raw_sort is None:
                async with conn.execute("SELECT COALESCE(MAX(sort_order), 0) + 1 AS nxt FROM worlds") as cur:
                    srow = await cur.fetchone()
                    clean_sort = int(srow["nxt"]) if srow is not None else 1
            else:
                clean_sort = int(raw_sort)

            await conn.execute(
                """
                INSERT INTO worlds (
                  id, name, badge_char, subtitle, genre_style, theme_key,
                  world_prompt, visual_style_prompt, map_negative_prompt, map_config_json,
                  default_spawn_room_id, user_bedroom_room_id, home_place_id,
                  rules_json, is_builtin, sort_order, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    wid,
                    clean_name,
                    clean_badge,
                    clean_subtitle,
                    clean_genre,
                    clean_theme,
                    clean_world_prompt,
                    clean_visual_prompt,
                    clean_neg_prompt,
                    json.dumps(map_cfg, ensure_ascii=False),
                    default_spawn,
                    user_bedroom,
                    home_place,
                    json.dumps(rules_obj, ensure_ascii=False),
                    clean_sort,
                    now,
                    now,
                ),
            )

        world = await self.get_world(wid, include_places=True)
        await self._broadcast("world.updated", {"action": "created", "world_id": wid, "world": world})
        return world

    async def update_world(self, world_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        """Update mutable world metadata and sync system_config if this world is currently active."""
        if not isinstance(updates, dict) or not updates:
            raise AppError("ERR_INVALID_WORLD", "至少需要提供一个可更新字段", status_code=400)

        unknown = sorted(set(updates.keys()) - _WORLD_MUTABLE_FIELDS)
        if unknown:
            raise AppError(
                "ERR_INVALID_WORLD",
                f"包含不支持的世界字段：{', '.join(unknown)}",
                status_code=400,
                detail={"unknown_fields": unknown},
            )

        existing = await self.db.fetchone(
            "SELECT * FROM worlds WHERE id = ?",
            (world_id,),
        )
        if existing is None:
            raise AppError(
                "ERR_WORLD_NOT_FOUND",
                f"世界不存在：{world_id}",
                status_code=404,
                detail={"world_id": world_id},
            )

        validated: dict[str, Any] = {}
        new_world_prompt: str | None = None
        new_map_config: dict[str, Any] | None = None

        if "name" in updates:
            validated["name"] = _validate_world_name(updates["name"])
        if "badge_char" in updates:
            fallback_name = validated.get("name", str(existing["name"]))
            validated["badge_char"] = _validate_badge_char(updates["badge_char"], fallback_name=fallback_name)
        if "subtitle" in updates:
            validated["subtitle"] = _validate_text_field(updates["subtitle"], "subtitle", max_len=120, strip=True)
        if "genre_style" in updates:
            validated["genre_style"] = _validate_text_field(
                updates["genre_style"] or "slice_of_life", "genre_style", max_len=64, strip=True
            )
        if "theme_key" in updates:
            validated["theme_key"] = _validate_theme_key(updates["theme_key"])
        if "world_prompt" in updates:
            new_world_prompt = _validate_text_field(
                updates["world_prompt"], "world_prompt", max_len=MAX_WORLD_PROMPT_CHARS, strip=False
            )
            validated["world_prompt"] = new_world_prompt
        if "visual_style_prompt" in updates:
            validated["visual_style_prompt"] = _validate_text_field(
                updates["visual_style_prompt"], "visual_style_prompt", max_len=4_000, strip=False
            )
        if "map_negative_prompt" in updates:
            validated["map_negative_prompt"] = _validate_text_field(
                updates["map_negative_prompt"], "map_negative_prompt", max_len=4_000, strip=False
            )
        if "map_config" in updates:
            mc = updates["map_config"]
            if not isinstance(mc, dict):
                raise AppError("ERR_INVALID_WORLD", "map_config 必须为 JSON 对象", status_code=400)
            if (
                "time_of_day_override" in mc
                and mc["time_of_day_override"] is not None
                and mc["time_of_day_override"] not in ALLOWED_TIME_OVERRIDES
            ):
                raise AppError(
                    "ERR_INVALID_WORLD",
                    f"不支持的天色覆盖值：{mc['time_of_day_override']}",
                    status_code=400,
                )
            merged_mc = _safe_json_loads(existing["map_config_json"], {})
            merged_mc.update(mc)
            new_map_config = merged_mc
            validated["map_config_json"] = json.dumps(merged_mc, ensure_ascii=False)
        if "rules" in updates:
            if not isinstance(updates["rules"], dict):
                raise AppError("ERR_INVALID_WORLD", "rules 必须为 JSON 对象", status_code=400)
            validated["rules_json"] = json.dumps(updates["rules"], ensure_ascii=False)
        for ref_key in ("default_spawn_room_id", "user_bedroom_room_id", "home_place_id"):
            if ref_key in updates:
                val = updates[ref_key]
                if val is None:
                    validated[ref_key] = None
                elif isinstance(val, str):
                    validated[ref_key] = val.strip() or None
                else:
                    raise AppError("ERR_INVALID_WORLD", f"{ref_key} 必须为字符串或空值", status_code=400)
        if "sort_order" in updates:
            so = updates["sort_order"]
            if isinstance(so, bool) or not isinstance(so, int):
                raise AppError("ERR_INVALID_WORLD", "sort_order 必须为整数", status_code=400)
            validated["sort_order"] = so

        now = utc_now_iso()
        validated["updated_at"] = now
        set_clause = ", ".join(f"{col} = ?" for col in validated)

        async with self.db.write_transaction() as conn:
            await conn.execute(
                f"UPDATE worlds SET {set_clause} WHERE id = ?",
                [*validated.values(), world_id],
            )
            active_wid = await get_active_world_id(conn)
            if world_id == active_wid:
                if new_world_prompt is not None:
                    await conn.execute(
                        """
                        INSERT INTO system_config (key, value_json, updated_at)
                        VALUES ('town_world_prompt', ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                        """,
                        (json.dumps(new_world_prompt, ensure_ascii=False), now),
                    )
                if new_map_config is not None:
                    await conn.execute(
                        """
                        INSERT INTO system_config (key, value_json, updated_at)
                        VALUES ('town_map_config', ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                        """,
                        (json.dumps(new_map_config, ensure_ascii=False), now),
                    )

        world = await self.get_world(world_id, include_places=True)
        await self._broadcast("world.updated", {"action": "updated", "world_id": world_id, "world": world})
        return world

    async def delete_world(self, world_id: str) -> dict[str, Any]:
        """Delete a non-builtin, non-active world, cascading places/rooms/worldbook/profiles and removing disk assets."""
        row = await self.db.fetchone(
            "SELECT id, is_builtin FROM worlds WHERE id = ?",
            (world_id,),
        )
        if row is None:
            raise AppError(
                "ERR_WORLD_NOT_FOUND",
                f"世界不存在：{world_id}",
                status_code=404,
                detail={"world_id": world_id},
            )
        if world_id == BUILTIN_TIDE_TOWN_WORLD_ID or bool(row["is_builtin"]):
            raise AppError(
                "ERR_WORLD_BUILTIN_PROTECTED",
                "内置世界（潮汐小镇）不可删除",
                status_code=400,
                detail={"world_id": world_id},
            )

        active_wid = await get_active_world_id(self.db)
        if world_id == active_wid:
            raise AppError(
                "ERR_WORLD_ACTIVE_PROTECTED",
                "当前激活的世界不可删除，请先切换到其他世界",
                status_code=400,
                detail={"world_id": world_id},
            )

        await self._cancel_directed_scenes_for_world(world_id, reason="世界已删除")

        async with self.db.write_transaction() as conn:
            # Re-verify inside lock to prevent TOCTOU race with concurrent activation
            if await get_active_world_id(conn) == world_id:
                raise AppError(
                    "ERR_WORLD_ACTIVE_PROTECTED",
                    "当前激活的世界不可删除，请先切换到其他世界",
                    status_code=400,
                    detail={"world_id": world_id},
                )
            bump_world_switch_generation(self.db)
            # P1-R3-04: Atomically purge bridge summaries & bump invalidation gens for this world
            # and clean world-owned timeline messages so same-ID world recreation can never resurrect them.
            await invalidate_bridge_summaries_for_world_in_conn(conn, world_id)
            await _cleanup_deleted_world_timeline_messages_in_conn(conn, world_id, db=self.db)
            try:
                await conn.execute("DELETE FROM directed_scenes WHERE world_id = ?", (world_id,))
            except sqlite3.OperationalError as exc:
                if "no such table" in str(exc).lower():
                    logger.debug(
                        "directed_scenes table unavailable during delete_world(%s): err_type=%s",
                        world_id,
                        type(exc).__name__,
                    )
                else:
                    raise
            await conn.execute("DELETE FROM worldbook_entries WHERE scope_world_id = ?", (world_id,))
            await conn.execute("DELETE FROM town_places WHERE world_id = ?", (world_id,))
            await conn.execute("DELETE FROM character_world_profiles WHERE world_id = ?", (world_id,))
            await conn.execute("DELETE FROM worlds WHERE id = ?", (world_id,))
            bump_world_switch_generation(self.db)
        bump_world_switch_generation(self.db)

        await self._cancel_bridge_summaries_for_world(world_id)

        # Clean up isolated asset directory safely (never touches tide_town or root map_assets_dir)
        try:
            world_dir = _world_asset_dir(self.settings, world_id)
            root = self.settings.map_assets_dir.resolve()
            if world_dir.resolve().parent == root and world_dir.exists():
                shutil.rmtree(world_dir, ignore_errors=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to clean asset dir for deleted world=%s: err_type=%s",
                world_id,
                type(exc).__name__,
            )

        await self._broadcast("world.updated", {"action": "deleted", "world_id": world_id})
        return {"deleted": True, "id": world_id}

    async def _cancel_all_in_flight_walks(self) -> int:
        """Safely cancel all in-flight walking transits before switching worlds."""
        transit = self.transit_service
        if transit is None:
            return 0
        cancelled = 0
        try:
            cancel_all_fn = getattr(transit, "cancel_all", None)
            if callable(cancel_all_fn):
                res = cancel_all_fn()
                if inspect.isawaitable(res):
                    await res
                return 0
            get_all_fn = getattr(transit, "get_all_transits", None)
            cancel_fn = getattr(transit, "cancel_walk", None)
            if callable(get_all_fn) and callable(cancel_fn):
                active_map = get_all_fn()
                if isinstance(active_map, dict):
                    for cid in list(active_map.keys()):
                        res = cancel_fn(cid)
                        if inspect.isawaitable(res):
                            await res
                        cancelled += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "WorldService failed while cancelling in-flight walks: err_type=%s",
                type(exc).__name__,
            )
        return cancelled

    async def _begin_world_switch(self) -> bool:
        """Enter transit world-switch barrier if supported; fallback to _cancel_all_in_flight_walks."""
        transit = self.transit_service
        if transit is None:
            return False
        begin_fn = getattr(transit, "begin_world_switch", None)
        if callable(begin_fn):
            try:
                res = begin_fn()
                if inspect.isawaitable(res):
                    await res
                return True
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "WorldService begin_world_switch failed: err_type=%s",
                    type(exc).__name__,
                )
                return False
        await self._cancel_all_in_flight_walks()
        return False

    def _end_world_switch(self) -> None:
        """Leave transit world-switch barrier safely."""
        transit = self.transit_service
        if transit is None:
            return
        end_fn = getattr(transit, "end_world_switch", None)
        if callable(end_fn):
            try:
                end_fn()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "WorldService end_world_switch failed: err_type=%s",
                    type(exc).__name__,
                )

    async def activate_world(self, world_id: str, *, force_rebalance: bool = False) -> dict[str, Any]:
        """Atomically switch active world (or force-rebalance characters in-place after overwrite) and broadcast."""
        # T49: Serialize end-to-end world activation + world.switched publish to prevent reversed WS/DB order.
        async with self._activate_lock:
            return await self._activate_world_locked(world_id, force_rebalance=force_rebalance)

    async def _activate_world_locked(self, world_id: str, *, force_rebalance: bool = False) -> dict[str, Any]:
        target_exists = await self.db.fetchone("SELECT id FROM worlds WHERE id = ?", (world_id,))
        if target_exists is None:
            raise AppError(
                "ERR_WORLD_NOT_FOUND",
                f"目标世界不存在：{world_id}",
                status_code=404,
                detail={"world_id": world_id},
            )

        # Step 2 (pre-tx): Bump generation and enter world-switch barrier, cancelling in-flight walks & old-world scenes
        bump_world_switch_generation(self.db)
        world_switch_entered = await self._begin_world_switch()
        try:
            pre_old_world_id = await get_active_world_id(self.db)
            cancelled_directed_world_id: str | None = None
            if pre_old_world_id != world_id:
                await self._cancel_directed_scenes_for_world(pre_old_world_id, reason="已切换世界")
                cancelled_directed_world_id = pre_old_world_id

            now = utc_now_iso()
            old_world_id = BUILTIN_TIDE_TOWN_WORLD_ID
            target_spawn_room_id: str | None = None

            async with self.db.write_transaction() as conn:
                old_world_id = await get_active_world_id(conn)
                async with conn.execute("SELECT * FROM worlds WHERE id = ?", (world_id,)) as cur:
                    target_world = await cur.fetchone()
                if target_world is None:
                    raise AppError(
                        "ERR_WORLD_NOT_FOUND",
                        f"目标世界不存在：{world_id}",
                        status_code=404,
                        detail={"world_id": world_id},
                    )

                # Query target world's enabled rooms (ordered by place sort_order, room sort_order)
                async with conn.execute(
                    """
                    SELECT r.id, r.place_id, r.room_role, r.auto_schedule_excluded
                    FROM rooms r
                    JOIN town_places tp ON tp.id = r.place_id
                    WHERE tp.world_id = ? AND r.enabled = 1 AND tp.enabled = 1
                    ORDER BY tp.sort_order ASC, r.sort_order ASC, r.id ASC
                    """,
                    (world_id,),
                ) as cur:
                    target_rooms = await cur.fetchall()
                target_room_ids = {str(r["id"]) for r in target_rooms}

                raw_default_spawn = target_world["default_spawn_room_id"]
                resolved_spawn_room_id: str | None
                if isinstance(raw_default_spawn, str) and raw_default_spawn in target_room_ids:
                    resolved_spawn_room_id = raw_default_spawn
                else:
                    living_room = next((str(r["id"]) for r in target_rooms if str(r["room_role"]) == "living"), None)
                    if living_room is not None:
                        resolved_spawn_room_id = living_room
                    elif target_rooms:
                        resolved_spawn_room_id = str(target_rooms[0]["id"])
                    else:
                        resolved_spawn_room_id = None

                # Step 1: Snapshot all characters' current position & routine into old world's character_world_profiles.
                # When force_rebalance=True with old_world_id == world_id (e.g. overwrite of active world),
                # skip snapshotting so nulled-out character_states do not clobber target profiles.
                is_world_change = old_world_id != world_id
                should_rebalance = is_world_change or force_rebalance
                if is_world_change:
                    async with conn.execute("SELECT id FROM worlds WHERE id = ?", (old_world_id,)) as cur:
                        old_world_exists = (await cur.fetchone()) is not None

                    if old_world_exists:
                        async with conn.execute(
                            """
                            SELECT r.id
                            FROM rooms r
                            JOIN town_places tp ON tp.id = r.place_id
                            WHERE tp.world_id = ?
                            """,
                            (old_world_id,),
                        ) as cur:
                            old_world_room_ids = {str(r["id"]) for r in await cur.fetchall()}

                        async with conn.execute(
                            """
                            SELECT c.id AS character_id, c.default_routine_json, cs.room_id
                            FROM characters c
                            LEFT JOIN character_states cs ON cs.character_id = c.id
                            """
                        ) as cur:
                            old_char_rows = await cur.fetchall()

                        for crow in old_char_rows:
                            cid = str(crow["character_id"])
                            cur_rid = str(crow["room_id"]) if crow["room_id"] else None
                            snap_room = cur_rid if cur_rid in old_world_room_ids else None
                            routine = _safe_json_loads(crow["default_routine_json"], {})
                            raw_bed = routine.get("bedroom_room_id")
                            snap_bed = raw_bed.strip() if isinstance(raw_bed, str) and raw_bed.strip() in old_world_room_ids else None
                            raw_favs = routine.get("favorite_rooms")
                            snap_favs: list[str] = []
                            if isinstance(raw_favs, list):
                                seen: set[str] = set()
                                for item in raw_favs:
                                    if isinstance(item, str) and item.strip() in old_world_room_ids and item.strip() not in seen:
                                        seen.add(item.strip())
                                        snap_favs.append(item.strip())

                            await conn.execute(
                                """
                                INSERT INTO character_world_profiles
                                  (character_id, world_id, room_id, bedroom_room_id, favorite_rooms_json, updated_at)
                                VALUES (?, ?, ?, ?, ?, ?)
                                ON CONFLICT(character_id, world_id) DO UPDATE SET
                                  room_id = excluded.room_id,
                                  bedroom_room_id = excluded.bedroom_room_id,
                                  favorite_rooms_json = excluded.favorite_rooms_json,
                                  updated_at = excluded.updated_at
                                """,
                                (
                                    cid,
                                    old_world_id,
                                    snap_room,
                                    snap_bed,
                                    json.dumps(snap_favs, ensure_ascii=False),
                                    now,
                                ),
                            )

                # Step 3: Switch system_config (active_world_id, town_world_prompt, town_map_config, user_room_id)
                target_map_cfg = _safe_json_loads(target_world["map_config_json"], {})
                next_user_room_id = resolved_spawn_room_id
                if not should_rebalance:
                    async with conn.execute("SELECT value_json FROM system_config WHERE key = 'user_room_id'") as cur:
                        urow = await cur.fetchone()
                    if urow is not None and urow["value_json"]:
                        try:
                            cur_user_room = json.loads(urow["value_json"])
                            if isinstance(cur_user_room, str) and cur_user_room in target_room_ids:
                                next_user_room_id = cur_user_room
                        except (TypeError, ValueError):
                            pass
                target_spawn_room_id = next_user_room_id

                bump_world_switch_generation(self.db)
                for cfg_key, cfg_val in (
                    ("active_world_id", world_id),
                    ("town_world_prompt", str(target_world["world_prompt"] or "")),
                    ("town_map_config", target_map_cfg),
                    ("user_room_id", next_user_room_id),
                ):
                    await conn.execute(
                        """
                        INSERT INTO system_config (key, value_json, updated_at)
                        VALUES (?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                        """,
                        (cfg_key, json.dumps(cfg_val, ensure_ascii=False), now),
                    )
                bump_world_switch_generation(self.db)

                # Step 4: Restore target world character_world_profiles (or re-place characters into target world)
                if should_rebalance:
                    async with conn.execute(
                        """
                        SELECT character_id, room_id, bedroom_room_id, favorite_rooms_json
                        FROM character_world_profiles
                        WHERE world_id = ?
                        """,
                        (world_id,),
                    ) as cur:
                        existing_profiles = {str(p["character_id"]): p for p in await cur.fetchall()}

                    char_bedrooms = [
                        str(r["id"]) for r in target_rooms if str(r["room_role"]) == "char_bedroom"
                    ]
                    char_bedroom_set = set(char_bedrooms)
                    claimed_bedrooms: set[str] = set()
                    for prof in existing_profiles.values():
                        pbed = prof["bedroom_room_id"]
                        if isinstance(pbed, str) and pbed in target_room_ids:
                            claimed_bedrooms.add(pbed)

                    async with conn.execute(
                        """
                        SELECT c.id AS character_id, c.default_routine_json,
                               cs.character_id AS has_state, cs.sleep_state
                        FROM characters c
                        LEFT JOIN character_states cs ON cs.character_id = c.id
                        ORDER BY c.sort_order ASC, c.id ASC
                        """
                    ) as cur:
                        all_chars = await cur.fetchall()

                    # On same-world force_rebalance (e.g. after active-world overwrite where FK ON DELETE SET NULL
                    # cleared character_world_profiles.bedroom_room_id), preserve still-valid char_bedroom IDs first.
                    recovered_bedrooms: dict[str, str] = {}
                    if force_rebalance and not is_world_change:
                        for crow in all_chars:
                            cid = str(crow["character_id"])
                            prof = existing_profiles.get(cid)
                            if (
                                prof is not None
                                and isinstance(prof["bedroom_room_id"], str)
                                and prof["bedroom_room_id"] in target_room_ids
                            ):
                                continue
                            routine = _safe_json_loads(crow["default_routine_json"], {})
                            raw_bed = routine.get("bedroom_room_id")
                            if isinstance(raw_bed, str):
                                cand_bed = raw_bed.strip()
                                if cand_bed in char_bedroom_set and cand_bed not in claimed_bedrooms:
                                    claimed_bedrooms.add(cand_bed)
                                    recovered_bedrooms[cid] = cand_bed

                    for crow in all_chars:
                        cid = str(crow["character_id"])
                        sleep_state = str(crow["sleep_state"] or "awake")
                        prof = existing_profiles.get(cid)

                        next_bedroom: str | None = None
                        if prof is not None and isinstance(prof["bedroom_room_id"], str) and prof["bedroom_room_id"] in target_room_ids:
                            next_bedroom = str(prof["bedroom_room_id"])
                        elif cid in recovered_bedrooms:
                            next_bedroom = recovered_bedrooms[cid]
                        else:
                            free_bed = next((b for b in char_bedrooms if b not in claimed_bedrooms), None)
                            if free_bed is not None:
                                claimed_bedrooms.add(free_bed)
                                next_bedroom = free_bed

                        next_favs: list[str] = []
                        if prof is not None:
                            raw_favs = _safe_json_loads(prof["favorite_rooms_json"], [])
                            seen_favs: set[str] = set()
                            for item in raw_favs:
                                if isinstance(item, str) and item in target_room_ids and item not in seen_favs:
                                    seen_favs.add(item)
                                    next_favs.append(item)

                        next_room: str | None = None
                        if prof is not None and isinstance(prof["room_id"], str) and prof["room_id"] in target_room_ids:
                            next_room = str(prof["room_id"])
                        elif sleep_state == "asleep" and next_bedroom is not None:
                            next_room = next_bedroom
                        else:
                            next_room = resolved_spawn_room_id

                        await conn.execute(
                            """
                            INSERT INTO character_world_profiles
                              (character_id, world_id, room_id, bedroom_room_id, favorite_rooms_json, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            ON CONFLICT(character_id, world_id) DO UPDATE SET
                              room_id = excluded.room_id,
                              bedroom_room_id = excluded.bedroom_room_id,
                              favorite_rooms_json = excluded.favorite_rooms_json,
                              updated_at = excluded.updated_at
                            """,
                            (
                                cid,
                                world_id,
                                next_room,
                                next_bedroom,
                                json.dumps(next_favs, ensure_ascii=False),
                                now,
                            ),
                        )

                        if crow["has_state"] is not None:
                            await conn.execute(
                                "UPDATE character_states SET room_id = ?, updated_at = ? WHERE character_id = ?",
                                (next_room, now, cid),
                            )
                        elif next_room is not None:
                            await conn.execute(
                                """
                                INSERT INTO character_states
                                  (character_id, room_id, activity_text, activity_basis, sleep_state, mood_updated_at, updated_at)
                                VALUES (?, ?, '', 'planned', 'awake', ?, ?)
                                """,
                                (cid, next_room, now, now),
                            )

                        routine = _safe_json_loads(crow["default_routine_json"], {})
                        routine["bedroom_room_id"] = next_bedroom
                        routine["favorite_rooms"] = next_favs
                        await conn.execute(
                            "UPDATE characters SET default_routine_json = ?, updated_at = ? WHERE id = ?",
                            (json.dumps(routine, ensure_ascii=False), now, cid),
                        )

                    # Reset today's (and future) unlocked schedule_slots so planner regenerates cleanly for the new world
                    tz_name = self.settings.system_timezone
                    async with conn.execute("SELECT value_json FROM system_config WHERE key = 'system_timezone'") as cur:
                        tz_row = await cur.fetchone()
                    if tz_row is not None and tz_row["value_json"]:
                        try:
                            parsed_tz = json.loads(tz_row["value_json"])
                            if isinstance(parsed_tz, str) and parsed_tz.strip():
                                tz_name = parsed_tz.strip()
                        except (TypeError, ValueError):
                            pass
                    try:
                        tz = ZoneInfo(tz_name)
                    except ZoneInfoNotFoundError:
                        tz = ZoneInfo("Asia/Shanghai")
                    today_str = datetime.now(timezone.utc).astimezone(tz).strftime("%Y-%m-%d")
                    await conn.execute(
                        "DELETE FROM schedule_slots WHERE local_date >= ? AND locked_by_user = 0",
                        (today_str,),
                    )
                    if is_world_change:
                        try:
                            await conn.execute(
                                """
                                UPDATE directed_scenes
                                SET status = 'cancelled', error = '已切换世界', updated_at = ?
                                WHERE world_id = ? AND status IN ('waiting', 'running')
                                """,
                                (now, old_world_id),
                            )
                        except sqlite3.OperationalError as exc:
                            if "no such table" in str(exc).lower():
                                logger.debug(
                                    "directed_scenes table unavailable during activate_world(%s): err_type=%s",
                                    world_id,
                                    type(exc).__name__,
                                )
                            else:
                                raise
                bump_world_switch_generation(self.db)
            bump_world_switch_generation(self.db)

            # Step 4.5: Immediately clean up any TV sessions & concurrent old-world directed scenes
            if old_world_id != world_id and old_world_id != cancelled_directed_world_id:
                await self._cancel_directed_scenes_for_world(old_world_id, reason="已切换世界")
            await self._notify_tv_world_switched(world_id)
        finally:
            if world_switch_entered:
                self._end_world_switch()

        # Step 5: Broadcast world.switched event (guarded by latest DB active_world_id under _activate_lock)
        full_world = await self.get_world(world_id, include_places=True)
        world_summary = {
            "id": full_world["id"],
            "name": full_world["name"],
            "badge_char": full_world["badge_char"],
            "subtitle": full_world["subtitle"],
            "theme_key": full_world["theme_key"],
            "genre_style": full_world["genre_style"],
            "visual_style_prompt": full_world["visual_style_prompt"],
            "home_place_id": full_world["home_place_id"],
            "default_spawn_room_id": full_world["default_spawn_room_id"],
            "user_bedroom_room_id": full_world["user_bedroom_room_id"],
            "is_builtin": full_world["is_builtin"],
        }
        latest_active_wid = await get_active_world_id(self.db)
        if latest_active_wid == world_id:
            await self._broadcast(
                "world.switched",
                {
                    "previous_world_id": old_world_id,
                    "world_id": world_id,
                    "world": world_summary,
                    "user_room_id": target_spawn_room_id,
                    "map_config": full_world["map_config"],
                },
            )
        return {
            "activated": True,
            "previous_world_id": old_world_id,
            "world_id": world_id,
            "user_room_id": target_spawn_room_id,
            "world": full_world,
        }

    # -----------------------------------------------------------------------
    # Standard World-Pack Import / Export
    # -----------------------------------------------------------------------

    async def import_world_pack(
        self,
        payload_dict: Any,
        *,
        asset_files: dict[str, bytes] | None = None,
        dry_run: bool = False,
        activate: bool = False,
        overwrite_world_id: str | None = None,
    ) -> dict[str, Any]:
        """Validate and atomically import a `tide-town-world-pack` (v1) JSON or ZIP payload with ID conflict remapping."""
        errors: list[dict[str, str]] = []
        warnings: list[dict[str, str]] = []
        id_remaps: dict[str, dict[str, str]] = {
            "places": {},
            "rooms": {},
            "worldbook_entries": {},
        }

        if not isinstance(payload_dict, dict):
            errors.append({"path": "$", "message": "地图包顶层必须为 JSON 对象"})
            return self._finish_invalid_pack(errors, warnings, id_remaps, dry_run=dry_run)

        fmt = payload_dict.get("format")
        if fmt != WORLD_PACK_FORMAT:
            errors.append(
                {
                    "path": "format",
                    "message": f"format 必须为 {WORLD_PACK_FORMAT!r}（当前为 {fmt!r}）",
                }
            )

        ver = payload_dict.get("schema_version")
        if isinstance(ver, bool) or ver != WORLD_PACK_SCHEMA_VERSION:
            errors.append(
                {
                    "path": "schema_version",
                    "message": f"schema_version 必须为整数 {WORLD_PACK_SCHEMA_VERSION}（当前为 {ver!r}）",
                }
            )

        world_obj = payload_dict.get("world")
        if not isinstance(world_obj, dict):
            errors.append({"path": "world", "message": "缺少 world 对象"})
            world_obj = {}

        # Determine & validate target_world_id
        target_world_id = ""
        is_overwrite = False
        if overwrite_world_id is not None and str(overwrite_world_id).strip():
            clean_ow = str(overwrite_world_id).strip()
            if clean_ow == BUILTIN_TIDE_TOWN_WORLD_ID:
                errors.append({"path": "overwrite_world_id", "message": "禁止覆盖内置世界潮汐小镇（tide_town）"})
            else:
                try:
                    target_world_id = _validate_world_id_safe(clean_ow)
                    is_overwrite = True
                except AppError as exc:
                    errors.append({"path": "overwrite_world_id", "message": exc.message})
        else:
            raw_wid = world_obj.get("id")
            if not isinstance(raw_wid, str) or not raw_wid.strip():
                errors.append({"path": "world.id", "message": "world.id 必须为非空英文 slug"})
            else:
                try:
                    target_world_id = _validate_world_id_safe(raw_wid.strip())
                except AppError as exc:
                    errors.append({"path": "world.id", "message": exc.message})

        existing_world_row = None
        if target_world_id:
            existing_world_row = await self.db.fetchone(
                "SELECT id, is_builtin FROM worlds WHERE id = ?",
                (target_world_id,),
            )
            if existing_world_row is not None:
                if bool(existing_world_row["is_builtin"]) or target_world_id == BUILTIN_TIDE_TOWN_WORLD_ID:
                    errors.append({"path": "world.id", "message": "不能使用或覆盖内置世界 ID：tide_town"})
                elif not is_overwrite:
                    errors.append(
                        {
                            "path": "world.id",
                            "message": f"世界 ID '{target_world_id}' 已存在，请更换 world.id 或传入 overwrite_world_id={target_world_id}",
                        }
                    )

        # Validate world fields
        raw_name = world_obj.get("name")
        world_name = ""
        if not isinstance(raw_name, str) or not raw_name.strip() or len(raw_name.strip()) > 64:
            errors.append({"path": "world.name", "message": "world.name 必须为 1~64 字的非空字符串"})
        else:
            world_name = raw_name.strip()

        raw_badge = world_obj.get("badge_char")
        if raw_badge is None or (isinstance(raw_badge, str) and not raw_badge.strip()):
            badge_char = world_name[0] if world_name else "世"
        elif isinstance(raw_badge, str) and 1 <= len(raw_badge.strip()) <= 2:
            badge_char = raw_badge.strip()
        else:
            errors.append({"path": "world.badge_char", "message": "world.badge_char 必须为 1~2 个字符"})
            badge_char = "世"

        raw_subtitle = world_obj.get("subtitle", "")
        if raw_subtitle is None:
            subtitle = ""
        elif isinstance(raw_subtitle, str) and len(raw_subtitle.strip()) <= 120:
            subtitle = raw_subtitle.strip()
        else:
            errors.append({"path": "world.subtitle", "message": "world.subtitle 必须为不超过 120 字的字符串"})
            subtitle = ""

        raw_genre = world_obj.get("genre_style", "slice_of_life")
        if raw_genre is None or (isinstance(raw_genre, str) and not raw_genre.strip()):
            genre_style = "slice_of_life"
        elif isinstance(raw_genre, str) and len(raw_genre.strip()) <= 64:
            genre_style = raw_genre.strip()
        else:
            errors.append({"path": "world.genre_style", "message": "world.genre_style 必须为不超过 64 字的字符串"})
            genre_style = "slice_of_life"

        raw_theme = world_obj.get("theme_key", "warm_paper")
        if raw_theme is None or (isinstance(raw_theme, str) and not raw_theme.strip()):
            theme_key = "warm_paper"
        elif isinstance(raw_theme, str) and raw_theme.strip() in _ALLOWED_THEME_KEY_SET:
            theme_key = raw_theme.strip()
        else:
            errors.append(
                {
                    "path": "world.theme_key",
                    "message": f"world.theme_key 不合法（允许：{', '.join(ALLOWED_THEME_KEYS)}）",
                }
            )
            theme_key = "warm_paper"

        raw_world_prompt = world_obj.get("world_prompt", "")
        if raw_world_prompt is None:
            world_prompt = ""
        elif isinstance(raw_world_prompt, str) and len(raw_world_prompt) <= MAX_WORLD_PROMPT_CHARS:
            world_prompt = raw_world_prompt
            if len(world_prompt) > RECOMMENDED_WORLD_PROMPT_CHARS:
                warnings.append(
                    {
                        "path": "world.world_prompt",
                        "message": f"world_prompt 长度为 {len(world_prompt)} 字，超过默认槽位推荐上限 {RECOMMENDED_WORLD_PROMPT_CHARS} 字，对话时尾部可能被截断",
                    }
                )
        else:
            errors.append(
                {
                    "path": "world.world_prompt",
                    "message": f"world.world_prompt 必须为不超过 {MAX_WORLD_PROMPT_CHARS} 字的字符串",
                }
            )
            world_prompt = ""

        visual_style_prompt = ""
        raw_vs = world_obj.get("visual_style_prompt", "")
        if raw_vs is not None:
            if isinstance(raw_vs, str) and len(raw_vs) <= 4_000:
                visual_style_prompt = raw_vs
            else:
                errors.append({"path": "world.visual_style_prompt", "message": "visual_style_prompt 不能超过 4000 字"})

        map_negative_prompt = ""
        raw_neg = world_obj.get("map_negative_prompt", "")
        if raw_neg is not None:
            if isinstance(raw_neg, str) and len(raw_neg) <= 4_000:
                map_negative_prompt = raw_neg
            else:
                errors.append({"path": "world.map_negative_prompt", "message": "map_negative_prompt 不能超过 4000 字"})

        tod_override = world_obj.get("time_of_day_override")
        if tod_override is not None:
            if not isinstance(tod_override, str) or tod_override not in ALLOWED_TIME_OVERRIDES:
                errors.append(
                    {
                        "path": "world.time_of_day_override",
                        "message": f"time_of_day_override 必须为 null 或 {sorted(ALLOWED_TIME_OVERRIDES)} 之一",
                    }
                )
                tod_override = None

        raw_rules = world_obj.get("rules", {})
        if raw_rules is None:
            rules_obj: dict[str, Any] = {}
        elif isinstance(raw_rules, dict):
            rules_obj = dict(raw_rules)
        else:
            errors.append({"path": "world.rules", "message": "world.rules 必须为 JSON 对象"})
            rules_obj = {}

        # Validate overview section & optional assets
        overview_obj = payload_dict.get("overview")
        if overview_obj is None:
            overview_obj = {}
        elif not isinstance(overview_obj, dict):
            errors.append({"path": "overview", "message": "overview 必须为 JSON 对象"})
            overview_obj = {}

        day_prompt = ""
        night_prompt = ""
        for pkey in ("day_prompt", "night_prompt"):
            pval = overview_obj.get(pkey, "")
            if pval is not None:
                if not isinstance(pval, str) or len(pval) > 4_000:
                    errors.append({"path": f"overview.{pkey}", "message": f"overview.{pkey} 必须为不超过 4000 字的字符串"})
                elif pkey == "day_prompt":
                    day_prompt = pval
                else:
                    night_prompt = pval

        overview_day_asset = _resolve_pack_asset(
            overview_obj.get("day_asset"),
            field_path="overview.day_asset",
            asset_files=asset_files,
            errors=errors,
        )
        overview_night_asset = _resolve_pack_asset(
            overview_obj.get("night_asset"),
            field_path="overview.night_asset",
            asset_files=asset_files,
            errors=errors,
        )

        # Collect existing primary keys in OTHER worlds for collision detection & auto-remapping
        existing_other_places: set[str] = set()
        existing_other_rooms: set[str] = set()
        existing_other_wbs: set[str] = set()
        if target_world_id:
            p_rows = await self.db.fetchall(
                "SELECT id FROM town_places WHERE world_id != ?",
                (target_world_id,),
            )
            existing_other_places = {str(r["id"]) for r in p_rows}
            r_rows = await self.db.fetchall(
                """
                SELECT r.id
                FROM rooms r
                JOIN town_places tp ON tp.id = r.place_id
                WHERE tp.world_id != ?
                """,
                (target_world_id,),
            )
            existing_other_rooms = {str(r["id"]) for r in r_rows}
            wb_rows = await self.db.fetchall(
                "SELECT id FROM worldbook_entries WHERE scope_world_id IS NULL OR scope_world_id != ?",
                (target_world_id,),
            )
            existing_other_wbs = {str(r["id"]) for r in wb_rows}

        used_place_ids = set(existing_other_places)
        used_room_ids = set(existing_other_rooms)
        used_wb_ids = set(existing_other_wbs)

        # Validate places, floors, and rooms (supporting nested places[].rooms[] AND optional top-level rooms[])
        raw_places = payload_dict.get("places")
        if not isinstance(raw_places, list) or not raw_places:
            errors.append({"path": "places", "message": "places 必须为包含至少 1 个地点的数组"})
            raw_places = []
        elif len(raw_places) > MAX_PACK_PLACES:
            errors.append({"path": "places", "message": f"地点数量不能超过 {MAX_PACK_PLACES} 个"})

        top_level_rooms = payload_dict.get("rooms")
        top_rooms_by_place: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        if top_level_rooms is not None:
            if not isinstance(top_level_rooms, list):
                errors.append({"path": "rooms", "message": "顶层 rooms 若提供必须为数组"})
            else:
                for ridx, ritem in enumerate(top_level_rooms):
                    if not isinstance(ritem, dict):
                        errors.append({"path": f"rooms[{ridx}]", "message": "房间项必须为对象"})
                        continue
                    rpid = ritem.get("place_id")
                    if not isinstance(rpid, str) or not rpid.strip():
                        errors.append({"path": f"rooms[{ridx}].place_id", "message": "顶层 rooms 的每项必须指定 place_id"})
                        continue
                    top_rooms_by_place.setdefault(rpid.strip(), []).append((ridx, ritem))

        seen_orig_place_ids: set[str] = set()
        seen_orig_room_ids: set[str] = set()
        place_id_map: dict[str, str] = {}
        room_id_map: dict[str, str] = {}
        orig_room_to_orig_place: dict[str, str] = {}
        enabled_orig_room_ids: set[str] = set()

        parsed_places: list[dict[str, Any]] = []
        total_floors = 0
        total_rooms = 0
        total_assets = (1 if overview_day_asset else 0) + (1 if overview_night_asset else 0)

        for pidx, pitem in enumerate(raw_places):
            p_path = f"places[{pidx}]"
            if not isinstance(pitem, dict):
                errors.append({"path": p_path, "message": "地点项必须为对象"})
                continue

            orig_pid_raw = pitem.get("id")
            if not isinstance(orig_pid_raw, str) or not _SAFE_ID_RE.fullmatch(orig_pid_raw.strip()):
                errors.append({"path": f"{p_path}.id", "message": "地点 id 必须为 1~64 位字母/数字/下划线/短横线"})
                continue
            orig_pid = orig_pid_raw.strip()
            if orig_pid in seen_orig_place_ids:
                errors.append({"path": f"{p_path}.id", "message": f"包内地点 id 重复：{orig_pid}"})
                continue
            seen_orig_place_ids.add(orig_pid)

            if orig_pid in existing_other_places and target_world_id:
                final_pid = _build_remapped_id(target_world_id, orig_pid, used_place_ids)
                id_remaps["places"][orig_pid] = final_pid
            else:
                final_pid = orig_pid
                used_place_ids.add(final_pid)
            place_id_map[orig_pid] = final_pid

            pname = pitem.get("name")
            if not isinstance(pname, str) or not pname.strip() or len(pname.strip()) > 64:
                errors.append({"path": f"{p_path}.name", "message": "地点名称必须为 1~64 字的非空字符串"})
                clean_pname = orig_pid
            else:
                clean_pname = pname.strip()

            pdesc = pitem.get("description", "")
            if pdesc is None:
                clean_pdesc = ""
            elif isinstance(pdesc, str) and len(pdesc) <= 4_000:
                clean_pdesc = pdesc
            else:
                errors.append({"path": f"{p_path}.description", "message": "地点描述必须为不超过 4000 字的字符串"})
                clean_pdesc = ""

            pcat = pitem.get("category", "custom")
            if not isinstance(pcat, str) or not (
                pcat.strip() in ALLOWED_PLACE_CATEGORIES or _PLACE_CATEGORY_SLUG_RE.fullmatch(pcat.strip())
            ):
                errors.append({"path": f"{p_path}.category", "message": f"不支持的地点分类：{pcat!r}"})
                clean_pcat = "custom"
            else:
                clean_pcat = pcat.strip()

            def _parse_coord(raw_val: Any, cpath: str, default_v: float = 50.0) -> float:
                if raw_val is None:
                    return default_v
                if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                    errors.append({"path": cpath, "message": "坐标必须为 0~100 的数值"})
                    return default_v
                fv = float(raw_val)
                if not math.isfinite(fv) or not (0.0 <= fv <= 100.0):
                    errors.append({"path": cpath, "message": "坐标必须在 0~100 范围内"})
                    return default_v
                return fv

            map_x = _parse_coord(pitem.get("map_x"), f"{p_path}.map_x")
            map_y = _parse_coord(pitem.get("map_y"), f"{p_path}.map_y")

            picon = pitem.get("icon")
            if picon is not None and (not isinstance(picon, str) or len(picon) > 64):
                errors.append({"path": f"{p_path}.icon", "message": "icon 必须为不超过 64 字符的字符串或 null"})
                picon = None

            psort = pitem.get("sort_order", pidx + 1)
            if isinstance(psort, bool) or not isinstance(psort, int):
                errors.append({"path": f"{p_path}.sort_order", "message": "sort_order 必须为整数"})
                psort = pidx + 1

            penabled = pitem.get("enabled", True)
            if not isinstance(penabled, bool):
                errors.append({"path": f"{p_path}.enabled", "message": "enabled 必须为布尔值"})
                penabled = True

            pcover_prompt = pitem.get("cover_prompt", "")
            if pcover_prompt is None:
                clean_cover_prompt = ""
            elif isinstance(pcover_prompt, str) and len(pcover_prompt) <= 4_000:
                clean_cover_prompt = pcover_prompt
            else:
                errors.append({"path": f"{p_path}.cover_prompt", "message": "cover_prompt 不能超过 4000 字"})
                clean_cover_prompt = ""

            cover_asset = _resolve_pack_asset(
                pitem.get("cover_asset"),
                field_path=f"{p_path}.cover_asset",
                asset_files=asset_files,
                errors=errors,
            )
            if cover_asset:
                total_assets += 1

            # Floors
            raw_floors = pitem.get("floors")
            if raw_floors is None or (isinstance(raw_floors, list) and not raw_floors):
                raw_floors = [{"id": "1f", "name": "一楼", "sort_order": 1}]
            elif not isinstance(raw_floors, list):
                errors.append({"path": f"{p_path}.floors", "message": "floors 必须为数组"})
                raw_floors = [{"id": "1f", "name": "一楼", "sort_order": 1}]
            elif len(raw_floors) > _MAX_PLACE_FLOORS:
                errors.append({"path": f"{p_path}.floors", "message": f"单地点楼层不能超过 {_MAX_PLACE_FLOORS} 层"})

            parsed_floors: list[dict[str, Any]] = []
            seen_fids: set[str] = set()
            for fidx, fitem in enumerate(raw_floors):
                f_path = f"{p_path}.floors[{fidx}]"
                if not isinstance(fitem, dict):
                    errors.append({"path": f_path, "message": "楼层项必须为对象"})
                    continue
                raw_fid = fitem.get("id")
                if not isinstance(raw_fid, str) or not _FLOOR_ID_RE.fullmatch(raw_fid.strip().lower()):
                    errors.append({"path": f"{f_path}.id", "message": "楼层 id 仅支持小写字母/数字/下划线/短横线（1~24 位）"})
                    continue
                fid = raw_fid.strip().lower()
                if fid in seen_fids:
                    errors.append({"path": f"{f_path}.id", "message": f"同一地点楼层 id 重复：{fid}"})
                    continue
                seen_fids.add(fid)

                fname = fitem.get("name")
                if not isinstance(fname, str) or not fname.strip() or len(fname.strip()) > 64:
                    errors.append({"path": f"{f_path}.name", "message": "楼层名称必须为 1~64 字的非空字符串"})
                    clean_fname = fid.upper()
                else:
                    clean_fname = fname.strip()

                fsort = fitem.get("sort_order", fidx + 1)
                if isinstance(fsort, bool) or not isinstance(fsort, int):
                    errors.append({"path": f"{f_path}.sort_order", "message": "楼层 sort_order 必须为整数"})
                    fsort = fidx + 1

                fprompt = fitem.get("floorplan_prompt", "")
                if fprompt is None:
                    clean_fprompt = ""
                elif isinstance(fprompt, str) and len(fprompt) <= 4_000:
                    clean_fprompt = fprompt
                else:
                    errors.append({"path": f"{f_path}.floorplan_prompt", "message": "floorplan_prompt 不能超过 4000 字"})
                    clean_fprompt = ""

                fp_asset = _resolve_pack_asset(
                    fitem.get("floorplan_asset"),
                    field_path=f"{f_path}.floorplan_asset",
                    asset_files=asset_files,
                    errors=errors,
                )
                if fp_asset:
                    total_assets += 1

                parsed_floors.append(
                    {
                        "id": fid,
                        "name": clean_fname,
                        "sort_order": fsort,
                        "floorplan_prompt": clean_fprompt,
                        "floorplan_asset": fp_asset,
                    }
                )
                total_floors += 1

            if not parsed_floors:
                parsed_floors = [
                    {"id": "1f", "name": "一楼", "sort_order": 1, "floorplan_prompt": "", "floorplan_asset": None}
                ]
            parsed_floors.sort(key=lambda fl: (fl["sort_order"], fl["id"]))
            valid_fids = [fl["id"] for fl in parsed_floors]

            # Rooms (nested + optional top-level rooms targeting orig_pid)
            nested_rooms = pitem.get("rooms")
            combined_rooms: list[tuple[str, dict[str, Any]]] = []
            if nested_rooms is not None:
                if not isinstance(nested_rooms, list):
                    errors.append({"path": f"{p_path}.rooms", "message": "rooms 必须为数组"})
                else:
                    for ridx, ritem in enumerate(nested_rooms):
                        if not isinstance(ritem, dict):
                            errors.append({"path": f"{p_path}.rooms[{ridx}]", "message": "房间项必须为对象"})
                            continue
                        combined_rooms.append((f"{p_path}.rooms[{ridx}]", ritem))

            for top_ridx, top_ritem in top_rooms_by_place.pop(orig_pid, []):
                combined_rooms.append((f"rooms[{top_ridx}]", top_ritem))

            parsed_rooms: list[dict[str, Any]] = []
            for local_idx, (r_path, ritem) in enumerate(combined_rooms):
                orig_rid_raw = ritem.get("id")
                if not isinstance(orig_rid_raw, str) or not _SAFE_ID_RE.fullmatch(orig_rid_raw.strip()):
                    errors.append({"path": f"{r_path}.id", "message": "房间 id 必须为 1~64 位字母/数字/下划线/短横线"})
                    continue
                orig_rid = orig_rid_raw.strip()
                if orig_rid in seen_orig_room_ids:
                    errors.append({"path": f"{r_path}.id", "message": f"包内房间 id 重复：{orig_rid}"})
                    continue
                seen_orig_room_ids.add(orig_rid)

                if orig_rid in existing_other_rooms and target_world_id:
                    final_rid = _build_remapped_id(target_world_id, orig_rid, used_room_ids)
                    id_remaps["rooms"][orig_rid] = final_rid
                else:
                    final_rid = orig_rid
                    used_room_ids.add(final_rid)
                room_id_map[orig_rid] = final_rid
                orig_room_to_orig_place[orig_rid] = orig_pid

                rname = ritem.get("name")
                if not isinstance(rname, str) or not rname.strip() or len(rname.strip()) > 64:
                    errors.append({"path": f"{r_path}.name", "message": "房间名称必须为 1~64 字的非空字符串"})
                    clean_rname = orig_rid
                else:
                    clean_rname = rname.strip()

                rdesc = ritem.get("description", "")
                if rdesc is None:
                    clean_rdesc = ""
                elif isinstance(rdesc, str) and len(rdesc) <= 4_000:
                    clean_rdesc = rdesc
                else:
                    errors.append({"path": f"{r_path}.description", "message": "房间描述不能超过 4000 字"})
                    clean_rdesc = ""

                rfid_raw = ritem.get("floor_id")
                if rfid_raw is None or (isinstance(rfid_raw, str) and not rfid_raw.strip()):
                    clean_rfid = valid_fids[0]
                elif isinstance(rfid_raw, str) and rfid_raw.strip().lower() in valid_fids:
                    clean_rfid = rfid_raw.strip().lower()
                else:
                    errors.append(
                        {
                            "path": f"{r_path}.floor_id",
                            "message": f"楼层 {rfid_raw!r} 不存在于地点 {orig_pid}（允许：{valid_fids}）",
                        }
                    )
                    clean_rfid = valid_fids[0]

                rrole_raw = ritem.get("room_role", "general")
                if rrole_raw is None or (isinstance(rrole_raw, str) and not rrole_raw.strip()):
                    clean_rrole = "general"
                elif isinstance(rrole_raw, str) and rrole_raw.strip() in _ALLOWED_ROOM_ROLE_SET:
                    clean_rrole = rrole_raw.strip()
                else:
                    errors.append(
                        {
                            "path": f"{r_path}.room_role",
                            "message": f"不支持的 room_role：{rrole_raw!r}（允许：{', '.join(ALLOWED_ROOM_ROLES)}）",
                        }
                    )
                    clean_rrole = "general"

                if "auto_schedule_excluded" in ritem and ritem["auto_schedule_excluded"] is not None:
                    if not isinstance(ritem["auto_schedule_excluded"], bool):
                        errors.append({"path": f"{r_path}.auto_schedule_excluded", "message": "auto_schedule_excluded 必须为布尔值"})
                        clean_excluded = clean_rrole == "private_excluded"
                    else:
                        clean_excluded = ritem["auto_schedule_excluded"]
                else:
                    clean_excluded = clean_rrole == "private_excluded"

                rx = _parse_coord(ritem.get("room_x"), f"{r_path}.room_x")
                ry = _parse_coord(ritem.get("room_y"), f"{r_path}.room_y")

                ricon = ritem.get("icon")
                if ricon is not None and (not isinstance(ricon, str) or len(ricon) > 64):
                    errors.append({"path": f"{r_path}.icon", "message": "icon 必须为不超过 64 字符的字符串或 null"})
                    ricon = None

                rsort = ritem.get("sort_order", local_idx + 1)
                if isinstance(rsort, bool) or not isinstance(rsort, int):
                    errors.append({"path": f"{r_path}.sort_order", "message": "sort_order 必须为整数"})
                    rsort = local_idx + 1

                renabled = ritem.get("enabled", True)
                if not isinstance(renabled, bool):
                    errors.append({"path": f"{r_path}.enabled", "message": "enabled 必须为布尔值"})
                    renabled = True

                rbg_prompt = ritem.get("bg_prompt", "")
                if rbg_prompt is None:
                    clean_rbg_prompt = ""
                elif isinstance(rbg_prompt, str) and len(rbg_prompt) <= 4_000:
                    clean_rbg_prompt = rbg_prompt
                else:
                    errors.append({"path": f"{r_path}.bg_prompt", "message": "bg_prompt 不能超过 4000 字"})
                    clean_rbg_prompt = ""

                bg_asset = _resolve_pack_asset(
                    ritem.get("bg_asset"),
                    field_path=f"{r_path}.bg_asset",
                    asset_files=asset_files,
                    errors=errors,
                )
                if bg_asset:
                    total_assets += 1

                if penabled and renabled:
                    enabled_orig_room_ids.add(orig_rid)

                parsed_rooms.append(
                    {
                        "orig_id": orig_rid,
                        "id": final_rid,
                        "place_id": final_pid,
                        "floor_id": clean_rfid,
                        "name": clean_rname,
                        "description": clean_rdesc,
                        "room_role": clean_rrole,
                        "auto_schedule_excluded": clean_excluded,
                        "room_x": rx,
                        "room_y": ry,
                        "icon": ricon,
                        "sort_order": rsort,
                        "enabled": renabled,
                        "bg_prompt": clean_rbg_prompt,
                        "bg_asset": bg_asset,
                    }
                )
                total_rooms += 1

            parsed_places.append(
                {
                    "orig_id": orig_pid,
                    "id": final_pid,
                    "name": clean_pname,
                    "description": clean_pdesc,
                    "category": clean_pcat,
                    "map_x": map_x,
                    "map_y": map_y,
                    "icon": picon,
                    "sort_order": psort,
                    "enabled": penabled,
                    "cover_prompt": clean_cover_prompt,
                    "cover_asset": cover_asset,
                    "floors": parsed_floors,
                    "rooms": parsed_rooms,
                }
            )

        # Any unmatched top-level rooms targeting unknown place_id
        for orphan_pid, orphan_list in top_rooms_by_place.items():
            for top_ridx, _ in orphan_list:
                errors.append(
                    {
                        "path": f"rooms[{top_ridx}].place_id",
                        "message": f"顶层房间引用的地点不存在：{orphan_pid}",
                    }
                )

        if total_rooms > MAX_PACK_ROOMS:
            errors.append({"path": "places", "message": f"房间总数不能超过 {MAX_PACK_ROOMS} 个"})
        if not enabled_orig_room_ids:
            errors.append({"path": "places", "message": "地图包至少需要包含 1 个启用状态的地点与房间"})

        # Resolve & remap world-level place/room references
        raw_home_pid = world_obj.get("home_place_id")
        final_home_place_id: str | None = None
        if raw_home_pid is not None and str(raw_home_pid).strip():
            orig_home = str(raw_home_pid).strip()
            if orig_home not in place_id_map:
                errors.append({"path": "world.home_place_id", "message": f"home_place_id 引用的地点不在包内：{orig_home}"})
            else:
                final_home_place_id = place_id_map[orig_home]
        elif parsed_places:
            res_place = next((p for p in parsed_places if p["category"] == "residential" and p["enabled"]), None)
            if res_place is not None:
                final_home_place_id = res_place["id"]

        raw_spawn_rid = world_obj.get("default_spawn_room_id")
        final_spawn_room_id: str | None = None
        if raw_spawn_rid is not None and str(raw_spawn_rid).strip():
            orig_spawn = str(raw_spawn_rid).strip()
            if orig_spawn not in room_id_map:
                errors.append(
                    {"path": "world.default_spawn_room_id", "message": f"default_spawn_room_id 引用的房间不在包内：{orig_spawn}"}
                )
            elif orig_spawn not in enabled_orig_room_ids:
                errors.append(
                    {"path": "world.default_spawn_room_id", "message": f"default_spawn_room_id 引用的房间未启用：{orig_spawn}"}
                )
            else:
                final_spawn_room_id = room_id_map[orig_spawn]
        else:
            # Auto-pick first enabled living room, else first enabled room
            all_enabled_rooms = [
                rm
                for pl in parsed_places
                if pl["enabled"]
                for rm in pl["rooms"]
                if rm["enabled"]
            ]
            living = next((rm for rm in all_enabled_rooms if rm["room_role"] == "living"), None)
            if living is not None:
                final_spawn_room_id = living["id"]
            elif all_enabled_rooms:
                final_spawn_room_id = all_enabled_rooms[0]["id"]

        raw_user_bed = world_obj.get("user_bedroom_room_id")
        final_user_bed_id: str | None = None
        if raw_user_bed is not None and str(raw_user_bed).strip():
            orig_ubed = str(raw_user_bed).strip()
            if orig_ubed not in room_id_map:
                errors.append(
                    {"path": "world.user_bedroom_room_id", "message": f"user_bedroom_room_id 引用的房间不在包内：{orig_ubed}"}
                )
            else:
                final_user_bed_id = room_id_map[orig_ubed]
        else:
            ubed = next(
                (rm for pl in parsed_places for rm in pl["rooms"] if rm["room_role"] == "user_bedroom"),
                None,
            )
            if ubed is not None:
                final_user_bed_id = ubed["id"]

        # Validate worldbook_entries
        raw_wb = payload_dict.get("worldbook_entries")
        parsed_wbs: list[dict[str, Any]] = []
        seen_orig_wb_ids: set[str] = set()
        if raw_wb is not None:
            if not isinstance(raw_wb, list):
                errors.append({"path": "worldbook_entries", "message": "worldbook_entries 必须为数组"})
            elif len(raw_wb) > MAX_PACK_WORLDBOOK_ENTRIES:
                errors.append(
                    {"path": "worldbook_entries", "message": f"worldbook_entries 不能超过 {MAX_PACK_WORLDBOOK_ENTRIES} 条"}
                )
            else:
                for widx, witem in enumerate(raw_wb):
                    w_path = f"worldbook_entries[{widx}]"
                    if not isinstance(witem, dict):
                        errors.append({"path": w_path, "message": "世界书词条必须为对象"})
                        continue
                    wb_name = witem.get("name")
                    if not isinstance(wb_name, str) or not wb_name.strip() or len(wb_name.strip()) > 200:
                        errors.append({"path": f"{w_path}.name", "message": "词条 name 必须为 1~200 字的非空字符串"})
                        continue
                    wb_content = witem.get("content")
                    if not isinstance(wb_content, str) or not wb_content.strip():
                        errors.append({"path": f"{w_path}.content", "message": "词条 content 必须为非空字符串"})
                        continue

                    raw_wbid = witem.get("id")
                    if isinstance(raw_wbid, str) and raw_wbid.strip():
                        orig_wbid = raw_wbid.strip()
                        if not _SAFE_ID_RE.fullmatch(orig_wbid):
                            errors.append({"path": f"{w_path}.id", "message": "词条 id 仅支持 1~64 位安全字符"})
                            continue
                        if orig_wbid in seen_orig_wb_ids:
                            errors.append({"path": f"{w_path}.id", "message": f"词条 id 重复：{orig_wbid}"})
                            continue
                        seen_orig_wb_ids.add(orig_wbid)
                        if orig_wbid in existing_other_wbs and target_world_id:
                            final_wbid = _build_remapped_id(target_world_id, orig_wbid, used_wb_ids)
                            id_remaps["worldbook_entries"][orig_wbid] = final_wbid
                        else:
                            final_wbid = orig_wbid
                            used_wb_ids.add(final_wbid)
                    else:
                        final_wbid = f"wb_{secrets.token_hex(6)}"
                        used_wb_ids.add(final_wbid)

                    tmode = witem.get("trigger_mode", "keyword")
                    if not isinstance(tmode, str) or tmode not in _VALID_WB_TRIGGER_MODES:
                        errors.append({"path": f"{w_path}.trigger_mode", "message": f"不支持的 trigger_mode：{tmode!r}"})
                        tmode = "keyword"

                    def _parse_str_list(val: Any, spath: str) -> list[str]:
                        if val is None:
                            return []
                        if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                            errors.append({"path": spath, "message": "必须为字符串数组"})
                            return []
                        return [x for x in val if x]

                    keywords = _parse_str_list(witem.get("keywords"), f"{w_path}.keywords")
                    secondary_keys = _parse_str_list(witem.get("secondary_keys"), f"{w_path}.secondary_keys")
                    slogic = witem.get("secondary_logic", "and_any")
                    if not isinstance(slogic, str) or slogic not in _VALID_WB_SECONDARY_LOGICS:
                        errors.append({"path": f"{w_path}.secondary_logic", "message": f"不支持的 secondary_logic：{slogic!r}"})
                        slogic = "and_any"

                    sdepth = witem.get("scan_depth", 6)
                    if isinstance(sdepth, bool) or not isinstance(sdepth, int) or not (1 <= sdepth <= 200):
                        errors.append({"path": f"{w_path}.scan_depth", "message": "scan_depth 必须为 1~200 的整数"})
                        sdepth = 6

                    islot = witem.get("insertion_slot")
                    if islot is None:
                        islot = "static_prefix" if tmode == "constant" else "dynamic_tail"
                    elif not isinstance(islot, str) or islot not in _VALID_WB_INSERTION_SLOTS:
                        errors.append({"path": f"{w_path}.insertion_slot", "message": f"不支持的 insertion_slot：{islot!r}"})
                        islot = "dynamic_tail"

                    prio = witem.get("priority", 100)
                    if isinstance(prio, bool) or not isinstance(prio, int) or not (-100000 <= prio <= 100000):
                        errors.append({"path": f"{w_path}.priority", "message": "priority 必须为 -100000~100000 的整数"})
                        prio = 100

                    wbenabled = witem.get("enabled", True)
                    if not isinstance(wbenabled, bool):
                        errors.append({"path": f"{w_path}.enabled", "message": "enabled 必须为布尔值"})
                        wbenabled = True

                    sc_pid_raw = witem.get("scope_place_id")
                    sc_rid_raw = witem.get("scope_room_id")
                    final_sc_pid: str | None = None
                    final_sc_rid: str | None = None
                    if sc_pid_raw is not None and str(sc_pid_raw).strip():
                        orig_sp = str(sc_pid_raw).strip()
                        if orig_sp not in place_id_map:
                            errors.append({"path": f"{w_path}.scope_place_id", "message": f"作用域地点不在包内：{orig_sp}"})
                        else:
                            final_sc_pid = place_id_map[orig_sp]
                    if sc_rid_raw is not None and str(sc_rid_raw).strip():
                        orig_sr = str(sc_rid_raw).strip()
                        if orig_sr not in room_id_map:
                            errors.append({"path": f"{w_path}.scope_room_id", "message": f"作用域房间不在包内：{orig_sr}"})
                        else:
                            final_sc_rid = room_id_map[orig_sr]
                            if sc_pid_raw is not None and str(sc_pid_raw).strip():
                                if orig_room_to_orig_place.get(orig_sr) != str(sc_pid_raw).strip():
                                    errors.append(
                                        {
                                            "path": f"{w_path}.scope_room_id",
                                            "message": f"房间 {orig_sr} 不属于地点 {sc_pid_raw}",
                                        }
                                    )

                    parsed_wbs.append(
                        {
                            "id": final_wbid,
                            "name": wb_name.strip(),
                            "content": wb_content,
                            "enabled": wbenabled,
                            "trigger_mode": tmode,
                            "keywords": keywords,
                            "secondary_keys": secondary_keys,
                            "secondary_logic": slogic,
                            "scan_depth": sdepth,
                            "insertion_slot": islot,
                            "priority": prio,
                            "scope_place_id": final_sc_pid,
                            "scope_room_id": final_sc_rid,
                        }
                    )

        summary = {
            "world_id": target_world_id,
            "world_name": world_name,
            "theme_key": theme_key,
            "place_count": len(parsed_places),
            "floor_count": total_floors,
            "room_count": total_rooms,
            "worldbook_count": len(parsed_wbs),
            "asset_count": total_assets,
        }

        overwrites_active_world = bool(
            is_overwrite and target_world_id and await get_active_world_id(self.db) == target_world_id
        )
        impact: dict[str, Any] = {
            "overwrites_active_world": overwrites_active_world,
            "removed_room_ids": [],
            "affected_schedule_slot_count": 0,
            "affected_character_count": 0,
            "user_will_relocate": False,
        }
        if overwrites_active_world and not errors:
            old_rooms = await self.db.fetchall(
                "SELECT r.id FROM rooms r JOIN town_places tp ON tp.id = r.place_id WHERE tp.world_id = ?",
                (target_world_id,),
            )
            old_room_ids = {str(row["id"]) for row in old_rooms}
            new_room_ids = {str(room["id"]) for place in parsed_places for room in place["rooms"]}
            removed_room_ids = sorted(old_room_ids - new_room_ids)
            impact["removed_room_ids"] = removed_room_ids
            if removed_room_ids:
                timezone_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone) or self.settings.system_timezone)
                try:
                    local_tz = ZoneInfo(timezone_name)
                except ZoneInfoNotFoundError:
                    local_tz = ZoneInfo("Asia/Shanghai")
                today_str = datetime.now(timezone.utc).astimezone(local_tz).strftime("%Y-%m-%d")
                placeholders = ", ".join("?" for _ in removed_room_ids)
                slots = await self.db.fetchone(
                    f"SELECT COUNT(*) AS cnt FROM schedule_slots WHERE local_date >= ? AND locked_by_user = 0 AND room_id IN ({placeholders})",
                    (today_str, *removed_room_ids),
                )
                impact["affected_schedule_slot_count"] = int(slots["cnt"] if slots else 0)
                chars = await self.db.fetchone(
                    f"SELECT COUNT(DISTINCT character_id) AS cnt FROM character_states WHERE room_id IN ({placeholders})",
                    tuple(removed_room_ids),
                )
                impact["affected_character_count"] = int(chars["cnt"] if chars else 0)
                user_room = await self.db.get_config("user_room_id")
                impact["user_will_relocate"] = user_room in set(removed_room_ids)

        if dry_run:
            return {
                "valid": len(errors) == 0,
                "dry_run": True,
                "errors": errors,
                "warnings": warnings,
                "summary": summary,
                "id_remaps": id_remaps,
                **impact,
            }

        if errors:
            raise AppError(
                "ERR_WORLD_PACK_INVALID",
                f"地图包校验失败（共 {len(errors)} 项错误）",
                status_code=400,
                detail={"errors": errors, "warnings": warnings, "summary": summary},
            )

        # Stage all disk assets in a temporary staging directory; commit DB in ONE transaction; swap cleanly on success
        self.settings.map_assets_dir.mkdir(parents=True, exist_ok=True)
        root_assets = self.settings.map_assets_dir.resolve()
        final_asset_dir = _world_asset_dir(self.settings, target_world_id).resolve()
        staging_dir = (root_assets / f".staging_{target_world_id}_{secrets.token_hex(6)}").resolve()
        backup_dir = (root_assets / f".backup_{target_world_id}_{secrets.token_hex(6)}").resolve()
        staging_dir.mkdir(parents=True, exist_ok=True)

        now = utc_now_iso()
        overwrote_active_world = False
        activate_lock_held = False
        try:
            # 1. Write staged image assets
            map_cfg: dict[str, Any] = {
                **DEFAULT_TOWN_MAP_CONFIG,
                "bg_cleared": False,
                "time_of_day_override": tod_override,
                "day_prompt": day_prompt,
                "night_prompt": night_prompt,
            }
            if overview_day_asset is not None:
                raw_bytes, _, ext = overview_day_asset
                raw_stem = f"map_{secrets.token_urlsafe(12)}"
                atomic_write_bytes(staging_dir / f"{raw_stem}.{ext}", raw_bytes, mode=0o600)
                aid = encode_world_asset_id(target_world_id, raw_stem)
                map_cfg["bg_asset_id"] = aid
                map_cfg["bg_image_url"] = f"/api/map/assets/{aid}"
            if overview_night_asset is not None:
                raw_bytes, _, ext = overview_night_asset
                raw_stem = f"map_{secrets.token_urlsafe(12)}"
                atomic_write_bytes(staging_dir / f"{raw_stem}.{ext}", raw_bytes, mode=0o600)
                aid = encode_world_asset_id(target_world_id, raw_stem)
                map_cfg["bg_night_asset_id"] = aid
                map_cfg["bg_night_image_url"] = f"/api/map/assets/{aid}"

            for place in parsed_places:
                place["cover_image_url"] = None
                if place["cover_asset"] is not None:
                    raw_bytes, _, ext = place["cover_asset"]
                    raw_stem = f"map_{secrets.token_urlsafe(12)}"
                    atomic_write_bytes(staging_dir / f"{raw_stem}.{ext}", raw_bytes, mode=0o600)
                    aid = encode_world_asset_id(target_world_id, raw_stem)
                    place["cover_image_url"] = f"/api/map/assets/{aid}"

                persisted_floors: list[dict[str, Any]] = []
                for fl in place["floors"]:
                    fl_entry: dict[str, Any] = {
                        "id": fl["id"],
                        "name": fl["name"],
                        "sort_order": fl["sort_order"],
                        "bg_cleared": False,
                    }
                    if fl["floorplan_prompt"]:
                        fl_entry["floorplan_prompt"] = fl["floorplan_prompt"]
                    if fl["floorplan_asset"] is not None:
                        raw_bytes, _, ext = fl["floorplan_asset"]
                        stem = _floorplan_asset_stem(place["id"], fl["id"])
                        atomic_write_bytes(staging_dir / f"{stem}.{ext}", raw_bytes, mode=0o600)
                        fl_entry["custom_etag"] = hashlib.sha256(raw_bytes).hexdigest()[:12]
                    persisted_floors.append(fl_entry)
                place["floors_json"] = json.dumps(persisted_floors, ensure_ascii=False)

                for rm in place["rooms"]:
                    rm["bg_image_url"] = None
                    if rm["bg_asset"] is not None:
                        raw_bytes, _, ext = rm["bg_asset"]
                        raw_stem = f"map_{secrets.token_urlsafe(12)}"
                        atomic_write_bytes(staging_dir / f"{raw_stem}.{ext}", raw_bytes, mode=0o600)
                        aid = encode_world_asset_id(target_world_id, raw_stem)
                        rm["bg_image_url"] = f"/api/map/assets/{aid}"

            # T61: Serialize overwrite commit + active-world broadcast with activate_world() under _activate_lock.
            if is_overwrite:
                await self._activate_lock.acquire()
                activate_lock_held = True

            # 2. Single atomic SQLite transaction
            async with self.db.write_transaction() as conn:
                active_overwrite_snapshot: dict[str, Any] | None = None
                if is_overwrite and existing_world_row is not None:
                    overwrote_active_world = await get_active_world_id(conn) == target_world_id
                    if overwrote_active_world:
                        async with conn.execute("SELECT value_json FROM system_config WHERE key = ?", ("user_room_id",)) as cur:
                            user_config = await cur.fetchone()
                        try:
                            previous_user_room = json.loads(user_config["value_json"]) if user_config else None
                        except (TypeError, ValueError):
                            previous_user_room = None
                        async with conn.execute(
                            "SELECT r.id FROM rooms r JOIN town_places tp ON tp.id = r.place_id WHERE tp.world_id = ?",
                            (target_world_id,),
                        ) as cur:
                            previous_room_ids = {str(row["id"]) for row in await cur.fetchall()}
                        async with conn.execute(
                            """SELECT c.id AS character_id, cs.room_id AS state_room_id, cs.sleep_state,
                                      c.default_routine_json, p.room_id AS profile_room_id,
                                      p.bedroom_room_id, p.favorite_rooms_json
                               FROM characters c LEFT JOIN character_states cs ON cs.character_id = c.id
                               LEFT JOIN character_world_profiles p ON p.character_id = c.id AND p.world_id = ?""",
                            (target_world_id,),
                        ) as cur:
                            character_snapshots = [dict(row) for row in await cur.fetchall()]
                        active_overwrite_snapshot = {
                            "user_room_id": previous_user_room,
                            "room_ids": previous_room_ids,
                            "characters": character_snapshots,
                        }
                    # P1-R3-04: Invalidate bridge summaries & bump invgen atomically on overwrite import
                    # so stale summaries from replaced rooms/settings never carry over.
                    bump_world_switch_generation(self.db)
                    await invalidate_bridge_summaries_for_world_in_conn(conn, target_world_id)
                    await conn.execute("DELETE FROM worldbook_entries WHERE scope_world_id = ?", (target_world_id,))
                    if not overwrote_active_world:
                        await conn.execute("DELETE FROM town_places WHERE world_id = ?", (target_world_id,))
                    await conn.execute(
                        """
                        UPDATE worlds
                        SET name = ?, badge_char = ?, subtitle = ?, genre_style = ?, theme_key = ?,
                            world_prompt = ?, visual_style_prompt = ?, map_negative_prompt = ?,
                            map_config_json = ?, default_spawn_room_id = ?, user_bedroom_room_id = ?,
                            home_place_id = ?, rules_json = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            world_name,
                            badge_char,
                            subtitle,
                            genre_style,
                            theme_key,
                            world_prompt,
                            visual_style_prompt,
                            map_negative_prompt,
                            json.dumps(map_cfg, ensure_ascii=False),
                            final_spawn_room_id,
                            final_user_bed_id,
                            final_home_place_id,
                            json.dumps(rules_obj, ensure_ascii=False),
                            now,
                            target_world_id,
                        ),
                    )
                else:
                    async with conn.execute("SELECT COALESCE(MAX(sort_order), 0) + 1 AS nxt FROM worlds") as cur:
                        srow = await cur.fetchone()
                        sort_order = int(srow["nxt"]) if srow is not None else 1
                    await conn.execute(
                        """
                        INSERT INTO worlds (
                          id, name, badge_char, subtitle, genre_style, theme_key,
                          world_prompt, visual_style_prompt, map_negative_prompt, map_config_json,
                          default_spawn_room_id, user_bedroom_room_id, home_place_id,
                          rules_json, is_builtin, sort_order, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                        """,
                        (
                            target_world_id,
                            world_name,
                            badge_char,
                            subtitle,
                            genre_style,
                            theme_key,
                            world_prompt,
                            visual_style_prompt,
                            map_negative_prompt,
                            json.dumps(map_cfg, ensure_ascii=False),
                            final_spawn_room_id,
                            final_user_bed_id,
                            final_home_place_id,
                            json.dumps(rules_obj, ensure_ascii=False),
                            sort_order,
                            now,
                            now,
                        ),
                    )

                for place in parsed_places:
                    await conn.execute(
                        """
                        INSERT INTO town_places (
                          id, world_id, name, description, category, map_x, map_y,
                          cover_image_url, cover_prompt, icon, sort_order, enabled, created_at, floors_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET world_id = excluded.world_id,
                          name = excluded.name, description = excluded.description,
                          category = excluded.category, map_x = excluded.map_x, map_y = excluded.map_y,
                          cover_image_url = excluded.cover_image_url, cover_prompt = excluded.cover_prompt,
                          icon = excluded.icon, sort_order = excluded.sort_order, enabled = excluded.enabled,
                          floors_json = excluded.floors_json
                        """,
                        (
                            place["id"],
                            target_world_id,
                            place["name"],
                            place["description"],
                            place["category"],
                            place["map_x"],
                            place["map_y"],
                            place["cover_image_url"],
                            place["cover_prompt"],
                            place["icon"],
                            place["sort_order"],
                            1 if place["enabled"] else 0,
                            now,
                            place["floors_json"],
                        ),
                    )
                    for rm in place["rooms"]:
                        await conn.execute(
                            """
                            INSERT INTO rooms (
                              id, place_id, name, description, room_x, room_y, bg_image_url, icon,
                              sort_order, enabled, created_at, floor_id, room_role, auto_schedule_excluded, bg_prompt
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(id) DO UPDATE SET place_id = excluded.place_id,
                              name = excluded.name, description = excluded.description,
                              room_x = excluded.room_x, room_y = excluded.room_y,
                              bg_image_url = excluded.bg_image_url, icon = excluded.icon,
                              sort_order = excluded.sort_order, enabled = excluded.enabled,
                              floor_id = excluded.floor_id, room_role = excluded.room_role,
                              auto_schedule_excluded = excluded.auto_schedule_excluded,
                              bg_prompt = excluded.bg_prompt
                            """,
                            (
                                rm["id"],
                                place["id"],
                                rm["name"],
                                rm["description"],
                                rm["room_x"],
                                rm["room_y"],
                                rm["bg_image_url"],
                                rm["icon"],
                                rm["sort_order"],
                                1 if rm["enabled"] else 0,
                                now,
                                rm["floor_id"],
                                rm["room_role"],
                                1 if rm["auto_schedule_excluded"] else 0,
                                rm["bg_prompt"],
                            ),
                        )

                if overwrote_active_world and active_overwrite_snapshot is not None:
                    new_room_ids = {str(room["id"]) for place in parsed_places for room in place["rooms"]}
                    removed_room_ids = active_overwrite_snapshot["room_ids"] - new_room_ids
                    if removed_room_ids:
                        removed_list = sorted(removed_room_ids)
                        placeholders = ", ".join("?" for _ in removed_list)
                        timezone_name = str(await self.db.get_config("system_timezone", self.settings.system_timezone) or self.settings.system_timezone)
                        try:
                            local_tz = ZoneInfo(timezone_name)
                        except ZoneInfoNotFoundError:
                            local_tz = ZoneInfo("Asia/Shanghai")
                        today_str = datetime.now(timezone.utc).astimezone(local_tz).strftime("%Y-%m-%d")
                        await conn.execute(
                            f"DELETE FROM schedule_slots WHERE local_date >= ? AND locked_by_user = 0 AND room_id IN ({placeholders})",
                            (today_str, *removed_list),
                        )
                        await conn.execute(
                            f"DELETE FROM rooms WHERE id IN ({placeholders}) AND place_id IN (SELECT id FROM town_places WHERE world_id = ?)",
                            (*removed_list, target_world_id),
                        )
                    new_place_ids = sorted({str(place["id"]) for place in parsed_places})
                    if new_place_ids:
                        placeholders = ", ".join("?" for _ in new_place_ids)
                        await conn.execute(
                            f"DELETE FROM town_places WHERE world_id = ? AND id NOT IN ({placeholders})",
                            (target_world_id, *new_place_ids),
                        )

                    spawn_room_id = final_spawn_room_id
                    user_room = active_overwrite_snapshot["user_room_id"]
                    next_user_room = user_room if isinstance(user_room, str) and user_room in new_room_ids else spawn_room_id
                    for key, value in (("town_world_prompt", world_prompt), ("town_map_config", map_cfg), ("user_room_id", next_user_room)):
                        await conn.execute(
                            """INSERT INTO system_config (key, value_json, updated_at) VALUES (?, ?, ?)
                               ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at""",
                            (key, json.dumps(value, ensure_ascii=False), now),
                        )

                    bedrooms = [str(room["id"]) for place in parsed_places if place["enabled"]
                                for room in place["rooms"] if room["enabled"] and room["room_role"] == "char_bedroom"]
                    snapshots = active_overwrite_snapshot["characters"]
                    claimed = {str(row["bedroom_room_id"]) for row in snapshots
                               if isinstance(row["bedroom_room_id"], str) and row["bedroom_room_id"] in new_room_ids}
                    for snap in snapshots:
                        cid = str(snap["character_id"])
                        routine = _safe_json_loads(snap["default_routine_json"], {})
                        old_bed = snap["bedroom_room_id"] or routine.get("bedroom_room_id")
                        if isinstance(old_bed, str) and old_bed in new_room_ids:
                            bedroom = old_bed
                        else:
                            bedroom = next((rid for rid in bedrooms if rid not in claimed), None)
                            if bedroom:
                                claimed.add(bedroom)
                        old_favs = _safe_json_loads(snap["favorite_rooms_json"], routine.get("favorite_rooms", []))
                        favorites = list(dict.fromkeys(rid for rid in old_favs if isinstance(rid, str) and rid in new_room_ids)) if isinstance(old_favs, list) else []
                        state_room = snap["state_room_id"]
                        if state_room not in new_room_ids:
                            state_room = bedroom if snap["sleep_state"] == "asleep" and bedroom else spawn_room_id
                        profile_room = snap["profile_room_id"]
                        if profile_room not in new_room_ids:
                            profile_room = bedroom if snap["sleep_state"] == "asleep" and bedroom else spawn_room_id
                        await conn.execute("UPDATE character_states SET room_id = ?, updated_at = ? WHERE character_id = ?", (state_room, now, cid))
                        await conn.execute(
                            """INSERT INTO character_world_profiles
                               (character_id, world_id, room_id, bedroom_room_id, favorite_rooms_json, updated_at)
                               VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(character_id, world_id) DO UPDATE SET
                               room_id=excluded.room_id, bedroom_room_id=excluded.bedroom_room_id,
                               favorite_rooms_json=excluded.favorite_rooms_json, updated_at=excluded.updated_at""",
                            (cid, target_world_id, profile_room, bedroom, json.dumps(favorites, ensure_ascii=False), now),
                        )
                        routine["bedroom_room_id"] = bedroom
                        routine["favorite_rooms"] = favorites
                        await conn.execute("UPDATE characters SET default_routine_json = ?, updated_at = ? WHERE id = ?", (json.dumps(routine, ensure_ascii=False), now, cid))

                for wb in parsed_wbs:
                    await conn.execute(
                        """
                        INSERT INTO worldbook_entries (
                          id, name, content, enabled, trigger_mode,
                          keywords_json, secondary_keys_json, secondary_logic,
                          scan_depth, insertion_slot, priority,
                          scope_character_id, scope_place_id, scope_room_id,
                          updated_at, scope_world_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)
                        """,
                        (
                            wb["id"],
                            wb["name"],
                            wb["content"],
                            1 if wb["enabled"] else 0,
                            wb["trigger_mode"],
                            json.dumps(wb["keywords"], ensure_ascii=False),
                            json.dumps(wb["secondary_keys"], ensure_ascii=False),
                            wb["secondary_logic"],
                            wb["scan_depth"],
                            wb["insertion_slot"],
                            wb["priority"],
                            wb["scope_place_id"],
                            wb["scope_room_id"],
                            now,
                            target_world_id,
                        ),
                    )
                if is_overwrite:
                    bump_world_switch_generation(self.db)
            if is_overwrite:
                bump_world_switch_generation(self.db)

            # 3. Swap staged assets into final per-world directory
            has_staged_files = any(staging_dir.iterdir())
            if final_asset_dir.exists():
                final_asset_dir.rename(backup_dir)
            if has_staged_files:
                staging_dir.rename(final_asset_dir)
            else:
                shutil.rmtree(staging_dir, ignore_errors=True)
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
        except BaseException:
            if activate_lock_held:
                activate_lock_held = False
                self._activate_lock.release()
            shutil.rmtree(staging_dir, ignore_errors=True)
            if backup_dir.exists() and not final_asset_dir.exists():
                try:
                    backup_dir.rename(final_asset_dir)
                except OSError:
                    pass
            raise

        try:
            if is_overwrite and existing_world_row is not None:
                await self._cancel_bridge_summaries_for_world(target_world_id)
            if overwrote_active_world:
                removed_room_ids = set(impact["removed_room_ids"])
                transit = self.transit_service
                get_transits = getattr(transit, "get_all_transits", None)
                cancel_walk = getattr(transit, "cancel_walk", None)
                affected_character_ids = {
                    str(row["character_id"])
                    for row in active_overwrite_snapshot["characters"]
                    if row["state_room_id"] in removed_room_ids or row["profile_room_id"] in removed_room_ids
                }
                if callable(get_transits) and callable(cancel_walk):
                    active_transits = get_transits()
                    if isinstance(active_transits, dict):
                        for cid, walk in active_transits.items():
                            if cid in affected_character_ids or walk.get("from_room_id") in removed_room_ids or walk.get("to_room_id") in removed_room_ids:
                                result = cancel_walk(cid)
                                if inspect.isawaitable(result):
                                    await result
                world = await self.get_world(target_world_id, include_places=True)
                world_summary = {key: world[key] for key in (
                    "id", "name", "badge_char", "subtitle", "theme_key", "genre_style", "visual_style_prompt",
                    "home_place_id", "default_spawn_room_id", "user_bedroom_room_id", "is_builtin")}
                latest_active_wid = await get_active_world_id(self.db)
                if latest_active_wid == target_world_id:
                    await self._broadcast("world.switched", {
                        "previous_world_id": target_world_id, "world_id": target_world_id, "world": world_summary,
                        "user_room_id": await self.db.get_config("user_room_id"), "map_config": world["map_config"],
                    })
                    await self._broadcast("map.updated", {"action": "world_overwritten", "world_id": target_world_id})
        finally:
            if activate_lock_held:
                activate_lock_held = False
                self._activate_lock.release()

        if not overwrote_active_world and activate:
            await self.activate_world(target_world_id)

        full_world = await self.get_world(target_world_id, include_places=True)
        await self._broadcast(
            "world.updated",
            {"action": "imported", "world_id": target_world_id, "world": full_world},
        )
        return {
            "valid": True,
            "dry_run": False,
            "imported": True,
            "activated": bool(activate),
            "world_id": target_world_id,
            "world": full_world,
            "warnings": warnings,
            "summary": summary,
            "id_remaps": id_remaps,
            **impact,
        }

    async def export_world_pack(
        self,
        world_id: str,
        *,
        as_zip: bool = False,
        include_assets: bool = True,
    ) -> dict[str, Any] | bytes:
        """Export any world (including built-in tide_town) as a standard `tide-town-world-pack` JSON dict or ZIP bytes."""
        world = await self.get_world(world_id, include_places=True)
        map_cfg = world["map_config"]
        zip_assets: dict[str, bytes] = {}

        def _export_asset(url: str | None, logical_stem: str) -> str | None:
            if not include_assets or not url:
                return None
            aid = _extract_asset_id_from_url(url)
            if not aid:
                return None
            try:
                raw_bytes, mime, _ = self.map_service.load_map_asset(aid)
            except AppError:
                return None
            detected = detect_image_magic(raw_bytes)
            ext = detected[1] if detected is not None else "png"
            mime_clean = detected[0] if detected is not None else mime
            if as_zip:
                rel_path = f"assets/{logical_stem}.{ext}"
                zip_assets[rel_path] = raw_bytes
                return rel_path
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            return f"data:{mime_clean};base64,{b64}"

        overview_payload: dict[str, Any] = {
            "day_asset": _export_asset(map_cfg.get("bg_image_url"), "overview_day"),
            "night_asset": _export_asset(map_cfg.get("bg_night_image_url"), "overview_night"),
            "day_prompt": str(map_cfg.get("day_prompt") or ""),
            "night_prompt": str(map_cfg.get("night_prompt") or ""),
        }

        exported_places: list[dict[str, Any]] = []
        place_ids: list[str] = []
        room_ids: list[str] = []
        for pl in world.get("places", []):
            pid = str(pl["id"])
            place_ids.append(pid)

            exported_floors: list[dict[str, Any]] = []
            for fl in pl.get("floors", []):
                fid = str(fl["id"])
                exported_floors.append(
                    {
                        "id": fid,
                        "name": str(fl["name"]),
                        "sort_order": int(fl["sort_order"]),
                        "floorplan_asset": _export_asset(fl.get("image_url"), f"floorplan_{pid}_{fid}"),
                        "floorplan_prompt": str(fl.get("floorplan_prompt") or ""),
                    }
                )

            exported_rooms: list[dict[str, Any]] = []
            for rm in pl.get("rooms", []):
                rid = str(rm["id"])
                room_ids.append(rid)
                exported_rooms.append(
                    {
                        "id": rid,
                        "floor_id": str(rm["floor_id"]),
                        "name": str(rm["name"]),
                        "description": str(rm["description"]),
                        "room_role": str(rm.get("room_role") or "general"),
                        "auto_schedule_excluded": bool(rm.get("auto_schedule_excluded", False)),
                        "room_x": float(rm["room_x"]),
                        "room_y": float(rm["room_y"]),
                        "icon": rm.get("icon"),
                        "sort_order": int(rm["sort_order"]),
                        "enabled": bool(rm["enabled"]),
                        "bg_asset": _export_asset(rm.get("bg_image_url"), f"room_{rid}"),
                        "bg_prompt": str(rm.get("bg_prompt") or ""),
                    }
                )

            exported_places.append(
                {
                    "id": pid,
                    "name": str(pl["name"]),
                    "description": str(pl["description"]),
                    "category": str(pl["category"]),
                    "map_x": float(pl["map_x"]),
                    "map_y": float(pl["map_y"]),
                    "icon": pl.get("icon"),
                    "sort_order": int(pl["sort_order"]),
                    "enabled": bool(pl["enabled"]),
                    "cover_asset": _export_asset(pl.get("cover_image_url"), f"cover_{pid}"),
                    "cover_prompt": str(pl.get("cover_prompt") or ""),
                    "floors": exported_floors,
                    "rooms": exported_rooms,
                }
            )

        # Collect world-scoped, place-scoped, and room-scoped worldbook entries
        wb_clauses = ["scope_world_id = ?"]
        wb_params: list[Any] = [world_id]
        if place_ids:
            p_ph = ",".join("?" for _ in place_ids)
            wb_clauses.append(f"scope_place_id IN ({p_ph})")
            wb_params.extend(place_ids)
        if room_ids:
            r_ph = ",".join("?" for _ in room_ids)
            wb_clauses.append(f"scope_room_id IN ({r_ph})")
            wb_params.extend(room_ids)

        wb_rows = await self.db.fetchall(
            f"""
            SELECT id, name, content, enabled, trigger_mode,
                   keywords_json, secondary_keys_json, secondary_logic,
                   scan_depth, insertion_slot, priority,
                   scope_place_id, scope_room_id
            FROM worldbook_entries
            WHERE {' OR '.join(wb_clauses)}
            ORDER BY priority DESC, id ASC
            """,
            wb_params,
        )
        exported_wbs: list[dict[str, Any]] = [
            {
                "id": str(w["id"]),
                "name": str(w["name"]),
                "content": str(w["content"]),
                "enabled": bool(w["enabled"]),
                "trigger_mode": str(w["trigger_mode"]),
                "keywords": _safe_json_loads(w["keywords_json"], []),
                "secondary_keys": _safe_json_loads(w["secondary_keys_json"], []),
                "secondary_logic": str(w["secondary_logic"]),
                "scan_depth": int(w["scan_depth"]),
                "insertion_slot": str(w["insertion_slot"]),
                "priority": int(w["priority"]),
                "scope_place_id": w["scope_place_id"],
                "scope_room_id": w["scope_room_id"],
            }
            for w in wb_rows
        ]

        manifest: dict[str, Any] = {
            "format": WORLD_PACK_FORMAT,
            "schema_version": WORLD_PACK_SCHEMA_VERSION,
            "world": {
                "id": world["id"],
                "name": world["name"],
                "badge_char": world["badge_char"],
                "subtitle": world["subtitle"],
                "genre_style": world["genre_style"],
                "theme_key": world["theme_key"],
                "world_prompt": world["world_prompt"],
                "visual_style_prompt": world["visual_style_prompt"],
                "map_negative_prompt": world["map_negative_prompt"],
                "home_place_id": world["home_place_id"],
                "default_spawn_room_id": world["default_spawn_room_id"],
                "user_bedroom_room_id": world["user_bedroom_room_id"],
                "time_of_day_override": map_cfg.get("time_of_day_override"),
                "rules": world["rules"],
            },
            "overview": overview_payload,
            "places": exported_places,
            "worldbook_entries": exported_wbs,
        }

        if not as_zip:
            return manifest

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
            )
            for rel_path, raw_bytes in sorted(zip_assets.items()):
                # Images are already compressed; store verbatim to avoid wasted CPU
                zf.writestr(rel_path, raw_bytes, compress_type=zipfile.ZIP_STORED)
        return buf.getvalue()

    @staticmethod
    def _finish_invalid_pack(
        errors: list[dict[str, str]],
        warnings: list[dict[str, str]],
        id_remaps: dict[str, dict[str, str]],
        *,
        dry_run: bool,
    ) -> dict[str, Any]:
        if dry_run:
            return {
                "valid": False,
                "dry_run": True,
                "errors": errors,
                "warnings": warnings,
                "summary": {
                    "world_id": "",
                    "world_name": "",
                    "theme_key": "",
                    "place_count": 0,
                    "floor_count": 0,
                    "room_count": 0,
                    "worldbook_count": 0,
                    "asset_count": 0,
                },
                "id_remaps": id_remaps,
                "overwrites_active_world": False,
                "removed_room_ids": [],
                "affected_schedule_slot_count": 0,
                "affected_character_count": 0,
                "user_will_relocate": False,
            }
        raise AppError(
            "ERR_WORLD_PACK_INVALID",
            "地图包校验失败",
            status_code=400,
            detail={"errors": errors, "warnings": warnings},
        )
