"""Database storage layer for character wardrobes, current outfits, outfit logs, weather, and Plan B pending gifts.

Re-exports all constants, asset/ETag utilities, and 0ms gating pure functions from
``app.world.wardrobe_assets`` so callers importing from ``app.world.wardrobe_store`` stay 100% compatible.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import aiosqlite

from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID
from app.world import weather_service
from app.world.wardrobe_assets import (
    OUTFIT_DESC_MAX_CHARS,
    OUTFIT_LOG_SOURCES,
    WARDROBE_ASSET_MAX_BYTES,
    WARDROBE_CATEGORIES,
    WARDROBE_ITEM_DESC_MAX_CHARS,
    WARDROBE_ITEM_SOURCES,
    WARDROBE_SEASONS,
    WEATHER_MAX_CHARS,
    build_wardrobe_asset_url,
    clone_wardrobe_asset,
    copy_chat_upload_to_wardrobe,
    etag_matches,
    format_http_etag,
    format_outfit_one_line,
    gc_wardrobe_asset_if_unreferenced,
    needs_outfit_processing,
    needs_photo_lookback,
    needs_wardrobe_prompt_context,
    normalize_etag,
    resolve_wardrobe_asset,
    save_wardrobe_asset,
)

logger = logging.getLogger(__name__)

WARDROBE_ITEM_NAME_MAX_CHARS = 64
WARDROBE_VISUAL_TAGS_MAX_CHARS = 300
OUTFIT_EXTRA_TEXT_MAX_CHARS = 200
TOWN_WEATHER_RETENTION_DAYS = 30
DAILY_OUTFIT_CONFIG_MAX_ENTRIES = 60

WARDROBE_IMAGE_STYLES: tuple[str, ...] = ("", "character_tryon", "item_display")

# Outfit sources that rewrite a whole outfit on the user's behalf via AI.
# While such a source targets a character whose saved outfit still holds
# hand-composed `free_layers`, the atomic writer rechecks the AI dressing
# preference instead of silently clobbering the user's arrangement.
# Only sources that are reachable in ``OUTFIT_LOG_SOURCES`` can ever reach the
# writer, so unreachable legacy names are deliberately not listed here.
AI_DRESSING_GUARDED_SOURCES: frozenset[str] = frozenset({"chat_change", "daily_gen", "weather_adjust"})

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_WS_RE = re.compile(r"\s+")
_OUTFIT_MATCH_PUNCT_RE = re.compile(
    r"[\s，。、；：！？,.;:!?（）()【】\[\]「」『』《》\"'“”‘’·\-+/_~～]+"
)
_OUTFIT_MATCH_LEAD_FILLER_RE = re.compile(
    r"^(?:今天穿着?|今日穿着?|目前穿着?|现在穿着?|身上穿着?|换上了?|换成了?|改穿了?|穿上了?|穿着|身穿|一身|一套|一件|一条)+"
)
_OUTFIT_MATCH_TAIL_SUFFIXES: tuple[str, ...] = (
    "穿搭",
    "套装",
    "服饰",
    "装扮",
    "搭配",
    "造型",
    "组合",
)
_OUTFIT_MATCH_FILLER_BIGRAMS: frozenset[str] = frozenset(
    {
        "套装",
        "穿搭",
        "服饰",
        "衣服",
        "装扮",
        "搭配",
        "造型",
        "款式",
        "风格",
        "日常",
        "外出",
        "居家",
        "今天",
        "今日",
        "穿着",
        "换上",
        "换成",
        "一件",
        "一套",
        "一条",
        "一身",
        "配着",
        "搭配",
    }
)
_OUTFIT_MATCH_PURE_COLOR_BIGRAMS: frozenset[str] = frozenset(
    {
        "米白",
        "奶白",
        "纯白",
        "雪白",
        "白色",
        "黑色",
        "纯黑",
        "墨黑",
        "粉色",
        "浅粉",
        "樱粉",
        "淡粉",
        "蓝色",
        "浅蓝",
        "深蓝",
        "天蓝",
        "藏青",
        "雾蓝",
        "红色",
        "酒红",
        "深红",
        "绯红",
        "米色",
        "米杏",
        "卡其",
        "燕麦",
        "灰色",
        "浅灰",
        "深灰",
        "绿色",
        "浅绿",
        "墨绿",
        "紫色",
        "浅紫",
        "淡紫",
        "黄色",
        "鹅黄",
        "淡黄",
        "棕色",
        "浅棕",
        "深棕",
        "焦糖",
        "驼色",
        "杏色",
        "银色",
        "金色",
    }
)

# Explicit color family grouping used to hard-block contradictory color fuzzy matches
# (e.g. 白色连帽卫衣 vs 黑色连帽卫衣) while still allowing same-family aliases (奶白 vs 米白).
_OUTFIT_COLOR_FAMILY_TERMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("white", ("象牙白", "米白", "奶白", "乳白", "雪白", "纯白", "月白", "白色", "白")),
    ("black", ("墨黑", "炭黑", "深黑", "纯黑", "漆黑", "黑色", "黑")),
    ("gray", ("浅灰", "深灰", "银灰", "烟灰", "雾灰", "炭灰", "灰色", "灰")),
    ("red", ("酒红", "猩红", "绯红", "深红", "正红", "暗红", "砖红", "枣红", "朱红", "大红", "红色", "红")),
    ("pink", ("蜜桃粉", "樱粉", "浅粉", "桃粉", "玫红", "淡粉", "粉红", "嫩粉", "藕粉", "裸粉", "粉色", "粉")),
    (
        "blue",
        (
            "牛仔蓝",
            "浅蓝",
            "深蓝",
            "藏青",
            "天蓝",
            "宝蓝",
            "雾蓝",
            "海蓝",
            "湖蓝",
            "冰蓝",
            "靛蓝",
            "蔚蓝",
            "淡青",
            "水青",
            "青色",
            "蓝色",
            "蓝",
            "青",
        ),
    ),
    ("green", ("牛油果绿", "薄荷绿", "墨绿", "浅绿", "军绿", "翠绿", "嫩绿", "草绿", "橄榄绿", "绿色", "绿")),
    ("yellow", ("柠檬黄", "米黄", "鹅黄", "姜黄", "淡黄", "明黄", "暖黄", "金色", "黄色", "黄", "金")),
    ("purple", ("薰衣草紫", "香芋紫", "浅紫", "深紫", "淡紫", "丁香紫", "葡萄紫", "紫色", "紫")),
    (
        "brown",
        (
            "咖啡色",
            "焦糖色",
            "奶茶色",
            "卡其色",
            "巧克力",
            "驼色",
            "浅棕",
            "深棕",
            "棕色",
            "浅咖",
            "深咖",
            "咖色",
            "咖啡",
            "焦糖",
            "奶茶",
            "卡其",
            "栗色",
            "可可",
            "棕",
            "咖",
            "驼",
        ),
    ),
    ("orange", ("珊瑚橘", "橘红", "橙红", "橘色", "橙色", "焦橘", "橘", "橙")),
)
_OUTFIT_COLOR_TERM_TO_FAMILY: dict[str, str] = {
    term: family
    for family, terms in _OUTFIT_COLOR_FAMILY_TERMS
    for term in terms
}
_OUTFIT_COLOR_TERM_RE = re.compile(
    "|".join(
        re.escape(term)
        for term in sorted(_OUTFIT_COLOR_TERM_TO_FAMILY, key=len, reverse=True)
    )
)
# Mask common non-garment compounds (drinks, places, body/hair/eye traits) so they never
# trigger spurious clothing color contradictions (e.g. "咖啡馆喝红茶", "银发", "黑瞳").
_NON_CLOTHING_COLOR_CONTEXT_RE = re.compile(
    r"咖啡(?:馆|厅|店|屋|机|杯|豆|桌|香)|(?:喝|买|泡|端|点)咖啡|"
    r"(?:喝|买|端|点)奶茶|奶茶(?:店|杯|铺)|"
    r"红茶|红酒|红豆|红包|红灯|红唇|红润|口红|腮红|脸红|泛红|微红|涨红|耳红|"
    r"白桃|白天|白开水|空白|明白|表白|告白|独白|留白|白皙|"
    r"黑夜|天黑|擦黑|黑板|黑咖啡|冰咖啡|"
    r"青春|青年|青梅|青草|沥青|"
    r"绿茶|绿植|绿灯|绿豆|黄昏|昏黄|蛋黄|"
    r"粉丝|面粉|淀粉|花粉|粉尘|米粉|紫外线|紫菜|灰尘|积灰|心灰|"
    r"金属|五金|现金|奖金|租金|押金|棕榈|骆驼|驼背|橙汁|橘子|"
    r"(?:黑|白|银|金|棕|蓝|红|粉|紫|绿|灰)(?:发|瞳|眼|眸|眉)"
)

_CATEGORY_ZH: dict[str, str] = {
    "outdoor": "外出",
    "homewear": "居家",
    "sleepwear": "睡衣",
    "formal": "礼服",
    "special": "特别",
    "accessory": "配饰",
}
_SEASON_ZH: dict[str, str] = {
    "spring": "春",
    "summer": "夏",
    "autumn": "秋",
    "winter": "冬",
}

__all__ = [
    # Re-exported from wardrobe_assets
    "WARDROBE_CATEGORIES",
    "WARDROBE_SEASONS",
    "WARDROBE_ITEM_SOURCES",
    "OUTFIT_LOG_SOURCES",
    "WARDROBE_ASSET_MAX_BYTES",
    "OUTFIT_DESC_MAX_CHARS",
    "WARDROBE_ITEM_DESC_MAX_CHARS",
    "WEATHER_MAX_CHARS",
    "normalize_etag",
    "format_http_etag",
    "etag_matches",
    "build_wardrobe_asset_url",
    "save_wardrobe_asset",
    "copy_chat_upload_to_wardrobe",
    "clone_wardrobe_asset",
    "resolve_wardrobe_asset",
    "gc_wardrobe_asset_if_unreferenced",
    "format_outfit_one_line",
    "needs_wardrobe_prompt_context",
    "needs_outfit_processing",
    "needs_photo_lookback",
    # Store helpers & DB operations
    "WARDROBE_IMAGE_STYLES",
    "EMPTY_OUTFIT_FINGERPRINT",
    "UNAVAILABLE_OUTFIT_FINGERPRINT",
    "parse_current_outfit_json",
    "compute_outfit_fingerprint",
    "get_current_outfit",
    "get_current_outfit_raw_for_cas",
    "list_wardrobe_items",
    "get_wardrobe_item",
    "create_wardrobe_item",
    "batch_create_wardrobe_items",
    "update_wardrobe_item",
    "delete_wardrobe_item",
    "match_wardrobe_item_by_text",
    "get_current_outfit",
    "wear_outfit",
    "wear_outfit_if_unchanged",
    "set_outfit_lock",
    "list_outfit_logs",
    "get_town_weather",
    "update_town_weather",
    "create_pending_gift",
    "list_pending_gifts",
    "claim_pending_gift",
    "dismiss_pending_gift",
    "undo_gift_item",
    "build_compact_wardrobe_catalog",
    "build_planner_wardrobe_brief",
]


# ---------------------------------------------------------------------------
# Internal Parsing, Validation & Config Helpers
# ---------------------------------------------------------------------------


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        return []


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _collapse_ws(text: str, max_chars: int) -> str:
    compact = _WS_RE.sub(" ", text).strip()
    if max_chars > 0 and len(compact) > max_chars:
        return compact[: max_chars - 1].rstrip("，、；：,. ") + "…"
    return compact


def _validate_date_str(value: str) -> str:
    cleaned = value.strip()
    if not _DATE_RE.fullmatch(cleaned):
        raise AppError(
            "ERR_INVALID_DATE",
            f"非法日期格式：{value}（需 YYYY-MM-DD）",
            status_code=400,
            detail={"date": value},
        )
    try:
        date.fromisoformat(cleaned)
    except ValueError as exc:
        raise AppError(
            "ERR_INVALID_DATE",
            f"无效日期：{cleaned}",
            status_code=400,
            detail={"date": cleaned},
        ) from exc
    return cleaned


async def _resolve_local_date(db: Database, local_date: str | None = None) -> str:
    if isinstance(local_date, str) and local_date.strip():
        return _validate_date_str(local_date)
    tz_name = str(await db.get_config("system_timezone", "Asia/Shanghai") or "Asia/Shanghai")
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        logger.warning("Invalid system_timezone=%r; falling back to UTC", tz_name)
        tz = ZoneInfo("UTC")
    return datetime.now(timezone.utc).astimezone(tz).strftime("%Y-%m-%d")


def _validate_character_id(character_id: str) -> str:
    if not isinstance(character_id, str) or not character_id.strip():
        raise AppError("ERR_INVALID_INPUT", "character_id 不能为空", status_code=400)
    return character_id.strip()


def _validate_category(category: Any) -> str:
    if not isinstance(category, str) or category not in WARDROBE_CATEGORIES:
        raise AppError(
            "ERR_INVALID_CATEGORY",
            f"非法服饰分类：{category!r}",
            status_code=400,
            detail={"category": category, "allowed": list(WARDROBE_CATEGORIES)},
        )
    return category


def _validate_item_source(source: Any) -> str:
    if not isinstance(source, str) or source not in WARDROBE_ITEM_SOURCES:
        raise AppError(
            "ERR_INVALID_SOURCE",
            f"非法衣橱来源：{source!r}",
            status_code=400,
            detail={"source": source, "allowed": list(WARDROBE_ITEM_SOURCES)},
        )
    return source


def _validate_outfit_source(source: Any) -> str:
    if not isinstance(source, str) or source not in OUTFIT_LOG_SOURCES:
        raise AppError(
            "ERR_INVALID_SOURCE",
            f"非法穿搭来源：{source!r}",
            status_code=400,
            detail={"source": source, "allowed": list(OUTFIT_LOG_SOURCES)},
        )
    return source


def _validate_item_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise AppError("ERR_INVALID_INPUT", "服饰名称不能为空", status_code=400)
    cleaned = name.strip()
    if len(cleaned) > WARDROBE_ITEM_NAME_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_INPUT",
            f"服饰名称不能超过 {WARDROBE_ITEM_NAME_MAX_CHARS} 个字符",
            status_code=400,
            detail={"max_chars": WARDROBE_ITEM_NAME_MAX_CHARS, "length": len(cleaned)},
        )
    return cleaned


def _validate_item_description(description: Any) -> str:
    """Validate wardrobe item description while preserving verbatim original text (no .strip())."""
    if not isinstance(description, str) or not description.strip():
        raise AppError("ERR_INVALID_INPUT", "服饰描述不能为空", status_code=400)
    if len(description) > WARDROBE_ITEM_DESC_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_INPUT",
            f"服饰描述不能超过 {WARDROBE_ITEM_DESC_MAX_CHARS} 个字符",
            status_code=400,
            detail={"max_chars": WARDROBE_ITEM_DESC_MAX_CHARS, "length": len(description)},
        )
    return description


def _validate_visual_tags(visual_tags: Any) -> str:
    if visual_tags is None:
        return ""
    if not isinstance(visual_tags, str):
        raise AppError("ERR_INVALID_INPUT", "visual_tags 必须为字符串", status_code=400)
    if len(visual_tags) > WARDROBE_VISUAL_TAGS_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_INPUT",
            f"visual_tags 不能超过 {WARDROBE_VISUAL_TAGS_MAX_CHARS} 个字符",
            status_code=400,
            detail={"max_chars": WARDROBE_VISUAL_TAGS_MAX_CHARS, "length": len(visual_tags)},
        )
    return visual_tags


def _validate_seasons(seasons: Any) -> list[str]:
    if seasons is None:
        return []
    if not isinstance(seasons, (list, tuple)):
        raise AppError("ERR_INVALID_SEASON", "seasons 必须为数组", status_code=400)
    seen: set[str] = set()
    out: list[str] = []
    for entry in seasons:
        if not isinstance(entry, str) or entry not in WARDROBE_SEASONS:
            raise AppError(
                "ERR_INVALID_SEASON",
                f"非法季节标签：{entry!r}",
                status_code=400,
                detail={"season": entry, "allowed": list(WARDROBE_SEASONS)},
            )
        if entry not in seen:
            seen.add(entry)
            out.append(entry)
    return out


def _validate_weather_tags(weather_tags: Any) -> list[str]:
    if weather_tags is None:
        return []
    if not isinstance(weather_tags, (list, tuple)):
        raise AppError("ERR_INVALID_INPUT", "weather_tags 必须为数组", status_code=400)
    seen: set[str] = set()
    out: list[str] = []
    for entry in weather_tags:
        if not isinstance(entry, str):
            raise AppError("ERR_INVALID_INPUT", "weather_tags 元素必须为字符串", status_code=400)
        tok = entry.strip()
        if not tok:
            continue
        if len(tok) > 32:
            raise AppError("ERR_INVALID_INPUT", "单个天气标签不能超过 32 个字符", status_code=400)
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
        if len(out) >= 16:
            break
    return out


def _clean_optional_asset(
    image_asset_id: str | None,
    image_etag: str | None,
) -> tuple[str | None, str | None]:
    aid = image_asset_id.strip() if isinstance(image_asset_id, str) and image_asset_id.strip() else None
    if not aid:
        return None, None
    etag = normalize_etag(image_etag) or None
    return aid, etag


def _validate_image_style(image_style: Any) -> str:
    if image_style is None:
        return ""
    if not isinstance(image_style, str):
        raise AppError("ERR_INVALID_INPUT", "image_style 必须为字符串", status_code=400)
    cleaned = image_style.strip()
    if cleaned not in WARDROBE_IMAGE_STYLES:
        raise AppError(
            "ERR_INVALID_IMAGE_STYLE",
            f"非法服饰参考图风格：{image_style!r}",
            status_code=400,
            detail={"image_style": image_style, "allowed": list(WARDROBE_IMAGE_STYLES)},
        )
    return cleaned


def _normalize_image_style_safe(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()
    return cleaned if cleaned in WARDROBE_IMAGE_STYLES else ""


async def _ensure_character_exists(db: Database, character_id: str) -> None:
    row = await db.fetchone("SELECT id FROM characters WHERE id = ?", (character_id,))
    if row is None:
        raise AppError(
            "ERR_CHARACTER_NOT_FOUND",
            f"角色 '{character_id}' 不存在",
            status_code=404,
            detail={"character_id": character_id},
        )


async def _read_config_dict_in_conn(conn: aiosqlite.Connection, key: str) -> dict[str, Any]:
    async with conn.execute("SELECT value_json FROM system_config WHERE key = ?", (key,)) as cur:
        row = await cur.fetchone()
    if row is None or not row["value_json"]:
        return {}
    try:
        parsed = json.loads(row["value_json"])
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


async def _write_config_dict_in_conn(
    conn: aiosqlite.Connection,
    key: str,
    data: dict[str, Any],
    now_iso: str,
    *,
    max_entries: int | None = None,
    sort_by_colon_date: bool = False,
) -> None:
    trimmed = dict(data)
    if max_entries is not None and len(trimmed) > max_entries:
        if sort_by_colon_date:
            keep_keys = sorted(
                trimmed.keys(),
                key=lambda k: (k.rsplit(":", 1)[-1], k),
                reverse=True,
            )[:max_entries]
        else:
            keep_keys = sorted(trimmed.keys(), reverse=True)[:max_entries]
        trimmed = {k: trimmed[k] for k in keep_keys}

    payload = json.dumps(trimmed, ensure_ascii=False)
    await conn.execute(
        """
        INSERT INTO system_config (key, value_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
        """,
        (key, payload, now_iso),
    )


async def _upsert_character_outfit_in_conn(
    conn: aiosqlite.Connection,
    character_id: str,
    outfit: dict[str, Any] | None,
    now_iso: str,
) -> None:
    payload = json.dumps(outfit, ensure_ascii=False) if outfit is not None else "{}"
    cur = await conn.execute(
        """
        UPDATE character_states
        SET current_outfit_json = ?, updated_at = ?
        WHERE character_id = ?
        """,
        (payload, now_iso, character_id),
    )
    if cur.rowcount == 0:
        await conn.execute(
            """
            INSERT INTO character_states (character_id, mood_updated_at, current_outfit_json, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (character_id, now_iso, payload, now_iso),
        )


# ---------------------------------------------------------------------------
# Row / JSON Serializers (100% aligned with frontend/src/lib/types.ts)
# ---------------------------------------------------------------------------


def _row_to_wardrobe_item(row: aiosqlite.Row) -> dict[str, Any]:
    keys = set(row.keys())
    asset_id = row["image_asset_id"] or None
    etag = normalize_etag(row["image_etag"]) or None if asset_id else None
    image_style = _normalize_image_style_safe(row["image_style"]) if "image_style" in keys else ""
    return {
        "id": str(row["id"]),
        "character_id": str(row["character_id"]),
        "name": str(row["name"]),
        "category": str(row["category"]),
        "description": str(row["description"]),
        "visual_tags": str(row["visual_tags"] or ""),
        "seasons": [str(s) for s in _parse_json_list(row["seasons_json"]) if isinstance(s, str)],
        "weather_tags": [str(t) for t in _parse_json_list(row["weather_tags_json"]) if isinstance(t, str)],
        "image_asset_id": asset_id,
        "image_etag": etag,
        "image_style": image_style,
        "image_url": build_wardrobe_asset_url(asset_id, etag),
        "source": str(row["source"]),
        "source_message_id": int(row["source_message_id"]) if row["source_message_id"] is not None else None,
        "is_favorite": bool(row["is_favorite"]),
        "wear_count": int(row["wear_count"] or 0),
        "last_worn_date": str(row["last_worn_date"]) if row["last_worn_date"] else None,
        "archived": bool(row["archived"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _row_to_outfit_log(row: aiosqlite.Row) -> dict[str, Any]:
    keys = set(row.keys())
    asset_id = row["image_asset_id"] or None
    joined_etag = row["joined_image_etag"] if "joined_image_etag" in keys else None
    etag = normalize_etag(joined_etag) or None if asset_id else None
    return {
        "id": str(row["id"]),
        "character_id": str(row["character_id"]),
        "local_date": str(row["local_date"]),
        "hour": int(row["hour"]) if row["hour"] is not None else None,
        "wardrobe_item_id": str(row["wardrobe_item_id"]) if row["wardrobe_item_id"] else None,
        "outfit_name": str(row["outfit_name"] or ""),
        "outfit_description": str(row["outfit_description"] or ""),
        "visual_tags": str(row["visual_tags"] or ""),
        "accessories_text": str(row["accessories_text"] or ""),
        "state_note": str(row["state_note"] or ""),
        "image_asset_id": asset_id,
        "image_etag": etag,
        "image_url": build_wardrobe_asset_url(asset_id, etag),
        "source": str(row["source"]),
        "locked_by_user": bool(row["locked_by_user"]),
        "trigger_message_id": int(row["trigger_message_id"]) if row["trigger_message_id"] is not None else None,
        "created_at": str(row["created_at"]),
    }


def _clean_optional_msg_id(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _build_current_outfit_dict(
    *,
    local_date: str,
    wardrobe_item_id: str | None,
    name: str,
    category: str,
    description: str,
    visual_tags: str,
    accessories_text: str,
    state_note: str,
    image_asset_id: str | None,
    image_etag: str | None,
    image_style: str = "",
    source: str,
    locked_by_user: bool,
    updated_at: str,
    item_source: str | None = None,
    wear_count: int | None = None,
    trigger_message_id: int | None = None,
    dressed_for_message_id: int | None = None,
) -> dict[str, Any]:
    clean_aid, clean_etag = _clean_optional_asset(image_asset_id, image_etag)
    clean_style = _normalize_image_style_safe(image_style) if clean_aid else ""
    clean_item_source = (
        item_source.strip()
        if isinstance(item_source, str) and item_source.strip() in WARDROBE_ITEM_SOURCES
        else None
    )
    clean_wear_count: int | None = None
    if wear_count is not None and not isinstance(wear_count, bool):
        try:
            parsed_wc = int(wear_count)
            if parsed_wc >= 0:
                clean_wear_count = parsed_wc
        except (TypeError, ValueError):
            clean_wear_count = None
    return {
        "local_date": local_date,
        "wardrobe_item_id": wardrobe_item_id or None,
        "name": name,
        "category": category or "outdoor",
        "description": description,
        "visual_tags": visual_tags,
        "accessories_text": accessories_text,
        "state_note": state_note,
        "image_asset_id": clean_aid,
        "image_etag": clean_etag,
        "image_style": clean_style,
        "image_url": build_wardrobe_asset_url(clean_aid, clean_etag),
        "source": source or "fallback",
        "item_source": clean_item_source,
        "wear_count": clean_wear_count,
        "locked_by_user": bool(locked_by_user),
        "trigger_message_id": _clean_optional_msg_id(trigger_message_id),
        "dressed_for_message_id": _clean_optional_msg_id(dressed_for_message_id),
        "updated_at": updated_at,
    }


def parse_current_outfit_json(raw: Any) -> dict[str, Any] | None:
    """O(1) pure parser for ``character_states.current_outfit_json``."""
    data = _parse_json_dict(raw)
    if not data:
        return None
    name = str(data.get("name") or data.get("outfit_name") or "")
    description = str(data.get("description") or data.get("outfit_description") or "")
    if not name.strip() and not description.strip():
        return None
    outfit = _build_current_outfit_dict(
        local_date=str(data.get("local_date") or ""),
        wardrobe_item_id=str(data["wardrobe_item_id"]) if data.get("wardrobe_item_id") else None,
        name=name,
        category=str(data.get("category") or "outdoor"),
        description=description,
        visual_tags=str(data.get("visual_tags") or ""),
        accessories_text=str(data.get("accessories_text") or ""),
        state_note=str(data.get("state_note") or ""),
        image_asset_id=str(data["image_asset_id"]) if data.get("image_asset_id") else None,
        image_etag=str(data["image_etag"]) if data.get("image_etag") else None,
        image_style=str(data.get("image_style") or ""),
        source=str(data.get("source") or "fallback"),
        item_source=data.get("item_source"),
        wear_count=data.get("wear_count"),
        locked_by_user=bool(data.get("locked_by_user", False)),
        trigger_message_id=data.get("trigger_message_id"),
        dressed_for_message_id=data.get("dressed_for_message_id"),
        updated_at=str(data.get("updated_at") or ""),
    )
    if isinstance(data.get("free_layers"), dict) and not outfit.get("wardrobe_item_id"):
        outfit["free_layers"] = data["free_layers"]
        if data.get("allow_weather") is True:
            outfit["allow_weather"] = True
    return outfit


def _outfit_from_log_row(row: aiosqlite.Row, *, updated_at: str | None = None) -> dict[str, Any]:
    keys = set(row.keys())
    asset_id = str(row["image_asset_id"]) if row["image_asset_id"] else None
    joined_etag = row["joined_image_etag"] if "joined_image_etag" in keys else None
    joined_cat = row["joined_category"] if "joined_category" in keys else None
    joined_style = row["joined_image_style"] if "joined_image_style" in keys else ""
    joined_aid = row["joined_image_asset_id"] if "joined_image_asset_id" in keys else None
    joined_item_source = row["joined_item_source"] if "joined_item_source" in keys else None
    joined_wear_count = row["joined_wear_count"] if "joined_wear_count" in keys else None
    log_source = str(row["source"] or "fallback")
    effective_item_source = (
        str(joined_item_source).strip()
        if joined_item_source
        else ("gift" if log_source == "chat_gift" else None)
    )
    effective_style = (
        str(joined_style or "")
        if asset_id and (not joined_aid or str(joined_aid) == asset_id)
        else ""
    )
    return _build_current_outfit_dict(
        local_date=str(row["local_date"]),
        wardrobe_item_id=str(row["wardrobe_item_id"]) if row["wardrobe_item_id"] else None,
        name=str(row["outfit_name"] or ""),
        category=str(joined_cat or "outdoor"),
        description=str(row["outfit_description"] or ""),
        visual_tags=str(row["visual_tags"] or ""),
        accessories_text=str(row["accessories_text"] or ""),
        state_note=str(row["state_note"] or ""),
        image_asset_id=asset_id,
        image_etag=str(joined_etag) if joined_etag else None,
        image_style=effective_style,
        source=log_source,
        item_source=effective_item_source,
        wear_count=joined_wear_count,
        locked_by_user=bool(row["locked_by_user"]),
        trigger_message_id=row["trigger_message_id"] if "trigger_message_id" in keys else None,
        dressed_for_message_id=None,
        updated_at=updated_at or str(row["created_at"]),
    )


async def _load_char_name_map(db: Database, char_ids: list[str]) -> dict[str, str]:
    unique = [cid for cid in dict.fromkeys(char_ids) if cid]
    if not unique:
        return {}
    placeholders = ",".join("?" for _ in unique)
    rows = await db.fetchall(
        f"SELECT id, name FROM characters WHERE id IN ({placeholders})",
        tuple(unique),
    )
    return {str(r["id"]): str(r["name"] or r["id"]) for r in rows}


def _row_to_pending_gift(row: aiosqlite.Row, char_name_map: dict[str, str]) -> dict[str, Any]:
    asset_id = str(row["image_asset_id"]) if row["image_asset_id"] else None
    etag = normalize_etag(row["image_etag"]) or None if asset_id else None
    cand_ids = [str(c).strip() for c in _parse_json_list(row["candidate_char_ids_json"]) if str(c).strip()]
    return {
        "id": str(row["id"]),
        "room_key": str(row["room_key"]),
        "trigger_message_id": int(row["trigger_message_id"]),
        "source_upload_id": str(row["source_upload_id"]) if row["source_upload_id"] else None,
        "image_asset_id": asset_id,
        "image_etag": etag,
        "image_url": build_wardrobe_asset_url(asset_id, etag),
        "item": _parse_json_dict(row["item_json"]),
        "candidate_char_ids": cand_ids,
        "candidate_characters": [
            {"id": cid, "name": char_name_map.get(cid, cid)} for cid in cand_ids
        ],
        "wear_immediately": bool(row["wear_immediately"]),
        "status": str(row["status"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


# ---------------------------------------------------------------------------
# 1. Wardrobe Items CRUD (Strict character_id Isolation)
# ---------------------------------------------------------------------------


async def list_wardrobe_items(
    db: Database,
    character_id: str,
    *,
    category: str | None = None,
    search: str | None = None,
    favorite_only: bool = False,
    include_archived: bool = False,
) -> list[dict[str, Any]]:
    char_id = _validate_character_id(character_id)
    clauses = ["character_id = ?"]
    params: list[Any] = [char_id]

    if not include_archived:
        clauses.append("archived = 0")

    if isinstance(category, str) and category.strip() and category.strip() != "all":
        clauses.append("category = ?")
        params.append(_validate_category(category.strip()))

    if favorite_only:
        clauses.append("is_favorite = 1")

    if isinstance(search, str) and search.strip():
        escaped = (
            search.strip()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        pattern = f"%{escaped}%"
        clauses.append(
            "(name LIKE ? ESCAPE '\\' OR description LIKE ? ESCAPE '\\' "
            "OR visual_tags LIKE ? ESCAPE '\\' OR weather_tags_json LIKE ? ESCAPE '\\')"
        )
        params.extend([pattern, pattern, pattern, pattern])

    sql = (
        f"SELECT * FROM wardrobe_items WHERE {' AND '.join(clauses)} "
        "ORDER BY is_favorite DESC, updated_at DESC, created_at DESC"
    )
    rows = await db.fetchall(sql, tuple(params))
    return [_row_to_wardrobe_item(r) for r in rows]


async def get_wardrobe_item(
    db: Database,
    item_id: str,
    *,
    character_id: str | None = None,
) -> dict[str, Any] | None:
    if not isinstance(item_id, str) or not item_id.strip():
        return None
    if character_id is not None:
        row = await db.fetchone(
            "SELECT * FROM wardrobe_items WHERE id = ? AND character_id = ?",
            (item_id.strip(), character_id.strip()),
        )
    else:
        row = await db.fetchone("SELECT * FROM wardrobe_items WHERE id = ?", (item_id.strip(),))
    return _row_to_wardrobe_item(row) if row is not None else None


async def create_wardrobe_item(
    db: Database,
    character_id: str,
    *,
    name: str,
    description: str,
    category: str = "outdoor",
    visual_tags: str = "",
    seasons: list[str] | None = None,
    weather_tags: list[str] | None = None,
    image_asset_id: str | None = None,
    image_etag: str | None = None,
    image_style: str = "",
    source: str = "user",
    source_message_id: int | None = None,
    is_favorite: bool = False,
) -> dict[str, Any]:
    char_id = _validate_character_id(character_id)
    await _ensure_character_exists(db, char_id)

    clean_name = _validate_item_name(name)
    raw_description = _validate_item_description(description)
    clean_category = _validate_category(category)
    clean_source = _validate_item_source(source)
    raw_visual_tags = _validate_visual_tags(visual_tags)
    clean_seasons = _validate_seasons(seasons)
    clean_weather_tags = _validate_weather_tags(weather_tags)
    clean_aid, clean_etag = _clean_optional_asset(image_asset_id, image_etag)
    clean_image_style = _validate_image_style(image_style)

    item_id = _new_id("wi")
    now_iso = utc_now_iso()
    msg_id = int(source_message_id) if source_message_id is not None else None

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO wardrobe_items (
                id, character_id, name, category, description, visual_tags,
                seasons_json, weather_tags_json, image_asset_id, image_etag, image_style,
                source, source_message_id, is_favorite, wear_count,
                last_worn_date, archived, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, 0, ?, ?)
            """,
            (
                item_id,
                char_id,
                clean_name,
                clean_category,
                raw_description,
                raw_visual_tags,
                json.dumps(clean_seasons, ensure_ascii=False),
                json.dumps(clean_weather_tags, ensure_ascii=False),
                clean_aid,
                clean_etag,
                clean_image_style,
                clean_source,
                msg_id,
                1 if is_favorite else 0,
                now_iso,
                now_iso,
            ),
        )

    created = await get_wardrobe_item(db, item_id)
    assert created is not None
    return created


async def batch_create_wardrobe_items(
    db: Database,
    character_id: str,
    items: list[dict[str, Any]],
    *,
    source: str = "ai",
) -> list[dict[str, Any]]:
    char_id = _validate_character_id(character_id)
    await _ensure_character_exists(db, char_id)
    default_source = _validate_item_source(source)

    if not items:
        return []
    if not isinstance(items, list):
        raise AppError("ERR_INVALID_INPUT", "items 必须为列表", status_code=400)

    prepared: list[tuple[str, dict[str, Any]]] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise AppError(
                "ERR_INVALID_INPUT",
                f"第 {idx + 1} 条服饰必须为对象",
                status_code=400,
            )
        clean_aid, clean_etag = _clean_optional_asset(
            entry.get("image_asset_id"),
            entry.get("image_etag"),
        )
        msg_raw = entry.get("source_message_id")
        prepared.append(
            (
                _new_id("wi"),
                {
                    "name": _validate_item_name(entry.get("name")),
                    "description": _validate_item_description(entry.get("description")),
                    "category": _validate_category(entry.get("category", "outdoor")),
                    "visual_tags": _validate_visual_tags(entry.get("visual_tags", "")),
                    "seasons": _validate_seasons(entry.get("seasons")),
                    "weather_tags": _validate_weather_tags(entry.get("weather_tags")),
                    "image_asset_id": clean_aid,
                    "image_etag": clean_etag,
                    "image_style": _validate_image_style(entry.get("image_style", "")),
                    "source": _validate_item_source(entry.get("source") or default_source),
                    "source_message_id": int(msg_raw) if msg_raw is not None else None,
                    "is_favorite": bool(entry.get("is_favorite", False)),
                },
            )
        )

    now_iso = utc_now_iso()
    created_ids: list[str] = []
    async with db.write_transaction() as conn:
        for item_id, data in prepared:
            await conn.execute(
                """
                INSERT INTO wardrobe_items (
                    id, character_id, name, category, description, visual_tags,
                    seasons_json, weather_tags_json, image_asset_id, image_etag, image_style,
                    source, source_message_id, is_favorite, wear_count,
                    last_worn_date, archived, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, 0, ?, ?)
                """,
                (
                    item_id,
                    char_id,
                    data["name"],
                    data["category"],
                    data["description"],
                    data["visual_tags"],
                    json.dumps(data["seasons"], ensure_ascii=False),
                    json.dumps(data["weather_tags"], ensure_ascii=False),
                    data["image_asset_id"],
                    data["image_etag"],
                    data["image_style"],
                    data["source"],
                    data["source_message_id"],
                    1 if data["is_favorite"] else 0,
                    now_iso,
                    now_iso,
                ),
            )
            created_ids.append(item_id)

    placeholders = ",".join("?" for _ in created_ids)
    rows = await db.fetchall(
        f"SELECT * FROM wardrobe_items WHERE id IN ({placeholders})",
        tuple(created_ids),
    )
    by_id = {str(r["id"]): _row_to_wardrobe_item(r) for r in rows}
    return [by_id[iid] for iid in created_ids if iid in by_id]


async def update_wardrobe_item(
    db: Database,
    settings: Settings,
    item_id: str,
    updates: dict[str, Any],
    *,
    character_id: str | None = None,
) -> dict[str, Any]:
    existing_row = await db.fetchone("SELECT * FROM wardrobe_items WHERE id = ?", (item_id,))
    if existing_row is None or (character_id is not None and existing_row["character_id"] != character_id):
        raise AppError(
            "ERR_WARDROBE_ITEM_NOT_FOUND",
            f"衣橱服饰不存在：{item_id}",
            status_code=404,
            detail={"item_id": item_id},
        )

    if not isinstance(updates, dict):
        raise AppError("ERR_INVALID_INPUT", "updates 必须为对象", status_code=400)

    char_id = str(existing_row["character_id"])
    old_asset_id = str(existing_row["image_asset_id"]) if existing_row["image_asset_id"] else None

    new_name = _validate_item_name(updates["name"]) if "name" in updates else str(existing_row["name"])
    new_category = (
        _validate_category(updates["category"]) if "category" in updates else str(existing_row["category"])
    )
    new_description = (
        _validate_item_description(updates["description"])
        if "description" in updates
        else str(existing_row["description"])
    )
    new_visual_tags = (
        _validate_visual_tags(updates["visual_tags"])
        if "visual_tags" in updates
        else str(existing_row["visual_tags"] or "")
    )
    new_seasons_json = (
        json.dumps(_validate_seasons(updates["seasons"]), ensure_ascii=False)
        if "seasons" in updates
        else str(existing_row["seasons_json"] or "[]")
    )
    new_weather_tags_json = (
        json.dumps(_validate_weather_tags(updates["weather_tags"]), ensure_ascii=False)
        if "weather_tags" in updates
        else str(existing_row["weather_tags_json"] or "[]")
    )
    new_is_favorite = (
        int(bool(updates["is_favorite"]))
        if "is_favorite" in updates
        else int(existing_row["is_favorite"] or 0)
    )
    new_archived = (
        int(bool(updates["archived"]))
        if "archived" in updates
        else int(existing_row["archived"] or 0)
    )

    if "image_asset_id" in updates:
        raw_aid = updates.get("image_asset_id")
        raw_etag = updates.get("image_etag") if "image_etag" in updates else None
        new_asset_id, new_etag = _clean_optional_asset(raw_aid, raw_etag)
        if new_asset_id and not new_etag:
            resolved = resolve_wardrobe_asset(settings, new_asset_id)
            if resolved is not None:
                new_etag = normalize_etag(resolved[2]) or None
    else:
        new_asset_id = old_asset_id
        if "image_etag" in updates:
            new_etag = normalize_etag(updates.get("image_etag")) or None if new_asset_id else None
        else:
            new_etag = str(existing_row["image_etag"]) if existing_row["image_etag"] else None

    existing_keys = set(existing_row.keys())
    old_image_style = (
        _normalize_image_style_safe(existing_row["image_style"])
        if "image_style" in existing_keys
        else ""
    )
    if "image_style" in updates:
        new_image_style = _validate_image_style(updates.get("image_style"))
    elif "image_asset_id" in updates and new_asset_id != old_asset_id:
        new_image_style = ""
    else:
        new_image_style = old_image_style

    now_iso = utc_now_iso()
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            UPDATE wardrobe_items
            SET name = ?, category = ?, description = ?, visual_tags = ?,
                seasons_json = ?, weather_tags_json = ?, image_asset_id = ?, image_etag = ?,
                image_style = ?, is_favorite = ?, archived = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                new_name,
                new_category,
                new_description,
                new_visual_tags,
                new_seasons_json,
                new_weather_tags_json,
                new_asset_id,
                new_etag,
                new_image_style,
                new_is_favorite,
                new_archived,
                now_iso,
                item_id,
            ),
        )

        # Keep character_states.current_outfit_json synchronized when wearing this item
        async with conn.execute(
            "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
            (char_id,),
        ) as cur:
            state_row = await cur.fetchone()
        cur_outfit = parse_current_outfit_json(state_row["current_outfit_json"]) if state_row else None
        if cur_outfit and cur_outfit.get("wardrobe_item_id") == item_id:
            synced = _build_current_outfit_dict(
                local_date=cur_outfit["local_date"],
                wardrobe_item_id=item_id,
                name=new_name,
                category=new_category,
                description=new_description,
                visual_tags=new_visual_tags,
                accessories_text=cur_outfit["accessories_text"],
                state_note=cur_outfit["state_note"],
                image_asset_id=new_asset_id,
                image_etag=new_etag,
                image_style=new_image_style,
                source=cur_outfit["source"],
                item_source=str(existing_row["source"] or "") or None,
                wear_count=int(existing_row["wear_count"] or 0),
                locked_by_user=cur_outfit["locked_by_user"],
                updated_at=now_iso,
            )
            await _upsert_character_outfit_in_conn(conn, char_id, synced, now_iso)
            if synced["local_date"]:
                outfit_cfg = await _read_config_dict_in_conn(conn, "daily_outfit_by_char_date")
                outfit_cfg[f"{char_id}:{synced['local_date']}"] = format_outfit_one_line(
                    synced, max_chars=OUTFIT_DESC_MAX_CHARS
                )
                await _write_config_dict_in_conn(
                    conn,
                    "daily_outfit_by_char_date",
                    outfit_cfg,
                    now_iso,
                    max_entries=DAILY_OUTFIT_CONFIG_MAX_ENTRIES,
                    sort_by_colon_date=True,
                )

    if old_asset_id and old_asset_id != new_asset_id:
        await gc_wardrobe_asset_if_unreferenced(db, settings, old_asset_id)

    updated = await get_wardrobe_item(db, item_id)
    assert updated is not None
    return updated


async def delete_wardrobe_item(
    db: Database,
    settings: Settings,
    item_id: str,
    *,
    character_id: str | None = None,
) -> dict[str, Any]:
    existing_row = await db.fetchone("SELECT * FROM wardrobe_items WHERE id = ?", (item_id,))
    if existing_row is None or (character_id is not None and existing_row["character_id"] != character_id):
        raise AppError(
            "ERR_WARDROBE_ITEM_NOT_FOUND",
            f"衣橱服饰不存在：{item_id}",
            status_code=404,
            detail={"item_id": item_id},
        )

    char_id = str(existing_row["character_id"])
    old_asset_id = str(existing_row["image_asset_id"]) if existing_row["image_asset_id"] else None
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        await conn.execute("DELETE FROM wardrobe_items WHERE id = ?", (item_id,))

        # Detach wardrobe_item_id and release deleted image reference if currently worn
        async with conn.execute(
            "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
            (char_id,),
        ) as cur:
            state_row = await cur.fetchone()
        cur_outfit = parse_current_outfit_json(state_row["current_outfit_json"]) if state_row else None
        if cur_outfit and cur_outfit.get("wardrobe_item_id") == item_id:
            clear_img = bool(old_asset_id and cur_outfit.get("image_asset_id") == old_asset_id)
            detached = _build_current_outfit_dict(
                local_date=cur_outfit["local_date"],
                wardrobe_item_id=None,
                name=cur_outfit["name"],
                category=cur_outfit["category"],
                description=cur_outfit["description"],
                visual_tags=cur_outfit["visual_tags"],
                accessories_text=cur_outfit["accessories_text"],
                state_note=cur_outfit["state_note"],
                image_asset_id=None if clear_img else cur_outfit["image_asset_id"],
                image_etag=None if clear_img else cur_outfit["image_etag"],
                image_style="" if clear_img else str(cur_outfit.get("image_style") or ""),
                source=cur_outfit["source"],
                locked_by_user=cur_outfit["locked_by_user"],
                updated_at=now_iso,
            )
            await _upsert_character_outfit_in_conn(conn, char_id, detached, now_iso)

    gc_deleted = False
    if old_asset_id:
        gc_deleted = await gc_wardrobe_asset_if_unreferenced(db, settings, old_asset_id)

    return {
        "ok": True,
        "deleted": True,
        "id": item_id,
        "character_id": char_id,
        "asset_gc_deleted": gc_deleted,
    }


# ---------------------------------------------------------------------------
# 2. Current Outfit, Wear, Lock & Outfit Logs
# ---------------------------------------------------------------------------


async def _outfit_for_date_in_conn(
    conn: aiosqlite.Connection,
    char_id: str,
    target_date: str,
) -> dict[str, Any] | None:
    """Resolve the outfit for a specific day inside an existing transaction.

    Order: same-day state snapshot, that day's newest outfit log, then the legacy
    ``daily_outfit_by_char_date`` map. Shared by ``get_current_outfit`` and
    ``set_outfit_lock`` so both read the identical snapshot under the same lock.
    """
    async with conn.execute(
        "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
        (char_id,),
    ) as cur:
        state_row = await cur.fetchone()
    state_outfit = parse_current_outfit_json(state_row["current_outfit_json"]) if state_row else None
    if state_outfit is not None and state_outfit.get("local_date") == target_date:
        return state_outfit

    async with conn.execute(
        """
        SELECT l.*, w.image_etag AS joined_image_etag, w.category AS joined_category,
               w.image_style AS joined_image_style, w.image_asset_id AS joined_image_asset_id,
               w.source AS joined_item_source, w.wear_count AS joined_wear_count
        FROM character_outfit_logs l
        LEFT JOIN wardrobe_items w ON l.wardrobe_item_id = w.id
        WHERE l.character_id = ? AND l.local_date = ?
        ORDER BY l.created_at DESC, l.rowid DESC
        LIMIT 1
        """,
        (char_id, target_date),
    ) as log_cur:
        log_row = await log_cur.fetchone()
    if log_row is not None:
        return _outfit_from_log_row(log_row)

    outfit_map = await _read_config_dict_in_conn(conn, "daily_outfit_by_char_date")
    legacy = outfit_map.get(f"{char_id}:{target_date}", "")
    if isinstance(legacy, str) and legacy.strip():
        return _build_current_outfit_dict(
            local_date=target_date,
            wardrobe_item_id=None,
            name="",
            category="outdoor",
            description=legacy,
            visual_tags="",
            accessories_text="",
            state_note="",
            image_asset_id=None,
            image_etag=None,
            source="fallback",
            locked_by_user=False,
            updated_at="",
        )
    return None


async def get_current_outfit(
    db: Database,
    character_id: str,
    local_date: str | None = None,
) -> dict[str, Any] | None:
    char_id = _validate_character_id(character_id)
    target_date = _validate_date_str(local_date) if isinstance(local_date, str) and local_date.strip() else None

    state_row = await db.fetchone(
        "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
        (char_id,),
    )
    state_outfit = parse_current_outfit_json(state_row["current_outfit_json"]) if state_row else None

    if target_date is None:
        if state_outfit is not None:
            return state_outfit
        fallback_date = await _resolve_local_date(db)
        outfit_map = await db.get_config("daily_outfit_by_char_date", {})
        legacy = outfit_map.get(f"{char_id}:{fallback_date}", "") if isinstance(outfit_map, dict) else ""
        if isinstance(legacy, str) and legacy.strip():
            return _build_current_outfit_dict(
                local_date=fallback_date,
                wardrobe_item_id=None,
                name="",
                category="outdoor",
                description=legacy,
                visual_tags="",
                accessories_text="",
                state_note="",
                image_asset_id=None,
                image_etag=None,
                source="fallback",
                locked_by_user=False,
                updated_at="",
            )
        return None

    if state_outfit is not None and state_outfit.get("local_date") == target_date:
        return state_outfit

    return await _outfit_for_date_in_conn(db.conn, char_id, target_date)


async def get_current_outfit_raw_for_cas(
    db: Database,
    character_id: str,
) -> dict[str, Any] | None:
    """Read the RAW outfit snapshot that outfit CAS compares against.

    Reads only ``character_states.current_outfit_json`` — the exact source
    ``_write_wear_outfit_atomic`` fingerprints as ``prev_outfit``. It deliberately
    skips the legacy ``daily_outfit_by_char_date`` fallback that
    :func:`get_current_outfit` applies, so a caller's pre-flight fingerprint can
    never disagree with the writer's in-transaction comparison (which would turn
    a cross-day or cold-start write into a spurious ``skipped_changed``).
    """
    char_id = _validate_character_id(character_id)
    state_row = await db.fetchone(
        "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
        (char_id,),
    )
    return parse_current_outfit_json(state_row["current_outfit_json"]) if state_row else None


EMPTY_OUTFIT_FINGERPRINT: str = "__empty_outfit__"
UNAVAILABLE_OUTFIT_FINGERPRINT: str = "__snapshot_unavailable__"


def compute_outfit_fingerprint(outfit: dict[str, Any] | None) -> str:
    """Compute a deterministic content+version fingerprint for CAS concurrency checks.

    Returns ``EMPTY_OUTFIT_FINGERPRINT`` (not ``""``) when ``outfit`` is ``None`` so CAS
    strictly distinguishes "observed empty initial outfit" from "no snapshot provided".
    """
    if not isinstance(outfit, dict):
        return EMPTY_OUTFIT_FINGERPRINT
    canonical = {
        "local_date": str(outfit.get("local_date") or ""),
        "wardrobe_item_id": str(outfit.get("wardrobe_item_id") or ""),
        "name": str(outfit.get("name") or ""),
        "category": str(outfit.get("category") or ""),
        "description": str(outfit.get("description") or ""),
        "visual_tags": str(outfit.get("visual_tags") or ""),
        "accessories_text": str(outfit.get("accessories_text") or ""),
        "state_note": str(outfit.get("state_note") or ""),
        "image_asset_id": str(outfit.get("image_asset_id") or ""),
        "image_etag": str(outfit.get("image_etag") or ""),
        "source": str(outfit.get("source") or ""),
        "locked_by_user": bool(outfit.get("locked_by_user", False)),
        "trigger_message_id": _clean_optional_msg_id(outfit.get("trigger_message_id")),
        "dressed_for_message_id": _clean_optional_msg_id(outfit.get("dressed_for_message_id")),
        "updated_at": str(outfit.get("updated_at") or ""),
    }
    if outfit.get("allow_weather") is True:
        canonical["allow_weather"] = True
    if "free_layers" in outfit:
        canonical["free_layers"] = outfit["free_layers"]
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _keeps_same_worn_garment(
    prev_outfit: dict[str, Any],
    *,
    wardrobe_item_id: str | None,
    name: str,
    description: str,
) -> bool:
    """Whether a wear call only annotates the currently worn garment.

    True when the request names the very same garment: same ``wardrobe_item_id``
    (both absent, or both equal) AND the incoming ``name`` / ``description`` are
    either empty (the writer then resolves them from the item row / current outfit)
    or already equal to the stored ones. Anything else is a garment change.
    """
    prev_id = str(prev_outfit.get("wardrobe_item_id") or "").strip() or None
    if wardrobe_item_id != prev_id:
        return False

    def _same_or_blank(candidate: str, stored: Any) -> bool:
        text = str(candidate or "").strip()
        return not text or text == str(stored or "").strip()

    return _same_or_blank(name, prev_outfit.get("name")) and _same_or_blank(
        description, prev_outfit.get("description")
    )


async def _write_wear_outfit_atomic(
    db: Database,
    character_id: str,
    *,
    wardrobe_item_id: str | None = None,
    name: str = "",
    description: str = "",
    category: str = "outdoor",
    visual_tags: str = "",
    accessories_text: str = "",
    state_note: str = "",
    image_asset_id: str | None = None,
    image_etag: str | None = None,
    image_style: str | None = None,
    source: str = "manual",
    locked_by_user: bool | None = None,
    trigger_message_id: int | None = None,
    dressed_for_message_id: int | None = None,
    local_date: str | None = None,
    hour: int | None = None,
    increment_wear_count: bool = True,
    clear_visual_tags: bool = False,
    cas_check: bool = False,
    allow_weather: bool = False,
    weather_dressing_update: dict[str, Any] | None = None,
    baseline_feels_like_c: float | None = None,
    free_layers: dict[str, Any] | None = None,
    preserve_free_layers: bool = False,
    respect_ai_dressing_guard: bool | None = None,
    expected_updated_at: str | None = None,
    expected_fingerprint: str | None = None,
    expected_world_id: str | None = None,
    forbid_override_if_locked: bool = False,
    allow_same_base_chat_reconcile: bool = False,
    reconcile_predicate: Any = None,
    skip_if_dressed_for_message: bool = False,
    enforce_message_monotonicity: bool | None = None,
) -> dict[str, Any]:
    """Single-transaction outfit write with optional atomic CAS version & lock guards."""
    char_id = _validate_character_id(character_id)
    clean_source = _validate_outfit_source(source)
    _validate_category(category)

    if hour is not None:
        hour_int = int(hour)
        if not (0 <= hour_int <= 23):
            raise AppError("ERR_INVALID_INPUT", "hour 必须在 0~23 之间", status_code=400)
    else:
        hour_int = None

    if not isinstance(accessories_text, str) or len(accessories_text) > OUTFIT_EXTRA_TEXT_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_INPUT",
            f"配饰备注不能超过 {OUTFIT_EXTRA_TEXT_MAX_CHARS} 个字符",
            status_code=400,
        )
    if not isinstance(state_note, str) or len(state_note) > OUTFIT_EXTRA_TEXT_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_INPUT",
            f"状态备注不能超过 {OUTFIT_EXTRA_TEXT_MAX_CHARS} 个字符",
            status_code=400,
        )
    # Layer records remain lossless; their joined display fields share the legacy outfit limits.
    if free_layers and clean_source in ("daily_gen", "weather_adjust"):
        description = description[:WARDROBE_ITEM_DESC_MAX_CHARS]
        visual_tags = visual_tags[:WARDROBE_VISUAL_TAGS_MAX_CHARS]
    raw_visual_tags_input = _validate_visual_tags(visual_tags)

    target_date = await _resolve_local_date(db, local_date)
    clean_item_id = wardrobe_item_id.strip() if isinstance(wardrobe_item_id, str) and wardrobe_item_id.strip() else None

    if not clean_item_id:
        pre_name = name.strip() if isinstance(name, str) else ""
        if len(pre_name) > WARDROBE_ITEM_NAME_MAX_CHARS:
            raise AppError(
                "ERR_INVALID_INPUT",
                f"服饰名称不能超过 {WARDROBE_ITEM_NAME_MAX_CHARS} 个字符",
                status_code=400,
            )
        if isinstance(description, str) and description.strip():
            _validate_item_description(description)
        elif not pre_name:
            raise AppError("ERR_INVALID_INPUT", "穿搭描述与名称不能同时为空", status_code=400)

    now_iso = utc_now_iso()
    log_id = _new_id("ol")
    msg_id = _clean_optional_msg_id(trigger_message_id)
    clean_dressed_for_msg_id = _clean_optional_msg_id(dressed_for_message_id)
    clean_expected_world_id = (
        expected_world_id.strip()
        if isinstance(expected_world_id, str) and expected_world_id.strip()
        else None
    )

    async with db.write_transaction() as conn:
        if clean_expected_world_id is not None:
            async with conn.execute(
                "SELECT value_json FROM system_config WHERE key = 'active_world_id'"
            ) as w_cur:
                w_row = await w_cur.fetchone()
            active_wid = BUILTIN_TIDE_TOWN_WORLD_ID
            if w_row is not None and w_row["value_json"]:
                try:
                    parsed_wid = json.loads(w_row["value_json"])
                    if isinstance(parsed_wid, str) and parsed_wid.strip():
                        active_wid = parsed_wid.strip()
                except (TypeError, ValueError):
                    pass
            if active_wid != clean_expected_world_id:
                return {
                    "status": "skipped_world_changed",
                    "current_outfit": None,
                    "log": None,
                }

        async with conn.execute("SELECT id FROM characters WHERE id = ?", (char_id,)) as ch_cur:
            if await ch_cur.fetchone() is None:
                raise AppError(
                    "ERR_CHARACTER_NOT_FOUND",
                    f"角色 '{char_id}' 不存在",
                    status_code=404,
                    detail={"character_id": char_id},
                )

        async with conn.execute(
            "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
            (char_id,),
        ) as cur:
            st_row = await cur.fetchone()
        prev_outfit = parse_current_outfit_json(st_row["current_outfit_json"]) if st_row else None

        prev_dressed_for = (
            _clean_optional_msg_id(prev_outfit.get("dressed_for_message_id"))
            if prev_outfit is not None
            else None
        )
        prev_trigger_msg_id = (
            _clean_optional_msg_id(prev_outfit.get("trigger_message_id"))
            if prev_outfit is not None
            else None
        )

        effective_enforce_monotonicity = (
            bool(enforce_message_monotonicity)
            if enforce_message_monotonicity is not None
            else (bool(skip_if_dressed_for_message) or clean_source in ("chat_change", "chat_gift"))
        )

        if effective_enforce_monotonicity and msg_id is not None and prev_outfit is not None:
            if prev_dressed_for is not None and msg_id <= prev_dressed_for:
                return {
                    "status": "skipped_already_dressed",
                    "current_outfit": prev_outfit,
                    "log": None,
                }
            if prev_trigger_msg_id is not None and msg_id < prev_trigger_msg_id:
                return {
                    "status": "skipped_stale_message",
                    "current_outfit": prev_outfit,
                    "log": None,
                }

        if cas_check:
            if expected_fingerprint == UNAVAILABLE_OUTFIT_FINGERPRINT:
                return {
                    "status": "skipped_snapshot_unavailable",
                    "current_outfit": None,
                    "log": None,
                }
            if expected_fingerprint == EMPTY_OUTFIT_FINGERPRINT and prev_outfit is not None:
                return {
                    "status": "skipped_changed",
                    "current_outfit": prev_outfit,
                    "log": None,
                }
            latest_updated_at = str(prev_outfit.get("updated_at") or "") if prev_outfit else ""
            latest_fp = compute_outfit_fingerprint(prev_outfit)
            cas_mismatch = (
                (expected_updated_at is not None and latest_updated_at != expected_updated_at)
                or (expected_fingerprint is not None and latest_fp != expected_fingerprint)
            )
            if cas_mismatch:
                can_reconcile = bool(
                    allow_same_base_chat_reconcile
                    and prev_outfit is not None
                    and callable(reconcile_predicate)
                    and reconcile_predicate(prev_outfit)
                )
                if not can_reconcile:
                    return {
                        "status": "skipped_changed",
                        "current_outfit": prev_outfit,
                        "log": None,
                    }
            if forbid_override_if_locked and prev_outfit is not None and bool(prev_outfit.get("locked_by_user", False)):
                return {
                    "status": "skipped_locked",
                    "current_outfit": prev_outfit,
                    "log": None,
                }

        # AI free dressing must never be bypassed: recheck the preference under the same
        # write lock as the outfit CAS. Any AI-driven outfit rewrite (`chat_change`,
        # `daily_gen`, `weather_adjust`) is refused while the user is hand-composing a free outfit and AI
        # dressing is off. Two writes stay allowed: explicit user gifts, and pure
        # annotation updates that keep the very same worn garment (only `state_note` /
        # `accessories_text` / `visual_tags` change).
        #
        # `preserve_free_layers` is NOT part of this decision: it only controls whether
        # the existing `free_layers` field is carried over to the new outfit, and using
        # it as a guard exemption would let any caller silently disable AI-dressing
        # protection. The exemption is derived from the payload instead.
        #
        # The same-garment annotation exemption additionally requires that this write
        # will NOT drop the stored `free_layers` (see the writer below: the field
        # survives only when `free_layers` is passed, or when `preserve_free_layers` is
        # set and the write keeps no wardrobe item id). A caller that names the very
        # same garment but omits `free_layers` without `preserve_free_layers` would
        # wipe the hand-composed layers, so it stays behind the AI-dressing guard.
        # An explicitly passed `free_layers` only keeps the exemption when it is exactly
        # equal to the stored `prev_outfit["free_layers"]`: an empty `{}` or an edited
        # layer set would silently replace the hand-composed layers, so both stay behind
        # the AI-dressing guard.
        # This is a property of the payload, NOT an opt-out: neither flag lets a caller
        # turn the guard off — passing the identical `free_layers` keeps the layers, and
        # `preserve_free_layers` alone is inert when a wardrobe item id is given.
        enforce_ai_guard = (
            clean_source in AI_DRESSING_GUARDED_SOURCES
            if respect_ai_dressing_guard is None
            else bool(respect_ai_dressing_guard)
        )
        needs_ai_guard = bool(
            enforce_ai_guard
            and prev_outfit is not None
            and prev_outfit.get("free_layers")
            and not (
                _keeps_same_worn_garment(
                    prev_outfit,
                    wardrobe_item_id=clean_item_id,
                    name=name,
                    description=description,
                )
                and (
                    free_layers == prev_outfit.get("free_layers")
                    or (free_layers is None and preserve_free_layers and not clean_item_id)
                )
            )
        )
        if clean_source == "weather_adjust":
            async with conn.execute(
                "SELECT manual_hold FROM weather_dressing_state WHERE character_id = ?", (char_id,)
            ) as cursor:
                state = await cursor.fetchone()
            # The source is also authoritative for pre-migration outfits and stale sample writes.
            if (prev_outfit and prev_outfit.get("source") == "manual" and not prev_outfit.get("allow_weather")) or (state and state["manual_hold"]):
                return {"status": "skipped_manual_hold", "current_outfit": prev_outfit, "log": None}
            # Taking a new piece requires access to the wardrobe at commit time too.
            pick = (weather_dressing_update or {}).get("wardrobe_pick")
            if pick:
                async with conn.execute(
                    """SELECT 1 FROM wardrobe_pieces p JOIN character_states s ON s.character_id=p.character_id
                       JOIN rooms r ON r.id=s.room_id JOIN worlds w ON w.home_place_id=r.place_id
                       WHERE p.id=? AND p.character_id=? AND p.slot='outerwear' AND p.name=?
                       AND p.description=? AND COALESCE(p.visual_tags,'')=? AND w.id=? AND r.enabled=1""",
                    (pick["id"], char_id, pick["name"], pick["description"], pick["visual_tags"] or "", expected_world_id),
                ) as cursor:
                    if not await cursor.fetchone():
                        return {"status": "skipped_wardrobe_changed", "current_outfit": prev_outfit, "log": None}
            config = await _read_config_dict_in_conn(conn, "local_weather_config")
            if not config.get("enabled"):
                return {"status": "skipped_weather_disabled", "current_outfit": prev_outfit, "log": None}
        if clean_source == "weather_adjust" or (free_layers is not None and clean_source in AI_DRESSING_GUARDED_SOURCES):
            needs_ai_guard = True
        if needs_ai_guard or free_layers is not None:
            async with conn.execute(
                "SELECT free_dressing, ai_dressing FROM wardrobe_preferences WHERE character_id = ?",
                (char_id,),
            ) as pref_cur:
                pref = await pref_cur.fetchone()
            if needs_ai_guard and (not pref or not pref["free_dressing"] or not pref["ai_dressing"]):
                logger.info(
                    "wear_outfit refused by AI dressing guard: char=%s source=%s "
                    "free_dressing_off_or_ai_off=True",
                    char_id,
                    clean_source,
                )
                return {
                    "status": "skipped_ai_disabled",
                    "current_outfit": prev_outfit,
                    "log": None,
                }
            if free_layers is not None and (not pref or not pref["free_dressing"]):
                raise AppError("ERR_FREE_DRESSING_OFF", "该角色未开启自由穿搭", status_code=409)

        resolved_wear_count: int | None = 1 if (not clean_item_id and clean_source == "chat_gift") else None
        if clean_item_id:
            async with conn.execute("SELECT * FROM wardrobe_items WHERE id = ?", (clean_item_id,)) as it_cur:
                item_row = await it_cur.fetchone()
            if item_row is None:
                raise AppError(
                    "ERR_WARDROBE_ITEM_NOT_FOUND",
                    f"衣橱服饰不存在：{clean_item_id}",
                    status_code=404,
                    detail={"wardrobe_item_id": clean_item_id},
                )
            if str(item_row["character_id"]) != char_id:
                raise AppError(
                    "ERR_WARDROBE_ITEM_FORBIDDEN",
                    "禁止跨角色穿戴其他角色的衣橱服饰",
                    status_code=400,
                    detail={"wardrobe_item_id": clean_item_id, "character_id": char_id},
                )
            resolved_name = name.strip() if isinstance(name, str) and name.strip() else str(item_row["name"])
            if len(resolved_name) > WARDROBE_ITEM_NAME_MAX_CHARS:
                raise AppError(
                    "ERR_INVALID_INPUT",
                    f"服饰名称不能超过 {WARDROBE_ITEM_NAME_MAX_CHARS} 个字符",
                    status_code=400,
                )
            if isinstance(description, str) and description.strip():
                resolved_desc = _validate_item_description(description)
            else:
                resolved_desc = str(item_row["description"])
            resolved_category = str(item_row["category"])
            resolved_item_source: str | None = str(item_row["source"] or "").strip() or None
            if clear_visual_tags and not raw_visual_tags_input.strip():
                resolved_vtags = ""
            else:
                resolved_vtags = (
                    raw_visual_tags_input
                    if raw_visual_tags_input.strip()
                    else str(item_row["visual_tags"] or "")
                )
            item_row_keys = set(item_row.keys())
            item_row_style = (
                _normalize_image_style_safe(item_row["image_style"])
                if "image_style" in item_row_keys
                else ""
            )
            if image_asset_id and image_asset_id.strip():
                resolved_aid, resolved_etag = _clean_optional_asset(image_asset_id, image_etag)
                if image_style is not None:
                    resolved_image_style = _validate_image_style(image_style)
                elif resolved_aid and resolved_aid == (item_row["image_asset_id"] or None):
                    resolved_image_style = item_row_style
                else:
                    resolved_image_style = ""
            else:
                resolved_aid, resolved_etag = _clean_optional_asset(
                    item_row["image_asset_id"],
                    item_row["image_etag"],
                )
                resolved_image_style = (
                    _validate_image_style(image_style)
                    if image_style is not None
                    else item_row_style
                )
            if item_row["wear_count"] is not None:
                resolved_wear_count = int(item_row["wear_count"])
        else:
            resolved_name = name.strip() if isinstance(name, str) else ""
            if isinstance(description, str) and description.strip():
                resolved_desc = _validate_item_description(description)
            else:
                resolved_desc = resolved_name
            resolved_category = category
            resolved_item_source = "gift" if clean_source == "chat_gift" else None
            resolved_vtags = raw_visual_tags_input
            resolved_aid, resolved_etag = _clean_optional_asset(image_asset_id, image_etag)
            resolved_image_style = _validate_image_style(image_style) if image_style is not None else ""

        # Resolve effective lock flag inside the same write transaction
        if locked_by_user is not None:
            effective_locked = bool(locked_by_user)
        elif clean_source in ("daily_gen", "fallback"):
            effective_locked = False
        else:
            effective_locked = bool(
                prev_outfit
                and prev_outfit.get("local_date") == target_date
                and prev_outfit.get("locked_by_user")
            )

        await conn.execute(
            """
            INSERT INTO character_outfit_logs (
                id, character_id, local_date, hour, wardrobe_item_id,
                outfit_name, outfit_description, visual_tags, accessories_text,
                state_note, image_asset_id, source, locked_by_user,
                trigger_message_id, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log_id,
                char_id,
                target_date,
                hour_int,
                clean_item_id,
                resolved_name,
                resolved_desc,
                resolved_vtags,
                accessories_text,
                state_note,
                resolved_aid,
                clean_source,
                1 if effective_locked else 0,
                msg_id,
                now_iso,
            ),
        )

        if clean_item_id and increment_wear_count:
            await conn.execute(
                """
                UPDATE wardrobe_items
                SET wear_count = wear_count + 1,
                    last_worn_date = CASE
                        WHEN last_worn_date IS NULL OR last_worn_date < ? THEN ?
                        ELSE last_worn_date
                    END,
                    updated_at = ?
                WHERE id = ?
                """,
                (target_date, target_date, now_iso, clean_item_id),
            )
            async with conn.execute(
                "SELECT wear_count FROM wardrobe_items WHERE id = ?",
                (clean_item_id,),
            ) as wc_cur:
                wc_row = await wc_cur.fetchone()
            if wc_row is not None and wc_row["wear_count"] is not None:
                resolved_wear_count = int(wc_row["wear_count"])

        if prev_dressed_for is not None and clean_dressed_for_msg_id is not None:
            effective_dressed_for = max(prev_dressed_for, clean_dressed_for_msg_id)
        elif clean_dressed_for_msg_id is not None:
            effective_dressed_for = clean_dressed_for_msg_id
        else:
            effective_dressed_for = prev_dressed_for

        current_outfit = _build_current_outfit_dict(
            local_date=target_date,
            wardrobe_item_id=clean_item_id,
            name=resolved_name,
            category=resolved_category,
            description=resolved_desc,
            visual_tags=resolved_vtags,
            accessories_text=accessories_text,
            state_note=state_note,
            image_asset_id=resolved_aid,
            image_etag=resolved_etag,
            image_style=resolved_image_style,
            source=clean_source,
            item_source=resolved_item_source,
            wear_count=resolved_wear_count,
            locked_by_user=effective_locked,
            trigger_message_id=msg_id,
            dressed_for_message_id=effective_dressed_for,
            updated_at=now_iso,
        )
        if free_layers is not None:
            current_outfit["free_layers"] = free_layers
            if clean_source == "manual" and allow_weather:
                current_outfit["allow_weather"] = True
        elif preserve_free_layers and prev_outfit and "free_layers" in prev_outfit and not clean_item_id:
            current_outfit["free_layers"] = prev_outfit["free_layers"]
        await _upsert_character_outfit_in_conn(conn, char_id, current_outfit, now_iso)
        # Ownership, cooldown and baseline belong to this exact committed outfit.
        if clean_source == "weather_adjust":
            update = weather_dressing_update or {}
            removed = "outerwear" in (current_outfit.get("free_layers") or {}).get("removed", [])
            await conn.execute(
                """INSERT INTO weather_dressing_state
                   (character_id, outfit_fingerprint, manual_hold, outerwear_removed_by_weather,
                    baseline_feels_like_c, last_action, last_action_at, last_weather_sample_at, updated_at)
                   VALUES (?, ?, 0, ?, ?, ?, ?, '', ?)
                   ON CONFLICT(character_id) DO UPDATE SET
                     outfit_fingerprint=excluded.outfit_fingerprint, manual_hold=0,
                     outerwear_removed_by_weather=excluded.outerwear_removed_by_weather,
                     baseline_feels_like_c=excluded.baseline_feels_like_c, last_action=excluded.last_action,
                     last_action_at=excluded.last_action_at, last_weather_sample_at='', updated_at=excluded.updated_at""",
                (char_id, compute_outfit_fingerprint(current_outfit), int(removed),
                 update.get("baseline_feels_like_c") if removed else None,
                 update.get("last_action") or ("remove_outerwear" if removed else "restore_outerwear"),
                 update.get("last_action_at") or now_iso, now_iso),
            )
        elif clean_source in ("manual", "chat_change") or (clean_source == "daily_gen" and free_layers):
            await conn.execute(
                """INSERT OR REPLACE INTO weather_dressing_state
                   (character_id, outfit_fingerprint, manual_hold, outerwear_removed_by_weather,
                    baseline_feels_like_c, updated_at) VALUES (?, ?, ?, 0, ?, ?)""",
                (char_id, compute_outfit_fingerprint(current_outfit), int(clean_source == "manual" and not allow_weather),
                 baseline_feels_like_c if clean_source == "daily_gen" else None, now_iso),
            )

        outfit_cfg = await _read_config_dict_in_conn(conn, "daily_outfit_by_char_date")
        outfit_cfg[f"{char_id}:{target_date}"] = format_outfit_one_line(
            current_outfit,
            max_chars=OUTFIT_DESC_MAX_CHARS,
        )
        await _write_config_dict_in_conn(
            conn,
            "daily_outfit_by_char_date",
            outfit_cfg,
            now_iso,
            max_entries=DAILY_OUTFIT_CONFIG_MAX_ENTRIES,
            sort_by_colon_date=True,
        )

    log_dict = {
        "id": log_id,
        "character_id": char_id,
        "local_date": target_date,
        "hour": hour_int,
        "wardrobe_item_id": clean_item_id,
        "outfit_name": resolved_name,
        "outfit_description": resolved_desc,
        "visual_tags": resolved_vtags,
        "accessories_text": accessories_text,
        "state_note": state_note,
        "image_asset_id": resolved_aid,
        "image_etag": resolved_etag,
        "image_url": build_wardrobe_asset_url(resolved_aid, resolved_etag),
        "source": clean_source,
        "locked_by_user": effective_locked,
        "trigger_message_id": msg_id,
        "created_at": now_iso,
    }
    return {
        "status": "applied",
        "current_outfit": current_outfit,
        "log": log_dict,
    }


async def wear_outfit(
    db: Database,
    character_id: str,
    *,
    wardrobe_item_id: str | None = None,
    name: str = "",
    description: str = "",
    category: str = "outdoor",
    visual_tags: str = "",
    accessories_text: str = "",
    state_note: str = "",
    image_asset_id: str | None = None,
    image_etag: str | None = None,
    image_style: str | None = None,
    source: str = "manual",
    locked_by_user: bool | None = None,
    trigger_message_id: int | None = None,
    dressed_for_message_id: int | None = None,
    local_date: str | None = None,
    hour: int | None = None,
    increment_wear_count: bool = True,
    clear_visual_tags: bool = False,
    enforce_message_monotonicity: bool | None = None,
) -> dict[str, Any]:
    res = await _write_wear_outfit_atomic(
        db,
        character_id,
        wardrobe_item_id=wardrobe_item_id,
        name=name,
        description=description,
        category=category,
        visual_tags=visual_tags,
        accessories_text=accessories_text,
        state_note=state_note,
        image_asset_id=image_asset_id,
        image_etag=image_etag,
        image_style=image_style,
        source=source,
        locked_by_user=locked_by_user,
        trigger_message_id=trigger_message_id,
        dressed_for_message_id=dressed_for_message_id,
        local_date=local_date,
        hour=hour,
        increment_wear_count=increment_wear_count,
        clear_visual_tags=clear_visual_tags,
        cas_check=False,
        enforce_message_monotonicity=enforce_message_monotonicity,
    )
    return {
        "current_outfit": res["current_outfit"],
        "log": res["log"],
    }


async def wear_outfit_if_unchanged(
    db: Database,
    character_id: str,
    *,
    free_layers: dict[str, Any] | None = None,
    allow_weather: bool = False,
    weather_dressing_update: dict[str, Any] | None = None,
    baseline_feels_like_c: float | None = None,
    preserve_free_layers: bool = False,
    respect_ai_dressing_guard: bool | None = None,
    expected_updated_at: str | None = None,
    expected_fingerprint: str | None = None,
    expected_world_id: str | None = None,
    increment_wear_count: bool = True,
    clear_visual_tags: bool = False,
    forbid_override_if_locked: bool = False,
    allow_same_base_chat_reconcile: bool = False,
    reconcile_predicate: Any = None,
    skip_if_dressed_for_message: bool = False,
    enforce_message_monotonicity: bool | None = None,
    wardrobe_item_id: str | None = None,
    name: str = "",
    description: str = "",
    category: str = "outdoor",
    visual_tags: str = "",
    accessories_text: str = "",
    state_note: str = "",
    image_asset_id: str | None = None,
    image_etag: str | None = None,
    image_style: str | None = None,
    source: str = "manual",
    locked_by_user: bool | None = None,
    trigger_message_id: int | None = None,
    dressed_for_message_id: int | None = None,
    local_date: str | None = None,
    hour: int | None = None,
) -> dict[str, Any]:
    """Atomic single-transaction CAS wear_outfit that aborts if outfit changed, locked, world switched, or already dressed."""
    return await _write_wear_outfit_atomic(
        db,
        character_id,
        wardrobe_item_id=wardrobe_item_id,
        name=name,
        description=description,
        category=category,
        visual_tags=visual_tags,
        accessories_text=accessories_text,
        state_note=state_note,
        image_asset_id=image_asset_id,
        image_etag=image_etag,
        image_style=image_style,
        source=source,
        locked_by_user=locked_by_user,
        trigger_message_id=trigger_message_id,
        dressed_for_message_id=dressed_for_message_id,
        local_date=local_date,
        hour=hour,
        increment_wear_count=increment_wear_count,
        clear_visual_tags=clear_visual_tags,
        cas_check=True,
        allow_weather=allow_weather,
        weather_dressing_update=weather_dressing_update,
        free_layers=free_layers,
        baseline_feels_like_c=baseline_feels_like_c,
        preserve_free_layers=preserve_free_layers,
        respect_ai_dressing_guard=respect_ai_dressing_guard,
        expected_updated_at=expected_updated_at,
        expected_fingerprint=expected_fingerprint,
        expected_world_id=expected_world_id,
        forbid_override_if_locked=forbid_override_if_locked,
        allow_same_base_chat_reconcile=allow_same_base_chat_reconcile,
        reconcile_predicate=reconcile_predicate,
        skip_if_dressed_for_message=skip_if_dressed_for_message,
        enforce_message_monotonicity=enforce_message_monotonicity,
    )


async def set_outfit_lock(
    db: Database,
    character_id: str,
    locked: bool,
    local_date: str | None = None,
) -> dict[str, Any]:
    char_id = _validate_character_id(character_id)
    await _ensure_character_exists(db, char_id)
    target_date = await _resolve_local_date(db, local_date)

    async with db.write_transaction() as conn:
        # Stamp the version inside the write lock so two concurrent lock requests
        # never share an identical `updated_at` (which would defeat CAS checks).
        now_iso = utc_now_iso()
        # Read the authoritative snapshot inside the write lock so a concurrently
        # saved free outfit (or anything else written after we looked) is never
        # rolled back by a stale read; only the lock flag is touched.
        cur_outfit = await _outfit_for_date_in_conn(conn, char_id, target_date)

        if cur_outfit is None:
            # Nothing for this day; the pre-transaction read also accepted the raw
            # state snapshot regardless of its date, so keep that fallback.
            async with conn.execute(
                "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
                (char_id,),
            ) as cur:
                state_row = await cur.fetchone()
            cur_outfit = parse_current_outfit_json(state_row["current_outfit_json"]) if state_row else None

        if cur_outfit is None:
            raise AppError(
                "ERR_OUTFIT_NOT_FOUND",
                "当前角色暂无穿搭记录，请先换上一套穿搭后再锁定",
                status_code=404,
                detail={"character_id": char_id, "local_date": target_date},
            )

        updated_outfit = {
            **cur_outfit,
            "local_date": target_date,
            "locked_by_user": bool(locked),
            "updated_at": now_iso,
        }

        await _upsert_character_outfit_in_conn(conn, char_id, updated_outfit, now_iso)
        await conn.execute(
            """UPDATE weather_dressing_state
               SET outfit_fingerprint = ?, last_weather_sample_at = NULL, updated_at = ?
               WHERE character_id = ?""",
            (compute_outfit_fingerprint(updated_outfit), now_iso, char_id),
        )
        await conn.execute(
            """
            UPDATE character_outfit_logs
            SET locked_by_user = ?
            WHERE id = (
                SELECT id FROM character_outfit_logs
                WHERE character_id = ? AND local_date = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
            )
            """,
            (1 if locked else 0, char_id, target_date),
        )

    return {
        "current_outfit": updated_outfit,
        "locked_by_user": bool(locked),
    }


async def list_outfit_logs(
    db: Database,
    character_id: str,
    limit: int = 20,
    *,
    local_date: str | None = None,
) -> list[dict[str, Any]]:
    char_id = _validate_character_id(character_id)
    safe_limit = max(1, min(int(limit), 200))

    if isinstance(local_date, str) and local_date.strip():
        clean_date = _validate_date_str(local_date)
        rows = await db.fetchall(
            """
            SELECT l.*, w.image_etag AS joined_image_etag
            FROM character_outfit_logs l
            LEFT JOIN wardrobe_items w ON l.wardrobe_item_id = w.id
            WHERE l.character_id = ? AND l.local_date = ?
            ORDER BY l.created_at DESC, l.rowid DESC
            LIMIT ?
            """,
            (char_id, clean_date, safe_limit),
        )
    else:
        rows = await db.fetchall(
            """
            SELECT l.*, w.image_etag AS joined_image_etag
            FROM character_outfit_logs l
            LEFT JOIN wardrobe_items w ON l.wardrobe_item_id = w.id
            WHERE l.character_id = ?
            ORDER BY l.created_at DESC, l.rowid DESC
            LIMIT ?
            """,
            (char_id, safe_limit),
        )
    return [_row_to_outfit_log(r) for r in rows]


# ---------------------------------------------------------------------------
# 3. Town Weather (system_config.town_weather_by_date, <=24 chars, 30-day rolling)
# ---------------------------------------------------------------------------


async def get_town_weather(
    db: Database,
    local_date: str | None = None,
) -> str:
    today_str = await _resolve_local_date(db)
    target_date = await _resolve_local_date(db, local_date) if local_date else today_str
    if target_date == today_str:
        view = await weather_service.get_effective_weather_view(db, local_date=local_date)
        if view["mode"] in ("real", "override") and view.get("text"):
            return view["text"]
    weather_map = await db.get_config("town_weather_by_date", {})
    if isinstance(weather_map, dict):
        val = weather_map.get(target_date)
        if isinstance(val, str) and val.strip():
            return val

    if target_date == today_str:
        legacy = await db.get_config("town_weather", "")
        if isinstance(legacy, str) and legacy.strip():
            return legacy
    return ""


async def update_town_weather(
    db: Database,
    weather: str,
    local_date: str | None = None,
) -> dict[str, Any]:
    if not isinstance(weather, str) or not weather.strip():
        raise AppError("ERR_INVALID_WEATHER", "天气描述不能为空", status_code=400)
    cleaned = weather.strip()
    if len(cleaned) > WEATHER_MAX_CHARS:
        raise AppError(
            "ERR_INVALID_WEATHER",
            f"天气描述不能超过 {WEATHER_MAX_CHARS} 个字符",
            status_code=400,
            detail={"max_chars": WEATHER_MAX_CHARS, "length": len(cleaned)},
        )

    target_date = await _resolve_local_date(db, local_date)
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        weather_cfg = await _read_config_dict_in_conn(conn, "town_weather_by_date")
        weather_cfg[target_date] = cleaned
        await _write_config_dict_in_conn(
            conn,
            "town_weather_by_date",
            weather_cfg,
            now_iso,
            max_entries=TOWN_WEATHER_RETENTION_DAYS,
            sort_by_colon_date=False,
        )

    return {
        "local_date": target_date,
        "weather": cleaned,
    }


# ---------------------------------------------------------------------------
# 4. Plan B Pending Gifts & Gift Undo
# ---------------------------------------------------------------------------


async def create_pending_gift(
    db: Database,
    *,
    room_key: str,
    trigger_message_id: int,
    source_upload_id: str | None = None,
    image_asset_id: str | None = None,
    image_etag: str | None = None,
    item: dict[str, Any],
    candidate_char_ids: list[str],
    wear_immediately: bool = False,
) -> dict[str, Any]:
    if not isinstance(room_key, str) or not room_key.strip():
        raise AppError("ERR_INVALID_INPUT", "room_key 不能为空", status_code=400)
    if not isinstance(item, dict):
        raise AppError("ERR_INVALID_INPUT", "item 必须为对象", status_code=400)

    clean_candidates = [str(c).strip() for c in dict.fromkeys(candidate_char_ids or []) if str(c).strip()]
    if not clean_candidates:
        raise AppError("ERR_INVALID_INPUT", "candidate_char_ids 不能为空", status_code=400)

    clean_item = {
        "name": _validate_item_name(item.get("name")),
        "category": _validate_category(item.get("category", "outdoor")),
        "description": _validate_item_description(item.get("description")),
        "visual_tags": _validate_visual_tags(item.get("visual_tags", "")),
        "seasons": _validate_seasons(item.get("seasons")),
        "weather_tags": _validate_weather_tags(item.get("weather_tags")),
    }
    clean_aid, clean_etag = _clean_optional_asset(image_asset_id, image_etag)
    clean_upload = source_upload_id.strip() if isinstance(source_upload_id, str) and source_upload_id.strip() else None

    pending_id = _new_id("pg")
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO wardrobe_pending_gifts (
                id, room_key, trigger_message_id, source_upload_id,
                image_asset_id, image_etag, item_json, candidate_char_ids_json,
                wear_immediately, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                pending_id,
                room_key.strip(),
                int(trigger_message_id),
                clean_upload,
                clean_aid,
                clean_etag,
                json.dumps(clean_item, ensure_ascii=False),
                json.dumps(clean_candidates, ensure_ascii=False),
                1 if wear_immediately else 0,
                now_iso,
                now_iso,
            ),
        )

    row = await db.fetchone("SELECT * FROM wardrobe_pending_gifts WHERE id = ?", (pending_id,))
    assert row is not None
    char_name_map = await _load_char_name_map(db, clean_candidates)
    return _row_to_pending_gift(row, char_name_map)


async def list_pending_gifts(
    db: Database,
    *,
    room_key: str | None = None,
    status: str = "pending",
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if status and status != "all":
        clauses.append("status = ?")
        params.append(status)
    if isinstance(room_key, str) and room_key.strip():
        clauses.append("room_key = ?")
        params.append(room_key.strip())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = await db.fetchall(
        f"SELECT * FROM wardrobe_pending_gifts {where_sql} ORDER BY created_at DESC, rowid DESC",
        tuple(params),
    )
    if not rows:
        return []

    all_char_ids: list[str] = []
    for row in rows:
        all_char_ids.extend(
            str(c).strip() for c in _parse_json_list(row["candidate_char_ids_json"]) if str(c).strip()
        )
    char_name_map = await _load_char_name_map(db, all_char_ids)
    return [_row_to_pending_gift(r, char_name_map) for r in rows]


async def claim_pending_gift(
    db: Database,
    settings: Settings,
    pending_id: str,
    character_ids: list[str],
    *,
    wear_now: bool = False,
) -> dict[str, Any]:
    row = await db.fetchone("SELECT * FROM wardrobe_pending_gifts WHERE id = ?", (pending_id,))
    if row is None:
        raise AppError(
            "ERR_PENDING_GIFT_NOT_FOUND",
            f"待确认赠衣不存在：{pending_id}",
            status_code=404,
            detail={"pending_id": pending_id},
        )
    if str(row["status"]) != "pending":
        raise AppError(
            "ERR_PENDING_GIFT_ALREADY_HANDLED",
            f"该待确认赠衣已处理（当前状态：{row['status']}）",
            status_code=409,
            detail={"pending_id": pending_id, "status": str(row["status"])},
        )

    clean_char_ids = [str(c).strip() for c in dict.fromkeys(character_ids or []) if str(c).strip()]
    if not clean_char_ids:
        raise AppError("ERR_INVALID_INPUT", "请至少选择一位认领角色", status_code=400)

    for cid in clean_char_ids:
        await _ensure_character_exists(db, cid)

    item_data = _parse_json_dict(row["item_json"])
    item_name = _validate_item_name(item_data.get("name"))
    item_desc = _validate_item_description(item_data.get("description"))
    raw_cat = item_data.get("category", "outdoor")
    item_cat = raw_cat if raw_cat in WARDROBE_CATEGORIES else "outdoor"
    item_vtags = _validate_visual_tags(item_data.get("visual_tags", ""))
    item_seasons = [s for s in (item_data.get("seasons") or []) if s in WARDROBE_SEASONS]
    item_weather_tags = _validate_weather_tags(item_data.get("weather_tags"))

    orig_aid, orig_etag = _clean_optional_asset(row["image_asset_id"], row["image_etag"])
    trigger_msg_id = int(row["trigger_message_id"]) if row["trigger_message_id"] else None
    room_key = str(row["room_key"])

    # Assign independent asset copy to every additional recipient (multi-char claim clones asset)
    recipient_assets: list[tuple[str | None, str | None]] = []
    cloned_asset_ids: list[str] = []
    for idx in range(len(clean_char_ids)):
        if not orig_aid:
            recipient_assets.append((None, None))
        elif idx == 0:
            recipient_assets.append((orig_aid, orig_etag))
        else:
            cloned = clone_wardrobe_asset(settings, orig_aid)
            if cloned is not None:
                cloned_aid = str(cloned["asset_id"])
                cloned_etag = normalize_etag(cloned.get("etag")) or None
                recipient_assets.append((cloned_aid, cloned_etag))
                cloned_asset_ids.append(cloned_aid)
            else:
                logger.warning(
                    "clone_wardrobe_asset returned None for pending_id=%s asset=%s; falling back to shared ref",
                    pending_id,
                    orig_aid,
                )
                recipient_assets.append((orig_aid, orig_etag))

    now_iso = utc_now_iso()
    created_ids: list[str] = []

    try:
        async with db.write_transaction() as conn:
            upd = await conn.execute(
                """
                UPDATE wardrobe_pending_gifts
                SET status = 'claimed', updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (now_iso, pending_id),
            )
            if upd.rowcount != 1:
                raise AppError(
                    "ERR_PENDING_GIFT_ALREADY_HANDLED",
                    "该待确认赠衣已被其他操作处理",
                    status_code=409,
                    detail={"pending_id": pending_id},
                )

            for cid, (aid, etag) in zip(clean_char_ids, recipient_assets):
                new_item_id = _new_id("wi")
                await conn.execute(
                    """
                    INSERT INTO wardrobe_items (
                        id, character_id, name, category, description, visual_tags,
                        seasons_json, weather_tags_json, image_asset_id, image_etag, image_style,
                        source, source_message_id, is_favorite, wear_count,
                        last_worn_date, archived, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'gift', ?, 0, 0, NULL, 0, ?, ?)
                    """,
                    (
                        new_item_id,
                        cid,
                        item_name,
                        item_cat,
                        item_desc,
                        item_vtags,
                        json.dumps(item_seasons, ensure_ascii=False),
                        json.dumps(item_weather_tags, ensure_ascii=False),
                        aid,
                        etag,
                        _normalize_image_style_safe(item_data.get("image_style", "")),
                        trigger_msg_id,
                        now_iso,
                        now_iso,
                    ),
                )
                created_ids.append(new_item_id)
    except Exception:
        for cloned_aid in cloned_asset_ids:
            await gc_wardrobe_asset_if_unreferenced(db, settings, cloned_aid)
        raise

    placeholders = ",".join("?" for _ in created_ids)
    item_rows = await db.fetchall(
        f"SELECT * FROM wardrobe_items WHERE id IN ({placeholders})",
        tuple(created_ids),
    )
    by_id = {str(r["id"]): _row_to_wardrobe_item(r) for r in item_rows}
    created_items = [by_id[iid] for iid in created_ids if iid in by_id]

    worn_character_ids: list[str] = []
    if wear_now:
        for item in created_items:
            await wear_outfit(
                db,
                item["character_id"],
                wardrobe_item_id=item["id"],
                source="chat_gift",
                trigger_message_id=trigger_msg_id,
            )
            worn_character_ids.append(item["character_id"])
        # Refresh created_items so wear_count/last_worn_date reflect immediate wear
        refreshed = await db.fetchall(
            f"SELECT * FROM wardrobe_items WHERE id IN ({placeholders})",
            tuple(created_ids),
        )
        by_id = {str(r["id"]): _row_to_wardrobe_item(r) for r in refreshed}
        created_items = [by_id[iid] for iid in created_ids if iid in by_id]

    return {
        "ok": True,
        "pending_id": pending_id,
        "room_key": room_key,
        "status": "claimed",
        "items": created_items,
        "worn_character_ids": worn_character_ids,
    }


async def dismiss_pending_gift(
    db: Database,
    settings: Settings,
    pending_id: str,
) -> dict[str, Any]:
    row = await db.fetchone("SELECT * FROM wardrobe_pending_gifts WHERE id = ?", (pending_id,))
    if row is None:
        raise AppError(
            "ERR_PENDING_GIFT_NOT_FOUND",
            f"待确认赠衣不存在：{pending_id}",
            status_code=404,
            detail={"pending_id": pending_id},
        )
    if str(row["status"]) != "pending":
        raise AppError(
            "ERR_PENDING_GIFT_ALREADY_HANDLED",
            f"该待确认赠衣已处理（当前状态：{row['status']}）",
            status_code=409,
            detail={"pending_id": pending_id, "status": str(row["status"])},
        )

    asset_id = str(row["image_asset_id"]) if row["image_asset_id"] else None
    room_key = str(row["room_key"])
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        upd = await conn.execute(
            """
            UPDATE wardrobe_pending_gifts
            SET status = 'dismissed', updated_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (now_iso, pending_id),
        )
        if upd.rowcount != 1:
            raise AppError(
                "ERR_PENDING_GIFT_ALREADY_HANDLED",
                "该待确认赠衣已被其他操作处理",
                status_code=409,
                detail={"pending_id": pending_id},
            )

    gc_deleted = False
    if asset_id:
        gc_deleted = await gc_wardrobe_asset_if_unreferenced(db, settings, asset_id)

    return {
        "ok": True,
        "pending_id": pending_id,
        "room_key": room_key,
        "status": "dismissed",
        "asset_gc_deleted": gc_deleted,
    }


async def undo_gift_item(
    db: Database,
    settings: Settings,
    item_id: str,
) -> dict[str, Any]:
    existing_row = await db.fetchone("SELECT * FROM wardrobe_items WHERE id = ?", (item_id,))
    if existing_row is None:
        raise AppError(
            "ERR_WARDROBE_ITEM_NOT_FOUND",
            f"衣橱服饰不存在：{item_id}",
            status_code=404,
            detail={"item_id": item_id},
        )
    if str(existing_row["source"]) != "gift":
        raise AppError(
            "ERR_NOT_A_GIFT_ITEM",
            "仅支持撤销通过聊天赠衣入库的服饰",
            status_code=400,
            detail={"item_id": item_id, "source": str(existing_row["source"])},
        )

    char_id = str(existing_row["character_id"])
    old_asset_id = str(existing_row["image_asset_id"]) if existing_row["image_asset_id"] else None
    today_str = await _resolve_local_date(db)
    now_iso = utc_now_iso()

    was_wearing = False
    restored_outfit: dict[str, Any] | None = None

    async with db.write_transaction() as conn:
        async with conn.execute(
            "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
            (char_id,),
        ) as cur:
            state_row = await cur.fetchone()
        cur_outfit = parse_current_outfit_json(state_row["current_outfit_json"]) if state_row else None
        was_wearing = bool(cur_outfit and cur_outfit.get("wardrobe_item_id") == item_id)
        restored_outfit = cur_outfit

        # Delete the gift's own outfit logs BEFORE deleting wardrobe_items (ON DELETE SET NULL)
        # so querying the previous log below never resurrects the undone gift itself.
        await conn.execute(
            "DELETE FROM character_outfit_logs WHERE character_id = ? AND wardrobe_item_id = ?",
            (char_id, item_id),
        )
        await conn.execute("DELETE FROM wardrobe_items WHERE id = ?", (item_id,))

        if was_wearing:
            cur_date = (cur_outfit.get("local_date") if cur_outfit else "") or today_str
            async with conn.execute(
                """
                SELECT l.*, w.image_etag AS joined_image_etag, w.category AS joined_category,
                       w.image_style AS joined_image_style, w.image_asset_id AS joined_image_asset_id,
                       w.source AS joined_item_source, w.wear_count AS joined_wear_count
                FROM character_outfit_logs l
                LEFT JOIN wardrobe_items w ON l.wardrobe_item_id = w.id
                WHERE l.character_id = ?
                ORDER BY l.created_at DESC, l.rowid DESC
                LIMIT 1
                """,
                (char_id,),
            ) as cur:
                prev_log = await cur.fetchone()

            outfit_cfg = await _read_config_dict_in_conn(conn, "daily_outfit_by_char_date")
            if prev_log is not None:
                restored_outfit = _outfit_from_log_row(prev_log, updated_at=now_iso)
                await _upsert_character_outfit_in_conn(conn, char_id, restored_outfit, now_iso)
                restored_line = format_outfit_one_line(
                    restored_outfit,
                    max_chars=OUTFIT_DESC_MAX_CHARS,
                )
                outfit_cfg[f"{char_id}:{cur_date}"] = restored_line
                if restored_outfit["local_date"] and restored_outfit["local_date"] != cur_date:
                    outfit_cfg[f"{char_id}:{restored_outfit['local_date']}"] = restored_line
            else:
                restored_outfit = None
                await _upsert_character_outfit_in_conn(conn, char_id, None, now_iso)
                outfit_cfg.pop(f"{char_id}:{cur_date}", None)

            await _write_config_dict_in_conn(
                conn,
                "daily_outfit_by_char_date",
                outfit_cfg,
                now_iso,
                max_entries=DAILY_OUTFIT_CONFIG_MAX_ENTRIES,
                sort_by_colon_date=True,
            )

    gc_deleted = False
    if old_asset_id:
        gc_deleted = await gc_wardrobe_asset_if_unreferenced(db, settings, old_asset_id)

    return {
        "ok": True,
        "undone": True,
        "deleted_item_id": item_id,
        "character_id": char_id,
        "was_wearing": was_wearing,
        "restored_outfit": restored_outfit,
        "asset_gc_deleted": gc_deleted,
    }


# ---------------------------------------------------------------------------
# 5. Outfit Text Matching & Schedule Planner Wardrobe Builders
# ---------------------------------------------------------------------------


def _normalize_outfit_match_text(text: str) -> str:
    cleaned = _OUTFIT_MATCH_PUNCT_RE.sub("", (text or "").strip().lower())
    cleaned = _OUTFIT_MATCH_LEAD_FILLER_RE.sub("", cleaned)
    return cleaned


def _strip_outfit_name_suffix(norm_name: str) -> str:
    core = norm_name
    for suffix in _OUTFIT_MATCH_TAIL_SUFFIXES:
        if core.endswith(suffix) and len(core) - len(suffix) >= 2:
            core = core[: -len(suffix)]
            break
    return core


def _extract_meaningful_bigrams(norm_text: str) -> tuple[set[str], set[str]]:
    """Return ``(all_non_filler_bigrams, distinguishing_non_color_bigrams)``."""
    all_bg: set[str] = set()
    dist_bg: set[str] = set()
    n = len(norm_text)
    if n < 2:
        return all_bg, dist_bg
    for i in range(n - 1):
        bg = norm_text[i : i + 2]
        if bg in _OUTFIT_MATCH_FILLER_BIGRAMS:
            continue
        all_bg.add(bg)
        if bg not in _OUTFIT_MATCH_PURE_COLOR_BIGRAMS:
            dist_bg.add(bg)
    return all_bg, dist_bg


def _lcs_length(a: str, b: str) -> int:
    """Compute longest common subsequence length between two bounded short strings."""
    if not a or not b:
        return 0
    if len(a) > 64:
        a = a[:64]
    if len(b) > 120:
        b = b[:120]
    prev = [0] * (len(b) + 1)
    for ca in a:
        curr = [0] * (len(b) + 1)
        for j, cb in enumerate(b, start=1):
            if ca == cb:
                curr[j] = prev[j - 1] + 1
            else:
                left = curr[j - 1]
                up = prev[j]
                curr[j] = left if left >= up else up
        prev = curr
    return prev[-1]


def _extract_explicit_color_families(norm_text: str) -> frozenset[str]:
    """Extract normalized clothing color family IDs from normalized Chinese outfit text."""
    if not norm_text:
        return frozenset()
    scrubbed = _NON_CLOTHING_COLOR_CONTEXT_RE.sub("|", norm_text)
    families: set[str] = set()
    for match in _OUTFIT_COLOR_TERM_RE.finditer(scrubbed):
        fam = _OUTFIT_COLOR_TERM_TO_FAMILY.get(match.group(0))
        if fam:
            families.add(fam)
    return frozenset(families)


def _score_wardrobe_item_match(
    norm_text: str,
    text_all_bg: set[str],
    text_dist_bg: set[str],
    item: dict[str, Any],
    *,
    text_colors: frozenset[str] | None = None,
) -> tuple[float, int]:
    """Return ``(similarity_score, specificity_tiebreak)`` in ``[0.0, 1.0]``."""
    raw_name = str(item.get("name") or "")
    norm_name = _normalize_outfit_match_text(raw_name)
    core_name = _strip_outfit_name_suffix(norm_name)

    best_score = 0.0
    specificity = len(core_name)

    # 1. Exact name match
    if norm_name and norm_text == norm_name:
        return 1.0, len(norm_name)
    if core_name and norm_text == core_name:
        return 0.98, len(core_name)

    # Hard guard: when both query text and item core name declare explicit clothing color
    # families with an EMPTY intersection (e.g. 白色连帽卫衣 vs 黑色连帽卫衣, 红裙 vs 粉红裙),
    # reject immediately so contradictory colors never trigger containment/fuzzy/description matches.
    resolved_text_colors = (
        _extract_explicit_color_families(norm_text) if text_colors is None else text_colors
    )
    name_colors = _extract_explicit_color_families(core_name or norm_name)
    if resolved_text_colors and name_colors and not (resolved_text_colors & name_colors):
        return 0.0, 0

    # 1b. Direct containment match on item name / core name
    if len(norm_name) >= 2 and norm_name in norm_text:
        return 0.95, len(norm_name)
    if len(core_name) >= 2 and core_name in norm_text:
        return 0.92, len(core_name)
    if (
        len(norm_text) >= 3
        and norm_name
        and norm_text in norm_name
        and (len(norm_text) / len(norm_name)) >= 0.55
    ):
        _, sub_dist = _extract_meaningful_bigrams(norm_text)
        if sub_dist:
            return 0.88, len(norm_text)

    # 2. Abbreviated / ordered subsequence + bigram overlap against core item name
    if len(core_name) >= 3:
        name_all_bg, name_dist_bg = _extract_meaningful_bigrams(core_name)
        common_dist = name_dist_bg & text_dist_bg
        common_all = name_all_bg & text_all_bg
        if common_dist:
            lcs_len = _lcs_length(core_name, norm_text)
            if lcs_len >= 3:
                lcs_cov_name = lcs_len / len(core_name)
                lcs_cov_text = lcs_len / max(len(norm_text), 1)
                bg_cov_name = len(common_all) / max(len(name_all_bg), 1)
                bg_cov_text = len(common_all) / max(len(text_all_bg), 1)
                # Require meaningful distinguishing overlap (prevents pure-color-only false positives)
                if len(common_dist) >= 2 or (len(name_dist_bg) <= 2 and lcs_cov_name >= 0.65):
                    name_sim = 0.5 * max(lcs_cov_name, 0.85 * lcs_cov_text) + 0.5 * max(
                        bg_cov_name, 0.85 * bg_cov_text
                    )
                    if name_sim > best_score:
                        best_score = min(0.86, name_sim)
                        specificity = len(common_dist) * 10 + lcs_len

    # 3. Secondary description overlap (useful when item name is poetic/abstract)
    norm_desc = _normalize_outfit_match_text(str(item.get("description") or ""))
    if len(norm_desc) >= 6:
        desc_colors = _extract_explicit_color_families(norm_desc)
        desc_color_conflict = bool(
            resolved_text_colors and desc_colors and not (resolved_text_colors & desc_colors)
        )
        if not desc_color_conflict:
            if len(norm_text) >= 6 and (norm_text in norm_desc or norm_desc in norm_text):
                desc_score = 0.78
                if desc_score > best_score:
                    best_score = desc_score
                    specificity = min(len(norm_text), len(norm_desc))
            else:
                desc_all_bg, desc_dist_bg = _extract_meaningful_bigrams(norm_desc)
                common_desc_dist = desc_dist_bg & text_dist_bg
                if len(common_desc_dist) >= 4:
                    cov_desc = len(common_desc_dist) / max(len(desc_dist_bg), 1)
                    cov_text = len(common_desc_dist) / max(len(text_dist_bg), 1)
                    max_cov = max(cov_desc, cov_text)
                    if max_cov >= 0.45:
                        desc_score = min(0.72, 0.36 + 0.55 * max_cov)
                        if desc_score > best_score:
                            best_score = desc_score
                            specificity = len(common_desc_dist) * 8

    return best_score, specificity


async def match_wardrobe_item_by_text(
    db: Database,
    character_id: str,
    outfit_text: str,
    current_outfit: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Match a revised Chinese outfit description against the character's non-accessory wardrobe items.

    Prioritizes ``current_outfit["wardrobe_item_id"]`` when the revised text refers to the
    already-worn outfit (e.g. abbreviated name or core keywords) so chat revisions never
    clobber an active wardrobe link. Strictly excludes ``category == "accessory"`` items.
    """
    char_id = _validate_character_id(character_id)
    if not isinstance(outfit_text, str) or not outfit_text.strip():
        return None

    norm_text = _normalize_outfit_match_text(outfit_text)
    if len(norm_text) < 2:
        return None

    rows = await db.fetchall(
        """
        SELECT * FROM wardrobe_items
        WHERE character_id = ? AND archived = 0 AND category != 'accessory'
        ORDER BY is_favorite DESC, updated_at DESC, created_at DESC
        """,
        (char_id,),
    )
    candidates = [_row_to_wardrobe_item(r) for r in rows]

    current_item_id = (
        str(current_outfit.get("wardrobe_item_id") or "").strip()
        if isinstance(current_outfit, dict)
        else ""
    )
    if current_item_id and not any(it["id"] == current_item_id for it in candidates):
        cur_row = await db.fetchone(
            "SELECT * FROM wardrobe_items WHERE id = ? AND character_id = ? AND category != 'accessory'",
            (current_item_id, char_id),
        )
        if cur_row is not None:
            candidates.insert(0, _row_to_wardrobe_item(cur_row))

    if not candidates:
        return None

    text_all_bg, text_dist_bg = _extract_meaningful_bigrams(norm_text)
    text_colors = _extract_explicit_color_families(norm_text)

    scored: list[tuple[float, int, dict[str, Any]]] = []
    current_entry: tuple[float, int, dict[str, Any]] | None = None

    for item in candidates:
        score, spec = _score_wardrobe_item_match(
            norm_text,
            text_all_bg,
            text_dist_bg,
            item,
            text_colors=text_colors,
        )
        entry = (score, spec, item)
        scored.append(entry)
        if current_item_id and item["id"] == current_item_id:
            current_entry = entry

    scored.sort(key=lambda e: (e[0], e[1]), reverse=True)
    best_score, _best_spec, best_item = scored[0]

    # Prioritize the currently worn item when the text clearly refers to it and no other item
    # decisively outscores it (prevents schedule_revisor abbreviations from wiping metadata).
    if current_entry is not None:
        cur_score, _cur_spec, cur_item = current_entry
        if cur_score >= 0.48:
            if best_item["id"] == cur_item["id"] or best_score < cur_score + 0.12:
                return cur_item

    if best_score >= 0.58:
        return best_item
    return None


def _format_seasons_zh(seasons: list[str]) -> str:
    labels = [_SEASON_ZH[s] for s in WARDROBE_SEASONS if s in seasons]
    return "".join(labels)


async def build_compact_wardrobe_catalog(
    db: Database,
    character_id: str,
    limit: int = 24,
) -> str:
    char_id = _validate_character_id(character_id)
    safe_limit = max(1, min(int(limit), 50))
    state_row = await db.fetchone(
        "SELECT current_outfit_json FROM character_states WHERE character_id = ?",
        (char_id,),
    )
    current_outfit = parse_current_outfit_json(state_row["current_outfit_json"]) if state_row else None
    current_item_id = str((current_outfit or {}).get("wardrobe_item_id") or "")
    rows = await db.fetchall(
        """
        SELECT * FROM wardrobe_items
        WHERE character_id = ? AND archived = 0
        ORDER BY
            CASE WHEN id = ? THEN 0 ELSE 1 END ASC,
            is_favorite DESC,
            (last_worn_date IS NOT NULL) ASC,
            last_worn_date ASC,
            wear_count ASC,
            created_at DESC,
            id ASC
        LIMIT ?
        """,
        (char_id, current_item_id, safe_limit),
    )
    if not rows:
        return ""

    lines: list[str] = []
    for row in rows:
        item = _row_to_wardrobe_item(row)
        meta_parts = [_CATEGORY_ZH.get(item["category"], item["category"])]
        season_text = _format_seasons_zh(item["seasons"])
        if season_text:
            meta_parts.append(season_text)
        if item["is_favorite"]:
            meta_parts.append("常用")
        short_desc = _collapse_ws(item["description"], 60)
        lines.append(f"- [{item['id']}] {item['name']}（{'/'.join(meta_parts)}）：{short_desc}")
    return "\n".join(lines)


async def build_planner_wardrobe_brief(
    db: Database,
    character_id: str,
    local_date: str | None = None,
    limit: int = 32,
) -> tuple[str, list[dict[str, Any]]]:
    char_id = _validate_character_id(character_id)
    resolved_date = await _resolve_local_date(db, local_date)
    safe_limit = max(1, min(int(limit), 50))

    # Main daily outfit pool strictly excludes accessories so a bag/parasol is never selected as a full outfit.
    rows = await db.fetchall(
        """
        SELECT * FROM wardrobe_items
        WHERE character_id = ? AND archived = 0 AND category != 'accessory'
        ORDER BY is_favorite DESC,
                 (last_worn_date IS NOT NULL) ASC,
                 last_worn_date ASC,
                 wear_count ASC,
                 created_at DESC,
                 id ASC
        LIMIT ?
        """,
        (char_id, safe_limit),
    )
    if not rows:
        return "", []

    items = [_row_to_wardrobe_item(r) for r in rows]
    accessory_rows = await db.fetchall(
        """
        SELECT * FROM wardrobe_items
        WHERE character_id = ? AND archived = 0 AND category = 'accessory'
        ORDER BY is_favorite DESC, updated_at DESC, created_at DESC
        LIMIT 6
        """,
        (char_id,),
    )
    accessory_items = [_row_to_wardrobe_item(r) for r in accessory_rows]

    target_dt = date.fromisoformat(resolved_date)
    window_start = (target_dt - timedelta(days=3)).isoformat()

    recent_item_ids: set[str] = set()
    for item in items:
        lwd = item.get("last_worn_date")
        if isinstance(lwd, str) and _DATE_RE.fullmatch(lwd):
            try:
                delta_days = (target_dt - date.fromisoformat(lwd)).days
                if 0 <= delta_days <= 3:
                    recent_item_ids.add(item["id"])
            except ValueError:
                pass

    recent_log_rows = await db.fetchall(
        """
        SELECT DISTINCT wardrobe_item_id
        FROM character_outfit_logs
        WHERE character_id = ?
          AND wardrobe_item_id IS NOT NULL
          AND local_date >= ?
          AND local_date <= ?
        """,
        (char_id, window_start, resolved_date),
    )
    for r in recent_log_rows:
        if r["wardrobe_item_id"]:
            recent_item_ids.add(str(r["wardrobe_item_id"]))

    lines: list[str] = []
    for item in items:
        meta_parts = [_CATEGORY_ZH.get(item["category"], item["category"])]
        season_text = _format_seasons_zh(item["seasons"])
        if season_text:
            meta_parts.append(f"季节:{season_text}")
        if item["weather_tags"]:
            meta_parts.append(f"天气:{'/'.join(item['weather_tags'][:4])}")
        if item["is_favorite"]:
            meta_parts.append("常用")
        short_desc = _collapse_ws(item["description"], 70)
        gift_tag = " [你送的礼物]" if item.get("source") == "gift" else ""
        recent_tag = " [近期已穿，优先换别的]" if item["id"] in recent_item_ids else ""
        lines.append(
            f"- id={item['id']} | {item['name']}（{'，'.join(meta_parts)}）：{short_desc}{gift_tag}{recent_tag}"
        )

    if accessory_items:
        lines.append("可选搭配配饰（仅作点缀参考，禁止填入 outfit_item_id，不可单独作为全天主穿搭）：")
        for acc in accessory_items:
            short_acc = _collapse_ws(acc["description"], 50)
            acc_gift_tag = " [你送的礼物]" if acc.get("source") == "gift" else ""
            lines.append(f"- {acc['name']}：{short_acc}{acc_gift_tag}")

    return "\n".join(lines), items
