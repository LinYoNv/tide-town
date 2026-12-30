"""Unified timeline chat API: history, image uploads, active drafts, stop, decoupled SSE send, recall, SSE regenerate."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import inspect
import io
import json
import logging
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Body, Depends, File, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.auth.deps import get_container, require_auth
from app.auth.service import AuthSessionInfo
from app.chat.assist_service import (
    CHAT_ASSIST_MAX_DRAFT_CHARS,
    generate_chat_assist_reply,
)
from app.chat.timeline_service import (
    TimelineService,
    load_attachments_by_ids,
    resolve_upload_file,
    validate_and_save_upload,
)
from app.chat.turn_orchestrator import TurnOrchestrator
from app.config import AppError
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_META, BUILTIN_TIDE_TOWN_WORLD_ID
from app.image_gen.chat_image import generate_image_for_message
from app.prompt.composer import PromptComposer
from app.tv.models import TV_CONFIG_KEY
from app.world.calendar_context import get_calendar_context, get_local_now
from app.world.map_service import get_active_world_id
from app.world.wardrobe_assets import (
    build_wardrobe_asset_url,
    normalize_etag,
    resolve_wardrobe_asset,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


class ChatSendRequest(BaseModel):
    channel: str
    room_key: str
    room_id: str | None = None
    content: str = ""
    attachment_ids: list[str] = Field(default_factory=list)
    visible_char_ids: list[str] = Field(default_factory=list)
    extra_dynamic: dict[str, str] | None = None
    reply_to_message_id: int | None = None


class ChatStopRequest(BaseModel):
    room_key: str


class ChatAssistRequest(BaseModel):
    room_key: str = Field(..., min_length=1, max_length=200)
    draft: str = Field(default="", max_length=CHAT_ASSIST_MAX_DRAFT_CHARS)
    reply_to_message_id: int | None = None
    preset_override: str | None = None


class WakeInPersonRequest(BaseModel):
    room_id: str
    room_key: str | None = None
    character_ids: list[str] | None = None
    message_id: int | None = None


class RecallRequest(BaseModel):
    recall_pair: bool = True


class RegenerateRequest(BaseModel):
    extra_dynamic: dict[str, str] | None = None


class ChatMessageGenerateImageRequest(BaseModel):
    mode: Literal["auto", "scene", "selfie"] = "auto"


class BookmarkRequest(BaseModel):
    note: str | None = Field(default=None, max_length=500)


class PhoneReadRequest(BaseModel):
    room_key: str
    up_to_seq: int | None = None


_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SAFE_GEN_IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_ALLOWED_IMAGE_EXTS: tuple[str, ...] = ("png", "jpg", "jpeg", "webp", "gif")
_PHONE_EXCERPT_MAX_CHARS = 80
_PHONE_READ_CURSORS_KEY = "phone_read_cursors"
_VOICE_MESSAGE_META_KEY = "voice_message_meta"
_MEMOIR_EMBED_MAX_SIDE = 640
_MEMOIR_EMBED_JPEG_QUALITY = 76
_MEMOIR_EMBED_MAX_TOTAL_BYTES = 6 * 1024 * 1024
_MEMOIR_EMBED_MAX_SOURCE_BYTES = 25 * 1024 * 1024
_MEMOIR_HTML_EXPORT_SEMAPHORE = asyncio.Semaphore(2)
_BOOKMARK_IMPORTANCE_BOOST = 0.12
_BOOKMARK_IMPORTANCE_CAP = 0.95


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


def _extract_room_id_from_key(room_key: Any) -> str | None:
    if not isinstance(room_key, str):
        return None
    cleaned = room_key.strip()
    if cleaned.startswith("room:"):
        rid = cleaned.removeprefix("room:").strip()
        return rid or None
    if cleaned.startswith("backstage:"):
        rid = cleaned.removeprefix("backstage:").strip()
        return rid or None
    return None


def _normalize_world_scope(world_scope: str | None) -> Literal["active", "all"]:
    val = str(world_scope or "active").strip().lower()
    if val not in ("active", "all"):
        raise AppError(
            "ERR_INVALID_WORLD_SCOPE",
            f"不支持的世界范围：{world_scope}（仅支持 active 或 all）",
            status_code=400,
            detail={"allowed": ["active", "all"]},
        )
    return "all" if val == "all" else "active"


def _resolve_memoir_generated_image_path(
    settings: Any,
    asset_id: Any,
    file_ext: Any = None,
) -> Path | None:
    """Safely resolve a generated_images disk file inside settings.generated_images_dir (anti-traversal)."""
    if settings is None or not isinstance(asset_id, str):
        return None
    aid = asset_id.strip()
    if not aid or not _SAFE_GEN_IMAGE_ID_RE.fullmatch(aid):
        logger.warning("Memoir HTML embed rejected unsafe generated image id=%r", asset_id)
        return None
    gen_dir = getattr(settings, "generated_images_dir", None)
    if gen_dir is None:
        return None
    root = Path(gen_dir).resolve()
    if not root.is_dir():
        return None

    exts: list[str] = []
    if isinstance(file_ext, str):
        norm_ext = file_ext.strip().lower().lstrip(".")
        if norm_ext == "jpeg":
            norm_ext = "jpg"
        if norm_ext in _ALLOWED_IMAGE_EXTS:
            exts.append(norm_ext)
    for ext in _ALLOWED_IMAGE_EXTS:
        if ext not in exts:
            exts.append(ext)

    for ext in exts:
        raw_candidate = root / f"{aid}.{ext}"
        if raw_candidate.is_symlink():
            logger.warning("Memoir HTML embed skipped symlink image asset=%s", aid)
            continue
        try:
            candidate = raw_candidate.resolve()
        except OSError:
            continue
        if candidate.parent == root and candidate.is_file():
            return candidate
    return None


def _resolve_memoir_wardrobe_image_path(settings: Any, asset_id: Any) -> Path | None:
    """Safely resolve a wardrobe asset file inside settings.wardrobe_assets_dir (anti-traversal)."""
    if settings is None or not isinstance(asset_id, str) or not asset_id.strip():
        return None
    resolved = resolve_wardrobe_asset(settings, asset_id.strip())
    if resolved is None:
        return None
    path, _mime, _etag = resolved
    wardrobe_dir = getattr(settings, "wardrobe_assets_dir", None)
    if wardrobe_dir is None:
        return None
    root = Path(wardrobe_dir).resolve()
    if path.is_symlink():
        logger.warning("Memoir HTML embed skipped symlink wardrobe asset=%s", asset_id)
        return None
    try:
        resolved_path = path.resolve()
    except OSError:
        return None
    if resolved_path.parent != root or not resolved_path.is_file():
        return None
    return resolved_path


def _encode_memoir_thumbnail_data_uri(
    file_path: Path,
    *,
    max_side: int = _MEMOIR_EMBED_MAX_SIDE,
    quality: int = _MEMOIR_EMBED_JPEG_QUALITY,
) -> tuple[str, int] | None:
    """Compress a local image with Pillow (long side <= 640px, JPEG q=76) into a base64 data URI."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        logger.warning("Pillow unavailable; skipping memoir HTML thumbnail embedding")
        return None

    try:
        if file_path.is_symlink() or not file_path.is_file():
            return None
        file_size = file_path.stat().st_size
        if file_size <= 0 or file_size > _MEMOIR_EMBED_MAX_SOURCE_BYTES:
            logger.warning(
                "Memoir HTML embed skipped out-of-range image file %s (bytes=%d)",
                file_path.name,
                file_size,
            )
            return None
        with Image.open(file_path) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 253, 249))
                bg.paste(rgba, mask=rgba.split()[-1])
                img = bg
            elif img.mode != "RGB":
                img = img.convert("RGB")
            if max(img.size) > max_side:
                img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            jpeg_bytes = buf.getvalue()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Memoir HTML thumbnail encoding failed for %s: %s", file_path.name, exc)
        return None

    if not jpeg_bytes:
        return None
    b64_text = base64.b64encode(jpeg_bytes).decode("ascii")
    data_uri = f"data:image/jpeg;base64,{b64_text}"
    return data_uri, len(data_uri)


async def _boost_memories_for_bookmarked_message(
    conn: Any,
    *,
    message_id: int,
    visible_char_ids: list[str],
    now_iso: str,
) -> int:
    """Idempotently boost active visible-character memories sourced from ``message_id``."""
    clean_char_ids = list(dict.fromkeys(cid.strip() for cid in visible_char_ids if isinstance(cid, str) and cid.strip()))
    if not clean_char_ids:
        return 0

    placeholders = ",".join("?" for _ in clean_char_ids)
    like_pat = f"%{int(message_id)}%"
    try:
        async with conn.execute(
            f"""
            SELECT id, character_id, importance, reinforcement_count,
                   source_msg_ids_json, mention_feedback_json
            FROM memories
            WHERE status = 'active'
              AND character_id IN ({placeholders})
              AND source_msg_ids_json LIKE ?
            """,
            (*clean_char_ids, like_pat),
        ) as cur:
            rows = await cur.fetchall()
    except sqlite3.OperationalError as exc:
        logger.warning("Bookmark memory boost skipped (memories table unavailable): %s", exc)
        return 0

    boosted_count = 0
    target_mid = int(message_id)
    for row in rows:
        try:
            src_ids = json.loads(row["source_msg_ids_json"] or "[]")
        except (TypeError, ValueError):
            continue
        if not isinstance(src_ids, list):
            continue
        matched_source = False
        for sid in src_ids:
            try:
                if int(sid) == target_mid:
                    matched_source = True
                    break
            except (TypeError, ValueError):
                continue
        if not matched_source:
            continue

        try:
            feedback = json.loads(row["mention_feedback_json"] or "{}")
            if not isinstance(feedback, dict):
                feedback = {}
        except (TypeError, ValueError):
            feedback = {}

        raw_boosted = feedback.get("bookmark_boosted_msg_ids")
        boosted_msg_ids: list[int] = []
        if isinstance(raw_boosted, list):
            for bid in raw_boosted:
                try:
                    boosted_msg_ids.append(int(bid))
                except (TypeError, ValueError):
                    continue
        if target_mid in boosted_msg_ids:
            continue

        old_imp = float(row["importance"] if row["importance"] is not None else 0.5)
        boosted_imp = round(
            max(old_imp, min(_BOOKMARK_IMPORTANCE_CAP, old_imp + _BOOKMARK_IMPORTANCE_BOOST)),
            4,
        )
        new_reinf = int(row["reinforcement_count"] or 0) + 1
        boosted_msg_ids.append(target_mid)
        feedback["bookmark_boosted_msg_ids"] = boosted_msg_ids
        await conn.execute(
            """
            UPDATE memories
            SET importance = ?,
                reinforcement_count = ?,
                mention_feedback_json = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                boosted_imp,
                new_reinf,
                json.dumps(feedback, ensure_ascii=False),
                now_iso,
                int(row["id"]),
            ),
        )
        boosted_count += 1

    if boosted_count > 0:
        logger.info(
            "Bookmark gently boosted %d memory row(s) for message_id=%d (chars=%s)",
            boosted_count,
            target_mid,
            clean_char_ids,
        )
    return boosted_count


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _compact_excerpt(content: Any, max_chars: int = _PHONE_EXCERPT_MAX_CHARS) -> str:
    compact = " ".join(str(content or "").split())
    if not compact:
        return ""
    if max_chars > 0 and len(compact) > max_chars:
        return compact[: max_chars - 1].rstrip() + "…"
    return compact


def _resolve_sender_name(
    sender_type: str,
    sender_id: str,
    char_name: str | None,
    user_display_name: str,
) -> str:
    if sender_type == "user":
        return user_display_name or "你"
    if sender_type == "character":
        return (str(char_name or "").strip()) or str(sender_id or "")
    if sender_type == "system_event":
        return "系统"
    return (str(char_name or "").strip()) or str(sender_id or "")


async def _load_user_display_name(db: Database) -> str:
    persona = await db.get_config("user_persona", {"name": "你"})
    if isinstance(persona, dict):
        name = str(persona.get("name") or "").strip()
        if name:
            return name
    return "你"


async def _ensure_bookmarks_table(db: Database) -> None:
    """Idempotently ensure DB v5 message_bookmarks exists (compatible with pre-v5 test DBs)."""
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS message_bookmarks (
              id          INTEGER PRIMARY KEY AUTOINCREMENT,
              message_id  INTEGER NOT NULL UNIQUE REFERENCES timeline_messages(id) ON DELETE CASCADE,
              note        TEXT NOT NULL DEFAULT '',
              created_at  TEXT NOT NULL
            )
            """
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_message_bookmarks_created ON message_bookmarks(created_at DESC)"
        )


def _resolve_tz(tz_name: str) -> Any:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return timezone(timedelta(hours=8))


def _utc_iso_to_local_dt(raw: str | None, tz: Any) -> datetime | None:
    if not raw:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(tz)


def _format_room_label(room_key: str, room_name: str | None, place_name: str | None, char_name_map: dict[str, str]) -> str:
    if room_name and place_name:
        return f"{place_name}·{room_name}"
    if room_name:
        return room_name
    if room_key == "phone:group":
        return "手机群聊"
    if room_key.startswith("phone:dm:"):
        cid = room_key.removeprefix("phone:dm:")
        return f"手机私聊·{char_name_map.get(cid, cid)}"
    if room_key.startswith("phone:peer:"):
        return "同伴手机私聊"
    return room_key


def _parse_month_or_default(month: str | None, local_now: datetime) -> str:
    if month is None or not month.strip():
        return local_now.strftime("%Y-%m")
    cleaned = month.strip()
    if not _MONTH_RE.fullmatch(cleaned):
        raise AppError(
            "ERR_INVALID_MONTH",
            f"无效月份格式：{cleaned}（需 YYYY-MM）",
            status_code=400,
            detail={"month": cleaned},
        )
    return cleaned


async def _build_memoir_data(
    db: Database,
    default_tz: str,
    *,
    month: str | None = None,
    days: int | None = None,
    limit_days: int | None = None,
    world_scope: str = "active",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate diaries, bookmarked quotes, outfit logs, gallery images, backstage theater, and TV watchlist."""
    await _ensure_bookmarks_table(db)
    scope = _normalize_world_scope(world_scope)
    active_wid, active_world_name = await _load_active_world_id_and_name(db)

    tz_name = str(await db.get_config("system_timezone", default_tz) or "Asia/Shanghai")
    local_now = get_local_now(tz_name, now_utc=now_utc)
    tz = _resolve_tz(tz_name)

    if days is not None:
        clean_days = max(1, min(int(days), 90))
        end_date = local_now.date()
        start_date = end_date - timedelta(days=clean_days - 1)
        range_start_local = datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0, tzinfo=tz)
        range_end_local = datetime(end_date.year, end_date.month, end_date.day, 0, 0, 0, tzinfo=tz) + timedelta(days=1)
        start_date_str = start_date.isoformat()
        end_date_str = end_date.isoformat()
        month_str = local_now.strftime("%Y-%m")
        range_label = f"近 {clean_days} 天（{start_date_str} ~ {end_date_str}）"
        if limit_days is None:
            max_bucket_days = clean_days
        else:
            max_bucket_days = min(clean_days, max(1, min(int(limit_days), 90)))
    else:
        clean_days = None
        month_str = _parse_month_or_default(month, local_now)
        year_num, mon_num = int(month_str[:4]), int(month_str[5:7])
        range_start_local = datetime(year_num, mon_num, 1, 0, 0, 0, tzinfo=tz)
        next_year = year_num + (1 if mon_num == 12 else 0)
        next_mon = 1 if mon_num == 12 else mon_num + 1
        range_end_local = datetime(next_year, next_mon, 1, 0, 0, 0, tzinfo=tz)
        start_date_str = range_start_local.date().isoformat()
        end_date_str = (range_end_local - timedelta(days=1)).date().isoformat()
        range_label = month_str
        effective_limit = 31 if limit_days is None else int(limit_days)
        max_bucket_days = max(1, min(effective_limit, 31))

    start_utc = range_start_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    end_utc = range_end_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def _in_date_range(day_str: str) -> bool:
        return bool(_DATE_RE.fullmatch(day_str) and start_date_str <= day_str <= end_date_str)

    user_display_name = await _load_user_display_name(db)
    char_rows = await db.fetchall("SELECT id, name FROM characters")
    char_name_map = {str(r["id"]): str(r["name"]) for r in char_rows}

    room_world_map: dict[str, str] = {}
    if scope == "active":
        room_world_rows = await db.fetchall(
            """
            SELECT r.id AS room_id, tp.world_id
            FROM rooms r
            JOIN town_places tp ON tp.id = r.place_id
            """
        )
        room_world_map = {
            str(r["room_id"]): str(r["world_id"])
            for r in room_world_rows
            if r["room_id"] and r["world_id"]
        }

    weather_raw = await db.get_config("town_weather_by_date", {})
    weather_map = weather_raw if isinstance(weather_raw, dict) else {}
    important_raw = await db.get_config("important_dates", [])
    important_dates = important_raw if isinstance(important_raw, list) else []
    holiday_raw = await db.get_config("holiday_overrides", {})
    holiday_overrides = holiday_raw if isinstance(holiday_raw, dict) else {}

    buckets: dict[str, dict[str, list[dict[str, Any]]]] = {}

    def _bucket(day_str: str) -> dict[str, list[dict[str, Any]]]:
        return buckets.setdefault(
            day_str,
            {
                "diaries": [],
                "bookmarks": [],
                "outfits": [],
                "images": [],
                "backstage": [],
                "tv_watchlist": [],
            },
        )

    # 1. Character diaries (character-shared by schema; in active-world scope, exclude diaries
    #    explicitly tagged for another world or strictly sourced from another world's room messages)
    diary_rows = await db.fetchall(
        """
        SELECT m.id, m.character_id, m.diary_date, m.content, m.created_at,
               m.source_msg_ids_json, m.mention_feedback_json,
               c.name AS character_name
        FROM memories m
        LEFT JOIN characters c ON c.id = m.character_id
        WHERE m.tier = 'diary' AND m.status = 'active'
          AND (
            (m.diary_date >= ? AND m.diary_date <= ?)
            OR (m.diary_date IS NULL AND m.created_at >= ? AND m.created_at < ?)
          )
        ORDER BY m.created_at ASC, m.id ASC
        """,
        (start_date_str, end_date_str, start_utc, end_utc),
    )

    diary_source_msg_info: dict[int, tuple[str, str | None]] = {}
    parsed_diary_sources: dict[int, list[int]] = {}
    if scope == "active" and diary_rows:
        all_source_msg_ids: set[int] = set()
        for r in diary_rows:
            mid_list: list[int] = []
            try:
                raw_ids = json.loads(r["source_msg_ids_json"] or "[]")
            except (TypeError, ValueError):
                raw_ids = []
            if isinstance(raw_ids, list):
                for raw_mid in raw_ids:
                    try:
                        iv = int(raw_mid)
                    except (TypeError, ValueError):
                        continue
                    if iv > 0:
                        mid_list.append(iv)
                        all_source_msg_ids.add(iv)
            parsed_diary_sources[int(r["id"])] = mid_list

        if all_source_msg_ids:
            sorted_mids = sorted(all_source_msg_ids)
            for idx in range(0, len(sorted_mids), 500):
                batch = sorted_mids[idx : idx + 500]
                placeholders = ",".join("?" for _ in batch)
                src_rows = await db.fetchall(
                    f"""
                    SELECT tm.id, tm.channel, tm.room_id, tm.room_key, tp.world_id
                    FROM timeline_messages tm
                    LEFT JOIN rooms r ON r.id = tm.room_id
                    LEFT JOIN town_places tp ON tp.id = r.place_id
                    WHERE tm.id IN ({placeholders})
                      AND tm.room_key NOT LIKE 'phone:peer:%'
                    """,
                    tuple(batch),
                )
                for sr in src_rows:
                    ch = str(sr["channel"] or "").strip()
                    wid = str(sr["world_id"] or "").strip() or None
                    if not wid:
                        rk_rid = _extract_room_id_from_key(sr["room_key"])
                        if rk_rid:
                            wid = room_world_map.get(rk_rid)
                    diary_source_msg_info[int(sr["id"])] = (ch, wid)

    for r in diary_rows:
        d_str = str(r["diary_date"] or "").strip()
        if not _DATE_RE.fullmatch(d_str):
            ldt = _utc_iso_to_local_dt(r["created_at"], tz)
            d_str = ldt.strftime("%Y-%m-%d") if ldt else ""
        if not _in_date_range(d_str):
            continue
        if scope == "active":
            fb = _parse_json_dict(r["mention_feedback_json"])
            fb_wid = str(fb.get("world_id") or "").strip()
            if fb_wid and fb_wid != active_wid:
                logger.info(
                    "Memoir(active=%s) skipped diary id=%s with foreign metadata world_id=%s",
                    active_wid,
                    r["id"],
                    fb_wid,
                )
                continue
            src_mids = parsed_diary_sources.get(int(r["id"])) or []
            if src_mids:
                has_active_or_phone = False
                has_other_world = False
                for smid in src_mids:
                    info = diary_source_msg_info.get(smid)
                    if info is None:
                        continue
                    ch, wid = info
                    if ch == "phone" or wid == active_wid:
                        has_active_or_phone = True
                        break
                    if wid and wid != active_wid:
                        has_other_world = True
                if has_other_world and not has_active_or_phone:
                    logger.info(
                        "Memoir(active=%s) skipped diary id=%s strictly sourced from other-world room messages",
                        active_wid,
                        r["id"],
                    )
                    continue
        cid = str(r["character_id"])
        _bucket(d_str)["diaries"].append(
            {
                "id": int(r["id"]),
                "character_id": cid,
                "character_name": str(r["character_name"] or char_name_map.get(cid, cid)),
                "diary_date": d_str,
                "content": str(r["content"] or ""),
                "created_at": str(r["created_at"] or ""),
            }
        )

    # 2. Bookmarked quotes (bucketed by message creation local date; world-isolated when scope=='active')
    bm_world_sql = " AND (tm.channel = 'phone' OR tp.world_id = ?)" if scope == "active" else ""
    bm_params: list[Any] = [start_utc, end_utc]
    if scope == "active":
        bm_params.append(active_wid)
    bookmark_rows = await db.fetchall(
        f"""
        SELECT mb.id AS bookmark_id, mb.note, mb.created_at AS bookmarked_at,
               tm.id AS message_id, tm.seq, tm.room_key, tm.channel,
               tm.sender_type, tm.sender_id, tm.content, tm.created_at AS message_created_at,
               c.name AS char_name, r.name AS room_name, tp.name AS place_name
        FROM message_bookmarks mb
        JOIN timeline_messages tm ON tm.id = mb.message_id
        LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
        LEFT JOIN rooms r ON r.id = tm.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE tm.recalled_at IS NULL
          AND tm.room_key NOT LIKE 'phone:peer:%'
          AND tm.created_at >= ? AND tm.created_at < ?{bm_world_sql}
        ORDER BY tm.seq ASC
        """,
        tuple(bm_params),
    )
    for r in bookmark_rows:
        ldt = _utc_iso_to_local_dt(r["message_created_at"], tz)
        if ldt is None:
            continue
        d_str = ldt.strftime("%Y-%m-%d")
        if not _in_date_range(d_str):
            continue
        rk = str(r["room_key"] or "")
        _bucket(d_str)["bookmarks"].append(
            {
                "id": int(r["bookmark_id"]),
                "message_id": int(r["message_id"]),
                "seq": int(r["seq"]),
                "room_key": rk,
                "room_label": _format_room_label(rk, r["room_name"], r["place_name"], char_name_map),
                "channel": str(r["channel"]),
                "sender_type": str(r["sender_type"]),
                "sender_id": str(r["sender_id"]),
                "sender_name": _resolve_sender_name(
                    str(r["sender_type"]), str(r["sender_id"]), r["char_name"], user_display_name
                ),
                "content": str(r["content"] or ""),
                "note": str(r["note"] or ""),
                "local_time": ldt.strftime("%H:%M"),
                "created_at": str(r["message_created_at"] or ""),
                "bookmarked_at": str(r["bookmarked_at"] or ""),
            }
        )

    # 3. Outfit logs (character-shared by schema; in active-world scope, exclude logs triggered
    #    specifically by an in-person message inside another world's room)
    outfit_world_sql = (
        " AND (ol.trigger_message_id IS NULL OR tm.id IS NULL OR tm.channel = 'phone' OR tp.world_id IS NULL OR tp.world_id = ?)"
        if scope == "active"
        else ""
    )
    outfit_params: list[Any] = [start_date_str, end_date_str]
    if scope == "active":
        outfit_params.append(active_wid)
    outfit_rows = await db.fetchall(
        f"""
        SELECT ol.id, ol.character_id, ol.local_date, ol.hour, ol.wardrobe_item_id,
               ol.outfit_name, ol.outfit_description, ol.state_note,
               ol.image_asset_id, ol.source, ol.created_at,
               c.name AS character_name, wi.image_etag AS item_etag
        FROM character_outfit_logs ol
        LEFT JOIN characters c ON c.id = ol.character_id
        LEFT JOIN wardrobe_items wi ON wi.id = ol.wardrobe_item_id
        LEFT JOIN timeline_messages tm ON tm.id = ol.trigger_message_id
        LEFT JOIN rooms r ON r.id = tm.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE ol.local_date >= ? AND ol.local_date <= ?{outfit_world_sql}
        ORDER BY ol.created_at ASC
        """,
        tuple(outfit_params),
    )
    for r in outfit_rows:
        d_str = str(r["local_date"] or "")
        if not _in_date_range(d_str):
            continue
        cid = str(r["character_id"])
        aid = str(r["image_asset_id"]) if r["image_asset_id"] else None
        etag = normalize_etag(r["item_etag"]) or None if aid else None
        _bucket(d_str)["outfits"].append(
            {
                "id": str(r["id"]),
                "character_id": cid,
                "character_name": str(r["character_name"] or char_name_map.get(cid, cid)),
                "local_date": d_str,
                "hour": int(r["hour"]) if r["hour"] is not None else None,
                "outfit_name": str(r["outfit_name"] or ""),
                "outfit_description": str(r["outfit_description"] or ""),
                "state_note": str(r["state_note"] or ""),
                "image_asset_id": aid,
                "image_url": build_wardrobe_asset_url(aid, etag),
                "source": str(r["source"] or "daily_gen"),
                "created_at": str(r["created_at"] or ""),
            }
        )

    # 4. Gallery generated images (isolate message-bound & provenance-tagged images by active world;
    #    include message_id & room_key for MemoirPage origin-conversation links)
    img_world_sql = (
        " AND (g.message_id IS NULL OR tm.id IS NULL OR tm.channel = 'phone' OR tp.world_id = ?)"
        if scope == "active"
        else ""
    )
    img_params: list[Any] = [start_utc, end_utc]
    if scope == "active":
        img_params.append(active_wid)
    image_rows = await db.fetchall(
        f"""
        SELECT g.id, g.character_id, g.message_id, g.kind, g.prompt, g.params_json,
               g.file_ext, g.width, g.height, g.pinned, g.created_at,
               c.name AS character_name,
               tm.id AS tm_id, tm.room_key AS tm_room_key, tm.recalled_at AS tm_recalled_at
        FROM generated_images g
        LEFT JOIN characters c ON c.id = g.character_id
        LEFT JOIN timeline_messages tm ON tm.id = g.message_id
        LEFT JOIN rooms r ON r.id = tm.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE g.created_at >= ? AND g.created_at < ?
          AND (tm.id IS NULL OR tm.room_key NOT LIKE 'phone:peer:%'){img_world_sql}
        ORDER BY g.created_at ASC
        """,
        tuple(img_params),
    )
    for r in image_rows:
        ldt = _utc_iso_to_local_dt(r["created_at"], tz)
        if ldt is None:
            continue
        d_str = ldt.strftime("%Y-%m-%d")
        if not _in_date_range(d_str):
            continue
        aid = str(r["id"])
        tm_exists = r["tm_id"] is not None
        tm_valid = tm_exists and r["tm_recalled_at"] is None
        resolved_msg_id = int(r["message_id"]) if (r["message_id"] is not None and tm_valid) else None
        resolved_room_key = str(r["tm_room_key"]).strip() if (tm_valid and r["tm_room_key"]) else None

        if scope == "active":
            raw_rk = str(r["tm_room_key"] or "").strip() if tm_exists else ""
            rk_room_id = _extract_room_id_from_key(raw_rk)
            if rk_room_id and room_world_map.get(rk_room_id) not in (None, active_wid):
                logger.info(
                    "Memoir(active=%s) skipped image id=%s bound to foreign room_key=%s",
                    active_wid,
                    aid,
                    raw_rk,
                )
                continue
            if not raw_rk:
                img_meta = _parse_json_dict(r["params_json"])
                nested_meta = _parse_json_dict(img_meta.get("metadata"))
                meta_wid = str(img_meta.get("world_id") or nested_meta.get("world_id") or "").strip()
                if meta_wid and meta_wid != active_wid:
                    logger.info(
                        "Memoir(active=%s) skipped standalone image id=%s with foreign world_id=%s",
                        active_wid,
                        aid,
                        meta_wid,
                    )
                    continue
                meta_rid = (
                    str(img_meta.get("room_id") or nested_meta.get("room_id") or "").strip()
                    or _extract_room_id_from_key(img_meta.get("room_key") or nested_meta.get("room_key"))
                )
                if meta_rid and room_world_map.get(meta_rid) not in (None, active_wid):
                    logger.info(
                        "Memoir(active=%s) skipped standalone image id=%s with foreign room_id=%s",
                        active_wid,
                        aid,
                        meta_rid,
                    )
                    continue

        cid = str(r["character_id"]) if r["character_id"] else None
        _bucket(d_str)["images"].append(
            {
                "id": aid,
                "character_id": cid,
                "character_name": str(r["character_name"] or (char_name_map.get(cid, cid) if cid else "")),
                "message_id": resolved_msg_id,
                "room_key": resolved_room_key,
                "kind": str(r["kind"] or "unknown"),
                "prompt": str(r["prompt"] or ""),
                "file_ext": str(r["file_ext"] or "png"),
                "asset_url": f"/api/image-gen/assets/{aid}",
                "width": r["width"],
                "height": r["height"],
                "pinned": bool(r["pinned"]),
                "local_time": ldt.strftime("%H:%M"),
                "created_at": str(r["created_at"] or ""),
            }
        )

    # 5. Backstage theater lines (world-isolated when scope=='active')
    bs_world_sql = " AND tp.world_id = ?" if scope == "active" else ""
    bs_params: list[Any] = [start_utc, end_utc]
    if scope == "active":
        bs_params.append(active_wid)
    backstage_rows = await db.fetchall(
        f"""
        SELECT tm.id, tm.seq, tm.room_key, tm.sender_type, tm.sender_id,
               tm.content, tm.trace_id, tm.created_at,
               c.name AS char_name, r.name AS room_name, tp.name AS place_name
        FROM timeline_messages tm
        LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
        LEFT JOIN rooms r ON r.id = tm.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE tm.channel = 'backstage' AND tm.recalled_at IS NULL
          AND tm.room_key NOT LIKE 'phone:peer:%'
          AND tm.created_at >= ? AND tm.created_at < ?{bs_world_sql}
        ORDER BY tm.seq ASC
        """,
        tuple(bs_params),
    )
    for r in backstage_rows:
        ldt = _utc_iso_to_local_dt(r["created_at"], tz)
        if ldt is None:
            continue
        d_str = ldt.strftime("%Y-%m-%d")
        if not _in_date_range(d_str):
            continue
        rk = str(r["room_key"] or "")
        _bucket(d_str)["backstage"].append(
            {
                "id": int(r["id"]),
                "seq": int(r["seq"]),
                "room_key": rk,
                "room_label": _format_room_label(rk, r["room_name"], r["place_name"], char_name_map),
                "sender_id": str(r["sender_id"]),
                "sender_name": _resolve_sender_name(
                    str(r["sender_type"]), str(r["sender_id"]), r["char_name"], user_display_name
                ),
                "content": str(r["content"] or ""),
                "trace_id": r["trace_id"],
                "local_time": ldt.strftime("%H:%M"),
                "created_at": str(r["created_at"] or ""),
            }
        )

    # 6. TV watch-together watchlist (strictly read-only aggregation from tv_message_tags; never pollutes memories)
    tv_world_sql = " AND tmt.world_id = ?" if scope == "active" else ""
    tv_params: list[Any] = [start_utc, end_utc]
    if scope == "active":
        tv_params.append(active_wid)
    try:
        tv_rows = await db.fetchall(
            f"""
            SELECT tmt.message_id, tmt.world_id, tmt.room_id, tmt.tv_title, tmt.source_kind,
                   tmt.created_at AS tag_created_at,
                   tm.seq, tm.sender_type, tm.sender_id, tm.visible_char_ids_json,
                   tm.content, tm.created_at AS message_created_at,
                   c.name AS char_name,
                   mb.id AS bookmark_id, mb.note AS bookmark_note,
                   w.name AS world_name, r.name AS room_name, tp.name AS place_name
            FROM tv_message_tags tmt
            JOIN timeline_messages tm ON tm.id = tmt.message_id
            LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
            LEFT JOIN message_bookmarks mb ON mb.message_id = tm.id
            LEFT JOIN worlds w ON w.id = tmt.world_id
            LEFT JOIN rooms r ON r.id = tmt.room_id
            LEFT JOIN town_places tp ON tp.id = r.place_id
            WHERE tm.recalled_at IS NULL
              AND tm.created_at >= ? AND tm.created_at < ?{tv_world_sql}
            ORDER BY tm.seq ASC
            """,
            tuple(tv_params),
        )
    except sqlite3.OperationalError:
        tv_rows = []

    tv_groups_by_day: dict[str, dict[tuple[str, str, str, str], dict[str, Any]]] = {}
    for r in tv_rows:
        ldt = _utc_iso_to_local_dt(r["message_created_at"] or r["tag_created_at"], tz)
        if ldt is None:
            continue
        d_str = ldt.strftime("%Y-%m-%d")
        if not _in_date_range(d_str):
            continue
        tv_world_id = str(r["world_id"] or "").strip()
        tv_room_id = str(r["room_id"] or "").strip()
        tv_world_name = str(r["world_name"] or "").strip() or tv_world_id
        tv_room_label = (
            _format_room_label(f"room:{tv_room_id}", r["room_name"], r["place_name"], char_name_map)
            if tv_room_id
            else ""
        )
        title = str(r["tv_title"] or "").strip() or "未命名节目"
        source_kind = str(r["source_kind"] or "").strip()
        day_groups = tv_groups_by_day.setdefault(d_str, {})
        group_key = (tv_world_id, tv_room_id, title, source_kind)
        entry = day_groups.get(group_key)
        if entry is None:
            entry = {
                "date": d_str,
                "world_id": tv_world_id,
                "world_name": tv_world_name,
                "room_id": tv_room_id,
                "room_label": tv_room_label,
                "title": title,
                "source_kind": source_kind,
                "companions": [],
                "message_count": 0,
                "bookmarked_quotes": [],
            }
            day_groups[group_key] = entry
        entry["message_count"] += 1

        if str(r["sender_type"] or "") == "character":
            cname = str(r["char_name"] or char_name_map.get(str(r["sender_id"]), str(r["sender_id"]))).strip()
            if cname and cname not in entry["companions"]:
                entry["companions"].append(cname)
        try:
            vis_ids = json.loads(r["visible_char_ids_json"] or "[]")
        except (TypeError, ValueError):
            vis_ids = []
        if isinstance(vis_ids, list):
            for vcid in vis_ids:
                vcid_str = str(vcid or "").strip()
                if not vcid_str:
                    continue
                cname = char_name_map.get(vcid_str, "").strip()
                if cname and cname not in entry["companions"]:
                    entry["companions"].append(cname)

        if r["bookmark_id"] is not None:
            entry["bookmarked_quotes"].append(
                {
                    "message_id": int(r["message_id"]),
                    "sender_name": _resolve_sender_name(
                        str(r["sender_type"]), str(r["sender_id"]), r["char_name"], user_display_name
                    ),
                    "content": str(r["content"] or ""),
                    "note": str(r["bookmark_note"] or ""),
                    "local_time": ldt.strftime("%H:%M"),
                }
            )

    for d_str, day_groups in tv_groups_by_day.items():
        _bucket(d_str)["tv_watchlist"].extend(day_groups.values())

    sorted_dates = sorted(buckets.keys(), reverse=True)[:max_bucket_days]
    day_items: list[dict[str, Any]] = []
    totals = {"diaries": 0, "bookmarks": 0, "outfits": 0, "images": 0, "backstage": 0}
    flat_tv_watchlist: list[dict[str, Any]] = []
    for d_str in sorted_dates:
        items = buckets[d_str]
        d_obj = date.fromisoformat(d_str)
        cal = get_calendar_context(
            datetime(d_obj.year, d_obj.month, d_obj.day, 12, 0, tzinfo=tz),
            important_dates=important_dates,
            holiday_overrides=holiday_overrides,
        )
        w_val = weather_map.get(d_str)
        weather = (
            str(w_val.get("weather") or w_val.get("text") or "").strip()
            if isinstance(w_val, dict)
            else str(w_val or "").strip()
        )
        for k in totals:
            totals[k] += len(items[k])
        flat_tv_watchlist.extend(items["tv_watchlist"])
        day_items.append(
            {
                "local_date": d_str,
                "weekday_cn": cal["weekday_cn"],
                "lunar_text": cal["lunar_text"],
                "solar_term": cal["solar_term"],
                "festival": cal["festival"],
                "weather": weather,
                "diaries": items["diaries"],
                "bookmarks": items["bookmarks"],
                "outfits": items["outfits"],
                "images": items["images"],
                "backstage": items["backstage"],
                "tv_watchlist": items["tv_watchlist"],
            }
        )

    scope_note = (
        f"统计范围：当前世界（{active_world_name}）房间事件、留影与伴看片单，及跨世界共享的手机聊、角色日记与日常穿搭。"
        if scope == "active"
        else "统计范围：全部世界合并收录（各世界房间事件、留影、伴看片单、手机聊、角色日记与穿搭）。"
    )
    return {
        "month": month_str,
        "days_window": clean_days,
        "start_date": start_date_str,
        "end_date": end_date_str,
        "range_label": range_label,
        "world_scope": scope,
        "world_id": active_wid if scope == "active" else "all",
        "world_name": active_world_name if scope == "active" else "全部世界",
        "scope_note": scope_note,
        "timezone": tz_name,
        "total_days": len(day_items),
        "summary": totals,
        "tv_watchlist": flat_tv_watchlist,
        "days": day_items,
    }


async def _load_active_world_id_and_name(db: Database) -> tuple[str, str]:
    default_name = str(BUILTIN_TIDE_TOWN_META.get("name") or "潮汐小镇")
    try:
        active_wid = await get_active_world_id(db)
        row = await db.fetchone("SELECT id, name FROM worlds WHERE id = ?", (active_wid,))
        if row is None and active_wid != BUILTIN_TIDE_TOWN_WORLD_ID:
            row = await db.fetchone(
                "SELECT id, name FROM worlds WHERE id = ?",
                (BUILTIN_TIDE_TOWN_WORLD_ID,),
            )
        if row is not None and row["name"] and str(row["name"]).strip():
            return str(row["id"]), str(row["name"]).strip()
        return active_wid, default_name
    except Exception:  # noqa: BLE001
        return BUILTIN_TIDE_TOWN_WORLD_ID, default_name


def _render_memoir_markdown(memoir: dict[str, Any], *, world_name: str | None = None) -> str:
    range_label = str(memoir.get("range_label") or memoir.get("month") or "")
    is_all_worlds = str(memoir.get("world_scope") or "active") == "all"
    default_world_label = "全部世界" if is_all_worlds else str(memoir.get("world_name") or "")
    resolved_world_name = (world_name or default_world_label).strip() or "潮汐小镇"
    scope_note = str(memoir.get("scope_note") or "").strip()
    summary = memoir.get("summary") or {}
    tv_watchlist_all = memoir.get("tv_watchlist") or []
    tv_summary_suffix = f" · 共看 {len(tv_watchlist_all)} 部" if tv_watchlist_all else ""
    lines: list[str] = [
        f"# {resolved_world_name} · {range_label} 回忆录",
        "",
        (
            f"> 共收录 {memoir.get('total_days', 0)} 天时光："
            f"日记 {summary.get('diaries', 0)} 篇 · "
            f"金句 {summary.get('bookmarks', 0)} 条 · "
            f"穿搭 {summary.get('outfits', 0)} 套 · "
            f"画廊 {summary.get('images', 0)} 张 · "
            f"幕后 {summary.get('backstage', 0)} 句{tv_summary_suffix}"
        ),
    ]
    if scope_note:
        lines.append(f"> {scope_note}")
    lines.append("")
    days = memoir.get("days") or []
    if not days:
        lines.append("_该时间段暂未留下记录。_")
        return "\n".join(lines) + "\n"

    for day in days:
        meta_parts = [
            str(day.get("local_date") or ""),
            str(day.get("weekday_cn") or ""),
            str(day.get("lunar_text") or ""),
        ]
        if day.get("festival"):
            meta_parts.append(str(day["festival"]))
        elif day.get("solar_term"):
            meta_parts.append(str(day["solar_term"]))
        if day.get("weather"):
            meta_parts.append(str(day["weather"]))
        lines.append(f"## {' · '.join(p for p in meta_parts if p)}")
        lines.append("")

        if day.get("diaries"):
            lines.append("### 角色日记")
            for entry in day["diaries"]:
                lines.append(f"**{entry['character_name']}**")
                lines.append("")
                lines.append(entry["content"])
                lines.append("")

        if day.get("bookmarks"):
            lines.append("### 收藏金句")
            for bm in day["bookmarks"]:
                meta = " · ".join(p for p in (bm.get("local_time"), bm.get("room_label"), bm.get("sender_name")) if p)
                lines.append(f"- **{meta}**")
                for quote_line in str(bm.get("content") or "").splitlines() or [""]:
                    lines.append(f"  > {quote_line}")
                if bm.get("note"):
                    lines.append(f"  - 批注：{bm['note']}")
            lines.append("")

        if day.get("outfits"):
            lines.append("### 今日穿搭")
            for outfit in day["outfits"]:
                title = f"「{outfit['outfit_name']}」" if outfit.get("outfit_name") else ""
                note = f"（{outfit['state_note']}）" if outfit.get("state_note") else ""
                lines.append(f"- **{outfit['character_name']}** {title}{outfit['outfit_description']}{note}")
            lines.append("")

        if day.get("backstage"):
            lines.append("### 幕后小剧场")
            for bs in day["backstage"]:
                meta = " · ".join(p for p in (bs.get("local_time"), bs.get("room_label"), bs.get("sender_name")) if p)
                lines.append(f"- **{meta}**：{bs['content']}")
            lines.append("")

        if day.get("tv_watchlist"):
            lines.append("### 电视共看片单")
            for tv_item in day["tv_watchlist"]:
                world_tag = (
                    f"[{tv_item['world_name']}] "
                    if (is_all_worlds and tv_item.get("world_name"))
                    else ""
                )
                src = f"（{tv_item['source_kind']}）" if tv_item.get("source_kind") else ""
                comps = f" · 同看：{'、'.join(tv_item['companions'])}" if tv_item.get("companions") else ""
                lines.append(
                    f"- {world_tag}**《{tv_item['title']}》**{src}{comps} · 共聊 {int(tv_item.get('message_count', 0))} 句"
                )
                for q in tv_item.get("bookmarked_quotes") or []:
                    note_part = f"（批注：{q['note']}）" if q.get("note") else ""
                    lines.append(f"  - 收藏金句 · {q.get('sender_name', '')}：{q.get('content', '')}{note_part}")
            lines.append("")

        if day.get("images"):
            lines.append("### 画廊留影")
            for img in day["images"]:
                who = f"{img['character_name']} · " if img.get("character_name") else ""
                prompt_short = _compact_excerpt(img.get("prompt"), 100)
                lines.append(f"- [{img['id']}] {who}{img['kind']} ({img.get('local_time', '')})：{prompt_short}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _esc_multiline(val: Any) -> str:
    return _esc(val).replace("\r\n", "\n").replace("\n", "<br>")


def _render_memoir_html(
    memoir: dict[str, Any],
    *,
    world_name: str | None = None,
    embed_images: bool = True,
    settings: Any = None,
    max_embed_bytes: int = _MEMOIR_EMBED_MAX_TOTAL_BYTES,
) -> str:
    range_label = _esc(memoir.get("range_label") or memoir.get("month"))
    is_all_worlds = str(memoir.get("world_scope") or "active") == "all"
    default_world_label = "全部世界" if is_all_worlds else str(memoir.get("world_name") or "")
    resolved_world_name = _esc((world_name or default_world_label).strip() or "潮汐小镇")
    scope_note_raw = str(memoir.get("scope_note") or "").strip()
    summary = memoir.get("summary") or {}
    tv_watchlist_all = memoir.get("tv_watchlist") or []
    days = memoir.get("days") or []

    used_embed_bytes = 0
    embed_budget = max(0, int(max_embed_bytes))
    budget_exhausted = not embed_images or settings is None or embed_budget <= 0

    def _try_embed_path(path: Path | None) -> str | None:
        nonlocal used_embed_bytes, budget_exhausted
        if budget_exhausted or path is None:
            return None
        encoded = _encode_memoir_thumbnail_data_uri(path)
        if encoded is None:
            return None
        data_uri, byte_len = encoded
        if used_embed_bytes + byte_len > embed_budget:
            budget_exhausted = True
            logger.info(
                "Memoir HTML embed budget reached (%d + %d > %d bytes); degrading remaining images to text",
                used_embed_bytes,
                byte_len,
                embed_budget,
            )
            return None
        used_embed_bytes += byte_len
        return data_uri

    day_blocks: list[str] = []
    if not days:
        day_blocks.append('<p class="empty">该时间段暂未留下记录。</p>')
    else:
        for day in days:
            meta_parts = [
                _esc(day.get("local_date")),
                _esc(day.get("weekday_cn")),
                _esc(day.get("lunar_text")),
            ]
            if day.get("festival"):
                meta_parts.append(_esc(day["festival"]))
            elif day.get("solar_term"):
                meta_parts.append(_esc(day["solar_term"]))
            if day.get("weather"):
                meta_parts.append(_esc(day["weather"]))
            header = " · ".join(p for p in meta_parts if p)

            sections: list[str] = []
            if day.get("diaries"):
                items_html = "".join(
                    f'<div class="card diary"><div class="card-title">{_esc(e["character_name"])} 的日记</div>'
                    f'<div class="card-body">{_esc_multiline(e["content"])}</div></div>'
                    for e in day["diaries"]
                )
                sections.append(f'<section><h3>角色日记</h3>{items_html}</section>')

            if day.get("bookmarks"):
                bm_html_parts: list[str] = []
                for bm in day["bookmarks"]:
                    meta = " · ".join(
                        _esc(p) for p in (bm.get("local_time"), bm.get("room_label"), bm.get("sender_name")) if p
                    )
                    note_html = (
                        f'<div class="note">批注：{_esc_multiline(bm["note"])}</div>'
                        if bm.get("note")
                        else ""
                    )
                    bm_html_parts.append(
                        f'<blockquote class="card quote"><div class="meta">{meta}</div>'
                        f'<div class="card-body">{_esc_multiline(bm["content"])}</div>{note_html}</blockquote>'
                    )
                sections.append(f'<section><h3>收藏金句</h3>{"".join(bm_html_parts)}</section>')

            if day.get("outfits"):
                outfit_items_parts: list[str] = []
                for o in day["outfits"]:
                    thumb_uri = (
                        _try_embed_path(_resolve_memoir_wardrobe_image_path(settings, o.get("image_asset_id")))
                        if (embed_images and settings is not None and o.get("image_asset_id"))
                        else None
                    )
                    thumb_html = (
                        f'<img class="outfit-thumb" src="{thumb_uri}" alt="{_esc(o["character_name"])} 穿搭">'
                        if thumb_uri
                        else ""
                    )
                    outfit_items_parts.append(
                        f'<li class="outfit-item">{thumb_html}<div><strong>{_esc(o["character_name"])}</strong> '
                        f'{("「" + _esc(o["outfit_name"]) + "」") if o.get("outfit_name") else ""}'
                        f'{_esc(o["outfit_description"])}'
                        f'{("（" + _esc(o["state_note"]) + "）") if o.get("state_note") else ""}</div></li>'
                    )
                sections.append(
                    f'<section><h3>今日穿搭</h3><ul class="clean-list">{"".join(outfit_items_parts)}</ul></section>'
                )

            if day.get("backstage"):
                bs_items = "".join(
                    f'<li><span class="meta">{_esc(b.get("local_time"))} · {_esc(b.get("room_label"))} · '
                    f'<strong>{_esc(b["sender_name"])}</strong></span>：{_esc_multiline(b["content"])}</li>'
                    for b in day["backstage"]
                )
                sections.append(f'<section><h3>幕后小剧场</h3><ul class="clean-list">{bs_items}</ul></section>')

            if day.get("tv_watchlist"):
                tv_html_parts: list[str] = []
                for tv_item in day["tv_watchlist"]:
                    world_badge = (
                        f'<span class="badge">{_esc(tv_item["world_name"])}</span> '
                        if (is_all_worlds and tv_item.get("world_name"))
                        else ""
                    )
                    src_badge = (
                        f' <span class="badge">{_esc(tv_item["source_kind"])}</span>'
                        if tv_item.get("source_kind")
                        else ""
                    )
                    comps_text = (
                        f' · 同看：{_esc("、".join(tv_item["companions"]))}'
                        if tv_item.get("companions")
                        else ""
                    )
                    quotes_html = ""
                    if tv_item.get("bookmarked_quotes"):
                        q_items = "".join(
                            f'<div class="note">★ {_esc(q.get("sender_name"))}：{_esc_multiline(q.get("content"))}'
                            f'{("（批注：" + _esc(q["note"]) + "）") if q.get("note") else ""}</div>'
                            for q in tv_item["bookmarked_quotes"]
                        )
                        quotes_html = f'<div class="tv-quotes">{q_items}</div>'
                    tv_html_parts.append(
                        f'<li class="card tv-item">{world_badge}<strong>《{_esc(tv_item["title"])}》</strong>{src_badge}'
                        f'<span class="meta">{comps_text} · 共聊 {int(tv_item.get("message_count", 0))} 句</span>'
                        f'{quotes_html}</li>'
                    )
                sections.append(
                    f'<section><h3>电视共看片单</h3><ul class="clean-list tv-list">{"".join(tv_html_parts)}</ul></section>'
                )

            if day.get("images"):
                embedded_cards: list[str] = []
                text_items: list[str] = []
                for i in day["images"]:
                    who = f'{_esc(i["character_name"])} · ' if i.get("character_name") else ""
                    prompt_esc = _esc(_compact_excerpt(i.get("prompt"), 120))
                    time_esc = _esc(i.get("local_time"))
                    thumb_uri = (
                        _try_embed_path(
                            _resolve_memoir_generated_image_path(settings, i.get("id"), i.get("file_ext"))
                        )
                        if (embed_images and settings is not None)
                        else None
                    )
                    if thumb_uri:
                        alt_text = _esc(
                            f"{i.get('character_name') or ''} {i.get('kind') or '留影'}".strip()
                        )
                        embedded_cards.append(
                            f'<li class="thumb-card"><figure>'
                            f'<img src="{thumb_uri}" alt="{alt_text}">'
                            f'<figcaption><span class="badge">{_esc(i["kind"])}</span> '
                            f'{who}{prompt_esc} <span class="meta">({time_esc})</span></figcaption>'
                            f'</figure></li>'
                        )
                    else:
                        text_items.append(
                            f'<li><span class="badge">{_esc(i["kind"])}</span> '
                            f'{who}{prompt_esc} '
                            f'<span class="meta">({time_esc})</span></li>'
                        )
                img_section_body = ""
                if embedded_cards:
                    img_section_body += f'<ul class="thumb-grid">{"".join(embedded_cards)}</ul>'
                if text_items:
                    img_section_body += f'<ul class="clean-list">{"".join(text_items)}</ul>'
                sections.append(f'<section><h3>画廊留影</h3>{img_section_body}</section>')

            day_blocks.append(f'<article class="day"><h2>{header}</h2>{"".join(sections)}</article>')

    tv_summary_suffix = f" · 共看 {len(tv_watchlist_all)} 部" if tv_watchlist_all else ""
    summary_text = (
        f"共收录 {int(memoir.get('total_days', 0))} 天时光 · "
        f"日记 {int(summary.get('diaries', 0))} 篇 · "
        f"金句 {int(summary.get('bookmarks', 0))} 条 · "
        f"穿搭 {int(summary.get('outfits', 0))} 套 · "
        f"画廊 {int(summary.get('images', 0))} 张 · "
        f"幕后 {int(summary.get('backstage', 0))} 句{tv_summary_suffix}"
    )
    scope_note_html = (
        f'<p class="summary scope-note">{_esc(scope_note_raw)}</p>'
        if scope_note_raw
        else ""
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '  <meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:;">\n'
        f"  <title>{resolved_world_name} · {range_label} 回忆录</title>\n"
        "  <style>\n"
        "    body{margin:0;padding:24px 16px;background:#faf6f0;color:#2f2925;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif;line-height:1.7;}\n"
        "    main{max-width:760px;margin:0 auto;}\n"
        "    header{text-align:center;margin-bottom:28px;padding-bottom:16px;border-bottom:1px solid #e6dccf;}\n"
        "    h1{margin:0 0 8px;font-size:1.6rem;color:#3d2f24;}\n"
        "    .summary{margin:0;color:#7a6a5c;font-size:.92rem;}\n"
        "    .scope-note{margin-top:4px;font-size:.82rem;color:#8c7c6e;}\n"
        "    .day{background:#fffdf9;border:1px solid #eadfd2;border-radius:14px;padding:18px 20px;margin-bottom:20px;box-shadow:0 4px 14px rgba(61,47,36,.05);}\n"
        "    .day h2{margin:0 0 12px;font-size:1.15rem;color:#4a392c;border-bottom:1px dashed #e6dccf;padding-bottom:8px;}\n"
        "    section{margin-top:12px;}\n"
        "    section h3{margin:0 0 8px;font-size:.95rem;color:#8c6a4a;}\n"
        "    .card{background:#faf4eb;border-radius:10px;padding:12px 14px;margin:0 0 10px;}\n"
        "    .card-title{font-weight:600;margin-bottom:4px;color:#4a392c;}\n"
        "    .quote{border-left:3px solid #c99b6d;}\n"
        "    .meta{font-size:.84rem;color:#7d6d5f;}\n"
        "    .note{margin-top:6px;font-size:.88rem;color:#6c5742;}\n"
        "    .clean-list{margin:0;padding-left:18px;}\n"
        "    .clean-list li{margin-bottom:6px;}\n"
        "    .tv-list{padding-left:0;list-style:none;}\n"
        "    .tv-quotes{margin-top:6px;padding-left:8px;border-left:2px solid #d9c3aa;}\n"
        "    .outfit-item{display:flex;gap:10px;align-items:flex-start;list-style:none;margin-left:-18px;}\n"
        "    .outfit-thumb{width:64px;height:64px;object-fit:cover;border-radius:8px;border:1px solid #e6dccf;flex-shrink:0;}\n"
        "    .thumb-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px;margin:0 0 10px;padding:0;list-style:none;}\n"
        "    .thumb-card{background:#faf4eb;border:1px solid #eadfd2;border-radius:10px;padding:8px;}\n"
        "    .thumb-card figure{margin:0;}\n"
        "    .thumb-card img{display:block;width:100%;height:auto;max-height:260px;object-fit:cover;border-radius:6px;margin-bottom:6px;}\n"
        "    .thumb-card figcaption{font-size:.82rem;color:#6c5742;line-height:1.45;}\n"
        "    .badge{display:inline-block;padding:1px 7px;border-radius:999px;background:#efe3d3;color:#6c5238;font-size:.78rem;}\n"
        "    .empty{text-align:center;color:#8c7c6e;padding:36px 0;}\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "  <main>\n"
        f"    <header><h1>{resolved_world_name} · {range_label} 回忆录</h1><p class=\"summary\">{_esc(summary_text)}</p>{scope_note_html}</header>\n"
        f"    {''.join(day_blocks)}\n"
        "  </main>\n"
        "</body>\n"
        "</html>\n"
    )


def _get_timeline_service(request: Request) -> TimelineService:
    container = get_container(request)
    if container.timeline_service is None:
        container.timeline_service = TimelineService(container.db, container.settings)
    return container.timeline_service


def _get_orchestrator(request: Request) -> TurnOrchestrator:
    container = get_container(request)
    if container.turn_orchestrator is None:
        timeline = _get_timeline_service(request)
        composer = container.prompt_composer or PromptComposer(
            container.db,
            container.settings,
            timeline,
            transit_service=getattr(container, "transit_service", None),
            map_service=getattr(container, "map_service", None),
        )
        container.prompt_composer = composer
        container.turn_orchestrator = TurnOrchestrator(
            db=container.db,
            settings=container.settings,
            llm_client=container.llm_client,
            prompt_composer=composer,
            timeline_service=timeline,
            state_service=getattr(container, "state_service", None),
            rest_gate=getattr(container, "rest_gate", None),
            schedule_service=getattr(container, "schedule_service", None),
            air_coordinator=getattr(container, "air_coordinator", None),
            ws_hub=container.ws_hub,
            tts_service=getattr(container, "tts_service", None),
            wardrobe_service=container.wardrobe_service,
            image_gen_service=container.image_gen_service,
            transit_service=getattr(container, "transit_service", None),
            decision_client=getattr(container, "decision_client", None),
        )
    return container.turn_orchestrator


def _format_sse(event: dict[str, Any]) -> str:
    event_type = str(event.get("type") or "message")
    payload = json.dumps(event, ensure_ascii=False)
    return f"event: {event_type}\ndata: {payload}\n\n"


async def _broadcast_ws(ws_hub: Any, event_type: str, payload: dict[str, Any]) -> None:
    """Safely broadcast a WebSocket event, isolating transport/hub errors."""
    if ws_hub is None:
        return
    broadcast_fn = getattr(ws_hub, "broadcast", None)
    if not callable(broadcast_fn):
        return
    try:
        res = broadcast_fn(event_type, dict(payload))
        if inspect.isawaitable(res):
            await res
    except Exception as exc:  # noqa: BLE001
        logger.warning("WS broadcast failed for event=%s: %s", event_type, exc)


def _resolve_audio_meta_fields(
    audio_asset_id: Any,
    duration_ms: Any,
    voice_id: Any,
    *,
    asset_found: bool = True,
) -> tuple[int | None, bool]:
    """Compute (audio_duration_ms, audio_used_default_voice) for a serialized message."""
    aid = audio_asset_id.strip() if isinstance(audio_asset_id, str) else ""
    if not aid or not asset_found:
        return None, False
    resolved_duration = int(duration_ms) if duration_ms is not None else None
    used_default = voice_id is None or not str(voice_id).strip()
    return resolved_duration, used_default


async def _load_voice_message_meta_map(db: Database) -> dict[str, dict[str, Any]]:
    """Safely load persisted per-message voice metadata map from system_config (1 PK lookup)."""
    get_cfg = getattr(db, "get_config", None)
    if not callable(get_cfg):
        return {}
    try:
        raw = await get_cfg(_VOICE_MESSAGE_META_KEY, {})
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed reading system_config.%s (%s); skipping voice metadata enrichment",
            _VOICE_MESSAGE_META_KEY,
            exc,
        )
        return {}
    if not isinstance(raw, dict):
        if raw is not None:
            logger.warning(
                "Expected JSON object in system_config.%s, got %s; ignoring",
                _VOICE_MESSAGE_META_KEY,
                type(raw).__name__,
            )
        return {}
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}


async def _is_tv_enabled_for_presentation(db: Database, tv_service: Any = None) -> bool:
    """Authoritatively check whether TV extension is currently enabled (fail-closed)."""
    is_enabled_fn = getattr(tv_service, "is_tv_enabled", None) if tv_service is not None else None
    if callable(is_enabled_fn):
        try:
            res = is_enabled_fn()
            return bool(await res if inspect.isawaitable(res) else res)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed reading tv_service.is_tv_enabled(): %s; falling back to DB config", exc)
    raw_cfg = await db.get_config(TV_CONFIG_KEY, None)
    if isinstance(raw_cfg, dict):
        return bool(raw_cfg.get("enabled", False))
    return False


async def _enrich_messages_audio_metadata(
    db: Database,
    messages: list[dict[str, Any]],
    *,
    tv_service: Any = None,
) -> list[dict[str, Any]]:
    """Batch-attach audio metadata, merge persisted voice/message metadata, and gate/sign dynamic tv_share URLs."""
    if not messages:
        return messages

    asset_ids = list(
        dict.fromkeys(
            aid
            for msg in messages
            if isinstance(msg.get("audio_asset_id"), str)
            and (aid := msg["audio_asset_id"].strip())
        )
    )
    audio_by_id: dict[str, tuple[int | None, str | None]] = {}
    if asset_ids:
        chunk_size = 500
        for idx in range(0, len(asset_ids), chunk_size):
            batch = asset_ids[idx : idx + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            rows = await db.fetchall(
                f"""
                SELECT id, duration_ms, voice_id
                FROM audio_assets
                WHERE id IN ({placeholders})
                """,
                tuple(batch),
            )
            for row in rows:
                dur_raw = row["duration_ms"]
                dur_val = int(dur_raw) if dur_raw is not None else None
                audio_by_id[str(row["id"])] = (dur_val, row["voice_id"])

    voice_meta_map = await _load_voice_message_meta_map(db)
    tv_enabled = await _is_tv_enabled_for_presentation(db, tv_service)
    enrich_tv_fn = (
        getattr(tv_service, "enrich_tv_share_metadata", None)
        if tv_enabled and tv_service is not None
        else None
    )
    suppressed_tv_share_count = 0

    for msg in messages:
        raw_aid = msg.get("audio_asset_id")
        aid = raw_aid.strip() if isinstance(raw_aid, str) else ""
        if aid and aid in audio_by_id:
            dur_val, voice_id = audio_by_id[aid]
            duration_ms, used_default = _resolve_audio_meta_fields(
                aid, dur_val, voice_id, asset_found=True
            )
        else:
            duration_ms, used_default = None, False
        msg["audio_duration_ms"] = duration_ms
        msg["audio_used_default_voice"] = used_default

        msg_id = msg.get("id")
        if msg_id is not None:
            voice_meta = voice_meta_map.get(str(msg_id))
            if voice_meta:
                existing_meta = msg.get("metadata")
                if isinstance(existing_meta, dict):
                    msg["metadata"] = {**voice_meta, **existing_meta}
                else:
                    msg["metadata"] = dict(voice_meta)

        meta = msg.get("metadata")
        if isinstance(meta, dict) and "tv_share" in meta:
            if not tv_enabled:
                stripped = {k: v for k, v in meta.items() if k != "tv_share"}
                msg["metadata"] = stripped or None
                suppressed_tv_share_count += 1
            elif callable(enrich_tv_fn) and isinstance(meta.get("tv_share"), dict):
                msg["metadata"] = enrich_tv_fn(meta)

    if suppressed_tv_share_count > 0:
        logger.info(
            "Suppressed tv_share presentation metadata on %d timeline message(s) because TV is disabled",
            suppressed_tv_share_count,
        )

    return messages


@router.get("/chat/timeline")
async def get_chat_timeline(
    request: Request,
    room_key: str | None = None,
    channel: str | None = None,
    character_id: str | None = None,
    before_seq: int | None = None,
    limit: int = Query(50, ge=1, le=200),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    timeline = _get_timeline_service(request)
    messages = await timeline.list_messages(
        room_key=room_key,
        channel=channel,
        character_id=character_id,
        before_seq=before_seq,
        limit=limit,
    )
    db = getattr(timeline, "db", None) or container.db
    tv_service = getattr(container, "tv_service", None) or getattr(request.app.state, "tv_service", None)
    await _enrich_messages_audio_metadata(db, messages, tv_service=tv_service)
    return {"messages": messages}


@router.get("/chat/search")
async def search_chat_messages(
    request: Request,
    q: str = Query(..., min_length=1),
    room_key: str | None = Query(default=None),
    character_id: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=100),
    world_scope: str = Query(default="active"),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Search non-recalled timeline messages across rooms/phone channels with world isolation."""
    query_text = q.strip()
    if not query_text:
        raise AppError("ERR_INVALID_QUERY", "搜索关键词不能为空", status_code=400)
    scope = _normalize_world_scope(world_scope)

    container = get_container(request)
    db = container.db
    await _ensure_bookmarks_table(db)
    user_display_name = await _load_user_display_name(db)

    pattern = f"%{_escape_like(query_text)}%"
    clauses = [
        "tm.recalled_at IS NULL",
        "tm.room_key NOT LIKE 'phone:peer:%'",
        "tm.content LIKE ? ESCAPE '\\'",
    ]
    params: list[Any] = [pattern]

    if scope == "active":
        active_world_id = await get_active_world_id(db)
        clauses.append("(tm.channel = 'phone' OR tp.world_id = ?)")
        params.append(active_world_id)
    if room_key is not None and room_key.strip():
        clauses.append("tm.room_key = ?")
        params.append(room_key.strip())
    if character_id is not None and character_id.strip():
        cid = character_id.strip()
        clauses.append(
            "((tm.sender_type = 'character' AND tm.sender_id = ?) "
            "OR EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?))"
        )
        params.extend([cid, cid])

    where_sql = " AND ".join(clauses)
    params.append(limit)
    rows = await db.fetchall(
        f"""
        SELECT tm.id, tm.seq, tm.room_key, tm.room_id, tm.channel,
               tm.sender_type, tm.sender_id, tm.content, tm.audio_asset_id, tm.metadata_json, tm.created_at,
               c.name AS char_name, r.name AS room_name, tp.name AS place_name,
               mb.id AS bookmark_id,
               aa.id AS audio_meta_id, aa.duration_ms AS audio_duration_ms, aa.voice_id AS audio_voice_id
        FROM timeline_messages tm
        LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
        LEFT JOIN rooms r ON r.id = tm.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        LEFT JOIN message_bookmarks mb ON mb.message_id = tm.id
        LEFT JOIN audio_assets aa ON aa.id = tm.audio_asset_id
        WHERE {where_sql}
        ORDER BY tm.seq DESC
        LIMIT ?
        """,
        tuple(params),
    )

    voice_meta_map = await _load_voice_message_meta_map(db) if rows else {}
    tv_service = getattr(container, "tv_service", None) or getattr(request.app.state, "tv_service", None)
    tv_enabled = await _is_tv_enabled_for_presentation(db, tv_service) if rows else False
    enrich_tv_fn = (
        getattr(tv_service, "enrich_tv_share_metadata", None)
        if tv_enabled and tv_service is not None
        else None
    )
    suppressed_tv_share_count = 0
    items: list[dict[str, Any]] = []
    for r in rows:
        audio_duration_ms, audio_used_default_voice = _resolve_audio_meta_fields(
            r["audio_asset_id"],
            r["audio_duration_ms"],
            r["audio_voice_id"],
            asset_found=r["audio_meta_id"] is not None,
        )
        item: dict[str, Any] = {
            "id": int(r["id"]),
            "seq": int(r["seq"]),
            "room_key": str(r["room_key"]),
            "room_id": r["room_id"],
            "room_name": r["room_name"],
            "place_name": r["place_name"],
            "channel": str(r["channel"]),
            "sender_type": str(r["sender_type"]),
            "sender_id": str(r["sender_id"]),
            "sender_name": _resolve_sender_name(
                str(r["sender_type"]), str(r["sender_id"]), r["char_name"], user_display_name
            ),
            "content": str(r["content"] or ""),
            "audio_asset_id": r["audio_asset_id"],
            "audio_duration_ms": audio_duration_ms,
            "audio_used_default_voice": audio_used_default_voice,
            "created_at": str(r["created_at"]),
            "bookmarked": r["bookmark_id"] is not None,
        }
        merged_meta: dict[str, Any] = {}
        raw_meta_json = r["metadata_json"]
        if isinstance(raw_meta_json, str) and raw_meta_json.strip():
            try:
                parsed_meta = json.loads(raw_meta_json)
                if isinstance(parsed_meta, dict):
                    merged_meta.update(parsed_meta)
            except (TypeError, ValueError):
                logger.warning("Ignored malformed metadata_json in search for message_id=%s", r["id"])
        voice_meta = voice_meta_map.get(str(r["id"]))
        if voice_meta:
            merged_meta = {**voice_meta, **merged_meta}
        if merged_meta:
            if "tv_share" in merged_meta:
                if not tv_enabled:
                    merged_meta = {k: v for k, v in merged_meta.items() if k != "tv_share"}
                    suppressed_tv_share_count += 1
                elif callable(enrich_tv_fn) and isinstance(merged_meta.get("tv_share"), dict):
                    merged_meta = enrich_tv_fn(merged_meta)
            if merged_meta:
                item["metadata"] = merged_meta
        items.append(item)
    if suppressed_tv_share_count > 0:
        logger.info(
            "Suppressed tv_share presentation metadata on %d search message(s) because TV is disabled",
            suppressed_tv_share_count,
        )
    return {"query": query_text, "world_scope": scope, "total": len(items), "messages": items}


def _validate_phone_room_key(raw_room_key: str) -> str:
    """Validate and normalize a phone channel room_key ('phone:group' or 'phone:dm:<char_id>')."""
    cleaned = str(raw_room_key or "").strip()
    if cleaned == "phone:group":
        return cleaned
    if cleaned.startswith("phone:dm:"):
        suffix = cleaned.removeprefix("phone:dm:")
        if suffix and suffix == suffix.strip():
            return cleaned
    raise AppError(
        "ERR_INVALID_ROOM_KEY",
        f"无效的手机频道：{raw_room_key}",
        status_code=400,
        detail={"room_key": raw_room_key},
    )


def _parse_phone_read_cursors(raw_json: str | None) -> dict[str, int]:
    """Parse system_config.phone_read_cursors JSON safely; warn and fall back to {} on corruption."""
    if raw_json is None:
        return {}
    try:
        parsed = json.loads(raw_json)
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Corrupted JSON in system_config.%s (%s); falling back to empty dict",
            _PHONE_READ_CURSORS_KEY,
            exc,
        )
        return {}
    if not isinstance(parsed, dict):
        logger.warning(
            "Expected JSON object in system_config.%s, got %s; falling back to empty dict",
            _PHONE_READ_CURSORS_KEY,
            type(parsed).__name__,
        )
        return {}

    cursors: dict[str, int] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not key.strip():
            logger.warning("Skipping invalid room_key in system_config.%s: %r", _PHONE_READ_CURSORS_KEY, key)
            continue
        if isinstance(value, bool):
            logger.warning(
                "Skipping boolean cursor in system_config.%s[%s]: %r",
                _PHONE_READ_CURSORS_KEY,
                key,
                value,
            )
            continue
        if isinstance(value, int):
            seq_val = value
        elif isinstance(value, str):
            try:
                seq_val = int(value.strip())
            except ValueError:
                logger.warning(
                    "Skipping non-integer cursor in system_config.%s[%s]: %r",
                    _PHONE_READ_CURSORS_KEY,
                    key,
                    value,
                )
                continue
        else:
            logger.warning(
                "Skipping invalid cursor type in system_config.%s[%s]: %r",
                _PHONE_READ_CURSORS_KEY,
                key,
                value,
            )
            continue
        if seq_val < 0:
            logger.warning(
                "Negative cursor value in system_config.%s[%s]=%d; clamping to 0",
                _PHONE_READ_CURSORS_KEY,
                key,
                seq_val,
            )
            seq_val = 0
        cursors[key] = seq_val
    return cursors


async def _load_phone_read_cursors(conn: Any) -> dict[str, int]:
    async with conn.execute(
        "SELECT value_json FROM system_config WHERE key = ?",
        (_PHONE_READ_CURSORS_KEY,),
    ) as cur:
        row = await cur.fetchone()
    if row is None:
        return {}
    return _parse_phone_read_cursors(row["value_json"])


async def _save_phone_read_cursors(conn: Any, cursors: dict[str, int]) -> None:
    """Persist phone_read_cursors inside an active write_transaction()."""
    now = utc_now_iso()
    payload = json.dumps(cursors, ensure_ascii=False)
    await conn.execute(
        """
        INSERT INTO system_config (key, value_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
        """,
        (_PHONE_READ_CURSORS_KEY, payload, now),
    )


async def _list_active_phone_room_keys(conn: Any) -> list[str]:
    async with conn.execute(
        "SELECT id FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC"
    ) as cur:
        rows = await cur.fetchall()
    return [*(f"phone:dm:{str(r['id'])}" for r in rows), "phone:group"]


async def _compute_phone_unread_stats(
    conn: Any,
    room_keys: list[str],
    cursors: dict[str, int],
) -> tuple[dict[str, int], dict[str, int]]:
    """Return (effective_read_seq_by_key, unread_count_by_key) for the given phone room_keys.

    Cold-start baseline: when a room_key has no persisted cursor yet, fall back to the
    latest non-recalled user message seq in that room (or 0 if the user has never spoken).
    """
    unique_keys = list(dict.fromkeys(room_keys))
    if not unique_keys:
        return {}, {}

    missing_keys = [rk for rk in unique_keys if rk not in cursors]
    last_user_seq_by_key: dict[str, int] = {}
    if missing_keys:
        ph = ",".join("?" for _ in missing_keys)
        async with conn.execute(
            f"""
            SELECT room_key, COALESCE(MAX(seq), 0) AS max_user_seq
            FROM timeline_messages
            WHERE recalled_at IS NULL
              AND sender_type = 'user'
              AND room_key IN ({ph})
            GROUP BY room_key
            """,
            tuple(missing_keys),
        ) as cur:
            for row in await cur.fetchall():
                last_user_seq_by_key[str(row["room_key"])] = int(row["max_user_seq"] or 0)

    effective_read_seq: dict[str, int] = {
        rk: (cursors[rk] if rk in cursors else last_user_seq_by_key.get(rk, 0))
        for rk in unique_keys
    }

    values_clause = ",".join("(?, ?)" for _ in unique_keys)
    bound_params: list[Any] = []
    for rk in unique_keys:
        bound_params.append(rk)
        bound_params.append(effective_read_seq[rk])

    unread_by_key: dict[str, int] = {rk: 0 for rk in unique_keys}
    async with conn.execute(
        f"""
        WITH read_bounds(room_key, read_seq) AS (
            VALUES {values_clause}
        )
        SELECT tm.room_key, COUNT(*) AS unread_count
        FROM read_bounds rb
        JOIN timeline_messages tm
          ON tm.room_key = rb.room_key
         AND tm.recalled_at IS NULL
         AND tm.sender_type = 'character'
         AND tm.seq > rb.read_seq
        GROUP BY tm.room_key
        """,
        tuple(bound_params),
    ) as cur:
        for row in await cur.fetchall():
            unread_by_key[str(row["room_key"])] = int(row["unread_count"] or 0)

    return effective_read_seq, unread_by_key


@router.get("/chat/phone-summaries")
async def get_phone_channel_summaries(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return latest non-recalled message summary and unread stats for each enabled DM and phone:group."""
    container = get_container(request)
    db = container.db
    user_display_name = await _load_user_display_name(db)

    char_rows = await db.fetchall(
        "SELECT id, name, avatar_url FROM characters WHERE enabled = 1 ORDER BY sort_order ASC, id ASC"
    )
    target_channels: list[dict[str, Any]] = [
        {
            "room_key": f"phone:dm:{str(c['id'])}",
            "kind": "dm",
            "character_id": str(c["id"]),
            "title": str(c["name"]),
            "avatar_url": c["avatar_url"],
        }
        for c in char_rows
    ]
    _, active_world_name = await _load_active_world_id_and_name(db)
    target_channels.append(
        {
            "room_key": "phone:group",
            "kind": "group",
            "character_id": None,
            "title": f"{active_world_name}群聊",
            "avatar_url": None,
        }
    )

    room_keys = [ch["room_key"] for ch in target_channels]
    placeholders = ",".join("?" for _ in room_keys)
    latest_rows = await db.fetchall(
        f"""
        SELECT tm.id, tm.seq, tm.room_key, tm.channel, tm.sender_type, tm.sender_id,
               tm.content, tm.attachments_json, tm.created_at, c.name AS char_name
        FROM timeline_messages tm
        JOIN (
            SELECT room_key, MAX(seq) AS max_seq
            FROM timeline_messages
            WHERE recalled_at IS NULL AND room_key IN ({placeholders})
            GROUP BY room_key
        ) latest ON latest.room_key = tm.room_key AND latest.max_seq = tm.seq
        LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
        WHERE tm.recalled_at IS NULL
        """,
        tuple(room_keys),
    )
    latest_by_key = {str(r["room_key"]): r for r in latest_rows}

    cursors = await _load_phone_read_cursors(db.conn)
    effective_read_seq_by_key, unread_by_key = await _compute_phone_unread_stats(
        db.conn, room_keys, cursors
    )

    summaries: list[dict[str, Any]] = []
    for ch in target_channels:
        rk = ch["room_key"]
        unread_count = unread_by_key.get(rk, 0)
        last_read_seq = effective_read_seq_by_key.get(rk, 0)
        row = latest_by_key.get(rk)
        if row is None:
            summaries.append(
                {
                    **ch,
                    "last_message_id": None,
                    "seq": 0,
                    "last_seq": 0,
                    "sender_type": None,
                    "sender_id": None,
                    "sender_name": "",
                    "excerpt": "",
                    "content": "",
                    "created_at": None,
                    "has_message": False,
                    "unread_count": unread_count,
                    "last_read_seq": last_read_seq,
                }
            )
            continue

        raw_content = str(row["content"] or "")
        excerpt = _compact_excerpt(raw_content)
        if not excerpt:
            try:
                atts = json.loads(row["attachments_json"] or "[]")
                if isinstance(atts, list) and atts:
                    excerpt = "[图片]"
            except (TypeError, ValueError):
                pass
        sender_name = _resolve_sender_name(
            str(row["sender_type"]), str(row["sender_id"]), row["char_name"], user_display_name
        )
        seq_val = int(row["seq"])
        summaries.append(
            {
                **ch,
                "last_message_id": int(row["id"]),
                "seq": seq_val,
                "last_seq": seq_val,
                "sender_type": str(row["sender_type"]),
                "sender_id": str(row["sender_id"]),
                "sender_name": sender_name,
                "excerpt": excerpt,
                "content": raw_content,
                "created_at": str(row["created_at"]),
                "has_message": True,
                "unread_count": unread_count,
                "last_read_seq": last_read_seq,
            }
        )

    total_unread = sum(int(item["unread_count"]) for item in summaries)
    return {
        "summaries": summaries,
        "by_room_key": {item["room_key"]: item for item in summaries},
        "total_unread": total_unread,
    }


@router.post("/chat/phone-read")
async def mark_phone_channel_read(
    body: PhoneReadRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Advance and persist the user's read cursor for a phone DM or phone:group channel."""
    room_key = _validate_phone_room_key(body.room_key)
    container = get_container(request)
    db = container.db

    async with db.write_transaction() as conn:
        cursors = await _load_phone_read_cursors(conn)
        async with conn.execute(
            """
            SELECT
                COALESCE(MAX(seq), 0) AS max_seq,
                COALESCE(MAX(CASE WHEN sender_type = 'user' THEN seq END), 0) AS max_user_seq
            FROM timeline_messages
            WHERE room_key = ? AND recalled_at IS NULL
            """,
            (room_key,),
        ) as cur:
            row = await cur.fetchone()
        max_seq = int(row["max_seq"] or 0) if row is not None else 0
        max_user_seq = int(row["max_user_seq"] or 0) if row is not None else 0

        stored_cursor = cursors.get(room_key)
        existing_cursor = stored_cursor if stored_cursor is not None else max_user_seq
        requested_seq = (
            body.up_to_seq if (body.up_to_seq is not None and body.up_to_seq >= 0) else max_seq
        )
        target_seq = max(existing_cursor, requested_seq)

        cursors[room_key] = target_seq
        await _save_phone_read_cursors(conn, cursors)

        active_room_keys = await _list_active_phone_room_keys(conn)
        query_room_keys = (
            active_room_keys if room_key in active_room_keys else [*active_room_keys, room_key]
        )
        _, unread_by_key = await _compute_phone_unread_stats(conn, query_room_keys, cursors)
        remaining_unread = unread_by_key.get(room_key, 0)
        total_unread = sum(unread_by_key.get(rk, 0) for rk in active_room_keys)

    return {
        "ok": True,
        "room_key": room_key,
        "last_read_seq": target_seq,
        "unread_count": remaining_unread,
        "total_unread": total_unread,
    }


@router.post("/chat/messages/{message_id}/bookmark")
async def upsert_message_bookmark(
    message_id: int,
    request: Request,
    body: BookmarkRequest | None = Body(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Idempotently bookmark a non-recalled timeline message or update its note."""
    container = get_container(request)
    db = container.db
    await _ensure_bookmarks_table(db)

    msg = await db.fetchone(
        """
        SELECT tm.id, tm.seq, tm.room_key, tm.channel, tm.sender_type, tm.sender_id,
               tm.visible_char_ids_json, tm.content, tm.recalled_at, tm.created_at,
               c.name AS char_name, r.name AS room_name, tp.name AS place_name
        FROM timeline_messages tm
        LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
        LEFT JOIN rooms r ON r.id = tm.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE tm.id = ?
        """,
        (message_id,),
    )
    if msg is None:
        raise AppError("ERR_MESSAGE_NOT_FOUND", f"消息不存在：{message_id}", status_code=404)
    if msg["recalled_at"] is not None:
        raise AppError("ERR_MESSAGE_RECALLED", "已撤回的消息无法收藏", status_code=409)
    if str(msg["room_key"] or "").startswith("phone:peer:"):
        logger.info("Rejected bookmark on peer phone message_id=%s room_key=%s", message_id, msg["room_key"])
        raise AppError(
            "ERR_BOOKMARK_FORBIDDEN",
            "同伴私聊消息不支持收藏",
            status_code=400,
            detail={"message_id": message_id},
        )

    try:
        parsed_vis = json.loads(msg["visible_char_ids_json"] or "[]")
    except (TypeError, ValueError):
        parsed_vis = []
    visible_char_ids: list[str] = [
        str(cid).strip() for cid in (parsed_vis if isinstance(parsed_vis, list) else []) if str(cid or "").strip()
    ]
    if str(msg["sender_type"] or "") == "character" and str(msg["sender_id"] or "").strip():
        sid = str(msg["sender_id"]).strip()
        if sid not in visible_char_ids:
            visible_char_ids.append(sid)

    note_provided = body is not None and "note" in body.model_fields_set and body.note is not None
    note_val = body.note if (note_provided and body is not None and body.note is not None) else ""
    now_iso = utc_now_iso()

    async with db.write_transaction() as conn:
        async with conn.execute(
            "SELECT id FROM message_bookmarks WHERE message_id = ?",
            (message_id,),
        ) as cur:
            already_bookmarked = (await cur.fetchone()) is not None

        if note_provided:
            await conn.execute(
                """
                INSERT INTO message_bookmarks (message_id, note, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(message_id) DO UPDATE SET note = excluded.note
                """,
                (message_id, note_val, now_iso),
            )
        else:
            await conn.execute(
                """
                INSERT INTO message_bookmarks (message_id, note, created_at)
                VALUES (?, '', ?)
                ON CONFLICT(message_id) DO NOTHING
                """,
                (message_id, now_iso),
            )

        if not already_bookmarked and visible_char_ids:
            await _boost_memories_for_bookmarked_message(
                conn,
                message_id=message_id,
                visible_char_ids=visible_char_ids,
                now_iso=now_iso,
            )

    bm_row = await db.fetchone(
        "SELECT id, message_id, note, created_at FROM message_bookmarks WHERE message_id = ?",
        (message_id,),
    )
    assert bm_row is not None
    user_display_name = await _load_user_display_name(db)
    sender_name = _resolve_sender_name(
        str(msg["sender_type"]), str(msg["sender_id"]), msg["char_name"], user_display_name
    )
    return {
        "id": int(bm_row["id"]),
        "message_id": int(bm_row["message_id"]),
        "seq": int(msg["seq"]),
        "room_key": str(msg["room_key"]),
        "room_name": msg["room_name"],
        "place_name": msg["place_name"],
        "channel": str(msg["channel"]),
        "sender_type": str(msg["sender_type"]),
        "sender_id": str(msg["sender_id"]),
        "sender_name": sender_name,
        "character_name": msg["char_name"],
        "content": str(msg["content"] or ""),
        "note": str(bm_row["note"] or ""),
        "message_created_at": str(msg["created_at"]),
        "created_at": str(bm_row["created_at"]),
        "bookmarked": True,
    }


@router.delete("/chat/messages/{message_id}/bookmark")
async def delete_message_bookmark(
    message_id: int,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Idempotently remove a message bookmark."""
    container = get_container(request)
    db = container.db
    await _ensure_bookmarks_table(db)

    deleted = False
    async with db.write_transaction() as conn:
        cur = await conn.execute(
            "DELETE FROM message_bookmarks WHERE message_id = ?",
            (message_id,),
        )
        deleted = bool(cur.rowcount and cur.rowcount > 0)
    return {"ok": True, "deleted": deleted, "message_id": message_id, "bookmarked": False}


@router.get("/chat/bookmarks")
async def list_message_bookmarks(
    request: Request,
    limit: int = Query(default=30, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    character_id: str | None = Query(default=None),
    q: str | None = Query(default=None),
    world_scope: str = Query(default="active"),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return paginated bookmarked quotes with room, character/sender name, content, note, and world isolation."""
    scope = _normalize_world_scope(world_scope)
    container = get_container(request)
    db = container.db
    await _ensure_bookmarks_table(db)
    user_display_name = await _load_user_display_name(db)

    clauses = ["tm.recalled_at IS NULL", "tm.room_key NOT LIKE 'phone:peer:%'"]
    params: list[Any] = []
    if scope == "active":
        active_world_id = await get_active_world_id(db)
        clauses.append("(tm.channel = 'phone' OR tp.world_id = ?)")
        params.append(active_world_id)
    if character_id is not None and character_id.strip():
        cid = character_id.strip()
        clauses.append(
            "((tm.sender_type = 'character' AND tm.sender_id = ?) "
            "OR EXISTS (SELECT 1 FROM json_each(tm.visible_char_ids_json) WHERE value = ?))"
        )
        params.extend([cid, cid])
    if q is not None and q.strip():
        pat = f"%{_escape_like(q.strip())}%"
        clauses.append("(tm.content LIKE ? ESCAPE '\\' OR mb.note LIKE ? ESCAPE '\\')")
        params.extend([pat, pat])

    where_sql = " AND ".join(clauses)
    count_row = await db.fetchone(
        f"""
        SELECT COUNT(*) AS cnt
        FROM message_bookmarks mb
        JOIN timeline_messages tm ON tm.id = mb.message_id
        LEFT JOIN rooms r ON r.id = tm.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE {where_sql}
        """,
        tuple(params),
    )
    total = int(count_row["cnt"]) if count_row is not None else 0

    rows = await db.fetchall(
        f"""
        SELECT mb.id, mb.message_id, mb.note, mb.created_at,
               tm.seq, tm.room_key, tm.channel, tm.sender_type, tm.sender_id,
               tm.content, tm.created_at AS message_created_at,
               c.name AS char_name, r.name AS room_name, tp.name AS place_name
        FROM message_bookmarks mb
        JOIN timeline_messages tm ON tm.id = mb.message_id
        LEFT JOIN characters c ON tm.sender_type = 'character' AND c.id = tm.sender_id
        LEFT JOIN rooms r ON r.id = tm.room_id
        LEFT JOIN town_places tp ON tp.id = r.place_id
        WHERE {where_sql}
        ORDER BY mb.created_at DESC, mb.id DESC
        LIMIT ? OFFSET ?
        """,
        (*params, limit, offset),
    )

    items = [
        {
            "id": int(r["id"]),
            "message_id": int(r["message_id"]),
            "seq": int(r["seq"]),
            "room_key": str(r["room_key"]),
            "room_name": r["room_name"],
            "place_name": r["place_name"],
            "channel": str(r["channel"]),
            "sender_type": str(r["sender_type"]),
            "sender_id": str(r["sender_id"]),
            "sender_name": _resolve_sender_name(
                str(r["sender_type"]), str(r["sender_id"]), r["char_name"], user_display_name
            ),
            "character_name": r["char_name"],
            "content": str(r["content"] or ""),
            "note": str(r["note"] or ""),
            "message_created_at": str(r["message_created_at"]),
            "created_at": str(r["created_at"]),
        }
        for r in rows
    ]
    return {
        "bookmarks": items,
        "world_scope": scope,
        "total": total,
        "limit": limit,
        "offset": offset,
        "has_more": (offset + len(items)) < total,
    }


@router.get("/chat/memoir/export")
async def export_chat_memoir(
    request: Request,
    month: str | None = Query(default=None),
    days: int | None = Query(default=None, ge=1, le=90),
    fmt: str = Query(default="md", alias="format"),
    limit_days: int | None = Query(default=None, ge=1, le=90),
    world_scope: str = Query(default="active"),
    embed_images: bool = Query(default=True),
    _: AuthSessionInfo = Depends(require_auth),
) -> Response:
    """Export monthly or rolling cross-month polaroid memoir as Markdown or offline XSS-safe HTML."""
    clean_fmt = (fmt or "md").strip().lower()
    if clean_fmt not in ("md", "html"):
        raise AppError(
            "ERR_INVALID_FORMAT",
            f"不支持的导出格式：{fmt}（仅支持 md 或 html）",
            status_code=400,
            detail={"allowed": ["md", "html"]},
        )
    container = get_container(request)
    memoir = await _build_memoir_data(
        container.db,
        container.settings.system_timezone,
        month=month,
        days=days,
        limit_days=limit_days,
        world_scope=world_scope,
    )
    memoir_scope = str(memoir.get("world_scope") or "active")
    if memoir_scope == "all":
        export_world_name = "全部世界"
        file_slug = "all-worlds"
    else:
        active_wid = str(memoir.get("world_id") or BUILTIN_TIDE_TOWN_WORLD_ID)
        export_world_name = str(memoir.get("world_name") or "潮汐小镇")
        file_slug = (
            "tide-town"
            if active_wid == BUILTIN_TIDE_TOWN_WORLD_ID
            else re.sub(r"[^a-zA-Z0-9-]+", "-", active_wid).strip("-") or "world"
        )
    resolved_month = str(memoir["month"])
    range_slug = f"last{int(days)}d" if days is not None else resolved_month
    if clean_fmt == "md":
        body_text = _render_memoir_markdown(memoir, world_name=export_world_name)
        media_type = "text/markdown; charset=utf-8"
        filename = f"{file_slug}-memoir-{range_slug}.md"
    else:
        async with _MEMOIR_HTML_EXPORT_SEMAPHORE:
            body_text = await asyncio.to_thread(
                _render_memoir_html,
                memoir,
                world_name=export_world_name,
                embed_images=embed_images,
                settings=container.settings,
            )
        media_type = "text/html; charset=utf-8"
        filename = f"{file_slug}-memoir-{range_slug}.html"

    return Response(
        content=body_text.encode("utf-8"),
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "private, no-store",
        },
    )


@router.get("/chat/memoir")
async def get_chat_memoir(
    request: Request,
    month: str | None = Query(default=None),
    days: int | None = Query(default=None, ge=1, le=90),
    limit_days: int | None = Query(default=None, ge=1, le=90),
    world_scope: str = Query(default="active"),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return monthly or rolling-days polaroid timeline aggregating diaries, bookmarks, outfits, images, backstage, and TV watchlist."""
    container = get_container(request)
    return await _build_memoir_data(
        container.db,
        container.settings.system_timezone,
        month=month,
        days=days,
        limit_days=limit_days,
        world_scope=world_scope,
    )


@router.get("/chat/active")
async def get_active_chat_generation(
    request: Request,
    room_key: str = Query(..., min_length=1),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return live in-flight background generation drafts for `room_key`."""
    cleaned = room_key.strip()
    if not cleaned:
        raise AppError(
            "ERR_INVALID_ROOM_KEY",
            "room_key 不能为空",
            status_code=400,
        )
    orchestrator = _get_orchestrator(request)
    return orchestrator.get_active_generation(cleaned)


@router.post("/chat/stop")
async def stop_chat_generation(
    body: ChatStopRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Explicitly cancel active background generation(s) for `room_key`."""
    cleaned = body.room_key.strip()
    if not cleaned:
        raise AppError(
            "ERR_INVALID_ROOM_KEY",
            "room_key 不能为空",
            status_code=400,
        )
    orchestrator = _get_orchestrator(request)
    return await orchestrator.stop_room_generation(cleaned)


@router.post("/chat/assist")
async def assist_chat_draft(
    body: ChatAssistRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Statelessly compose or expand a protagonist chat draft without affecting main-chat KV-Cache."""
    container = get_container(request)
    if container.llm_client is None:
        raise AppError(
            "ERR_LLM_CLIENT_UNAVAILABLE",
            "LLM 客户端未初始化",
            status_code=503,
        )
    return await generate_chat_assist_reply(
        container.db,
        container.llm_client,
        room_key=body.room_key,
        draft=body.draft,
        reply_to_message_id=body.reply_to_message_id,
        preset_override=body.preset_override,
    )


@router.post("/chat/wake-in-person")
async def wake_in_person_room(
    body: WakeInPersonRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Manually wake sleeping character(s) in an in-person room and optionally replay a deferred message."""
    clean_room_id = body.room_id.strip()
    if not clean_room_id:
        raise AppError(
            "ERR_INVALID_ROOM_ID",
            "room_id 不能为空",
            status_code=400,
        )
    resolved_room_key = (body.room_key or "").strip() or f"room:{clean_room_id}"
    orchestrator = _get_orchestrator(request)
    return await orchestrator.wake_in_person_room(
        room_id=clean_room_id,
        room_key=resolved_room_key,
        character_ids=body.character_ids,
        message_id=body.message_id,
    )


@router.post("/chat/uploads")
async def upload_chat_image(
    request: Request,
    file: UploadFile = File(...),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    # Read up to max_bytes + 1 so oversized files fail cleanly without unbounded memory usage.
    max_read = container.settings.upload_max_bytes + 1
    content_bytes = await file.read(max_read)
    meta = validate_and_save_upload(
        container.settings,
        file.filename or "upload",
        content_bytes,
    )
    return {
        **meta,
        "url": f"/api/chat/uploads/{meta['id']}",
    }


@router.get("/chat/uploads/{upload_id}")
async def get_chat_upload(
    upload_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> Response:
    container = get_container(request)
    file_path, mime = resolve_upload_file(container.settings, upload_id)
    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise AppError(
            "ERR_IMAGE_READ_FAILED",
            f"读取图片文件失败：{upload_id}",
            status_code=500,
        ) from exc

    etag = f'"{hashlib.sha256(raw).hexdigest()}"'
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
    }
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and if_none_match.strip() == etag:
        return Response(status_code=304, headers=headers)

    return Response(content=raw, media_type=mime, headers=headers)


def _extract_arrived_char_ids(arrived: list[dict[str, Any]] | None) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for evt in arrived or ():
        if not isinstance(evt, dict):
            continue
        cid = str(evt.get("character_id") or "").strip()
        if cid and cid not in seen:
            seen.add(cid)
            ids.append(cid)
    return ids


def _merge_visible_char_ids(existing: list[str], extra: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for cid in (*existing, *extra):
        if cid and cid not in seen:
            seen.add(cid)
            merged.append(cid)
    return merged


@router.post("/chat/send")
async def send_chat_message(
    body: ChatSendRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> StreamingResponse:
    container = get_container(request)
    orchestrator = _get_orchestrator(request)

    if body.channel not in ("in_person", "phone"):
        raise AppError(
            "ERR_INVALID_CHANNEL",
            f"不支持的对话通道：{body.channel}",
            status_code=400,
        )
    if str(body.room_key or "").strip().startswith("phone:peer:"):
        logger.warning("Rejected /chat/send targeting peer phone room_key=%s", body.room_key)
        raise AppError(
            "ERR_INVALID_ROOM_KEY",
            "不支持直接向同伴私聊频道发送消息",
            status_code=400,
            detail={"room_key": body.room_key},
        )

    visible_char_ids = _merge_visible_char_ids([], list(body.visible_char_ids))
    clean_room_id = body.room_id.strip() if isinstance(body.room_id, str) else ""
    if not clean_room_id and body.channel == "in_person" and body.room_key.startswith("room:"):
        clean_room_id = body.room_key[len("room:") :].strip()

    transit_service = getattr(container, "transit_service", None)
    # Only in-person room chat triggers early arrival ("pushing the door open") and
    # retention of characters departing due to an earlier user_interaction revision;
    # phone messages intentionally let walking characters keep walking while replying.
    if (
        body.channel == "in_person"
        and clean_room_id
        and (body.content != "" or bool(body.attachment_ids))
    ):
        if transit_service is not None:
            arrive_fn = getattr(transit_service, "arrive_immediately_for_room", None)
            if callable(arrive_fn):
                arrived = await arrive_fn(clean_room_id)
                arrived_ids = _extract_arrived_char_ids(arrived)
                if arrived_ids:
                    logger.info(
                        "Early-arrived %d walking character(s) into room_id=%s before in_person chat send: %s",
                        len(arrived_ids),
                        clean_room_id,
                        arrived_ids,
                    )
                    visible_char_ids = _merge_visible_char_ids(visible_char_ids, arrived_ids)
        retain_fn = getattr(orchestrator, "retain_departing_room_characters", None)
        if callable(retain_fn):
            retained_ids = await retain_fn(clean_room_id)
            if retained_ids:
                visible_char_ids = _merge_visible_char_ids(visible_char_ids, retained_ids)

    # Never blindly trust client-supplied visible_char_ids for in_person rooms: verify against
    # authoritative characters & character_states before opening SSE (sleep isolation & wake-up
    # handling then run inside orchestrator.start_send_turn).
    if body.channel == "in_person" and (body.content != "" or bool(body.attachment_ids)):
        resolve_fn = getattr(orchestrator, "resolve_in_person_room_char_ids", None)
        if callable(resolve_fn):
            visible_char_ids = await resolve_fn(
                room_id=clean_room_id or body.room_id,
                room_key=body.room_key,
                requested_char_ids=visible_char_ids,
            )

    if not visible_char_ids:
        raise AppError(
            "ERR_NO_TARGET_CHARACTER",
            "至少需要指定一位对话角色",
            status_code=400,
        )
    if body.content == "" and not body.attachment_ids:
        raise AppError(
            "ERR_EMPTY_MESSAGE",
            "消息内容与图片不能同时为空",
            status_code=400,
        )

    # Validate same-room phone guard BEFORE opening the SSE stream so 409 JSON is returned cleanly!
    await orchestrator.assert_phone_allowed(body.channel, visible_char_ids)

    attachments = (
        load_attachments_by_ids(container.settings, body.attachment_ids)
        if body.attachment_ids
        else []
    )

    # Launch generation in a decoupled background Task BEFORE returning StreamingResponse.
    # Disconnecting the HTTP SSE stream only unsubscribes this queue and NEVER cancels generation.
    try:
        run, queue = await orchestrator.start_send_turn(
            channel=body.channel,
            room_key=body.room_key,
            room_id=body.room_id,
            visible_char_ids=visible_char_ids,
            content=body.content,
            attachments=attachments,
            extra_dynamic=body.extra_dynamic,
            reply_to_message_id=body.reply_to_message_id,
        )
    except ValueError as exc:
        raise AppError(
            "ERR_INVALID_REPLY_TARGET",
            str(exc) or "引用的消息无效",
            status_code=400,
            detail={"reply_to_message_id": body.reply_to_message_id},
        ) from exc

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for evt in orchestrator.iter_run_events(run, queue):
                yield _format_sse(evt)
        except (asyncio.CancelledError, GeneratorExit):
            logger.info(
                "SSE client disconnected for room_key=%s run_id=%s; background generation continues",
                run.room_key,
                run.run_id,
            )
            raise

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _assert_message_not_archived_disabled(
    db: Database,
    target_msg: dict[str, Any],
    *,
    action_label: str,
) -> None:
    """Reject mutations (recall / generate-image) targeting a disabled character's DM or authored message."""
    room_key = str(target_msg.get("room_key") or "").strip()
    sender_type = str(target_msg.get("sender_type") or "").strip()
    sender_id = str(target_msg.get("sender_id") or "").strip()

    check_cids: list[str] = []
    if room_key.startswith("phone:dm:"):
        dm_cid = room_key[len("phone:dm:") :].strip()
        if dm_cid:
            check_cids.append(dm_cid)
    if sender_type == "character" and sender_id and sender_id not in check_cids:
        check_cids.append(sender_id)

    if not check_cids:
        return

    placeholders = ",".join("?" for _ in check_cids)
    rows = await db.fetchall(
        f"SELECT id, name, enabled FROM characters WHERE id IN ({placeholders})",
        check_cids,
    )
    row_by_id = {str(r["id"]): r for r in rows}
    for cid in check_cids:
        row = row_by_id.get(cid)
        if row is not None and not bool(row["enabled"]):
            char_name = str(row["name"] or cid)
            logger.info(
                "Blocked %s on archived disabled character message: message_id=%s room_key=%s character_id=%s",
                action_label,
                target_msg.get("id"),
                room_key,
                cid,
            )
            raise AppError(
                "ERR_CHARACTER_DISABLED",
                f"「{char_name}」当前已停用封存，请先在角色页重新启用后再{action_label}",
                status_code=409,
                detail={"character_id": cid},
            )


@router.post("/chat/messages/{message_id}/recall")
async def recall_chat_message(
    message_id: int,
    request: Request,
    body: RecallRequest | None = None,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    timeline = _get_timeline_service(request)
    target = await timeline.get_message(message_id)
    if target is not None:
        await _assert_message_not_archived_disabled(container.db, target, action_label="撤回消息")
    recall_pair = body.recall_pair if body is not None else True
    result = await timeline.recall_message(message_id, recall_pair=recall_pair)
    if result.get("recalled_ids") and container.ws_hub is not None:
        await _broadcast_ws(
            container.ws_hub,
            "message.recalled",
            {
                "room_key": result.get("room_key") or "",
                "recalled_ids": list(result["recalled_ids"]),
                "recalled_at": result.get("recalled_at"),
            },
        )
    return result


@router.post("/chat/messages/{message_id}/regenerate")
async def regenerate_chat_message(
    message_id: int,
    request: Request,
    body: RegenerateRequest | None = None,
    _: AuthSessionInfo = Depends(require_auth),
) -> StreamingResponse:
    orchestrator = _get_orchestrator(request)
    timeline = _get_timeline_service(request)

    # Pre-validate message existence and phone guard before starting SSE stream.
    target = await timeline.get_message(message_id)
    if target is None:
        raise AppError(
            "ERR_MESSAGE_NOT_FOUND",
            f"消息不存在：{message_id}",
            status_code=404,
            detail={"message_id": message_id},
        )
    if str(target.get("room_key") or "").startswith("phone:peer:"):
        logger.warning(
            "Rejected /chat/messages/%s/regenerate on peer phone room_key=%s",
            message_id,
            target.get("room_key"),
        )
        raise AppError(
            "ERR_INVALID_ROOM_KEY",
            "同伴私聊消息不支持重新生成",
            status_code=400,
            detail={"message_id": message_id},
        )
    await orchestrator.assert_phone_allowed(target["channel"], target["visible_char_ids"])

    extra_dynamic = body.extra_dynamic if body is not None else None

    run, queue = await orchestrator.start_regenerate(
        message_id,
        extra_dynamic=extra_dynamic,
    )

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for evt in orchestrator.iter_run_events(run, queue):
                yield _format_sse(evt)
        except (asyncio.CancelledError, GeneratorExit):
            logger.info(
                "SSE client disconnected during regenerate for room_key=%s run_id=%s; background generation continues",
                run.room_key,
                run.run_id,
            )
            raise

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _resolve_same_room_companion_ids(
    db: Database,
    message_id: int,
) -> list[str] | None:
    """Resolve other enabled characters currently in the same real room as `message_id`."""
    msg_row = await db.fetchone(
        """
        SELECT channel, room_key, room_id, sender_type, sender_id, recalled_at
        FROM timeline_messages
        WHERE id = ?
        """,
        (int(message_id),),
    )
    if msg_row is None or msg_row["recalled_at"] is not None:
        return None
    if str(msg_row["sender_type"] or "").strip() != "character":
        return None

    room_key = str(msg_row["room_key"] or "").strip()
    channel = str(msg_row["channel"] or "").strip().lower()
    if room_key.lower().startswith("phone:") or channel == "phone":
        return None

    primary_char_id = str(msg_row["sender_id"] or "").strip()
    if not primary_char_id:
        return None

    room_id = str(msg_row["room_id"] or "").strip()
    if not room_id and room_key.lower().startswith("room:"):
        room_id = room_key[5:].strip()
    if not room_id:
        state_row = await db.fetchone(
            "SELECT room_id FROM character_states WHERE character_id = ?",
            (primary_char_id,),
        )
        if state_row is not None and state_row["room_id"]:
            room_id = str(state_row["room_id"]).strip()
    if not room_id:
        return None

    rows = await db.fetchall(
        """
        SELECT c.id
        FROM characters c
        JOIN character_states cs ON cs.character_id = c.id
        WHERE c.enabled = 1
          AND cs.room_id = ?
          AND c.id != ?
        ORDER BY c.sort_order ASC, c.id ASC
        """,
        (room_id, primary_char_id),
    )
    return [str(r["id"]) for r in rows if r["id"]]


@router.post("/chat/messages/{message_id}/generate-image")
async def generate_chat_message_image(
    message_id: int,
    request: Request,
    body: ChatMessageGenerateImageRequest | None = None,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    container = get_container(request)
    if container.image_gen_service is None:
        raise AppError(
            "ERR_IMAGE_GEN_DISABLED",
            "请先在「设置 → 生图引擎」开启生图引擎开关",
            status_code=400,
        )
    timeline = _get_timeline_service(request)
    target = await timeline.get_message(message_id)
    if target is not None:
        await _assert_message_not_archived_disabled(container.db, target, action_label="生成图片")
    mode = body.mode if body is not None else "auto"
    companion_char_ids = (
        await _resolve_same_room_companion_ids(container.db, message_id)
        if mode != "selfie"
        else None
    )
    result = await generate_image_for_message(
        db=container.db,
        llm_client=container.llm_client,
        image_gen_service=container.image_gen_service,
        timeline_service=timeline,
        ws_hub=container.ws_hub,
        message_id=message_id,
        mode=mode,
        companion_char_ids=companion_char_ids,
    )
    return {
        "ok": True,
        "message_id": int(result.get("message_id", message_id)),
        "mode": str(result.get("mode", mode)),
        "attachment": result.get("attachment"),
        "final_prompt": result.get("final_prompt", ""),
        "elapsed_ms": result.get("elapsed_ms", 0),
    }
