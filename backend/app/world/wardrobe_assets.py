"""Wardrobe constants, image asset storage/GC, ETag utilities, and 0ms prompt/chat gating."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
from pathlib import Path
from typing import Any

from app.chat.timeline_service import detect_image_magic, resolve_upload_file
from app.config import AppError, Settings
from app.db.crypto import atomic_write_bytes
from app.db.database import Database

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public Domain Constants
# ---------------------------------------------------------------------------

WARDROBE_CATEGORIES: tuple[str, ...] = (
    "outdoor",
    "homewear",
    "sleepwear",
    "formal",
    "special",
    "accessory",
)
WARDROBE_SEASONS: tuple[str, ...] = ("spring", "summer", "autumn", "winter")
WARDROBE_ITEM_SOURCES: tuple[str, ...] = ("preset", "user", "gift", "ai")
OUTFIT_LOG_SOURCES: tuple[str, ...] = (
    "daily_gen",
    "manual",
    "chat_change",
    "chat_gift",
    "fallback",
)

WARDROBE_ASSET_MAX_BYTES: int = 10 * 1024 * 1024
OUTFIT_DESC_MAX_CHARS: int = 80
WARDROBE_ITEM_DESC_MAX_CHARS: int = 300
WEATHER_MAX_CHARS: int = 24

_WARDROBE_ASSET_ID_RE = re.compile(r"^wa_[A-Za-z0-9_-]{8,48}$")
_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}
_WS_RE = re.compile(r"\s+")

# 0ms keyword regex: whether <current_state> needs an on-demand compact wardrobe catalog
_WARDROBE_CONTEXT_RE = re.compile(
    r"(?:"
    r"衣橱|衣柜|衣物|服饰|穿搭|搭配|装扮|行头|着装|造型|配饰|首饰"
    r"|换衣|换装|换身|换套|换一套|换件|换条|换上|换掉|换回|换下|改穿|试穿"
    r"|穿什么|穿啥|穿哪|穿这|穿那|今天穿|现在穿|身上穿|穿着什么|有几件|有什么衣服|都有什么穿"
    r"|挑衣|选衣|选一套|挑一套|脱掉|脱下|脱了|脱去"
    r"|新衣|新裙|买衣服|买件|买条|买套|给你买|送你.{0,6}(?:衣|裙|裤|袜|鞋|帽|服|装|饰|衫|套)"
    r"|睡衣|家居服|常服|礼服|正装|西装|制服|校服|水手服|女仆|洛丽塔|汉服|旗袍|泳衣|cos服"
    r"|外套|大衣|风衣|卫衣|毛衣|针织衫|开衫|衬衫|衬衣|t恤|T恤|上衣|裙子|连衣裙|半身裙|百褶裙|短裙|长裙"
    r"|牛仔裤|长裤|短裤|丝袜|黑丝|白丝|过膝袜|袜子|围巾|帽子|发卡|发饰|项链|耳环|鞋子|高跟鞋|靴子"
    r"|\b(?:wardrobe|outfit|closet|dress\s+up|change\s+clothes|try\s+on|pajamas?|cosplay)\b"
    r")",
    re.IGNORECASE,
)

# 0ms keyword regex: broad coverage for post-turn outfit change / gifting detection
_OUTFIT_PROCESSING_RE = re.compile(
    r"(?:"
    r"换衣|换装|换身|换套|换一套|换件|换条|换上|换掉|换回|换下|改穿|穿上|穿好|穿起|穿着|试穿|试一下这件"
    r"|脱掉|脱下|脱去|脱了|解开|披上|套上|系上|戴上|摘下|整理衣领|整理裙摆|拉上拉链"
    r"|新衣服|新衣|新裙子|新裙|买衣服|买了件|买了条|买了套|买了一件|买了一套|买了一条"
    r"|给你买|替你买|帮你买|赠衣|送的衣服|送你.{0,6}(?:衣|裙|裤|袜|鞋|帽|服|装|饰|衫|套)"
    r"|这件衣服|这条裙子|这套衣服|这身衣服|这双鞋"
    r"|衣橱|衣柜|衣物|服饰|穿搭|衣服|服装|装扮|着装|造型"
    r"|睡衣|家居服|浴袍|围裙|常服|便服|礼服|正装|西装|制服|校服|水手服|jk|女仆|洛丽塔|lolita"
    r"|汉服|旗袍|和服|泳衣|泳装|比基尼|cosplay|cos服"
    r"|裙子|连衣裙|半身裙|百褶裙|长裙|短裙|吊带裙|衬衫|衬衣|卫衣|毛衣|针织衫|开衫|马甲|背心|吊带|t恤|上衣"
    r"|外套|大衣|风衣|夹克|棉服|棉袄|羽绒服|冲锋衣|披风|斗篷"
    r"|牛仔裤|长裤|短裤|热裤|休闲裤|运动裤|阔腿裤|打底裤"
    r"|丝袜|黑丝|白丝|肉丝|网袜|过膝袜|长筒袜|短袜|袜子|内衣"
    r"|配饰|首饰|发卡|发夹|发带|发箍|发圈|头饰|丝带|蝴蝶结|围巾|披肩|手套|领带|领结"
    r"|帽子|贝雷帽|鸭舌帽|眼镜|墨镜|项链|项圈|choker|耳环|耳钉|手链|手镯|戒指|包包|背包"
    r"|鞋子|高跟鞋|皮鞋|运动鞋|帆布鞋|乐福鞋|靴子|拖鞋"
    r"|\b(?:wardrobe|outfit|clothes|clothing|pajamas?|hoodie|sweater|jacket|coat|skirt|dress"
    r"|stockings?|tights|maid|cosplay|accessor(?:y|ies)|change\s+into|put\s+on|take\s+off|try\s+on)\b"
    r")",
    re.IGNORECASE,
)

# 0ms keyword regex: whether to look back at recent (~3min) chat uploads for outfit photos
_PHOTO_LOOKBACK_RE = re.compile(
    r"(?:"
    r"新衣服|新衣|新裙子|新裙|新买的"
    r"|给你买|替你买|帮你买|买了件|买了条|买了套|买了一件|买了一条|买了一套"
    r"|送你|送给你的|送你的|给你的礼物|送你的礼物"
    r"|试穿这|试试这|换上这|穿上这|穿这(?:件|条|套|身)"
    r"|这(?:件|条|套|身)(?:衣服?|裙子?|裤子?|外套|大衣|风衣|卫衣|毛衣|衬衫|上衣|睡衣|礼服|女仆装|制服|汉服|旗袍|泳衣|丝袜|穿搭|装扮|好看|合适|适合|怎么样|咋样|送你|给你|换上|穿上|试试)"
    r"|这双鞋|这顶帽"
    r"|上面那张|刚刚那张|刚才那张|上一张|前面那张|刚发的图|刚才发的图|刚刚发的图|图里这|图里那|照片里|图片里"
    r"|\b(?:new\s+(?:clothes|outfit|dress|skirt)|bought\s+(?:this|you)|gift\s+for\s+you"
    r"|try\s+(?:this|it)\s+on|that\s+(?:photo|pic|image|outfit|dress))\b"
    r")",
    re.IGNORECASE,
)

__all__ = [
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
]


# ---------------------------------------------------------------------------
# ETag & Asset URL Helpers
# ---------------------------------------------------------------------------


def _compute_asset_etag(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:24]


def normalize_etag(etag: str | None) -> str:
    """Strip weak validator prefix (W/) and surrounding quotes from an ETag value."""
    if not etag:
        return ""
    val = str(etag).strip()
    if val.startswith(("W/", "w/")):
        val = val[2:].strip()
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        val = val[1:-1]
    return val.strip().strip('"').strip()


def format_http_etag(etag: str | None) -> str:
    """Format a bare or quoted ETag into a double-quoted HTTP ETag header value."""
    clean = normalize_etag(etag)
    return f'"{clean}"' if clean else ""


def etag_matches(if_none_match: str | None, etag: str) -> bool:
    """Check whether an HTTP If-None-Match header matches the target ETag (RFC 7232)."""
    if not if_none_match:
        return False
    target = normalize_etag(etag)
    if not target:
        return False
    for raw_token in str(if_none_match).split(","):
        token = raw_token.strip()
        if not token:
            continue
        if token == "*":
            return True
        if normalize_etag(token) == target:
            return True
    return False


def build_wardrobe_asset_url(asset_id: str | None, etag: str | None = None) -> str | None:
    """Build versioned wardrobe asset API URL (/api/wardrobe/assets/{id}?v={etag})."""
    if not asset_id:
        return None
    clean_id = str(asset_id).strip()
    if not clean_id:
        return None
    url = f"/api/wardrobe/assets/{clean_id}"
    clean_etag = normalize_etag(etag)
    if clean_etag:
        url = f"{url}?v={clean_etag}"
    return url


# ---------------------------------------------------------------------------
# Wardrobe Image Asset Storage, Resolution & GC
# ---------------------------------------------------------------------------


def save_wardrobe_asset(
    settings: Settings,
    raw_bytes: bytes,
    filename: str = "upload.png",
) -> dict[str, Any]:
    """Validate image magic bytes & <=10MB limit, then atomically save to wardrobe_assets_dir."""
    data = raw_bytes if isinstance(raw_bytes, bytes) else bytes(raw_bytes)
    if not data:
        logger.warning("Rejected empty wardrobe asset upload: filename=%r", filename)
        raise AppError(
            "ERR_INVALID_IMAGE",
            "图片文件为空",
            status_code=400,
            detail={"filename": filename},
        )

    if len(data) > WARDROBE_ASSET_MAX_BYTES:
        logger.warning(
            "Rejected oversized wardrobe asset: filename=%r bytes=%d max=%d",
            filename,
            len(data),
            WARDROBE_ASSET_MAX_BYTES,
        )
        raise AppError(
            "ERR_INVALID_IMAGE",
            f"图片体积超过上限（最大 {WARDROBE_ASSET_MAX_BYTES // (1024 * 1024)} MB）",
            status_code=400,
            detail={
                "filename": filename,
                "bytes": len(data),
                "max_bytes": WARDROBE_ASSET_MAX_BYTES,
            },
        )

    detected = detect_image_magic(data)
    if detected is None:
        logger.warning(
            "Rejected invalid wardrobe image magic bytes: filename=%r bytes=%d head=%s",
            filename,
            len(data),
            data[:12].hex(),
        )
        raise AppError(
            "ERR_INVALID_IMAGE",
            "不支持的图片格式或文件已损坏（仅支持 PNG/JPEG/WEBP/GIF）",
            status_code=400,
            detail={"filename": filename},
        )

    mime, ext = detected
    asset_id = f"wa_{secrets.token_hex(8)}"
    etag = _compute_asset_etag(data)
    settings.wardrobe_assets_dir.mkdir(parents=True, exist_ok=True)
    file_path = settings.wardrobe_assets_dir / f"{asset_id}.{ext}"
    atomic_write_bytes(file_path, data, mode=0o600)

    return {
        "asset_id": asset_id,
        "etag": etag,
        "mime": mime,
        "bytes": len(data),
        "ext": ext,
        "url": build_wardrobe_asset_url(asset_id, etag),
    }


def resolve_wardrobe_asset(
    settings: Settings,
    asset_id: str,
) -> tuple[Path, str, str] | None:
    """Safely resolve a wardrobe asset_id to (path, mime, etag); blocks path traversal."""
    if not asset_id or not isinstance(asset_id, str):
        return None
    if not _WARDROBE_ASSET_ID_RE.fullmatch(asset_id):
        logger.warning("Rejected invalid wardrobe asset_id during resolve: %r", asset_id)
        return None

    root = settings.wardrobe_assets_dir.resolve()
    if not root.exists():
        return None

    for ext, mime in _EXT_TO_MIME.items():
        candidate = (root / f"{asset_id}.{ext}").resolve()
        if candidate.parent == root and candidate.is_file():
            try:
                etag = _compute_asset_etag(candidate.read_bytes())
            except OSError as exc:
                logger.warning("Failed reading wardrobe asset %s for ETag: %s", asset_id, exc)
                return None
            return candidate, mime, etag
    return None


def copy_chat_upload_to_wardrobe(
    settings: Settings,
    upload_id: str,
) -> dict[str, Any] | None:
    """Safely copy an existing chat upload into independent wardrobe asset storage."""
    clean_upload_id = str(upload_id or "").strip()
    if not clean_upload_id:
        logger.warning("Skipped copying empty chat upload_id to wardrobe")
        return None
    try:
        upload_path, _mime = resolve_upload_file(settings, clean_upload_id)
        raw_bytes = upload_path.read_bytes()
        return save_wardrobe_asset(settings, raw_bytes, filename=upload_path.name)
    except (AppError, OSError) as exc:
        logger.warning(
            "Failed copying chat upload %s to wardrobe assets: %s",
            clean_upload_id,
            exc,
        )
        return None


def clone_wardrobe_asset(
    settings: Settings,
    asset_id: str,
) -> dict[str, Any] | None:
    """Clone an existing wardrobe asset into a new independent asset copy on disk."""
    resolved = resolve_wardrobe_asset(settings, asset_id)
    if resolved is None:
        logger.warning("Cannot clone missing wardrobe asset: %r", asset_id)
        return None
    src_path, _mime, _etag = resolved
    try:
        raw_bytes = src_path.read_bytes()
        return save_wardrobe_asset(settings, raw_bytes, filename=src_path.name)
    except (AppError, OSError) as exc:
        logger.warning("Failed cloning wardrobe asset %s: %s", asset_id, exc)
        return None


async def gc_wardrobe_asset_if_unreferenced(
    db: Database,
    settings: Settings,
    asset_id: str | None,
) -> bool:
    """Delete disk file for asset_id only when unreferenced by items, pending gifts, and states."""
    if not asset_id:
        return False
    clean_id = str(asset_id).strip()
    if not clean_id or not _WARDROBE_ASSET_ID_RE.fullmatch(clean_id):
        logger.warning("Skipped GC for invalid wardrobe asset_id: %r", asset_id)
        return False

    item_ref = await db.fetchone(
        "SELECT 1 FROM wardrobe_items WHERE image_asset_id = ? LIMIT 1",
        (clean_id,),
    )
    if item_ref is not None:
        return False

    pending_ref = await db.fetchone(
        "SELECT 1 FROM wardrobe_pending_gifts WHERE status = 'pending' AND image_asset_id = ? LIMIT 1",
        (clean_id,),
    )
    if pending_ref is not None:
        return False

    state_rows = await db.fetchall(
        "SELECT current_outfit_json FROM character_states WHERE current_outfit_json LIKE ?",
        (f"%{clean_id}%",),
    )
    for row in state_rows:
        raw_json = row[0]
        if not raw_json:
            continue
        try:
            parsed = json.loads(raw_json)
        except (TypeError, ValueError):
            logger.warning(
                "Aborted GC for wardrobe asset %s due to malformed current_outfit_json",
                clean_id,
            )
            return False
        if isinstance(parsed, dict) and str(parsed.get("image_asset_id") or "").strip() == clean_id:
            return False

    root = settings.wardrobe_assets_dir.resolve()
    if not root.exists():
        return False

    deleted = False
    for ext in _EXT_TO_MIME:
        candidate = (root / f"{clean_id}.{ext}").resolve()
        if candidate.parent != root or not candidate.is_file():
            continue
        try:
            candidate.unlink(missing_ok=True)
            deleted = True
            logger.info("GC deleted unreferenced wardrobe asset: %s (%s)", clean_id, candidate.name)
        except OSError as exc:
            logger.warning("Failed deleting wardrobe asset %s (%s): %s", clean_id, candidate, exc)
    return deleted


# ---------------------------------------------------------------------------
# Prompt Formatting & 0ms Gating Pure Functions
# ---------------------------------------------------------------------------


def _collapse_ws(value: Any) -> str:
    if not value:
        return ""
    return _WS_RE.sub(" ", str(value)).strip()


def format_outfit_one_line(
    outfit: dict[str, Any] | None,
    max_chars: int = OUTFIT_DESC_MAX_CHARS,
) -> str:
    """Format a CurrentOutfit / OutfitLog dict into a single concise line within max_chars."""
    if not isinstance(outfit, dict) or max_chars <= 0:
        return ""

    name = _collapse_ws(outfit.get("name") or outfit.get("outfit_name"))
    desc = _collapse_ws(outfit.get("description") or outfit.get("outfit_description"))
    accessories = _collapse_ws(outfit.get("accessories_text"))
    state_note = _collapse_ws(outfit.get("state_note"))

    if name and desc:
        base = desc if name in desc else f"{name}：{desc}"
    else:
        base = desc or name

    parts: list[str] = [base] if base else []
    if accessories and accessories not in base:
        parts.append(f"配饰：{accessories}")
    if state_note and state_note not in base:
        parts.append(state_note)

    text = "；".join(parts)
    if not text:
        return ""

    item_source = str(outfit.get("item_source") or "").strip().lower()
    outfit_source = str(outfit.get("source") or "").strip().lower()
    is_gift = item_source == "gift" or (not item_source and outfit_source == "chat_gift")
    wear_count: int | None = None
    raw_wc = outfit.get("wear_count")
    if raw_wc is not None and not isinstance(raw_wc, bool):
        try:
            wear_count = int(raw_wc)
        except (TypeError, ValueError):
            wear_count = None

    gift_note = ""
    if is_gift and "（你送的" not in text:
        gift_note = "（你送的 · 首次上身）" if wear_count == 1 else "（你送的）"

    if gift_note:
        if len(text) + len(gift_note) <= max_chars:
            return f"{text}{gift_note}"
        if max_chars > len(gift_note) + 2:
            body_budget = max_chars - len(gift_note)
            body = text[: body_budget - 1].rstrip("，、；：,. ") + "…"
            return f"{body}{gift_note}"

    if len(text) <= max_chars:
        return text
    if max_chars == 1:
        return text[:1]
    return text[: max_chars - 1].rstrip("，、；：,. ") + "…"


def needs_wardrobe_prompt_context(user_text: str) -> bool:
    """0ms keyword check: inject compact wardrobe catalog only when chat touches clothing."""
    if not user_text:
        return False
    return _WARDROBE_CONTEXT_RE.search(user_text) is not None


def needs_outfit_processing(
    user_text: str,
    reply_texts: list[str],
    has_images: bool,
) -> tuple[bool, str]:
    """0ms post-turn gate: decide whether to run LLM outfit/gift extraction."""
    if user_text:
        match = _OUTFIT_PROCESSING_RE.search(user_text)
        if match is not None:
            return True, f"user_keyword:{match.group(0)}"

    for reply in reply_texts or ():
        if not reply:
            continue
        match = _OUTFIT_PROCESSING_RE.search(reply)
        if match is not None:
            return True, f"reply_keyword:{match.group(0)}"

    if has_images:
        return True, "has_images"

    return False, "no_match"


def needs_photo_lookback(user_text: str) -> bool:
    """0ms keyword check: detect intent referring back to a recent (~3 min) chat photo."""
    if not user_text:
        return False
    return _PHOTO_LOOKBACK_RE.search(user_text) is not None
