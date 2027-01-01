"""AI wardrobe engine: starter wardrobe generation, vision outfit recognition, and Plan B chat outfit/gift processing.

Design guarantees:
- Lazy imports from ``app.world.schedule_service`` inside functions to avoid circular imports.
- Vision memory downscaling (max edge 1024px) via Pillow when installed; transparent fallback to
  original bytes when Pillow is unavailable. Disk copies always keep original unscaled bytes.
- Vision routing prioritizes ``schedule_revisor`` and automatically falls back to ``chat_main``
  with structured warning logs when unconfigured, rejected (4xx/unsupported image), or unparseable.
  Never fabricates results when both routes fail.
- Plan B multi-character gift attribution: in multi-character rooms, unaddressed gifts NEVER
  auto-write to any character's wardrobe; instead they create a persistent pending gift and
  broadcast ``wardrobe.gift_pending`` for explicit user confirmation.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import logging
import math
import re
from datetime import datetime, timezone
from typing import Any, Callable

from app.chat.timeline_service import detect_image_magic, resolve_upload_file
from app.config import AppError, Settings
from app.db.database import Database
from app.db.migrations import BUILTIN_TIDE_TOWN_META, BUILTIN_TIDE_TOWN_WORLD_ID
from app.world.map_service import get_active_world_id
from app.world.wardrobe_assets import has_explicit_outfit_state_cue
from app.world.wardrobe_store import (
    EMPTY_OUTFIT_FINGERPRINT,
    UNAVAILABLE_OUTFIT_FINGERPRINT,
    WARDROBE_ASSET_MAX_BYTES,
    WARDROBE_CATEGORIES,
    WARDROBE_SEASONS,
    build_compact_wardrobe_catalog,
    build_wardrobe_asset_url,
    compute_outfit_fingerprint,
    copy_chat_upload_to_wardrobe,
    create_pending_gift,
    create_wardrobe_item,
    format_outfit_one_line,
    get_current_outfit,
    get_wardrobe_item,
    list_wardrobe_items,
    needs_outfit_processing,
    needs_photo_lookback,
    resolve_wardrobe_asset,
    wear_outfit,
    wear_outfit_if_unchanged,
)

logger = logging.getLogger(__name__)

VISION_MAX_EDGE_PX = 1024
CHAT_LOOKBACK_WINDOW_SECONDS = 180
CHAT_LOOKBACK_MAX_MESSAGES = 3
CHAT_MAX_IMAGES = 2
STARTER_MIN_ITEMS = 4
STARTER_MAX_ITEMS = 6

_VALID_CATEGORY_SET = frozenset(WARDROBE_CATEGORIES)

_CATEGORY_ALIASES: dict[str, str] = {
    "outdoor": "outdoor",
    "外出": "outdoor",
    "日常": "outdoor",
    "外出装": "outdoor",
    "通勤": "outdoor",
    "休闲": "outdoor",
    "casual": "outdoor",
    "daily": "outdoor",
    "homewear": "homewear",
    "home": "homewear",
    "居家": "homewear",
    "居家服": "homewear",
    "家居": "homewear",
    "家居服": "homewear",
    "loungewear": "homewear",
    "sleepwear": "sleepwear",
    "pajamas": "sleepwear",
    "sleep": "sleepwear",
    "睡衣": "sleepwear",
    "睡裙": "sleepwear",
    "formal": "formal",
    "礼服": "formal",
    "正装": "formal",
    "晚礼服": "formal",
    "dress": "formal",
    "special": "special",
    "特别": "special",
    "特别装": "special",
    "主题": "special",
    "制服": "special",
    "cosplay": "special",
    "女仆装": "special",
    "泳装": "special",
    "泳衣": "special",
    "节日": "special",
    "accessory": "accessory",
    "accessories": "accessory",
    "配饰": "accessory",
    "饰品": "accessory",
    "首饰": "accessory",
    "鞋袜": "accessory",
    "帽饰": "accessory",
}

_SEASON_ALIASES: dict[str, tuple[str, ...]] = {
    "spring": ("spring",),
    "春": ("spring",),
    "春季": ("spring",),
    "春天": ("spring",),
    "summer": ("summer",),
    "夏": ("summer",),
    "夏季": ("summer",),
    "夏天": ("summer",),
    "autumn": ("autumn",),
    "fall": ("autumn",),
    "秋": ("autumn",),
    "秋季": ("autumn",),
    "秋天": ("autumn",),
    "winter": ("winter",),
    "冬": ("winter",),
    "冬季": ("winter",),
    "冬天": ("winter",),
    "all": ("spring", "summer", "autumn", "winter"),
    "四季": ("spring", "summer", "autumn", "winter"),
    "全年": ("spring", "summer", "autumn", "winter"),
    "全季": ("spring", "summer", "autumn", "winter"),
    "春秋": ("spring", "autumn"),
    "春夏": ("spring", "summer"),
    "秋冬": ("autumn", "winter"),
}

_GROUP_GIFT_KEYWORDS: tuple[str, ...] = (
    "你们俩",
    "你们两",
    "你们两个",
    "你们都",
    "都给你们",
    "每人一套",
    "每人一件",
    "各一套",
    "各一件",
    "人手一套",
    "人手一件",
    "姐妹装",
    "闺蜜装",
    "情侣装",
    "给你们买",
    "送你们",
    "给你们带",
    "给你们挑",
    "给你们准备",
    "你们一人",
    "双份",
)

_CHOICE_QUESTION_KEYWORDS: tuple[str, ...] = (
    "谁想穿",
    "给谁穿",
    "谁要穿",
    "谁先穿",
    "给谁好",
    "谁适合",
    "适合谁",
    "给哪位",
    "谁来穿",
    "谁收",
    "谁拿",
    "谁喜欢",
    "送给谁",
    "给你们谁",
    "你们谁",
)

_VISION_UNSUPPORTED_RE = re.compile(
    r"(?:"
    r"无法(?:查看|识别|读取|看到|解析|处理|浏览)(?:图片|图像|照片|这张图)|"
    r"(?:看不见|看不到|不支持)(?:图片|图像|视觉|多模态)|"
    r"纯文本模型|没有视觉(?:能力|功能)|"
    r"(?:cannot|can't|unable\s+to)\s+(?:see|view|read|inspect|analyze|process)\s+(?:the\s+)?images?|"
    r"don't\s+have\s+(?:the\s+ability\s+to\s+view|vision|image)\s|"
    r"as\s+a\s+text-?(?:only|based)\s+(?:ai|model)"
    r")",
    re.IGNORECASE,
)

_MODERATION_ERR_HINT_RE = re.compile(
    r"(?:content[_\s-]?filter|moderation|safety|prohibited|敏感|风控|审核|违规)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Generic Helpers & Normalization
# ---------------------------------------------------------------------------


async def _load_active_world_name(db: Any) -> str:
    default_name = str(BUILTIN_TIDE_TOWN_META.get("name") or "潮汐小镇")
    if db is None:
        return default_name
    try:
        active_wid = await get_active_world_id(db)
        row = await db.fetchone("SELECT name FROM worlds WHERE id = ?", (active_wid,))
        if row is None and active_wid != BUILTIN_TIDE_TOWN_WORLD_ID:
            row = await db.fetchone("SELECT name FROM worlds WHERE id = ?", (BUILTIN_TIDE_TOWN_WORLD_ID,))
        if row is not None and row["name"] and str(row["name"]).strip():
            return str(row["name"]).strip()
    except Exception:  # noqa: BLE001
        return default_name
    return default_name


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _parse_json_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "y", "是"):
            return True
        if low in ("false", "0", "no", "n", "否", ""):
            return False
    return default


def _clean_text(value: Any, max_chars: int) -> str:
    if value is None:
        return ""
    cleaned = re.sub(r"\s+", " ", str(value).strip())
    if max_chars > 0 and len(cleaned) > max_chars:
        return cleaned[:max_chars].rstrip()
    return cleaned


def _normalize_category(value: Any, default: str = "outdoor") -> str:
    raw = str(value or "").strip()
    if not raw:
        return default
    low = raw.lower()
    if low in _VALID_CATEGORY_SET:
        return low
    if low in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[low]
    if raw in _CATEGORY_ALIASES:
        return _CATEGORY_ALIASES[raw]
    for alias, mapped in _CATEGORY_ALIASES.items():
        if len(alias) >= 2 and alias in raw:
            return mapped
    return default


def _normalize_seasons(value: Any) -> list[str]:
    tokens: list[str] = []
    if isinstance(value, list):
        tokens = [str(x).strip() for x in value if str(x).strip()]
    elif isinstance(value, str) and value.strip():
        tokens = [s.strip() for s in re.split(r"[,，、/\s]+", value.strip()) if s.strip()]

    found: set[str] = set()
    for tok in tokens:
        mapped = _SEASON_ALIASES.get(tok.lower()) or _SEASON_ALIASES.get(tok)
        if mapped:
            found.update(mapped)
        else:
            if "春" in tok:
                found.add("spring")
            if "夏" in tok:
                found.add("summer")
            if "秋" in tok:
                found.add("autumn")
            if "冬" in tok:
                found.add("winter")

    return [s for s in WARDROBE_SEASONS if s in found]


def _normalize_weather_tags(value: Any, max_tags: int = 8) -> list[str]:
    tokens: list[str] = []
    if isinstance(value, list):
        tokens = [str(x).strip() for x in value if str(x).strip()]
    elif isinstance(value, str) and value.strip():
        tokens = [s.strip() for s in re.split(r"[,，、;/\n]+", value.strip()) if s.strip()]

    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        cleaned = _clean_text(tok, 16)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
            if len(out) >= max_tags:
                break
    return out


def _normalize_visual_tags(value: Any, max_chars: int = 300) -> str:
    if isinstance(value, list):
        parts = [_clean_text(v, 48) for v in value]
        joined = ", ".join(p for p in parts if p)
        return _clean_text(joined, max_chars)
    return _clean_text(value, max_chars)


def _extract_json_value(raw_text: str) -> Any:
    """Tolerantly extract a JSON object or array from LLM output (strips markdown fences/prose)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response")

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    obj_pos = text.find("{")
    arr_pos = text.find("[")
    starts: list[tuple[int, str, str]] = []
    if obj_pos != -1:
        starts.append((obj_pos, "{", "}"))
    if arr_pos != -1:
        starts.append((arr_pos, "[", "]"))
    starts.sort(key=lambda item: item[0])

    for start, open_ch, close_ch in starts:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : idx + 1]
                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            break

    raise ValueError("Failed to parse valid JSON from LLM response")


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    val = _extract_json_value(raw_text)
    if isinstance(val, dict):
        return val
    raise ValueError("Expected JSON object from LLM response")


def _is_vision_unavailable_reply(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped:
        return True
    if "{" in stripped and "}" in stripped and ('"is_clothing"' in stripped or '"changes"' in stripped):
        return False
    return bool(_VISION_UNSUPPORTED_RE.search(stripped))


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _unpack_wear_result(result: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not isinstance(result, dict):
        return None, None
    if "current_outfit" in result:
        cur = result.get("current_outfit")
        log = result.get("log")
        return (cur if isinstance(cur, dict) else None), (log if isinstance(log, dict) else None)
    return result, None


async def _broadcast_ws(ws_hub: Any, event_type: str, payload: dict[str, Any]) -> None:
    """Safely broadcast a WebSocket event, compatible with both WSHub and 1-arg test stubs."""
    if ws_hub is None:
        return
    broadcast_fn = getattr(ws_hub, "broadcast", None)
    if not callable(broadcast_fn):
        return

    safe_payload = dict(payload)
    try:
        use_single_dict = False
        try:
            sig = inspect.signature(broadcast_fn)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if not has_varargs and len(positional) == 1:
                use_single_dict = True
        except (TypeError, ValueError):
            use_single_dict = False

        if use_single_dict:
            frame = {"type": event_type, "payload": safe_payload, **safe_payload}
            res = broadcast_fn(frame)
        else:
            res = broadcast_fn(event_type, safe_payload)

        if inspect.isawaitable(res):
            await res
    except Exception as exc:  # noqa: BLE001
        logger.warning("ws_hub.broadcast(%s) failed: err_type=%s", event_type, type(exc).__name__)


# ---------------------------------------------------------------------------
# Image Memory Resize Helper (Pillow Optional, Disk Copy Always Untouched)
# ---------------------------------------------------------------------------


def prepare_vision_data_uri(
    raw_bytes: bytes,
    mime: str | None = None,
    *,
    max_edge: int = VISION_MAX_EDGE_PX,
) -> tuple[str, dict[str, Any]]:
    """Resize image in memory if Pillow is installed and longest edge > max_edge; return (data_uri, meta).

    Never modifies disk copies and never raises ImportError when Pillow is not installed.
    """
    detected = detect_image_magic(raw_bytes)
    resolved_mime = (mime or "").strip().lower()
    if not resolved_mime and detected is not None:
        resolved_mime = detected[0]
    if not resolved_mime:
        resolved_mime = "image/png"

    orig_size = len(raw_bytes)
    send_bytes = raw_bytes
    send_mime = resolved_mime
    resized = False
    orig_dims: tuple[int, int] | None = None
    sent_dims: tuple[int, int] | None = None

    try:
        from PIL import Image, ImageOps  # type: ignore[import-not-found]
    except ImportError:
        logger.debug(
            "Pillow not installed; encoding original image bytes (%d bytes, %s) for vision call",
            orig_size,
            resolved_mime,
        )
    else:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                img = ImageOps.exif_transpose(opened)
                width, height = img.size
                orig_dims = (width, height)
                sent_dims = (width, height)

                if max(width, height) > max_edge:
                    resampling = getattr(Image, "Resampling", Image)
                    lanczos = getattr(resampling, "LANCZOS", getattr(Image, "BICUBIC", 3))
                    img = img.copy()
                    img.thumbnail((max_edge, max_edge), lanczos)
                    sent_dims = img.size

                    has_alpha = (
                        img.mode in ("RGBA", "LA")
                        or (img.mode == "P" and "transparency" in img.info)
                    )
                    buf = io.BytesIO()
                    if has_alpha:
                        out_img = img.convert("RGBA") if img.mode != "RGBA" else img
                        out_img.save(buf, format="PNG", optimize=True)
                        send_mime = "image/png"
                    else:
                        out_img = img.convert("RGB") if img.mode != "RGB" else img
                        out_img.save(buf, format="JPEG", quality=85, optimize=True)
                        send_mime = "image/jpeg"

                    send_bytes = buf.getvalue()
                    resized = True
                    logger.debug(
                        "Resized image in memory for vision: %dx%d -> %dx%d (%d -> %d bytes, %s)",
                        orig_dims[0],
                        orig_dims[1],
                        sent_dims[0],
                        sent_dims[1],
                        orig_size,
                        len(send_bytes),
                        send_mime,
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "In-memory Pillow resize failed (err_type=%s); falling back to original image bytes (%d bytes)",
                type(exc).__name__,
                orig_size,
            )
            send_bytes = raw_bytes
            send_mime = resolved_mime
            resized = False

    b64 = base64.b64encode(send_bytes).decode("ascii")
    data_uri = f"data:{send_mime};base64,{b64}"
    meta = {
        "resized": resized,
        "orig_bytes": orig_size,
        "sent_bytes": len(send_bytes),
        "mime": send_mime,
        "orig_dims": orig_dims,
        "sent_dims": sent_dims,
    }
    return data_uri, meta


# ---------------------------------------------------------------------------
# Vision Route Resolution & Auto-Fallback (schedule_revisor -> chat_main)
# ---------------------------------------------------------------------------


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True if ``fn`` accepts keyword argument ``name`` or ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


async def _peek_route_identity(llm_client: Any, purpose: str) -> tuple[str, str] | None:
    resolve_fn = getattr(llm_client, "resolve_route", None)
    if not callable(resolve_fn):
        return None
    try:
        provider, model_id, _params = await resolve_fn(purpose)
        prov_id = str(provider.get("id") or "") if isinstance(provider, dict) else ""
        return (prov_id, str(model_id or ""))
    except Exception:
        return None


async def _complete_with_vision_fallback(
    llm_client: Any,
    *,
    system_prompt: str,
    messages: list[dict[str, Any]],
    manifest: dict[str, Any],
    character_id: str | None = None,
    params: dict[str, Any] | None = None,
    validator: Callable[[str], Any] | None = None,
) -> tuple[Any, Any, str]:
    """Call multimodal vision LLM: prefer ``schedule_revisor``, auto-fallback to ``chat_main``.

    Returns ``(llm_result, validated_payload_or_content, purpose_used)``.
    Raises ``AppError`` with a clear Chinese message if both routes fail.
    """
    from app.world.schedule_service import _is_moderation_refusal

    if llm_client is None:
        raise AppError(
            "ERR_VISION_UNAVAILABLE",
            "模型客户端尚未初始化，无法执行视觉识图，请检查后端模型配置。",
            status_code=503,
        )

    errors: list[dict[str, Any]] = []
    all_unconfigured = True
    first_identity: tuple[str, str] | None = None
    first_rate_limited = False

    for idx, purpose in enumerate(("schedule_revisor", "chat_main")):
        route_identity = await _peek_route_identity(llm_client, purpose)
        if idx == 1 and first_rate_limited and first_identity and route_identity == first_identity:
            logger.warning(
                "Skipping chat_main vision fallback because it shares the exact rate-limited route %s",
                route_identity,
            )
            errors.append(
                {
                    "purpose": purpose,
                    "code": "ERR_UPSTREAM_RATE_LIMITED",
                    "reason": "与已触发 429 限流的辅助路由指向同一供应商与模型，严格遵守 0 重试策略",
                }
            )
            break

        call_manifest = dict(manifest)
        call_manifest["purpose"] = purpose
        call_manifest["vision_fallback_attempt"] = idx + 1

        complete_kwargs: dict[str, Any] = {
            "purpose": purpose,
            "system_prompt": system_prompt,
            "messages": messages,
            "manifest": call_manifest,
            "character_id": character_id,
            "params": params,
        }
        if _accepts_kwarg(llm_client.complete, "allow_fallback"):
            # Hop 1 (schedule_revisor): disable utility text fallback to avoid hitting a non-vision model;
            # Hop 2 (chat_main): allow configured main-chat fallback model.
            complete_kwargs["allow_fallback"] = idx > 0

        try:
            llm_res = await llm_client.complete(**complete_kwargs)
        except AppError as exc:
            if exc.code != "ERR_MODEL_ROUTE_UNCONFIGURED":
                all_unconfigured = False
            if idx == 0:
                first_identity = route_identity
                first_rate_limited = exc.code == "ERR_UPSTREAM_RATE_LIMITED"
            errors.append({"purpose": purpose, "code": exc.code, "status_code": exc.status_code})
            if idx == 0:
                logger.warning(
                    "Vision call via purpose=%s failed (code=%s status=%s); falling back to chat_main",
                    purpose,
                    exc.code,
                    exc.status_code,
                )
            else:
                logger.warning(
                    "Vision fallback via purpose=%s also failed (code=%s status=%s)",
                    purpose,
                    exc.code,
                    exc.status_code,
                )
            continue
        except Exception as exc:  # noqa: BLE001
            all_unconfigured = False
            if idx == 0:
                first_identity = route_identity
            errors.append({"purpose": purpose, "code": type(exc).__name__})
            if idx == 0:
                logger.warning(
                    "Vision call via purpose=%s failed (err=%s); falling back to chat_main",
                    purpose,
                    type(exc).__name__,
                )
            else:
                logger.warning(
                    "Vision fallback via purpose=%s failed (err=%s)",
                    purpose,
                    type(exc).__name__,
                )
            continue

        all_unconfigured = False
        raw_content = str(getattr(llm_res, "content", "") or "")

        if _is_vision_unavailable_reply(raw_content):
            errors.append(
                {
                    "purpose": purpose,
                    "code": "ERR_VISION_UNSUPPORTED_BY_MODEL",
                    "reason": "vision_unavailable",
                }
            )
            logger.warning(
                "Vision call via purpose=%s indicated vision unavailable; %s",
                purpose,
                "falling back to chat_main" if idx == 0 else "no further fallback",
            )
            continue

        if _is_moderation_refusal(raw_content):
            errors.append(
                {
                    "purpose": purpose,
                    "code": "ERR_VISION_MODERATION_REFUSED",
                    "reason": "moderation_refused",
                }
            )
            logger.warning(
                "Vision call via purpose=%s hit moderation refusal; %s",
                purpose,
                "falling back to chat_main" if idx == 0 else "no further fallback",
            )
            continue

        if validator is not None:
            try:
                parsed = validator(raw_content)
                return llm_res, parsed, purpose
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    {
                        "purpose": purpose,
                        "code": "ERR_VISION_PARSE_FAILED",
                        "reason": type(exc).__name__,
                    }
                )
                logger.warning(
                    "Vision response from purpose=%s failed validation (err=%s); %s",
                    purpose,
                    type(exc).__name__,
                    "falling back to chat_main" if idx == 0 else "no further fallback",
                )
                continue

        return llm_res, raw_content, purpose

    if all_unconfigured:
        raise AppError(
            "ERR_MODEL_ROUTE_UNCONFIGURED",
            "尚未配置支持识图的模型路由，请先在「模型与路线」中配置日程修订或主对话模型。",
            status_code=400,
            detail={"errors": errors},
        )

    raise AppError(
        "ERR_VISION_FAILED",
        "日程修订模型与主对话模型均未能完成识图解析，请确认所选模型支持图片输入且服务正常后重试。",
        status_code=502,
        detail={"errors": errors},
    )


# ---------------------------------------------------------------------------
# 1. Starter Wardrobe Generation (Preview Only, No DB Insert)
# ---------------------------------------------------------------------------


def _normalize_starter_candidates(
    raw_content: str,
    *,
    existing_names: set[str],
) -> list[dict[str, Any]]:
    parsed = _extract_json_value(raw_content)
    raw_items: Any
    if isinstance(parsed, dict):
        raw_items = parsed.get("items") or parsed.get("outfits") or parsed.get("wardrobe")
    elif isinstance(parsed, list):
        raw_items = parsed
    else:
        raw_items = None

    if not isinstance(raw_items, list):
        raise ValueError("LLM starter wardrobe response missing 'items' list")

    seen_names = {n.strip().lower() for n in existing_names if n.strip()}
    candidates: list[dict[str, Any]] = []

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        name = _clean_text(entry.get("name"), 32)
        description = _clean_text(entry.get("description"), 300)
        if not name or not description:
            continue
        norm_key = name.lower()
        if norm_key in seen_names:
            logger.debug("Skipping duplicate starter wardrobe candidate name=%r", name)
            continue
        seen_names.add(norm_key)

        candidates.append(
            {
                "name": name,
                "category": _normalize_category(entry.get("category"), default="outdoor"),
                "description": description,
                "visual_tags": _normalize_visual_tags(entry.get("visual_tags"), max_chars=300),
                "seasons": _normalize_seasons(entry.get("seasons")),
                "weather_tags": _normalize_weather_tags(entry.get("weather_tags")),
                "source": "ai",
                "is_favorite": False,
            }
        )
        if len(candidates) >= STARTER_MAX_ITEMS:
            break

    if not candidates:
        raise ValueError("LLM starter wardrobe returned zero valid items")
    return candidates


async def generate_starter_wardrobe(
    db: Database,
    llm_client: Any,
    character_id: str,
) -> list[dict[str, Any]]:
    """Generate 4~6 persona-aligned starter outfit candidates (preview only; never persists to DB)."""
    from app.world.schedule_service import (
        _extract_persona_profile,
        _is_moderation_refusal,
        _preview_llm_text,
        _sanitize_persona_for_sfw_retry,
    )

    char_row = await db.fetchone("SELECT * FROM characters WHERE id = ?", (character_id,))
    if char_row is None:
        raise AppError(
            "ERR_CHARACTER_NOT_FOUND",
            f"角色 '{character_id}' 不存在",
            status_code=404,
            detail={"character_id": character_id},
        )

    if llm_client is None:
        raise AppError(
            "ERR_LLM_UNAVAILABLE",
            "模型客户端未初始化，无法生成初始衣橱",
            status_code=503,
        )

    char_name = str(char_row["name"] or character_id)
    short_bio = str(char_row["short_bio"] or "").strip()
    persona_profile = _extract_persona_profile(str(char_row["persona_text"] or ""), max_chars=3600)
    default_routine = _parse_json_dict(char_row["default_routine_json"])

    existing_rows = await db.fetchall(
        "SELECT name FROM wardrobe_items WHERE character_id = ? AND archived = 0 ORDER BY created_at DESC LIMIT 60",
        (character_id,),
    )
    existing_names = [str(r["name"]).strip() for r in existing_rows if r["name"] and str(r["name"]).strip()]
    existing_name_set = set(existing_names)

    world_name = await _load_active_world_name(db)
    system_prompt = (
        f"你是{world_name}的角色衣橱造型师。请根据角色人设与生活习惯，为其设计 4~6 套（推荐 5 套）"
        "贴合性格、区分鲜明的初始衣橱套装预览。\n"
        "严格要求：\n"
        "1. 严格只输出一个合法 JSON 对象：`{\"items\": [...]}`，不要附加任何解释或多余文字。\n"
        "2. 分类尽量多样，合理覆盖 outdoor（外出日常）、homewear（居家常服）、sleepwear（睡衣）、"
        "special（特别场合/标志装扮，或 formal 礼服），必要时可包含 1 件 accessory（常戴配饰）。\n"
        "3. **体貌/固定设定与可换衣物严格分离**：角色的发色、发型、瞳色、猫耳发箍或天生耳尾、"
        "创可贴、纹身、房间家具摆件、宠物或随身工具都不是衣服，严禁把这些写进服装名称或当成衣物本体；"
        "`description` 和 `visual_tags` 只描写这套可穿脱更换的服饰本身（版型、材质、配色、层次、鞋袜与本套自带配饰）。\n"
        "4. 避开角色已有衣橱中已存在的套装名，避免雷同。\n"
        "5. 每条必须包含字段：\n"
        "   - name: 2~18 字简洁中文服装名\n"
        "   - category: 严格取自 outdoor / homewear / sleepwear / formal / special / accessory\n"
        "   - description: 30~140 字细腻自然的中文穿搭描写\n"
        "   - visual_tags: 逗号分隔的简洁英文服饰视觉标签（4~10 词，仅服饰本身）\n"
        "   - seasons: 数组，取自 spring / summer / autumn / winter\n"
        "   - weather_tags: 2~4 个中文适用天气/场景标签数组（如 [\"晴朗\", \"微风\", \"室内\"]）"
    )

    def _build_user_prompt(persona_body: str, bio_body: str, *, sfw_mode: bool = False) -> str:
        existing_block = "、".join(existing_names[:30]) if existing_names else "无（当前衣橱为空）"
        routine_str = json.dumps(default_routine, ensure_ascii=False) if default_routine else "{}"
        lines = [
            f"角色：{char_name}（id={character_id}）",
            f"角色简介：{bio_body or '无'}",
        ]
        if persona_body:
            label = "角色日常风格摘要" if sfw_mode else "角色核心人设"
            lines.append(f"{label}：\n{persona_body}")
        lines.extend(
            [
                f"日常作息与默认偏好：{routine_str}",
                f"已有衣橱名称（请勿重复）：{existing_block}",
                f"请设计 {STARTER_MIN_ITEMS}~{STARTER_MAX_ITEMS} 套风格各异、便于日常轮换的服装，并严格输出 JSON。",
            ]
        )
        return "\n".join(lines)

    async def _invoke_planner(prompt_text: str, *, attempt_label: str) -> tuple[str, str]:
        purpose_order = ("schedule_planner", "chat_main")
        last_err: Exception | None = None
        for idx, purpose in enumerate(purpose_order):
            manifest = {
                "purpose": purpose,
                "task": "wardrobe_generate_starter",
                "character_id": character_id,
                "attempt": attempt_label,
                "existing_item_count": len(existing_names),
                "slots": [
                    {"slot_key": "wardrobe_starter_system", "rendered_text": system_prompt},
                    {"slot_key": "wardrobe_starter_input", "rendered_text": prompt_text},
                ],
            }
            try:
                res = await llm_client.complete(
                    purpose=purpose,
                    system_prompt=system_prompt,
                    messages=[{"role": "user", "content": prompt_text}],
                    manifest=manifest,
                    character_id=character_id,
                )
                return str(getattr(res, "content", "") or ""), purpose
            except AppError as exc:
                last_err = exc
                if exc.code == "ERR_MODEL_ROUTE_UNCONFIGURED" and idx == 0:
                    logger.warning(
                        "generate_starter_wardrobe: schedule_planner unconfigured for char=%s; falling back to chat_main",
                        character_id,
                    )
                    continue
                raise
        if last_err is not None:
            raise last_err
        raise AppError("ERR_MODEL_ROUTE_UNCONFIGURED", "未配置可用模型路由", status_code=400)

    primary_prompt = _build_user_prompt(persona_profile, short_bio, sfw_mode=False)
    hit_moderation = False
    raw_content = ""

    try:
        raw_content, _route_used = await _invoke_planner(primary_prompt, attempt_label="primary")
        if _is_moderation_refusal(raw_content):
            hit_moderation = True
            logger.warning(
                "generate_starter_wardrobe hit moderation refusal for char=%s; retrying once with SFW persona",
                character_id,
            )
    except AppError as exc:
        err_text = f"{exc.message} {json.dumps(exc.detail, ensure_ascii=False) if exc.detail else ''}"
        if exc.code in ("ERR_UPSTREAM_HTTP", "ERR_PSEUDO_SUCCESS_ERROR") and _MODERATION_ERR_HINT_RE.search(err_text):
            hit_moderation = True
            logger.warning(
                "generate_starter_wardrobe upstream moderation error for char=%s (code=%s); retrying once with SFW persona",
                character_id,
                exc.code,
            )
        else:
            raise

    if hit_moderation:
        sfw_persona = _sanitize_persona_for_sfw_retry(persona_profile, max_chars=1600)
        sfw_bio = _sanitize_persona_for_sfw_retry(short_bio, max_chars=300) or (
            short_bio if len(short_bio) <= 80 and not _MODERATION_ERR_HINT_RE.search(short_bio) else ""
        )
        retry_prompt = _build_user_prompt(sfw_persona, sfw_bio, sfw_mode=True)
        raw_content, _route_used = await _invoke_planner(retry_prompt, attempt_label="sfw_retry")
        if _is_moderation_refusal(raw_content):
            raise AppError(
                "ERR_WARDROBE_AI_MODERATION",
                "模型触发内容审核拒答，暂无法自动生成初始衣橱，请稍后重试或更换日程规划模型。",
                status_code=502,
                detail={"preview": _preview_llm_text(raw_content, 120)},
            )

    try:
        return _normalize_starter_candidates(raw_content, existing_names=existing_name_set)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "generate_starter_wardrobe parse failed for char=%s: err_type=%s",
            character_id,
            type(exc).__name__,
        )
        raise AppError(
            "ERR_WARDROBE_AI_PARSE",
            "AI 返回的初始衣橱格式异常，请稍后重试。",
            status_code=502,
            detail={"reason": str(exc)},
        ) from exc


# ---------------------------------------------------------------------------
# 2. Vision Outfit Recognition from Image
# ---------------------------------------------------------------------------


def _validate_recognize_payload(raw_content: str) -> dict[str, Any]:
    parsed = _extract_json_object(raw_content)
    # Require at least one recognized schema key so unrelated JSON objects trigger fallback
    expected_keys = {"is_clothing", "name", "category", "description", "visual_tags"}
    if not any(k in parsed for k in expected_keys):
        raise ValueError("Vision JSON missing expected outfit fields")
    return parsed


async def recognize_outfit_from_image(
    db: Database,
    llm_client: Any,
    settings: Settings,
    *,
    raw_bytes: bytes | None = None,
    mime: str | None = None,
    asset_id: str | None = None,
    hint_text: str = "",
    character_name: str = "",
) -> dict[str, Any]:
    """Recognize clothing attributes from image bytes or a stored wardrobe asset_id."""
    _ = db  # Reserved for consistent signature and future context enrichment
    resolved_bytes: bytes | None = raw_bytes
    resolved_mime: str | None = mime
    resolved_asset_id: str | None = asset_id.strip() if isinstance(asset_id, str) and asset_id.strip() else None
    resolved_etag: str | None = None

    if resolved_bytes is None:
        if not resolved_asset_id:
            raise AppError(
                "ERR_INVALID_INPUT",
                "请上传服饰图片或提供已上传的图片 asset_id",
                status_code=400,
            )
        asset_info = resolve_wardrobe_asset(settings, resolved_asset_id)
        if asset_info is None:
            raise AppError(
                "ERR_ASSET_NOT_FOUND",
                f"衣橱图片资产不存在：{resolved_asset_id}",
                status_code=404,
                detail={"asset_id": resolved_asset_id},
            )
        path, asset_mime, asset_etag = asset_info
        try:
            resolved_bytes = path.read_bytes()
        except OSError as exc:
            logger.error("Failed reading wardrobe asset %s: err_type=%s", resolved_asset_id, type(exc).__name__)
            raise AppError(
                "ERR_IMAGE_READ_FAILED",
                f"读取衣橱图片失败：{resolved_asset_id}",
                status_code=500,
            ) from exc
        resolved_mime = asset_mime
        resolved_etag = asset_etag
    else:
        if not resolved_bytes:
            raise AppError("ERR_INVALID_IMAGE", "图片文件为空", status_code=400)
        if len(resolved_bytes) > WARDROBE_ASSET_MAX_BYTES:
            raise AppError(
                "ERR_INVALID_IMAGE",
                f"图片体积超过上限（最大 {WARDROBE_ASSET_MAX_BYTES // (1024 * 1024)} MB）",
                status_code=400,
            )
        detected = detect_image_magic(resolved_bytes)
        if detected is None:
            raise AppError(
                "ERR_INVALID_IMAGE",
                "不支持的图片格式或文件已损坏（仅支持 PNG/JPEG/WEBP/GIF）",
                status_code=400,
            )
        resolved_mime = detected[0]
        if resolved_asset_id:
            asset_info = resolve_wardrobe_asset(settings, resolved_asset_id)
            if asset_info is not None:
                resolved_etag = asset_info[2]

    data_uri, img_meta = prepare_vision_data_uri(resolved_bytes, resolved_mime, max_edge=VISION_MAX_EDGE_PX)

    world_name = await _load_active_world_name(db)
    system_prompt = (
        f"你是{world_name}的服饰视觉识别专家。请仔细观察图片中的服饰主体，严格只输出一个合法 JSON 对象，"
        "不要附加任何解释或多余文字。\n"
        "核心识别规范：\n"
        "1. **严格忽略干扰元素**：完全忽略手机截图黑边、顶部状态栏/信号/电量/时间、电商页面文字与价格、"
        "水印与店铺 Logo、铁丝或木质衣架、床铺/地板/室内背景杂物、以及假人模特或真人的五官、脸型、发色、发型与姿势；"
        "只提取可穿戴的衣物、鞋袜与服饰配饰本身。\n"
        "2. 诚实判断 `is_clothing`（布尔值）：只有当图片主体明显包含可穿戴的衣物、鞋袜或服饰配饰时才为 true；"
        "若图片是风景、食物、宠物、聊天文字截图、表情包或家具等非服饰内容，必须返回 `\"is_clothing\": false`。\n"
        "3. 严格输出如下 JSON 结构：\n"
        "{\n"
        '  "is_clothing": true,\n'
        '  "name": "2~18字中文服饰名",\n'
        '  "category": "outdoor|homewear|sleepwear|formal|special|accessory 之一",\n'
        '  "description": "40~160字自然细腻的中文服饰描写，准确记录款式、领口袖型、颜色、面料质感、下装与可见配饰，严禁臆造图中未出现的细节，禁止描写人脸和头发",\n'
        '  "visual_tags": "逗号分隔的英文服饰视觉标签（6~14个短词，仅服饰本身）",\n'
        '  "seasons": ["spring", "summer", "autumn", "winter 中适用的季节"],\n'
        '  "weather_tags": ["2~4个中文适用天气/场景标签，如 晴朗/微凉/暖阳/室内"]\n'
        "}"
    )

    hint_lines: list[str] = ["请识别这张图片中的服饰主体并严格输出 JSON。"]
    if character_name and character_name.strip():
        hint_lines.append(
            f"目标衣橱所属角色：{character_name.strip()}（仅作风格命名参考，切勿将角色固定发色/外貌写入服饰描写）。"
        )
    if hint_text and hint_text.strip():
        hint_lines.append(f"用户补充线索：{_clean_text(hint_text, 160)}")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "\n".join(hint_lines)},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        }
    ]
    manifest = {
        "task": "wardrobe_recognize_image",
        "asset_id": resolved_asset_id,
        "image_meta": img_meta,
        "has_hint": bool(hint_text and hint_text.strip()),
    }

    llm_res, parsed, route_used = await _complete_with_vision_fallback(
        llm_client,
        system_prompt=system_prompt,
        messages=messages,
        manifest=manifest,
        validator=_validate_recognize_payload,
    )

    name = _clean_text(parsed.get("name"), 32)
    description = _clean_text(parsed.get("description"), 300)
    is_clothing = _parse_bool(parsed.get("is_clothing"), default=bool(name or description))
    category = _normalize_category(parsed.get("category"), default="outdoor")
    visual_tags = _normalize_visual_tags(parsed.get("visual_tags"), max_chars=300)
    seasons = _normalize_seasons(parsed.get("seasons"))
    weather_tags = _normalize_weather_tags(parsed.get("weather_tags"))

    if not is_clothing:
        logger.info("recognize_outfit_from_image judged non-clothing image (asset_id=%s, route=%s)", resolved_asset_id, route_used)
    else:
        logger.info(
            "recognize_outfit_from_image succeeded (asset_id=%s, route=%s, name=%r, category=%s)",
            resolved_asset_id,
            route_used,
            name,
            category,
        )

    return {
        "asset_id": resolved_asset_id,
        "etag": resolved_etag,
        "image_url": build_wardrobe_asset_url(resolved_asset_id, resolved_etag) if resolved_asset_id else None,
        "is_clothing": is_clothing,
        "name": name,
        "category": category,
        "description": description,
        "visual_tags": visual_tags,
        "seasons": seasons,
        "weather_tags": weather_tags,
        "route_used": route_used,
        "trace_id": getattr(llm_res, "trace_id", None),
    }


# ---------------------------------------------------------------------------
# 3. Chat Interactive Outfit Revision & Plan B Gift Auto-Storage
# ---------------------------------------------------------------------------


def _extract_upload_ids_from_attachments(attachments: Any) -> list[str]:
    if not isinstance(attachments, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in attachments:
        uid = ""
        if isinstance(item, dict):
            uid = str(item.get("id") or item.get("upload_id") or "").strip()
        elif isinstance(item, str):
            uid = item.strip()
        if uid and uid not in seen:
            seen.add(uid)
            out.append(uid)
    return out


async def _load_chat_images_with_lookback(
    db: Database,
    settings: Settings,
    *,
    room_key: str,
    trigger_message_id: int | None,
    user_text: str,
    user_attachments: list[Any] | None,
    character_id: str | None = None,
    visible_char_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], bool, int | None]:
    """Resolve up to 2 valid chat images, looking back up to 3 recent visible user messages within 3 minutes when needed."""
    upload_ids = _extract_upload_ids_from_attachments(user_attachments)
    lookback_used = False
    lookback_msg_id: int | None = None

    filter_char_ids: list[str] = []
    seen_filter_ids: set[str] = set()
    for raw_cid in ([character_id] if character_id else []) + list(visible_char_ids or []):
        cleaned_cid = str(raw_cid or "").strip()
        if cleaned_cid and cleaned_cid not in seen_filter_ids:
            seen_filter_ids.add(cleaned_cid)
            filter_char_ids.append(cleaned_cid)

    if not upload_ids and needs_photo_lookback(user_text):
        anchor_dt = datetime.now(timezone.utc)
        if trigger_message_id is not None:
            anchor_row = await db.fetchone(
                "SELECT created_at FROM timeline_messages WHERE id = ?",
                (trigger_message_id,),
            )
            if anchor_row is not None:
                parsed_anchor = _parse_iso_utc(anchor_row["created_at"])
                if parsed_anchor is not None:
                    anchor_dt = parsed_anchor

        conditions = [
            "room_key = ?",
            "sender_type = 'user'",
            "recalled_at IS NULL",
        ]
        params: list[Any] = [room_key]
        if trigger_message_id is not None:
            conditions.append("id < ?")
            params.append(int(trigger_message_id))
        for cid in filter_char_ids:
            conditions.append(
                "EXISTS (SELECT 1 FROM json_each(visible_char_ids_json) WHERE value = ?)"
            )
            params.append(cid)
        params.append(CHAT_LOOKBACK_MAX_MESSAGES)

        recent_rows = await db.fetchall(
            f"""
            SELECT id, attachments_json, visible_char_ids_json, created_at
            FROM timeline_messages
            WHERE {" AND ".join(conditions)}
            ORDER BY seq DESC, id DESC
            LIMIT ?
            """,
            tuple(params),
        )

        for row in recent_rows:
            if filter_char_ids:
                row_vis = {str(v) for v in _parse_json_list(row["visible_char_ids_json"]) if v}
                if not all(cid in row_vis for cid in filter_char_ids):
                    logger.warning(
                        "Skipping photo lookback candidate msg=%s failing visibility double-check (required=%s actual=%s)",
                        row["id"],
                        filter_char_ids,
                        sorted(row_vis),
                    )
                    continue
            msg_dt = _parse_iso_utc(row["created_at"])
            if msg_dt is not None:
                delta_s = (anchor_dt - msg_dt).total_seconds()
                if delta_s > CHAT_LOOKBACK_WINDOW_SECONDS or delta_s < -10:
                    logger.debug(
                        "Skipping photo lookback candidate msg=%s (delta=%.1fs > %ds)",
                        row["id"],
                        delta_s,
                        CHAT_LOOKBACK_WINDOW_SECONDS,
                    )
                    continue
            atts = _parse_json_list(row["attachments_json"])
            cand_ids = _extract_upload_ids_from_attachments(atts)
            if cand_ids:
                upload_ids = cand_ids
                lookback_used = True
                lookback_msg_id = int(row["id"])
                logger.info(
                    "Photo lookback hit: room_key=%s trigger_msg=%s filter_chars=%s -> lookback_msg=%s (%d attachment(s))",
                    room_key,
                    trigger_message_id,
                    filter_char_ids,
                    lookback_msg_id,
                    len(cand_ids),
                )
                break

    images: list[dict[str, Any]] = []
    for uid in upload_ids:
        if len(images) >= CHAT_MAX_IMAGES:
            break
        try:
            path, mime = resolve_upload_file(settings, uid)
            raw = path.read_bytes()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping unreadable chat attachment upload_id=%r: err=%s", uid, type(exc).__name__)
            continue
        data_uri, meta = prepare_vision_data_uri(raw, mime, max_edge=VISION_MAX_EDGE_PX)
        images.append(
            {
                "upload_id": uid,
                "mime": mime,
                "data_uri": data_uri,
                "meta": meta,
            }
        )

    return images, lookback_used, lookback_msg_id


def resolve_chat_outfit_attribution(
    room_key: str,
    room_chars: list[dict[str, Any]],
    user_text: str,
) -> tuple[bool, list[str], str]:
    """Determine (ambiguous, target_char_ids, reason) strictly following Plan B multi-char rules.

    Rules:
    - Single character in room OR phone private chat (``phone:*``) -> unambiguous, targets that character.
    - Multi-character room:
      * Explicit single named character (without group-gift phrase) -> unambiguous, targets that character.
      * Explicit group-gift phrase (e.g. 你们俩/都给你们/每人一套/姐妹装/给你们买/送你们) without a choice
        question (谁想穿/给谁穿/适合谁...) -> unambiguous, targets all characters in room.
      * Explicit multiple named characters without a choice question -> unambiguous, targets named characters.
      * Unaddressed and not a group-gift phrase (or asks who wants it) -> ``ambiguous=True`` (Plan B!).
    """
    char_ids = [str(c["id"]) for c in room_chars if c.get("id")]
    if not char_ids:
        return True, [], "no_characters"

    clean_room_key = str(room_key or "").strip()
    is_phone_group = clean_room_key == "phone:group" or clean_room_key.startswith("phone:group:")
    is_phone_dm = clean_room_key.startswith("phone:dm:") or (
        clean_room_key.startswith("phone:") and not is_phone_group and len(char_ids) == 1
    )
    if len(char_ids) == 1:
        return False, list(char_ids), "single_character"
    if is_phone_dm:
        if clean_room_key.startswith("phone:dm:"):
            dm_cid = clean_room_key[len("phone:dm:") :].strip()
            if dm_cid in char_ids:
                return False, [dm_cid], "single_character"
        return False, char_ids[:1], "single_character"

    text = user_text or ""
    text_lower = text.lower()

    # Build unique matching tokens per character (full name, aliases, and unique 2-char Chinese given-name suffix)
    raw_tokens_by_char: dict[str, set[str]] = {}
    short_suffix_owners: dict[str, set[str]] = {}

    for ch in room_chars:
        cid = str(ch["id"])
        name = str(ch.get("name") or "").strip()
        aliases = ch.get("aliases") if isinstance(ch.get("aliases"), list) else []
        tokens: set[str] = set()
        if name:
            tokens.add(name)
            # For 3~4 char Chinese full names (e.g. 林知夏), allow last 2 chars (知夏) if unique in room
            if len(name) in (3, 4) and all("\u4e00" <= c <= "\u9fff" for c in name):
                suffix = name[-2:]
                short_suffix_owners.setdefault(suffix, set()).add(cid)
        for al in aliases:
            cleaned = str(al or "").strip()
            if len(cleaned) >= 2:
                tokens.add(cleaned)
        raw_tokens_by_char[cid] = tokens

    for suffix, owners in short_suffix_owners.items():
        if len(owners) == 1:
            only_cid = next(iter(owners))
            raw_tokens_by_char[only_cid].add(suffix)

    named_char_ids: list[str] = []
    for ch in room_chars:
        cid = str(ch["id"])
        matched = False
        for tok in raw_tokens_by_char.get(cid, ()):
            if tok.isascii():
                if len(tok) >= 2 and re.search(rf"(?<![a-z0-9]){re.escape(tok.lower())}(?![a-z0-9])", text_lower):
                    matched = True
                    break
            elif tok in text:
                matched = True
                break
        if matched:
            named_char_ids.append(cid)

    has_group_gift = any(kw in text for kw in _GROUP_GIFT_KEYWORDS)
    has_choice_question = any(kw in text for kw in _CHOICE_QUESTION_KEYWORDS)

    if has_choice_question:
        return True, [], "choice_question_ambiguous"

    if len(named_char_ids) == 1 and not has_group_gift:
        return False, named_char_ids, "explicit_single_named"

    if has_group_gift and not has_choice_question:
        return False, list(char_ids), "explicit_group_gift"

    if len(named_char_ids) >= 2 and not has_choice_question:
        return False, named_char_ids, "explicit_multi_named"

    return True, [], "multi_char_unaddressed"


def _validate_chat_outfit_payload(raw_content: str) -> dict[str, Any]:
    parsed = _extract_json_object(raw_content)
    if "changes" not in parsed and "gift" not in parsed:
        raise ValueError("Chat outfit revision JSON missing both 'changes' and 'gift'")
    return parsed


async def _load_room_characters(db: Database, room_char_ids: list[str]) -> list[dict[str, Any]]:
    deduped: list[str] = []
    seen: set[str] = set()
    for cid in room_char_ids:
        cleaned = str(cid or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
    if not deduped:
        return []

    placeholders = ",".join("?" for _ in deduped)
    rows = await db.fetchall(
        f"SELECT id, name, aliases_json FROM characters WHERE id IN ({placeholders})",
        tuple(deduped),
    )
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        cid = str(row["id"])
        by_id[cid] = {
            "id": cid,
            "name": str(row["name"] or cid),
            "aliases": [str(a).strip() for a in _parse_json_list(row["aliases_json"]) if str(a).strip()],
        }
    return [by_id[cid] for cid in deduped if cid in by_id]


WARDROBE_DIRECT_SWITCH_MIN_CONFIDENCE = 0.80


def _verdict_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _has_verdict_field(obj: Any, key: str) -> bool:
    if obj is None:
        return False
    if isinstance(obj, dict):
        return key in obj
    return hasattr(obj, key)


def _safe_confidence_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


async def _is_wardrobe_decision_client_active(
    decision_client: Any,
    purpose: str = "decision_default",
) -> bool:
    if decision_client is None or not callable(getattr(decision_client, "decide", None)):
        return False
    has_active_fn = getattr(decision_client, "has_active_decision_route", None)
    if callable(has_active_fn):
        try:
            res = has_active_fn(purpose)
            if inspect.isawaitable(res):
                res = await res
            return bool(res)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "process_chat_outfit_turn gate1.5 route active check failed (%s); failing open: err=%s",
                purpose,
                type(exc).__name__,
            )
            return False
    resolve_fn = getattr(decision_client, "resolve_decision_route", None)
    if callable(resolve_fn):
        try:
            res = resolve_fn(purpose)
            if inspect.isawaitable(res):
                res = await res
            return res is not None
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "process_chat_outfit_turn gate1.5 route resolution failed (%s); failing open: err=%s",
                purpose,
                type(exc).__name__,
            )
            return False
    return True


def _normalize_outfit_snapshots_dict(raw: Any) -> dict[str, tuple[str, str]]:
    """Normalize ``{char_id: {"updated_at": ..., "fingerprint": ...} | (u, fp)}`` into tuples."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, tuple[str, str]] = {}
    for raw_cid, val in raw.items():
        cid = str(raw_cid or "").strip()
        if not cid:
            continue
        if isinstance(val, dict):
            u = str(val.get("updated_at") or "")
            fp = str(val.get("fingerprint") or "")
            if u or fp:
                out[cid] = (u, fp)
        elif isinstance(val, (tuple, list)) and len(val) == 2:
            u = str(val[0] or "")
            fp = str(val[1] or "")
            if u or fp:
                out[cid] = (u, fp)
    return out


def _extract_pre_decision_outfit_snapshots(pre_decision: Any) -> dict[str, tuple[str, str]]:
    """Extract optional pre-decision CAS snapshots ``{char_id: (updated_at, fingerprint)}``."""
    return _normalize_outfit_snapshots_dict(_verdict_field(pre_decision, "outfit_snapshots", None))


def _resolve_pre_turn_outfit_snapshots(
    pre_turn_outfit_snapshots: Any,
    pre_decision: Any,
) -> dict[str, tuple[str, str]]:
    """Merge explicit ``pre_turn_outfit_snapshots`` (highest priority) with ``pre_decision.outfit_snapshots``."""
    merged = _extract_pre_decision_outfit_snapshots(pre_decision)
    merged.update(_normalize_outfit_snapshots_dict(pre_turn_outfit_snapshots))
    return merged


async def _is_manual_free_outfit_protected(db: Database, character_id: str) -> bool:
    """True when the character wears hand-composed free layers while AI dressing is off.

    A user-built free outfit must not be replaced by an AI-driven whole-outfit write.
    Reads ``wardrobe_preferences`` directly to avoid importing ``free_dressing`` (which
    imports ``wardrobe_store``) from this module.
    """
    current = await get_current_outfit(db, character_id)
    if not current or not current.get("free_layers"):
        return False
    row = await db.fetchone(
        "SELECT free_dressing, ai_dressing FROM wardrobe_preferences WHERE character_id = ?",
        (character_id,),
    )
    return not (row and row["free_dressing"] and row["ai_dressing"])


def _parse_wardrobe_pre_decision(pre_decision: Any) -> dict[str, Any] | None:
    if pre_decision is None:
        return None
    has_change = _has_verdict_field(pre_decision, "has_outfit_change")
    has_gift = _has_verdict_field(pre_decision, "has_text_gift")
    if not has_change and not has_gift:
        return None
    raw_change = _verdict_field(pre_decision, "has_outfit_change", False)
    raw_gift = _verdict_field(pre_decision, "has_text_gift", False)
    raw_item_id = _verdict_field(pre_decision, "matched_item_id", None)
    matched_item_id = str(raw_item_id).strip() if isinstance(raw_item_id, str) and raw_item_id.strip() else None
    matched_confidence = _safe_confidence_float(_verdict_field(pre_decision, "matched_confidence", None))
    is_plain_switch = _parse_bool(_verdict_field(pre_decision, "is_plain_switch", False), False)
    raw_trace = _verdict_field(pre_decision, "trace_id", None)
    trace_id = str(raw_trace).strip() if isinstance(raw_trace, str) and raw_trace.strip() else None
    return {
        "has_outfit_change": _parse_bool(raw_change, False),
        "has_text_gift": _parse_bool(raw_gift, False),
        "matched_item_id": matched_item_id,
        "matched_confidence": matched_confidence,
        "is_plain_switch": is_plain_switch,
        "trace_id": trace_id,
        "source": "pre_decision",
    }


async def _run_standalone_wardrobe_gate15(
    db: Database,
    decision_client: Any,
    *,
    room_key: str,
    clean_room_chars: list[dict[str, Any]],
    user_text: str,
    normalized_replies: list[dict[str, str]],
) -> dict[str, Any] | None:
    """Optional standalone text-only Gate 1.5 when pre_decision is absent and decision_client is active."""
    if not await _is_wardrobe_decision_client_active(decision_client, "decision_default"):
        return None

    from app.llm.decision_client import DecisionQuestion

    clean_char_ids = [c["id"] for c in clean_room_chars]
    solo_cid = clean_char_ids[0] if len(clean_char_ids) == 1 else None

    char_lines: list[str] = []
    for ch in clean_room_chars:
        cur = await get_current_outfit(db, ch["id"])
        cur_line = format_outfit_one_line(cur) if cur else "暂无记录"
        char_lines.append(f"- {ch['name']}({ch['id']}): 当前穿着={cur_line}")

    choice_key_to_item_id: dict[str, str] = {}
    choice_criteria: dict[str, str] = {}
    if solo_cid is not None:
        items = await list_wardrobe_items(db, solo_cid, include_archived=False)
        non_acc = [
            it
            for it in items
            if str(it.get("category") or "").strip().lower() != "accessory" and not it.get("archived")
        ][:20]
        for idx, it in enumerate(non_acc):
            key = f"w{idx}"
            choice_key_to_item_id[key] = str(it["id"])
            choice_criteria[key] = _clean_text(f"{it.get('name', '')}: {it.get('description', '')}", 90)
        if choice_criteria:
            choice_criteria["none"] = "No exact existing wardrobe outfit matches (custom change or no change)."

    reply_text = (
        "\n".join(
            f"- {r['character_name']}({r['character_id']}): {_clean_text(r['content'], 320)}"
            for r in normalized_replies
        )
        if normalized_replies
        else "（无）"
    )
    state = (
        f"房间：{room_key}\n"
        f"在场角色与当前穿着：\n" + "\n".join(char_lines) + "\n"
        f"用户发言：{_clean_text(user_text or '', 500)}\n"
        f"角色回复：\n{reply_text}"
    )

    questions: dict[str, DecisionQuestion] = {
        "has_outfit_change": DecisionQuestion(
            type="noul",
            instructions=(
                "Did any present character actually change clothes, put on/take off garments or accessories, "
                "become undressed/bare/in underwear/wrapped only in a bath towel, have their clothes become "
                "disheveled/unbuttoned/wet/messy, or tidy up/fasten/re-dress previously disheveled clothing "
                "in this turn (not mere praise, casual chat, or talking about future outfits)?"
            ),
        ),
        "has_text_gift": DecisionQuestion(
            type="noul",
            instructions=(
                "Did the user explicitly buy or gift a new clothing item or accessory to be added into a "
                "character's wardrobe in this text-only turn?"
            ),
        ),
    }
    if solo_cid is not None and choice_criteria:
        questions["is_plain_switch"] = DecisionQuestion(
            type="noul",
            instructions=(
                "Is the character simply switching cleanly into one existing wardrobe outfit without extra "
                "custom accessories, custom clothing details, or special disheveled/undressed/wet/tidying state notes?"
            ),
        )
        questions["matched_item"] = DecisionQuestion(
            type="choice",
            instructions="Which existing wardrobe outfit did the character switch into, if any?",
            criteria=choice_criteria,
        )

    try:
        res = await decision_client.decide(
            purpose="decision_default",
            state=state,
            questions=questions,
            timeout_s=3.5,
            character_id=solo_cid,
            task="wardrobe_text_gate15",
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "process_chat_outfit_turn standalone gate1.5 decision failed; failing open to text LLM: "
            "room_key=%s err=%s",
            room_key,
            type(exc).__name__,
        )
        return None

    answers = getattr(res, "answers", None) or {}
    ans_change = answers.get("has_outfit_change")
    ans_gift = answers.get("has_text_gift")
    ans_plain = answers.get("is_plain_switch")
    ans_match = answers.get("matched_item")

    change_noul = _safe_confidence_float(getattr(ans_change, "noul", None))
    gift_noul = _safe_confidence_float(getattr(ans_gift, "noul", None))
    plain_noul = _safe_confidence_float(getattr(ans_plain, "noul", None))

    # Conservative 0.45 threshold to preserve high recall
    has_change = True if change_noul is None else (change_noul >= 0.45)
    has_gift = False if gift_noul is None else (gift_noul >= 0.45)
    is_plain = plain_noul is not None and plain_noul >= 0.70

    matched_item_id: str | None = None
    matched_confidence: float | None = None
    if ans_match is not None:
        raw_choice = str(getattr(ans_match, "choice", "") or "").strip()
        if raw_choice in choice_key_to_item_id:
            matched_item_id = choice_key_to_item_id[raw_choice]
            probs = getattr(ans_match, "probabilities", None)
            if isinstance(probs, dict) and raw_choice in probs:
                matched_confidence = _safe_confidence_float(probs.get(raw_choice))
            if matched_confidence is None:
                matched_confidence = _safe_confidence_float(getattr(ans_match, "confidence", None))

    return {
        "has_outfit_change": has_change,
        "has_text_gift": has_gift,
        "matched_item_id": matched_item_id,
        "matched_confidence": matched_confidence,
        "is_plain_switch": is_plain,
        "trace_id": getattr(res, "trace_id", None),
        "source": "standalone_decision",
    }


async def process_chat_outfit_turn(
    db: Database,
    llm_client: Any,
    settings: Settings,
    ws_hub: Any,
    *,
    room_key: str,
    room_char_ids: list[str],
    trigger_message_id: int | None,
    user_text: str,
    user_attachments: list[Any] | None = None,
    reply_items: list[dict[str, Any]] | None = None,
    pre_decision: Any = None,
    decision_client: Any = None,
    allow_standalone_decision: bool = True,
    pre_turn_outfit_snapshots: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Post-turn wardrobe & outfit processor supporting vision lookback and Plan B gift confirmation."""
    clean_room_chars = await _load_room_characters(db, room_char_ids)
    clean_char_ids = [c["id"] for c in clean_room_chars]
    char_name_map = {c["id"]: c["name"] for c in clean_room_chars}
    # World in effect for this turn; every outfit write below is CAS-guarded on it
    # so a world switch mid-turn can never land the write into the wrong world.
    expected_world_id = await get_active_world_id(db)

    if not clean_char_ids:
        logger.debug("process_chat_outfit_turn skipped: no valid characters in room_key=%s", room_key)
        return {
            "processed": False,
            "skipped_reason": "no_room_characters",
            "changes": [],
            "gifts": [],
            "pending_gift": None,
        }

    normalized_replies: list[dict[str, str]] = []
    for item in reply_items or []:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("character_id") or item.get("sender_id") or "").strip()
        content = str(item.get("content") or item.get("text") or "").strip()
        if content:
            normalized_replies.append(
                {
                    "character_id": cid,
                    "character_name": str(item.get("character_name") or char_name_map.get(cid, cid)),
                    "content": content,
                }
            )
    reply_texts = [r["content"] for r in normalized_replies]

    raw_upload_ids = _extract_upload_ids_from_attachments(user_attachments)
    has_direct_images = bool(raw_upload_ids)

    matched, gate_reason = needs_outfit_processing(user_text or "", reply_texts, has_direct_images)
    if not matched and needs_photo_lookback(user_text or ""):
        matched = True
        gate_reason = "photo_lookback_phrase"

    if not matched:
        logger.debug(
            "process_chat_outfit_turn skipped by 0ms gate: room_key=%s trigger_msg=%s reason=%s",
            room_key,
            trigger_message_id,
            gate_reason,
        )
        return {
            "processed": False,
            "skipped_reason": "gate_not_matched",
            "gate_reason": gate_reason,
            "changes": [],
            "gifts": [],
            "pending_gift": None,
        }

    ambiguous, target_char_ids, attribution_reason = resolve_chat_outfit_attribution(
        room_key=room_key,
        room_chars=clean_room_chars,
        user_text=user_text or "",
    )
    lookback_visible_ids = list(target_char_ids) if target_char_ids else list(clean_char_ids)
    effective_images, lookback_used, lookback_msg_id = await _load_chat_images_with_lookback(
        db,
        settings,
        room_key=room_key,
        trigger_message_id=trigger_message_id,
        user_text=user_text or "",
        user_attachments=user_attachments,
        character_id=lookback_visible_ids[0] if len(lookback_visible_ids) == 1 else None,
        visible_char_ids=lookback_visible_ids,
    )
    logger.info(
        "process_chat_outfit_turn gate=%s room_key=%s chars=%s images=%d lookback=%s ambiguous=%s targets=%s (%s)",
        gate_reason,
        room_key,
        clean_char_ids,
        len(effective_images),
        lookback_used,
        ambiguous,
        target_char_ids,
        attribution_reason,
    )

    # T41 + T50 + T51: Resolve authoritative pre-turn CAS snapshots (independent of pre_decision
    # verdict so decision-timeout fallbacks still protect manual swaps; None outfit uses
    # EMPTY_OUTFIT_FINGERPRINT so empty->manual swaps are strictly detected).
    provided_snapshots = _resolve_pre_turn_outfit_snapshots(
        pre_turn_outfit_snapshots,
        pre_decision,
    )
    baseline_snapshots: dict[str, tuple[str, str]] = {}
    for ch in clean_room_chars:
        cid_snap = ch["id"]
        if cid_snap in provided_snapshots:
            baseline_snapshots[cid_snap] = provided_snapshots[cid_snap]
        else:
            try:
                cur_snap = await get_current_outfit(db, cid_snap)
                baseline_snapshots[cid_snap] = (
                    str(cur_snap.get("updated_at") or "") if cur_snap else "",
                    compute_outfit_fingerprint(cur_snap),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "process_chat_outfit_turn failed capturing baseline snapshot; failing closed: char=%s err_type=%s",
                    cid_snap,
                    type(exc).__name__,
                )
                baseline_snapshots[cid_snap] = ("", UNAVAILABLE_OUTFIT_FINGERPRINT)

    # Gate 1.5 (strictly text-only turns; image turns ALWAYS go straight to VLM _complete_with_vision_fallback)
    if effective_images:
        if pre_decision is not None:
            logger.info(
                "process_chat_outfit_turn bypassing pre_decision on image turn (images=%d lookback=%s room_key=%s); "
                "preserving VLM path",
                len(effective_images),
                lookback_used,
                room_key,
            )
    else:
        wardrobe_verdict = _parse_wardrobe_pre_decision(pre_decision)
        if (
            wardrobe_verdict is None
            and pre_decision is None
            and allow_standalone_decision
            and decision_client is not None
        ):
            wardrobe_verdict = await _run_standalone_wardrobe_gate15(
                db,
                decision_client,
                room_key=room_key,
                clean_room_chars=clean_room_chars,
                user_text=user_text or "",
                normalized_replies=normalized_replies,
            )
        elif (
            wardrobe_verdict is None
            and pre_decision is None
            and not allow_standalone_decision
            and decision_client is not None
        ):
            logger.debug(
                "process_chat_outfit_turn skipped standalone gate1.5 (allow_standalone_decision=False): room_key=%s",
                room_key,
            )

        if wardrobe_verdict is not None:
            v_change = bool(wardrobe_verdict["has_outfit_change"])
            v_gift = bool(wardrobe_verdict["has_text_gift"])
            v_trace_id = wardrobe_verdict.get("trace_id")
            explicit_state_cue = has_explicit_outfit_state_cue(user_text or "", reply_texts)

            if not v_change and not v_gift:
                if explicit_state_cue:
                    logger.info(
                        "process_chat_outfit_turn bypassing gate1.5 skip due to explicit clothing state cue: "
                        "room_key=%s trigger_msg=%s source=%s trace_id=%s",
                        room_key,
                        trigger_message_id,
                        wardrobe_verdict.get("source"),
                        v_trace_id,
                    )
                else:
                    logger.info(
                        "process_chat_outfit_turn skipped at gate1.5: reason=decision_no_outfit_change "
                        "room_key=%s trigger_msg=%s source=%s trace_id=%s",
                        room_key,
                        trigger_message_id,
                        wardrobe_verdict.get("source"),
                        v_trace_id,
                    )
                    return {
                        "processed": False,
                        "skipped_reason": "decision_no_outfit_change",
                        "gate_reason": gate_reason,
                        "photo_lookback_used": lookback_used,
                        "ambiguous": ambiguous,
                        "changes": [],
                        "gifts": [],
                        "pending_gift": None,
                        "trace_id": v_trace_id,
                    }

            # Single-character high-confidence direct switch (0 generative LLM calls!)
            # Bypassed whenever an explicit disheveled/undressed/tidying cue is present so state_note is accurately extracted.
            v_item_id = wardrobe_verdict.get("matched_item_id")
            v_conf = wardrobe_verdict.get("matched_confidence")
            v_plain = bool(wardrobe_verdict.get("is_plain_switch"))
            direct_switch_allowed = (
                not explicit_state_cue
                and len(clean_char_ids) == 1
                and not ambiguous
                and v_change
                and not v_gift
                and v_plain
                and bool(v_item_id)
                and v_conf is not None
                and v_conf >= WARDROBE_DIRECT_SWITCH_MIN_CONFIDENCE
            )
            solo_cid_direct = clean_char_ids[0] if clean_char_ids else ""
            if direct_switch_allowed and await _is_manual_free_outfit_protected(db, solo_cid_direct):
                # AI dressing off must not be bypassed by the 0-LLM fast path: a manual
                # free outfit stays intact and the turn falls through to text extraction.
                direct_switch_allowed = False
                logger.info(
                    "process_chat_outfit_turn direct-switch skipped: manual free outfit protected "
                    "while AI dressing disabled (char=%s item_id=%s)",
                    solo_cid_direct,
                    v_item_id,
                )

            if direct_switch_allowed:
                solo_cid = solo_cid_direct
                snap_updated_at, snap_fp = baseline_snapshots.get(solo_cid, ("", EMPTY_OUTFIT_FINGERPRINT))
                item_rec = await get_wardrobe_item(db, v_item_id, character_id=solo_cid)
                item_cat = str(item_rec.get("category") or "").strip().lower() if item_rec else ""
                if (
                    item_rec is not None
                    and item_rec.get("character_id") == solo_cid
                    and not item_rec.get("archived")
                    and item_cat != "accessory"
                ):
                    wear_res = await wear_outfit_if_unchanged(
                        db,
                        solo_cid,
                        expected_updated_at=snap_updated_at,
                        expected_fingerprint=snap_fp,
                        expected_world_id=expected_world_id,
                        forbid_override_if_locked=True,
                        skip_if_dressed_for_message=True,
                        wardrobe_item_id=v_item_id,
                        source="chat_change",
                        trigger_message_id=int(trigger_message_id) if trigger_message_id is not None else None,
                    )
                    if str(wear_res.get("status") or "applied") != "applied":
                        logger.info(
                            "process_chat_outfit_turn direct-switch skipped by atomic CAS: char=%s status=%s",
                            solo_cid,
                            wear_res.get("status"),
                        )
                        return {
                            "processed": False,
                            "skipped_reason": str(wear_res.get("status") or "skipped_changed"),
                            "gate_reason": gate_reason,
                            "photo_lookback_used": lookback_used,
                            "ambiguous": ambiguous,
                            "changes": [],
                            "gifts": [],
                            "pending_gift": None,
                            "trace_id": v_trace_id,
                        }
                    cur_outfit, _log = _unpack_wear_result(wear_res)
                    outfit_evt = {
                        "character_id": solo_cid,
                        "current_outfit": cur_outfit,
                        "room_key": room_key,
                        "source": "chat_change",
                    }
                    await _broadcast_ws(ws_hub, "outfit.updated", {**outfit_evt, "data": dict(outfit_evt)})
                    logger.info(
                        "process_chat_outfit_turn direct-switched via decision gate1.5 (0 LLM calls): "
                        "char=%s item_id=%s conf=%.3f source=%s trace_id=%s",
                        solo_cid,
                        v_item_id,
                        v_conf,
                        wardrobe_verdict.get("source"),
                        v_trace_id,
                    )
                    return {
                        "processed": True,
                        "gate_reason": gate_reason,
                        "route_used": "decision_direct_switch",
                        "photo_lookback_used": lookback_used,
                        "image_count": 0,
                        "ambiguous": ambiguous,
                        "attribution_reason": attribution_reason,
                        "target_char_ids": target_char_ids,
                        "changes": [
                            {
                                "character_id": solo_cid,
                                "action": "wear_item",
                                "current_outfit": cur_outfit,
                            }
                        ],
                        "gifts": [],
                        "pending_gift": None,
                        "trace_id": v_trace_id,
                    }
                logger.info(
                    "process_chat_outfit_turn direct-switch candidate rejected (item_id=%r found=%s archived=%s category=%r); "
                    "falling back to text extraction LLM",
                    v_item_id,
                    item_rec is not None,
                    bool(item_rec.get("archived")) if item_rec else None,
                    item_cat or None,
                )

    if llm_client is None:
        logger.warning("process_chat_outfit_turn skipped: llm_client is None (room_key=%s)", room_key)
        return {
            "processed": False,
            "skipped_reason": "llm_client_unconfigured",
            "gate_reason": gate_reason,
            "changes": [],
            "gifts": [],
            "pending_gift": None,
        }

    # Build per-character current outfit + CAS snapshot + compact wardrobe catalog context
    char_context_blocks: list[str] = []
    current_outfit_map: dict[str, dict[str, Any] | None] = {}
    outfit_snapshot_map: dict[str, tuple[str, str]] = {}
    ai_dressing_map: dict[str, bool] = {}
    from app.world import free_dressing as _free_dressing

    for ch in clean_room_chars:
        cid = ch["id"]
        cname = ch["name"]
        cur_outfit = await get_current_outfit(db, cid)
        current_outfit_map[cid] = cur_outfit
        outfit_snapshot_map[cid] = baseline_snapshots[cid]
        cur_line = format_outfit_one_line(cur_outfit) if cur_outfit else "暂无记录"
        catalog = await build_compact_wardrobe_catalog(db, cid, limit=24)
        ai_on = await _free_dressing.ai_enabled(db, cid)
        ai_dressing_map[cid] = ai_on
        extra_block = ""
        if ai_on:
            saved_pieces = await _free_dressing.collection(db, cid)
            extra_block = "\n" + _free_dressing.format_ai_context(cur_outfit, saved_pieces, limit=20)
        char_context_blocks.append(
            f"【角色 {cname} (character_id={cid})】\n"
            f"- 当前穿着：{cur_line}\n"
            f"- 衣橱目录：\n{catalog or '（空）'}{extra_block}"
        )

    reply_block = (
        "\n".join(
            f"- {r['character_name']}({r['character_id']}): {_clean_text(r['content'], 400)}"
            for r in normalized_replies
        )
        if normalized_replies
        else "（本轮暂无角色回复文本）"
    )

    any_ai_free_dressing = any(ai_dressing_map.values())
    if any_ai_free_dressing:
        free_change_rule = (
            "   - 对于上下文标注了「AI 自主穿搭：已开启」的角色：单件增减、替换、脱下或穿回衣物"
            "（如披外套、脱外套、摘围巾、换鞋、复用收藏单品、临时加穿新单品），**必须**使用 `\"action\": \"free_change\"`"
            " 并填写 `remove_slots` / `restore_slots` / `equip_piece_ids` / `equip_pieces`，**不要**改用 `\"custom_change\"` 覆盖整套搭配。\n"
            "   - 对于未标注「AI 自主穿搭：已开启」的角色，严禁输出 `\"action\": \"free_change\"`。\n"
        )
        custom_change_rule = (
            "   - 若是未开启「AI 自主穿搭」角色的目录外新穿搭，或仅记录穿着状态变化（如凌乱、微湿、解扣、整理好），使用 `\"action\": \"custom_change\"`。\n"
        )
        action_enum_line = '      "action": "wear_item" | "custom_change" | "free_change",\n'
        free_change_fields = (
            '      "remove_slots": ["仅free_change：要脱下的部位"],\n'
            '      "restore_slots": ["仅free_change：要原样穿回的已脱部位"],\n'
            '      "equip_piece_ids": ["仅free_change：要复用穿上的收藏单品ID"],\n'
            '      "equip_pieces": [{"slot": "outerwear", "name": "临时单品名", "description": "中文描写", "visual_tags": "english tags"}],\n'
        )
    else:
        free_change_rule = ""
        custom_change_rule = (
            "   - 若是目录外的新穿搭或仅微调配饰/状态（如披外套、摘围巾、微湿），使用 `\"action\": \"custom_change\"`。\n"
        )
        action_enum_line = '      "action": "wear_item" | "custom_change",\n'
        free_change_fields = ""

    world_name = await _load_active_world_name(db)
    system_prompt = (
        f"你是{world_name}的聊天穿搭与赠衣状态提取器。请结合本轮对话、角色回复以及附图（如有），"
        "严格只输出一个合法 JSON 对象，不要附加任何解释或多余文字。\n"
        "判断原则（防误报优先）：\n"
        "1. `changes`（角色实际换装/增减配饰/服饰状态变化）：\n"
        "   - 只有当本轮对话中角色**确实已经换装、穿脱外套/鞋袜、增减配饰或衣物状态发生明确变化**时才填写；"
        "如果只是闲聊夸赞、讨论以后买什么、或询问意见而尚未更换，必须返回 `\"changes\": []`。\n"
        "   - 若换上了该角色衣橱目录中已有条目，使用 `\"action\": \"wear_item\"` 并填写精确的 `wardrobe_item_id`。\n"
        + free_change_rule
        + custom_change_rule
        + "   - **衣物不整/未正常着衣与重新整理记录规则**：\n"
        "     * 当对话中角色衣物变得凌乱、衣衫不整、扣子解开/松开、领口散开、肩带滑落、裙摆撩起/凌乱、湿身/湿透，"
        "或处于仅穿内衣、仅裹浴巾、未着衣物等状态时，即使未换衣橱新衣服，也**必须**输出 `\"action\": \"custom_change\"`，"
        "并把具体的凌乱/不整/未着衣状态如实写入 `state_note`（保留原衣物 `name` 与 `description`，严禁虚构新衣）。\n"
        "     * 当对话中角色已经重新穿好、扣好、拉好拉链或整理好原本不整的衣物恢复规整时，必须输出 `\"action\": \"custom_change\"`"
        "（若换上衣橱其他衣服则用 `\"wear_item\"`）并将 `state_note` 显式置为空字符串 `\"\"`。\n"
        "2. `gift`（用户赠送/购入新衣物入库）：\n"
        "   - 只有当用户明确给角色送衣/买衣/展示打算收入角色衣橱的**真实服饰或服饰配饰**时，才将 `is_clothing_gift` 设为 true。\n"
        "   - 若附图是风景、食物、宠物、聊天截图、表情包等非服饰图片，或用户并非赠衣，必须将 `is_clothing_gift` 设为 false！\n"
        "   - 若有附图且确为赠衣，提取服饰本身信息并**忽略截图黑边、状态栏、电商文字水印、衣架、背景与模特脸/发型**。\n"
        "   - `wear_immediately`: 仅当用户明确要求立刻试穿/换上，或角色回复已明确表示当下换上时才为 true。\n"
        "   - `recipient_char_ids`: 只能取自在场 character_id 列表。\n"
        "严格 JSON 输出格式：\n"
        "{\n"
        '  "changes": [\n'
        "    {\n"
        '      "character_id": "角色ID",\n'
        + action_enum_line
        + '      "wardrobe_item_id": "衣橱条目ID或null",\n'
        + free_change_fields
        + '      "name": "服饰名",\n'
        '      "category": "outdoor|homewear|sleepwear|formal|special|accessory",\n'
        '      "description": "中文穿着描写",\n'
        '      "visual_tags": "english clothing tags",\n'
        '      "accessories_text": "配饰补充",\n'
        '      "state_note": "服饰状态补充"\n'
        "    }\n"
        "  ],\n"
        '  "gift": {\n'
        '    "is_clothing_gift": false,\n'
        '    "name": "",\n'
        '    "category": "outdoor",\n'
        '    "description": "",\n'
        '    "visual_tags": "",\n'
        '    "seasons": [],\n'
        '    "weather_tags": [],\n'
        '    "wear_immediately": false,\n'
        '    "recipient_char_ids": []\n'
        "  }\n"
        "}"
    )

    photo_note = ""
    if effective_images:
        if lookback_used:
            photo_note = f"（附带用户 3 分钟内刚发的 {len(effective_images)} 张关联图片，供识别是否为服饰赠衣）"
        else:
            photo_note = f"（附带本条消息的 {len(effective_images)} 张图片）"

    user_prompt_text = (
        f"房间标识：{room_key}\n"
        f"在场角色列表：{', '.join(f'{c['name']}({c['id']})' for c in clean_room_chars)}\n\n"
        + "\n\n".join(char_context_blocks)
        + f"\n\n【本轮用户发言】{photo_note}\n{_clean_text(user_text or '（无文本，仅发送图片）', 800)}\n\n"
        + f"【本轮角色回复】\n{reply_block}\n\n"
        + "请严格按规范提取 changes 与 gift，输出纯 JSON。"
    )

    manifest = {
        "task": "wardrobe_chat_outfit_turn",
        "room_key": room_key,
        "room_char_ids": clean_char_ids,
        "trigger_message_id": trigger_message_id,
        "gate_reason": gate_reason,
        "image_count": len(effective_images),
        "photo_lookback_used": lookback_used,
        "photo_lookback_msg_id": lookback_msg_id,
        "ambiguous": ambiguous,
        "attribution_reason": attribution_reason,
    }

    parsed: dict[str, Any] | None = None
    trace_id: str | None = None
    route_used = "schedule_revisor"

    try:
        if effective_images:
            content_parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt_text}]
            for img in effective_images:
                content_parts.append({"type": "image_url", "image_url": {"url": img["data_uri"]}})
            llm_res, parsed, route_used = await _complete_with_vision_fallback(
                llm_client,
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": content_parts}],
                manifest=manifest,
                character_id=clean_char_ids[0] if len(clean_char_ids) == 1 else None,
                validator=_validate_chat_outfit_payload,
            )
            trace_id = getattr(llm_res, "trace_id", None)
        else:
            manifest["purpose"] = "schedule_revisor"
            text_complete_kwargs: dict[str, Any] = {
                "purpose": "schedule_revisor",
                "system_prompt": system_prompt,
                "messages": [{"role": "user", "content": user_prompt_text}],
                "manifest": manifest,
                "character_id": clean_char_ids[0] if len(clean_char_ids) == 1 else None,
            }
            if _accepts_kwarg(llm_client.complete, "params"):
                text_complete_kwargs["params"] = {"disable_thinking": True}
            llm_res = await llm_client.complete(**text_complete_kwargs)
            trace_id = getattr(llm_res, "trace_id", None)
            parsed = _validate_chat_outfit_payload(str(getattr(llm_res, "content", "") or ""))
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "process_chat_outfit_turn LLM extraction failed (room_key=%s trigger_msg=%s gate=%s err=%s)",
            room_key,
            trigger_message_id,
            gate_reason,
            type(exc).__name__,
        )
        return {
            "processed": False,
            "skipped_reason": "llm_failed",
            "error": type(exc).__name__,
            "gate_reason": gate_reason,
            "photo_lookback_used": lookback_used,
            "ambiguous": ambiguous,
            "changes": [],
            "gifts": [],
            "pending_gift": None,
        }

    primary_upload_id = effective_images[0]["upload_id"] if effective_images else None
    created_gifts: list[dict[str, Any]] = []
    pending_gift_result: dict[str, Any] | None = None
    applied_changes: list[dict[str, Any]] = []
    gifted_and_worn_char_ids: set[str] = set()

    # ---- Step A: Gift handling (strict Plan B split + idempotency) ----
    raw_gift = parsed.get("gift")
    if isinstance(raw_gift, dict) and _parse_bool(raw_gift.get("is_clothing_gift"), False):
        gift_name = _clean_text(raw_gift.get("name"), 32)
        gift_desc = _clean_text(raw_gift.get("description"), 300)
        if not gift_name and gift_desc:
            gift_name = _clean_text(gift_desc, 16)
        if not gift_desc and gift_name:
            gift_desc = gift_name

        if not gift_name and not gift_desc:
            logger.info("Ignoring empty clothing gift payload (room_key=%s msg=%s)", room_key, trigger_message_id)
        else:
            gift_category = _normalize_category(raw_gift.get("category"), default="outdoor")
            gift_visual_tags = _normalize_visual_tags(raw_gift.get("visual_tags"), max_chars=300)
            gift_seasons = _normalize_seasons(raw_gift.get("seasons"))
            gift_weather_tags = _normalize_weather_tags(raw_gift.get("weather_tags"))
            wear_immediately = _parse_bool(raw_gift.get("wear_immediately"), False)

            if ambiguous:
                # Plan B: NEVER auto-write to any character's wardrobe; create persistent pending gift!
                existing_pending = None
                if trigger_message_id is not None:
                    existing_pending = await db.fetchone(
                        """
                        SELECT id FROM wardrobe_pending_gifts
                        WHERE room_key = ? AND trigger_message_id = ?
                          AND COALESCE(source_upload_id, '') = COALESCE(?, '')
                        LIMIT 1
                        """,
                        (room_key, int(trigger_message_id), primary_upload_id),
                    )
                if existing_pending is not None:
                    logger.info(
                        "Skipping duplicate pending gift creation (room_key=%s msg=%s existing_id=%s)",
                        room_key,
                        trigger_message_id,
                        existing_pending["id"],
                    )
                else:
                    copied_asset = (
                        copy_chat_upload_to_wardrobe(settings, primary_upload_id)
                        if primary_upload_id
                        else None
                    )
                    gift_item_payload = {
                        "name": gift_name,
                        "category": gift_category,
                        "description": gift_desc,
                        "visual_tags": gift_visual_tags,
                        "seasons": gift_seasons,
                        "weather_tags": gift_weather_tags,
                    }
                    pending_gift_result = await create_pending_gift(
                        db,
                        room_key=room_key,
                        trigger_message_id=int(trigger_message_id or 0),
                        source_upload_id=primary_upload_id,
                        image_asset_id=copied_asset["asset_id"] if copied_asset else None,
                        image_etag=copied_asset["etag"] if copied_asset else None,
                        item=gift_item_payload,
                        candidate_char_ids=clean_char_ids,
                        wear_immediately=wear_immediately,
                    )
                    await _broadcast_ws(
                        ws_hub,
                        "wardrobe.gift_pending",
                        {**pending_gift_result, "data": dict(pending_gift_result)},
                    )
                    logger.info(
                        "Plan B pending gift created & broadcast: id=%s room_key=%s candidates=%s",
                        pending_gift_result.get("id"),
                        room_key,
                        clean_char_ids,
                    )
            else:
                # Explicit recipient(s): constrain LLM recipient_char_ids strictly inside target_char_ids
                allowed_targets = set(target_char_ids)
                llm_recipients_raw = raw_gift.get("recipient_char_ids")
                llm_recipients = [
                    str(x).strip()
                    for x in (llm_recipients_raw if isinstance(llm_recipients_raw, list) else [])
                    if str(x).strip() in allowed_targets
                ]
                final_recipients = (
                    list(dict.fromkeys(llm_recipients))
                    if (llm_recipients and attribution_reason == "explicit_multi_named")
                    else list(target_char_ids)
                )

                for cid in final_recipients:
                    # Idempotency check against duplicate (trigger_message_id, character_id, name)
                    if trigger_message_id is not None:
                        dup_row = await db.fetchone(
                            """
                            SELECT id FROM wardrobe_items
                            WHERE character_id = ? AND source = 'gift'
                              AND source_message_id = ? AND name = ?
                            LIMIT 1
                            """,
                            (cid, int(trigger_message_id), gift_name),
                        )
                        if dup_row is not None:
                            logger.info(
                                "Skipping duplicate gift item for char=%s msg=%s name=%r (existing=%s)",
                                cid,
                                trigger_message_id,
                                gift_name,
                                dup_row["id"],
                            )
                            continue

                    # Independent image copy per recipient so deleting one never affects another
                    copied_asset = (
                        copy_chat_upload_to_wardrobe(settings, primary_upload_id)
                        if primary_upload_id
                        else None
                    )
                    created_item = await create_wardrobe_item(
                        db,
                        cid,
                        name=gift_name,
                        description=gift_desc,
                        category=gift_category,
                        visual_tags=gift_visual_tags,
                        seasons=gift_seasons,
                        weather_tags=gift_weather_tags,
                        image_asset_id=copied_asset["asset_id"] if copied_asset else None,
                        image_etag=copied_asset["etag"] if copied_asset else None,
                        source="gift",
                        source_message_id=int(trigger_message_id) if trigger_message_id is not None else None,
                    )

                    worn_now = False
                    if wear_immediately:
                        gift_snap_updated_at, gift_snap_fp = outfit_snapshot_map.get(cid, ("", EMPTY_OUTFIT_FINGERPRINT))
                        wear_res = await wear_outfit_if_unchanged(
                            db,
                            cid,
                            expected_updated_at=gift_snap_updated_at,
                            expected_fingerprint=gift_snap_fp,
                            expected_world_id=expected_world_id,
                            forbid_override_if_locked=True,
                            skip_if_dressed_for_message=True,
                            wardrobe_item_id=created_item["id"],
                            source="chat_gift",
                            trigger_message_id=int(trigger_message_id) if trigger_message_id is not None else None,
                        )
                        if str(wear_res.get("status") or "applied") == "applied":
                            cur_outfit, _log = _unpack_wear_result(wear_res)
                            current_outfit_map[cid] = cur_outfit
                            outfit_snapshot_map[cid] = (
                                str(cur_outfit.get("updated_at") or "") if cur_outfit else "",
                                compute_outfit_fingerprint(cur_outfit),
                            )
                            worn_now = True
                            gifted_and_worn_char_ids.add(cid)
                            outfit_evt = {
                                "character_id": cid,
                                "current_outfit": cur_outfit,
                                "room_key": room_key,
                                "source": "chat_gift",
                            }
                            await _broadcast_ws(ws_hub, "outfit.updated", {**outfit_evt, "data": dict(outfit_evt)})
                        else:
                            logger.info(
                                "Gift saved to wardrobe but skipped wear_immediately via CAS: char=%s status=%s",
                                cid,
                                wear_res.get("status"),
                            )

                    gift_evt = {
                        "action": "gift_added",
                        "undo_item_id": created_item["id"],
                        "item_id": created_item["id"],
                        "character_id": cid,
                        "character_name": char_name_map.get(cid, cid),
                        "item_name": created_item["name"],
                        "worn_now": worn_now,
                        "room_key": room_key,
                        "item": created_item,
                    }
                    await _broadcast_ws(ws_hub, "wardrobe.updated", {**gift_evt, "data": dict(gift_evt)})
                    created_gifts.append(
                        {
                            "character_id": cid,
                            "item_id": created_item["id"],
                            "item_name": created_item["name"],
                            "worn_now": worn_now,
                        }
                    )

    # ---- Step B: Outfit change handling ----
    # Separate gift recipient ambiguity from self-reported character clothing changes:
    # in multi-character rooms / phone:group, any character whose own reply explicitly
    # describes a clothing/state change is authorized to update their OWN outfit state.
    raw_changes = parsed.get("changes")
    if isinstance(raw_changes, list) and raw_changes:
        valid_room_char_set = set(clean_char_ids)
        reply_outfit_char_ids: set[str] = set()
        for r in normalized_replies:
            rcid = r.get("character_id") or ""
            rtext = r.get("content") or ""
            if rcid in valid_room_char_set and rtext:
                r_matched, _ = needs_outfit_processing("", [rtext], False)
                if r_matched:
                    reply_outfit_char_ids.add(rcid)

        allowed_change_chars = (
            set(reply_outfit_char_ids)
            if ambiguous
            else (set(target_char_ids) | reply_outfit_char_ids)
        )
        if not allowed_change_chars:
            logger.info(
                "Skipped %d chat outfit change(s) due to ambiguous multi-char attribution (room_key=%s)",
                len(raw_changes),
                room_key,
            )
        else:
            for chg in raw_changes:
                if not isinstance(chg, dict):
                    continue
                cid = str(chg.get("character_id") or "").strip()
                if cid not in allowed_change_chars:
                    logger.info(
                        "Skipped chat outfit change for unaddressed char=%r (allowed=%s room_key=%s)",
                        cid,
                        sorted(allowed_change_chars),
                        room_key,
                    )
                    continue
                if cid in gifted_and_worn_char_ids:
                    logger.debug(
                        "Skipped redundant chat outfit change for char=%s already worn via gift",
                        cid,
                    )
                    continue

                action = str(chg.get("action") or "").strip()
                acc_text = _clean_text(chg.get("accessories_text"), 160)
                state_note = _clean_text(chg.get("state_note"), 160)
                snap_updated_at, snap_fp = outfit_snapshot_map.get(cid, ("", EMPTY_OUTFIT_FINGERPRINT))

                if action == "wear_item":
                    base_for_wear = current_outfit_map.get(cid) or {}
                    if base_for_wear.get("free_layers") and not ai_dressing_map.get(cid):
                        logger.info(
                            "Skipped legacy wear_item for char=%s: manual free outfit protected while AI dressing disabled",
                            cid,
                        )
                        continue
                    wid = str(chg.get("wardrobe_item_id") or "").strip() or None
                    item_rec = await get_wardrobe_item(db, wid) if wid else None
                    if item_rec is not None and item_rec.get("character_id") == cid:
                        same_base_item = bool(wid and wid == base_for_wear.get("wardrobe_item_id"))
                        wear_res = await wear_outfit_if_unchanged(
                            db,
                            cid,
                            expected_updated_at=snap_updated_at,
                            expected_fingerprint=snap_fp,
                            expected_world_id=expected_world_id,
                            increment_wear_count=not same_base_item,
                            forbid_override_if_locked=not same_base_item,
                            skip_if_dressed_for_message=True,
                            wardrobe_item_id=wid,
                            accessories_text=acc_text,
                            state_note=state_note,
                            source="chat_change",
                            trigger_message_id=int(trigger_message_id) if trigger_message_id is not None else None,
                        )
                    else:
                        logger.warning(
                            "wear_item referenced invalid/foreign wardrobe_item_id=%r for char=%s; trying custom_change fallback",
                            wid,
                            cid,
                        )
                        fallback_name = _clean_text(chg.get("name"), 32)
                        fallback_desc = _clean_text(chg.get("description"), 300)
                        if not fallback_name and not fallback_desc:
                            continue
                        wear_res = await wear_outfit_if_unchanged(
                            db,
                            cid,
                            expected_updated_at=snap_updated_at,
                            expected_fingerprint=snap_fp,
                            expected_world_id=expected_world_id,
                            forbid_override_if_locked=True,
                            skip_if_dressed_for_message=True,
                            name=fallback_name,
                            category=_normalize_category(chg.get("category"), default="outdoor"),
                            description=fallback_desc or fallback_name,
                            visual_tags=_normalize_visual_tags(chg.get("visual_tags"), max_chars=300),
                            accessories_text=acc_text,
                            state_note=state_note,
                            source="chat_change",
                            trigger_message_id=int(trigger_message_id) if trigger_message_id is not None else None,
                        )
                elif action == "custom_change":
                    chg_name = _clean_text(chg.get("name"), 32)
                    chg_desc = _clean_text(chg.get("description"), 300)
                    chg_vtags = _normalize_visual_tags(chg.get("visual_tags"), max_chars=300)
                    base = current_outfit_map.get(cid) or {}
                    base_state_note = str(base.get("state_note") or "")
                    has_explicit_state_clear = (
                        "state_note" in chg
                        and state_note == ""
                        and bool(base_state_note.strip())
                    )
                    if not any((chg_name, chg_desc, acc_text, state_note)) and not has_explicit_state_clear:
                        logger.debug("Skipped empty custom_change for char=%s", cid)
                        continue

                    base_name = _clean_text(base.get("name"), 32)
                    base_desc = _clean_text(base.get("description"), 300)
                    chg_wid = str(chg.get("wardrobe_item_id") or "").strip() or None
                    same_wid = bool(chg_wid and chg_wid == base.get("wardrobe_item_id"))
                    same_name = (not chg_name) or (bool(base_name) and chg_name == base_name)
                    same_desc = (not chg_desc) or (bool(base_desc) and chg_desc == base_desc)
                    # Preserve base outfit metadata/assets when only state/accessories changed
                    # or when the LLM kept the existing garment's name/description/wardrobe_item_id.
                    keep_base = bool(base) and (same_wid or (same_name and same_desc))
                    state_note_changed = ("state_note" in chg) and (state_note != base_state_note)
                    base_locked = bool(base.get("locked_by_user", False))
                    preserve_manual_free = bool(base.get("free_layers")) and not ai_dressing_map.get(cid)

                    if preserve_manual_free and not keep_base and not (state_note_changed or has_explicit_state_clear):
                        logger.info(
                            "Skipped legacy custom_change for char=%s: manual free outfit protected while AI dressing disabled",
                            cid,
                        )
                        continue

                    if keep_base or base_locked or preserve_manual_free:
                        if base_locked and not keep_base:
                            logger.info(
                                "Respecting locked_by_user on custom_change for char=%s: preserving base outfit and applying state_note update",
                                cid,
                            )
                        elif preserve_manual_free and not keep_base:
                            logger.info(
                                "Preserving manual free outfit on custom_change for char=%s while AI dressing disabled; applying state_note update only",
                                cid,
                            )
                        preserved_wid = base.get("wardrobe_item_id")
                        if preserved_wid:
                            existing_item = await get_wardrobe_item(db, str(preserved_wid), character_id=cid)
                            if existing_item is None:
                                preserved_wid = None
                        preserved_name = str(base.get("name") or "") or chg_name
                        preserved_desc = str(base.get("description") or "") or chg_desc or preserved_name
                        preserved_cat = _normalize_category(
                            base.get("category") or chg.get("category"),
                            default="outdoor",
                        )
                        preserved_vtags = str(base.get("visual_tags") or "")
                        if not base.get("free_layers"):
                            preserved_vtags = chg_vtags or preserved_vtags
                        if preserve_manual_free and not keep_base:
                            preserved_acc = str(base.get("accessories_text") or "")
                        elif acc_text:
                            preserved_acc = acc_text
                        elif state_note_changed or (base_locked and not keep_base):
                            preserved_acc = str(base.get("accessories_text") or "")
                        else:
                            preserved_acc = acc_text
                        wear_res = await wear_outfit_if_unchanged(
                            db,
                            cid,
                            expected_updated_at=snap_updated_at,
                            expected_fingerprint=snap_fp,
                            expected_world_id=expected_world_id,
                            increment_wear_count=False,
                            forbid_override_if_locked=False,
                            skip_if_dressed_for_message=True,
                            preserve_free_layers=True,
                            wardrobe_item_id=preserved_wid,
                            name=preserved_name,
                            category=preserved_cat,
                            description=preserved_desc,
                            visual_tags=preserved_vtags,
                            accessories_text=preserved_acc,
                            state_note=state_note,
                            image_asset_id=base.get("image_asset_id"),
                            image_etag=base.get("image_etag"),
                            image_style=str(base.get("image_style") or ""),
                            source="chat_change",
                            locked_by_user=base_locked,
                            trigger_message_id=int(trigger_message_id) if trigger_message_id is not None else None,
                        )
                    else:
                        # A genuine new garment: the base free layers are replaced, so no
                        # `preserve_free_layers` here. Pure state_note-only touches are
                        # handled by the branch above, which does preserve them.
                        wear_res = await wear_outfit_if_unchanged(
                            db,
                            cid,
                            expected_updated_at=snap_updated_at,
                            expected_fingerprint=snap_fp,
                            expected_world_id=expected_world_id,
                            forbid_override_if_locked=True,
                            skip_if_dressed_for_message=True,
                            wardrobe_item_id=None,
                            name=chg_name or str(base.get("name") or ""),
                            category=_normalize_category(chg.get("category"), default="outdoor"),
                            description=chg_desc or str(base.get("description") or chg_name),
                            visual_tags=chg_vtags,
                            accessories_text=acc_text,
                            state_note=state_note,
                            image_asset_id=None,
                            image_etag=None,
                            source="chat_change",
                            trigger_message_id=int(trigger_message_id) if trigger_message_id is not None else None,
                        )
                elif action == "free_change":
                    if not ai_dressing_map.get(cid):
                        logger.info("Skipped free_change for char=%s: AI dressing disabled", cid)
                        continue
                    cur_for_free = current_outfit_map.get(cid)
                    if cur_for_free and cur_for_free.get("locked_by_user"):
                        logger.info("Skipped free_change for char=%s: outfit locked by user", cid)
                        continue
                    next_layers = await _free_dressing.resolve_ai_layers(
                        db,
                        cid,
                        cur_for_free,
                        remove_slots=chg.get("remove_slots") if isinstance(chg.get("remove_slots"), list) else None,
                        restore_slots=chg.get("restore_slots") if isinstance(chg.get("restore_slots"), list) else None,
                        equip_piece_ids=(
                            chg.get("equip_piece_ids") if isinstance(chg.get("equip_piece_ids"), list) else None
                        ),
                        equip_pieces=chg.get("equip_pieces") if isinstance(chg.get("equip_pieces"), list) else None,
                    )
                    if next_layers is None:
                        logger.debug("Skipped no-op/invalid free_change for char=%s", cid)
                        continue
                    active_pieces = next_layers.active()
                    composed = _free_dressing.compose_fields(active_pieces)
                    base_free = cur_for_free or {}
                    next_name = (
                        _clean_text(chg.get("name"), 32)
                        or ("自由搭配" if active_pieces else str(base_free.get("name") or "自由搭配")[:32])
                    )
                    next_desc = (composed["description"] if composed else _free_dressing.EMPTY_NOTE)
                    next_vtags = (composed["visual_tags"] if composed else "")
                    next_cat = _normalize_category(
                        chg.get("category") or base_free.get("category") or "outdoor",
                        default="outdoor",
                    )
                    next_state_note = state_note if active_pieces else _free_dressing.EMPTY_NOTE
                    wear_res = await wear_outfit_if_unchanged(
                        db,
                        cid,
                        expected_updated_at=snap_updated_at,
                        expected_fingerprint=snap_fp,
                        expected_world_id=expected_world_id,
                        increment_wear_count=False,
                        forbid_override_if_locked=True,
                        skip_if_dressed_for_message=True,
                        free_layers=next_layers.model_dump(),
                        wardrobe_item_id=None,
                        name=next_name,
                        category=next_cat,
                        description=next_desc,
                        visual_tags=next_vtags,
                        accessories_text=acc_text if "accessories_text" in chg else str(base_free.get("accessories_text") or ""),
                        state_note=next_state_note,
                        image_asset_id=None,
                        image_etag=None,
                        image_style="",
                        source="chat_change",
                        trigger_message_id=int(trigger_message_id) if trigger_message_id is not None else None,
                    )
                else:
                    logger.warning("Ignored unknown outfit change action=%r for char=%s", action, cid)
                    continue

                if str(wear_res.get("status") or "applied") != "applied":
                    logger.info(
                        "Skipped stale/locked chat outfit write via CAS: char=%s action=%s status=%s",
                        cid,
                        action,
                        wear_res.get("status"),
                    )
                    continue

                cur_outfit, _log = _unpack_wear_result(wear_res)
                current_outfit_map[cid] = cur_outfit
                outfit_snapshot_map[cid] = (
                    str(cur_outfit.get("updated_at") or "") if cur_outfit else "",
                    compute_outfit_fingerprint(cur_outfit),
                )
                outfit_evt = {
                    "character_id": cid,
                    "current_outfit": cur_outfit,
                    "room_key": room_key,
                    "source": "chat_change",
                }
                await _broadcast_ws(ws_hub, "outfit.updated", {**outfit_evt, "data": dict(outfit_evt)})
                applied_changes.append(
                    {
                        "character_id": cid,
                        "action": action,
                        "current_outfit": cur_outfit,
                    }
                )

    return {
        "processed": True,
        "gate_reason": gate_reason,
        "route_used": route_used,
        "photo_lookback_used": lookback_used,
        "image_count": len(effective_images),
        "ambiguous": ambiguous,
        "attribution_reason": attribution_reason,
        "target_char_ids": target_char_ids,
        "changes": applied_changes,
        "gifts": created_gifts,
        "pending_gift": pending_gift_result,
        "trace_id": trace_id,
    }
