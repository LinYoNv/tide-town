"""Image generation service: encrypted multi-backend config, generation orchestration,
atomic asset storage, weak ETag serving, and pinned-safe LRU cache eviction."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import logging
import math
import os
import re
import secrets as py_secrets
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from app.chat.timeline_service import detect_image_magic
from app.config import AppError, Settings
from app.db.crypto import SecretManager, mask_secret_tail
try:
    from app.db.database import Database, get_world_switch_generation, utc_now_iso
except ImportError:  # pragma: no cover - defensive fallback
    from app.db.database import Database, utc_now_iso

    def get_world_switch_generation(db: Any) -> int:
        getter = getattr(db, "get_world_switch_generation", None)
        if callable(getter):
            try:
                return int(getter())
            except Exception:  # noqa: BLE001
                return 0
        return 0
from app.image_gen import moss_image as _moss_image_mod
from app.image_gen.base import ImageGenError, ImageGenProvider
from app.image_gen.gpt_image import GptImageProvider
from app.image_gen.moss_image import MossImageProvider
from app.image_gen.nai_native import NaiNativeProvider, clear_v5_caption_capability_cache
from app.image_gen.sta1n import Sta1nProvider
from app.image_gen.types import (
    ARTIST_PRESET_MAP,
    ARTIST_SLOT_ARTISTS_MAX_LEN,
    DEFAULT_ARTIST_PRESET_SLOT_IDS,
    DEFAULT_ARTIST_PRESETS,
    DEFAULT_GPT_IMAGE_BASE_URL,
    DEFAULT_MOSS_BASE_URL,
    DEFAULT_MOSS_MODEL,
    DEFAULT_MOSS_QUALITY,
    DEFAULT_MOSS_SIZE,
    DEFAULT_NAI_BASE_URL,
    DEFAULT_NEGATIVE_PROMPT,
    GPT_IMAGE_API_MODES,
    GPT_IMAGE_BACKGROUNDS,
    GPT_IMAGE_MODELS,
    GPT_IMAGE_OUTPUT_FORMATS,
    GPT_IMAGE_QUALITIES,
    GPT_IMAGE_SIZES,
    IMAGE_GEN_BACKENDS,
    MOSS_CFG_MAX,
    MOSS_CFG_MIN,
    MOSS_DETAIL_MAX,
    MOSS_DETAIL_MIN,
    MOSS_EDIT_STRENGTH_MAX,
    MOSS_MAX_NEGATIVE_CHARS,
    MOSS_MAX_SEED,
    MOSS_MODELS,
    MOSS_NEGATIVE_PRESETS,
    MOSS_QUALITIES,
    MOSS_QUALITY_PRESETS,
    MOSS_QUICK_BASE_URLS,
    MOSS_SAMPLERS,
    MOSS_SCHEDULERS,
    MOSS_SHIFT_MAX,
    MOSS_SHIFT_MIN,
    MOSS_SIZE_PRESETS,
    MOSS_STEPS_MAX,
    MOSS_STEPS_MIN,
    NAI_CHAR_REF_DEFAULT_FIDELITY,
    NAI_CHAR_REF_DEFAULT_STRENGTH,
    NAI_CHAR_REF_FIDELITY_MAX,
    NAI_CHAR_REF_FIDELITY_MIN,
    NAI_CHAR_REF_STRENGTH_MAX,
    NAI_CHAR_REF_STRENGTH_MIN,
    NAI_MODELS,
    NAI_NOISE_SCHEDULES,
    NAI_PROTOCOL_MODES,
    NAI_QUICK_BASE_URLS,
    NAI_RESOLUTION_PRESETS,
    NAI_SAMPLERS,
    STA1N_MODELS,
    STA1N_SIZE_TIERS,
    ImageGenRequest,
    ReferenceImageSpec,
    build_default_artist_slots,
    evaluate_moss_sampling_budget,
    extract_image_dimensions,
    normalize_artist_slots,
    normalize_moss_loras,
    normalize_moss_post,
    normalize_prompt,
    resolve_artist_tags,
    resolve_default_sta1n_base_url,
    validate_moss_size,
)
from app.tts.fish_audio import normalize_proxy_url, redact_proxy_url

logger = logging.getLogger(__name__)

IMAGE_GEN_CONFIG_KEY = "image_gen_config"
DEFAULT_IMAGE_GEN_PROXY_URL = ""

CACHE_MAX_MB_MIN = 64
CACHE_MAX_MB_MAX = 4096
REQUEST_TIMEOUT_MIN = 15
REQUEST_TIMEOUT_MAX = 900
NAI_STEPS_MIN = 1
NAI_STEPS_MAX = 50
NAI_SCALE_MIN = 0.0
NAI_SCALE_MAX = 20.0
NAI_CFG_RESCALE_MIN = 0.0
NAI_CFG_RESCALE_MAX = 1.0
NAI_SEED_MIN = -1
NAI_SEED_MAX = 2**32 - 1
MOSS_GROUP_MAX_LEN = 80
MOSS_CATALOG_VERSION_MAX_LEN = 128

_MOSS_NULLABLE_NUMERIC_KEYS: tuple[str, ...] = (
    "steps",
    "cfg",
    "shift",
    "detail_amount",
    "edit_strength",
)

_TRUSTED_STARBRIDGE_HTTPS_ORIGINS: frozenset[tuple[str, str, int]] = frozenset(
    {
        ("https", "api.starbridge.zone", 443),
        ("https", "aiapi.starbridge.zone", 443),
        ("https", "ai-api.starbridge.zone", 443),
    }
)

_SAFE_ASSET_ID_RE = re.compile(r"^gen_[A-Za-z0-9_-]{8,48}$")
_RESOLUTION_RE = re.compile(r"^(\d{2,4})[xX](\d{2,4})$")

_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}

_NAI_SHARED_FIELDS: tuple[str, ...] = (
    "artist_preset",
    "custom_artist",
    "negative_prompt",
    "resolution",
    "steps",
    "scale",
    "cfg_rescale",
    "sampler",
    "noise_schedule",
    "seed",
)

_CHAR_REF_META_KEYS: tuple[str, ...] = (
    "char_reference_requested",
    "char_reference_used",
    "char_reference_count",
    "char_reference_mode",
    "char_reference_degraded",
    "char_reference_degrade_reason",
    "char_reference_padded_size",
    "char_reference_strength",
    "char_ref_roles",
    "char_ref_sources",
    "v5_caption_degraded",
    "char_captions_count",
    "user_reference_included",
    "user_reference_dropped_on_400",
)


def _parse_params_json_safe(raw: Any, *, asset_id: str = "") -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        logger.warning("Corrupted params_json on generated_images.id=%s", asset_id)
        return {}


def _extract_char_ref_status(meta: Any) -> dict[str, Any]:
    """Extract normalized character-reference status fields from provider meta or stored params_json."""
    src = meta if isinstance(meta, dict) else {}
    raw_used = src.get("char_reference_used")
    char_ref_used: bool | None = bool(raw_used) if isinstance(raw_used, bool) else None

    raw_degraded = src.get("char_reference_degraded")
    char_ref_degraded = bool(raw_degraded) if isinstance(raw_degraded, bool) else False

    raw_mode = src.get("char_reference_mode")
    char_ref_mode = raw_mode.strip() if isinstance(raw_mode, str) and raw_mode.strip() else None

    raw_reason = src.get("char_reference_degrade_reason")
    char_ref_degrade_reason = (
        raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
    )

    raw_padded = src.get("char_reference_padded_size")
    char_ref_padded_size = (
        raw_padded.strip() if isinstance(raw_padded, str) and raw_padded.strip() else None
    )

    raw_count = src.get("char_reference_count")
    char_ref_count: int | None = (
        int(raw_count)
        if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count >= 0
        else None
    )

    raw_user_ref = src.get("user_reference_included")
    user_ref_included = bool(raw_user_ref) if isinstance(raw_user_ref, bool) else False

    raw_user_ref_dropped = src.get("user_reference_dropped_on_400")
    user_ref_dropped_on_400 = (
        bool(raw_user_ref_dropped) if isinstance(raw_user_ref_dropped, bool) else False
    )

    raw_ref_roles = src.get("char_ref_roles")
    char_ref_roles: list[str] = (
        [str(role) for role in raw_ref_roles if isinstance(role, str)]
        if isinstance(raw_ref_roles, list)
        else []
    )

    raw_ref_sources = src.get("char_ref_sources")
    char_ref_sources: list[str] = (
        [str(source) for source in raw_ref_sources if isinstance(source, str)]
        if isinstance(raw_ref_sources, list)
        else []
    )

    raw_v5_caption_degraded = src.get("v5_caption_degraded")
    v5_caption_degraded = (
        bool(raw_v5_caption_degraded) if isinstance(raw_v5_caption_degraded, bool) else False
    )

    return {
        "char_reference_used": char_ref_used,
        "char_reference_count": char_ref_count,
        "char_reference_degraded": char_ref_degraded,
        "char_reference_mode": char_ref_mode,
        "char_reference_degrade_reason": char_ref_degrade_reason,
        "char_reference_padded_size": char_ref_padded_size,
        "char_ref_roles": char_ref_roles,
        "char_ref_sources": char_ref_sources,
        "v5_caption_degraded": v5_caption_degraded,
        "user_reference_included": user_ref_included,
        "user_reference_dropped_on_400": user_ref_dropped_on_400,
    }


class ImageGenConfigError(ImageGenError):
    """Configuration or missing-credential error mapped directly to HTTP 400."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "ERR_IMAGE_GEN_NOT_CONFIGURED",
        detail: Any = None,
    ) -> None:
        super().__init__(
            code=code,
            message=message,
            status_code=400,
            safe_to_failover=False,
            detail=detail,
        )


class GeneratedImageResponse(dict[str, Any]):
    """JSON-serializable dict response with attribute access for cross-service callers."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def default_image_gen_config() -> dict[str, Any]:
    """Return a fresh copy of the full default image generation configuration."""
    return {
        "enabled": False,
        "active_backend": "sta1n",
        "cache_max_mb": 1024,
        "request_timeout": 180,
        "sta1n": {
            "base_url": resolve_default_sta1n_base_url(),
            "token_enc": "",
            "model": "nai-diffusion-4-5-full",
            "size_tier": "竖图",
            "bypass_system_proxy": True,
        },
        "nai_native": {
            "base_url": DEFAULT_NAI_BASE_URL,
            "api_key_enc": "",
            "model": "nai-diffusion-4-5-full",
            "protocol_mode": "native_ai",
            "proxy_url": DEFAULT_IMAGE_GEN_PROXY_URL,
            "enable_fallback": False,
            "backup_base_url": "",
            "backup_api_key_enc": "",
            "enable_char_reference": True,
            "enable_user_char_reference": False,
            "char_reference_strength": NAI_CHAR_REF_DEFAULT_STRENGTH,
            "char_reference_fidelity": NAI_CHAR_REF_DEFAULT_FIDELITY,
        },
        "gpt_image": {
            "base_url": DEFAULT_GPT_IMAGE_BASE_URL,
            "api_key_enc": "",
            "model": "gpt-image-1",
            "api_mode": "images_api",
            "size": "1024x1024",
            "quality": "auto",
            "output_format": "png",
            "background": "auto",
            "proxy_url": DEFAULT_IMAGE_GEN_PROXY_URL,
        },
        "moss_image": {
            "base_url": DEFAULT_MOSS_BASE_URL,
            "api_key_enc": "",
            "model": DEFAULT_MOSS_MODEL,
            "group": "",
            "size": DEFAULT_MOSS_SIZE,
            "quality": DEFAULT_MOSS_QUALITY,
            "quality_preset": "none",
            "negative_preset": "none",
            "negative_prompt": "",
            "seed": -1,
            "steps": None,
            "cfg": None,
            "shift": None,
            "sampler": "",
            "scheduler": "",
            "detail_amount": None,
            "post": {},
            "edit_strength": None,
            "auto_high_on_edit": True,
            "enable_char_reference": True,
            "enable_user_char_reference": False,
            "loras": [],
            "lora_catalog_version": "",
            "proxy_url": DEFAULT_IMAGE_GEN_PROXY_URL,
        },
        "enable_artist_slots": True,
        "artist_slots": build_default_artist_slots(),
        "active_artist_slot": "1",
        "artist_preset": "kr_fresh",
        "custom_artist": "",
        "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
        "resolution": "832x1216",
        "steps": 24,
        "scale": 6.0,
        "cfg_rescale": 1.0,
        "sampler": "k_dpmpp_2m_sde",
        "noise_schedule": "karras",
        "seed": -1,
    }


def _parse_iso_ns(iso_str: str | None) -> int:
    if not iso_str:
        return 0
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return int(dt.timestamp() * 1_000_000_000)
    except Exception:
        return 0


def _validate_http_url(value: Any, *, field_label: str, allow_empty: bool = False) -> str:
    if value is None:
        if allow_empty:
            return ""
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{field_label} 不能为空", status_code=400)
    if not isinstance(value, str):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{field_label} 必须为字符串", status_code=400)
    cleaned = value.strip().rstrip("/")
    if not cleaned:
        if allow_empty:
            return ""
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{field_label} 不能为空", status_code=400)
    if any(ch.isspace() for ch in cleaned):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{field_label} 不能包含空白字符", status_code=400)
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"{field_label} 必须为有效的 http:// 或 https:// 地址",
            status_code=400,
        )
    return cleaned


def _validate_proxy_url(value: Any) -> str:
    try:
        return normalize_proxy_url("" if value is None else value)
    except ValueError as exc:
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", str(exc), status_code=400) from exc


def _validate_int_range(value: Any, *, lo: int, hi: int, label: str) -> int:
    if isinstance(value, bool):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 必须为整数", status_code=400)
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("non-integer float")
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 必须为整数", status_code=400) from exc
    if not (lo <= parsed <= hi):
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"{label} 必须在 {lo} 到 {hi} 之间",
            status_code=400,
        )
    return parsed


def _validate_float_range(value: Any, *, lo: float, hi: float, label: str) -> float:
    if isinstance(value, bool):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 必须为数值", status_code=400)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 必须为数值", status_code=400) from exc
    if not math.isfinite(parsed) or not (lo <= parsed <= hi):
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"{label} 必须在 {lo} 到 {hi} 之间",
            status_code=400,
        )
    return parsed


def _validate_model_name(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 必须为字符串", status_code=400)
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 120:
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 不能为空且长度不超过 120 字符", status_code=400)
    return cleaned


def _validate_choice(value: Any, allowed: tuple[str, ...], *, label: str) -> str:
    if not isinstance(value, str):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 必须为字符串", status_code=400)
    cleaned = value.strip()
    if cleaned not in allowed:
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"不支持的 {label}：{value}",
            status_code=400,
            detail={"allowed": list(allowed)},
        )
    return cleaned


def _validate_resolution(value: Any) -> str:
    if not isinstance(value, str):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "分辨率格式无效，示例：832x1216", status_code=400)
    cleaned = value.strip()
    match = _RESOLUTION_RE.fullmatch(cleaned)
    if not match:
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"分辨率格式无效（需为 宽x高，如 832x1216）：{value}",
            status_code=400,
        )
    width = int(match.group(1))
    height = int(match.group(2))
    if not (64 <= width <= 4096 and 64 <= height <= 4096):
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            "分辨率宽高均需在 64 到 4096 之间",
            status_code=400,
        )
    return f"{width}x{height}"


def _parse_resolution_safe(resolution: str) -> tuple[int, int]:
    match = _RESOLUTION_RE.fullmatch((resolution or "").strip())
    if not match:
        return 832, 1216
    return int(match.group(1)), int(match.group(2))


def _validate_gpt_size(value: Any) -> str:
    if not isinstance(value, str):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "GPT Image 尺寸必须为字符串", status_code=400)
    cleaned = value.strip().lower()
    if cleaned == "auto" or cleaned in GPT_IMAGE_SIZES:
        return cleaned
    match = _RESOLUTION_RE.fullmatch(cleaned)
    if match:
        width = int(match.group(1))
        height = int(match.group(2))
        if 256 <= width <= 4096 and 256 <= height <= 4096:
            return f"{width}x{height}"
    raise AppError(
        "ERR_IMAGE_GEN_INVALID_CONFIG",
        f"不支持的 GPT Image 尺寸：{value}",
        status_code=400,
        detail={"allowed": list(GPT_IMAGE_SIZES)},
    )


def _validate_artist_preset(value: Any) -> str:
    if not isinstance(value, str):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "画师串预设必须为字符串", status_code=400)
    cleaned = value.strip()
    allowed = set(ARTIST_PRESET_MAP.keys()) | {"custom", "none"}
    if cleaned not in allowed:
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"不支持的画师串预设：{value}",
            status_code=400,
            detail={"allowed": sorted(allowed)},
        )
    return cleaned


def _normalize_http_origin(url: str) -> tuple[str, str, int] | None:
    """Normalize an HTTP(S) URL to ``(scheme, hostname, port)`` or ``None`` if invalid."""
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    resolved_port = port if port is not None else (443 if scheme == "https" else 80)
    return (scheme, parsed.hostname.lower().rstrip("."), resolved_port)


def _is_same_or_trusted_moss_origin(saved_url: str, target_url: str) -> bool:
    """Return True iff ``target_url`` shares the same origin as ``saved_url`` or both belong to
    the official Starbridge HTTPS route aliases (allowing safe reuse of a saved MOSS API key)."""
    saved_origin = _normalize_http_origin(saved_url)
    target_origin = _normalize_http_origin(target_url)
    if saved_origin is None or target_origin is None:
        return False
    if saved_origin == target_origin:
        return True
    return (
        saved_origin in _TRUSTED_STARBRIDGE_HTTPS_ORIGINS
        and target_origin in _TRUSTED_STARBRIDGE_HTTPS_ORIGINS
    )


def _validate_moss_group(value: Any) -> str:
    if not isinstance(value, str):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "MOSS 分组 group 必须为字符串", status_code=400)
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            "MOSS 分组 group 不能包含换行符或控制字符",
            status_code=400,
        )
    cleaned = value.strip()
    if len(cleaned) > MOSS_GROUP_MAX_LEN:
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"MOSS 分组 group 长度不能超过 {MOSS_GROUP_MAX_LEN} 字符",
            status_code=400,
        )
    return cleaned


def _validate_moss_catalog_version(value: Any) -> str:
    if not isinstance(value, str):
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            "MOSS LoRA 目录版本 lora_catalog_version 必须为字符串",
            status_code=400,
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            "MOSS LoRA 目录版本不能包含换行符或控制字符",
            status_code=400,
        )
    cleaned = value.strip()
    if len(cleaned) > MOSS_CATALOG_VERSION_MAX_LEN:
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"MOSS LoRA 目录版本长度不能超过 {MOSS_CATALOG_VERSION_MAX_LEN} 字符",
            status_code=400,
        )
    return cleaned


def _validate_optional_moss_int(value: Any, *, lo: int, hi: int, label: str) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _validate_int_range(value, lo=lo, hi=hi, label=label)


def _validate_optional_moss_float(
    value: Any,
    *,
    lo: float,
    hi: float,
    label: str,
    exclusive_min: bool = False,
) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 必须为数值", status_code=400)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", f"{label} 必须为数值", status_code=400) from exc
    too_low = (parsed <= lo) if exclusive_min else (parsed < lo)
    if not math.isfinite(parsed) or too_low or parsed > hi:
        bound_desc = f"({lo:g}, {hi:g}]" if exclusive_min else f"[{lo:g}, {hi:g}]"
        raise AppError(
            "ERR_IMAGE_GEN_INVALID_CONFIG",
            f"{label} 必须在 {bound_desc} 范围内",
            status_code=400,
        )
    return round(parsed, 4)


def _coerce_stored_optional_int(value: Any, *, lo: int, hi: int, label: str) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        logger.warning("Invalid stored %s=%r (bool); falling back to None", label, value)
        return None
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("non-integer float")
        parsed = int(value)
    except (TypeError, ValueError):
        logger.warning("Invalid stored %s=%r; falling back to None", label, value)
        return None
    if not (lo <= parsed <= hi):
        logger.warning("Out-of-range stored %s=%r; falling back to None", label, value)
        return None
    return parsed


def _coerce_stored_optional_float(
    value: Any,
    *,
    lo: float,
    hi: float,
    label: str,
    exclusive_min: bool = False,
) -> float | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        logger.warning("Invalid stored %s=%r (bool); falling back to None", label, value)
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        logger.warning("Invalid stored %s=%r; falling back to None", label, value)
        return None
    too_low = (parsed <= lo) if exclusive_min else (parsed < lo)
    if not math.isfinite(parsed) or too_low or parsed > hi:
        logger.warning("Out-of-range stored %s=%r; falling back to None", label, value)
        return None
    return round(parsed, 4)


def _find_active_artist_slot(
    slots: list[dict[str, str]],
    active_id: str,
) -> dict[str, str] | None:
    if not slots:
        return None
    target = (active_id or "").strip()
    for slot in slots:
        if slot["id"] == target:
            return slot
    return slots[0]


def _has_explicit_model_override(overrides: dict[str, Any], backend: str) -> bool:
    if overrides.get("model") is not None:
        return True
    sec = overrides.get(backend)
    return isinstance(sec, dict) and sec.get("model") is not None


def _normalize_stored_config(stored: dict[str, Any] | None) -> dict[str, Any]:
    """Merge persisted ``image_gen_config`` with defaults and smoothly migrate legacy configs."""
    merged = default_image_gen_config()
    if not isinstance(stored, dict):
        return merged

    for top_key in ("enabled", "active_backend", "cache_max_mb", "request_timeout", *_NAI_SHARED_FIELDS):
        if top_key in stored and stored[top_key] is not None:
            merged[top_key] = stored[top_key]

    for section in ("sta1n", "nai_native", "gpt_image", "moss_image"):
        raw_sec = stored.get(section)
        if isinstance(raw_sec, dict):
            target_sec = merged[section]
            for key in list(target_sec.keys()):
                if key not in raw_sec:
                    continue
                if section == "moss_image" and key in _MOSS_NULLABLE_NUMERIC_KEYS:
                    target_sec[key] = raw_sec[key]
                elif raw_sec[key] is not None:
                    target_sec[key] = raw_sec[key]

    if not str(merged["sta1n"].get("base_url") or "").strip():
        merged["sta1n"]["base_url"] = resolve_default_sta1n_base_url()

    merged["enabled"] = bool(merged["enabled"])
    if str(merged.get("active_backend") or "") not in IMAGE_GEN_BACKENDS:
        merged["active_backend"] = "sta1n"
    try:
        cache_mb = int(merged["cache_max_mb"])
        merged["cache_max_mb"] = max(CACHE_MAX_MB_MIN, min(CACHE_MAX_MB_MAX, cache_mb))
    except (TypeError, ValueError):
        merged["cache_max_mb"] = 1024
    try:
        timeout_s = int(merged["request_timeout"])
        merged["request_timeout"] = max(REQUEST_TIMEOUT_MIN, min(REQUEST_TIMEOUT_MAX, timeout_s))
    except (TypeError, ValueError):
        merged["request_timeout"] = 180

    merged["sta1n"]["bypass_system_proxy"] = bool(merged["sta1n"].get("bypass_system_proxy", True))
    merged["nai_native"]["enable_fallback"] = bool(merged["nai_native"].get("enable_fallback", False))
    merged["nai_native"]["enable_char_reference"] = bool(
        merged["nai_native"].get("enable_char_reference", True)
    )
    merged["nai_native"]["enable_user_char_reference"] = bool(
        merged["nai_native"].get("enable_user_char_reference", False)
    )
    try:
        ref_strength = float(merged["nai_native"].get("char_reference_strength", NAI_CHAR_REF_DEFAULT_STRENGTH))
        if not math.isfinite(ref_strength):
            raise ValueError("non-finite")
        merged["nai_native"]["char_reference_strength"] = max(
            NAI_CHAR_REF_STRENGTH_MIN, min(NAI_CHAR_REF_STRENGTH_MAX, ref_strength)
        )
    except (TypeError, ValueError):
        merged["nai_native"]["char_reference_strength"] = NAI_CHAR_REF_DEFAULT_STRENGTH
    try:
        ref_fidelity = float(merged["nai_native"].get("char_reference_fidelity", NAI_CHAR_REF_DEFAULT_FIDELITY))
        if not math.isfinite(ref_fidelity):
            raise ValueError("non-finite")
        merged["nai_native"]["char_reference_fidelity"] = max(
            NAI_CHAR_REF_FIDELITY_MIN, min(NAI_CHAR_REF_FIDELITY_MAX, ref_fidelity)
        )
    except (TypeError, ValueError):
        merged["nai_native"]["char_reference_fidelity"] = NAI_CHAR_REF_DEFAULT_FIDELITY

    moss_sec = merged["moss_image"]
    moss_sec["base_url"] = (
        str(moss_sec.get("base_url") or "").strip().rstrip("/") or DEFAULT_MOSS_BASE_URL
    )
    moss_sec["api_key_enc"] = str(moss_sec.get("api_key_enc") or "")
    moss_sec["model"] = str(moss_sec.get("model") or "").strip() or DEFAULT_MOSS_MODEL
    raw_moss_group = moss_sec.get("group")
    if isinstance(raw_moss_group, str) and not any(
        ord(ch) < 32 or ord(ch) == 127 for ch in raw_moss_group
    ):
        moss_sec["group"] = raw_moss_group.strip()[:MOSS_GROUP_MAX_LEN]
    else:
        if raw_moss_group not in (None, ""):
            logger.warning("Invalid stored image_gen_config.moss_image.group; falling back to empty")
        moss_sec["group"] = ""
    try:
        norm_moss_size, _, _ = validate_moss_size(str(moss_sec.get("size") or DEFAULT_MOSS_SIZE))
        moss_sec["size"] = norm_moss_size
    except ValueError:
        logger.warning(
            "Invalid stored image_gen_config.moss_image.size=%r; falling back to %s",
            moss_sec.get("size"),
            DEFAULT_MOSS_SIZE,
        )
        moss_sec["size"] = DEFAULT_MOSS_SIZE
    moss_quality = str(moss_sec.get("quality") or DEFAULT_MOSS_QUALITY).strip().lower()
    if moss_quality == "auto":
        moss_quality = DEFAULT_MOSS_QUALITY
    if moss_quality not in MOSS_QUALITIES:
        logger.warning(
            "Invalid stored image_gen_config.moss_image.quality=%r; falling back to %s",
            moss_sec.get("quality"),
            DEFAULT_MOSS_QUALITY,
        )
        moss_quality = DEFAULT_MOSS_QUALITY
    moss_sec["quality"] = moss_quality
    moss_qp = str(moss_sec.get("quality_preset") or "none").strip().lower()
    if moss_qp not in MOSS_QUALITY_PRESETS:
        logger.warning(
            "Invalid stored image_gen_config.moss_image.quality_preset=%r; falling back to 'none'",
            moss_sec.get("quality_preset"),
        )
        moss_qp = "none"
    moss_sec["quality_preset"] = moss_qp
    moss_np = str(moss_sec.get("negative_preset") or "none").strip().lower()
    if moss_np not in MOSS_NEGATIVE_PRESETS:
        logger.warning(
            "Invalid stored image_gen_config.moss_image.negative_preset=%r; falling back to 'none'",
            moss_sec.get("negative_preset"),
        )
        moss_np = "none"
    moss_sec["negative_preset"] = moss_np
    raw_moss_neg = moss_sec.get("negative_prompt")
    if isinstance(raw_moss_neg, str):
        moss_sec["negative_prompt"] = raw_moss_neg
    else:
        if raw_moss_neg is not None:
            logger.warning("Invalid stored image_gen_config.moss_image.negative_prompt; falling back to empty")
        moss_sec["negative_prompt"] = ""
    raw_moss_seed = moss_sec.get("seed", -1)
    if isinstance(raw_moss_seed, bool):
        logger.warning("Invalid stored image_gen_config.moss_image.seed (bool); falling back to -1")
        moss_sec["seed"] = -1
    else:
        try:
            parsed_moss_seed = int(raw_moss_seed)
            if -1 <= parsed_moss_seed <= MOSS_MAX_SEED:
                moss_sec["seed"] = parsed_moss_seed
            else:
                logger.warning(
                    "Out-of-range stored image_gen_config.moss_image.seed=%r; falling back to -1",
                    raw_moss_seed,
                )
                moss_sec["seed"] = -1
        except (TypeError, ValueError):
            logger.warning("Invalid stored image_gen_config.moss_image.seed=%r; falling back to -1", raw_moss_seed)
            moss_sec["seed"] = -1
    moss_sec["steps"] = _coerce_stored_optional_int(
        moss_sec.get("steps"),
        lo=MOSS_STEPS_MIN,
        hi=MOSS_STEPS_MAX,
        label="moss_image.steps",
    )
    moss_sec["cfg"] = _coerce_stored_optional_float(
        moss_sec.get("cfg"),
        lo=MOSS_CFG_MIN,
        hi=MOSS_CFG_MAX,
        label="moss_image.cfg",
    )
    moss_sec["shift"] = _coerce_stored_optional_float(
        moss_sec.get("shift"),
        lo=MOSS_SHIFT_MIN,
        hi=MOSS_SHIFT_MAX,
        label="moss_image.shift",
    )
    moss_sampler = str(moss_sec.get("sampler") or "").strip()
    if moss_sampler and moss_sampler not in MOSS_SAMPLERS:
        logger.warning(
            "Invalid stored image_gen_config.moss_image.sampler=%r; falling back to empty",
            moss_sampler,
        )
        moss_sampler = ""
    moss_sec["sampler"] = moss_sampler
    moss_scheduler = str(moss_sec.get("scheduler") or "").strip()
    if moss_scheduler and moss_scheduler not in MOSS_SCHEDULERS:
        logger.warning(
            "Invalid stored image_gen_config.moss_image.scheduler=%r; falling back to empty",
            moss_scheduler,
        )
        moss_scheduler = ""
    moss_sec["scheduler"] = moss_scheduler
    moss_sec["detail_amount"] = _coerce_stored_optional_float(
        moss_sec.get("detail_amount"),
        lo=MOSS_DETAIL_MIN,
        hi=MOSS_DETAIL_MAX,
        label="moss_image.detail_amount",
    )
    try:
        moss_sec["post"] = normalize_moss_post(moss_sec.get("post"))
    except ValueError as exc:
        logger.warning("Invalid stored image_gen_config.moss_image.post (%s); falling back to {}", exc)
        moss_sec["post"] = {}
    moss_sec["edit_strength"] = _coerce_stored_optional_float(
        moss_sec.get("edit_strength"),
        lo=0.0,
        hi=MOSS_EDIT_STRENGTH_MAX,
        label="moss_image.edit_strength",
        exclusive_min=True,
    )
    moss_sec["auto_high_on_edit"] = bool(moss_sec.get("auto_high_on_edit", True))
    moss_sec["enable_char_reference"] = bool(moss_sec.get("enable_char_reference", True))
    moss_sec["enable_user_char_reference"] = bool(moss_sec.get("enable_user_char_reference", False))
    try:
        moss_sec["loras"] = normalize_moss_loras(moss_sec.get("loras"), strict_single_edit=False)
    except ValueError as exc:
        logger.warning("Invalid stored image_gen_config.moss_image.loras (%s); falling back to []", exc)
        moss_sec["loras"] = []
    raw_catalog_ver = moss_sec.get("lora_catalog_version")
    if isinstance(raw_catalog_ver, str) and not any(
        ord(ch) < 32 or ord(ch) == 127 for ch in raw_catalog_ver
    ):
        moss_sec["lora_catalog_version"] = raw_catalog_ver.strip()[:MOSS_CATALOG_VERSION_MAX_LEN]
    else:
        moss_sec["lora_catalog_version"] = ""

    for section in ("nai_native", "gpt_image", "moss_image"):
        raw_proxy = merged[section].get("proxy_url")
        if raw_proxy is None:
            merged[section]["proxy_url"] = ""
        else:
            try:
                merged[section]["proxy_url"] = normalize_proxy_url(str(raw_proxy))
            except ValueError:
                logger.warning(
                    "Invalid stored image_gen_config.%s.proxy_url (%s); falling back to direct",
                    section,
                    redact_proxy_url(str(raw_proxy)),
                )
                merged[section]["proxy_url"] = ""

    merged["steps"] = int(merged.get("steps", 24))
    merged["scale"] = float(merged.get("scale", 6.0))
    merged["cfg_rescale"] = float(merged.get("cfg_rescale", 1.0))
    merged["seed"] = int(merged.get("seed", -1))

    if "enable_artist_slots" in stored and stored["enable_artist_slots"] is not None:
        merged["enable_artist_slots"] = bool(stored["enable_artist_slots"])

    raw_slots = stored.get("artist_slots")
    raw_active_slot = (
        str(stored["active_artist_slot"]).strip()
        if stored.get("active_artist_slot") is not None
        else ""
    )

    if raw_slots is None:
        migrated_slots = build_default_artist_slots()
        legacy_preset = str(merged.get("artist_preset") or "").strip()
        legacy_custom = str(merged.get("custom_artist") or "")
        migrated_active = "1"

        if legacy_preset == "custom" and legacy_custom.strip():
            migrated_artists = legacy_custom
            if len(migrated_artists) > ARTIST_SLOT_ARTISTS_MAX_LEN:
                logger.warning(
                    "Legacy custom_artist length (%d) exceeds slot limit (%d); truncating for migrated slot",
                    len(migrated_artists),
                    ARTIST_SLOT_ARTISTS_MAX_LEN,
                )
                migrated_artists = migrated_artists[:ARTIST_SLOT_ARTISTS_MAX_LEN]
            migrated_slots.append(
                {
                    "id": "custom",
                    "name": "自定义画风",
                    "model": "",
                    "artists": migrated_artists,
                }
            )
            migrated_active = "custom"
        elif legacy_preset in DEFAULT_ARTIST_PRESET_SLOT_IDS:
            migrated_active = DEFAULT_ARTIST_PRESET_SLOT_IDS[legacy_preset]

        merged["artist_slots"] = migrated_slots
        valid_ids = {slot["id"] for slot in migrated_slots}
        if raw_active_slot and raw_active_slot in valid_ids:
            merged["active_artist_slot"] = raw_active_slot
        elif migrated_active in valid_ids:
            merged["active_artist_slot"] = migrated_active
        else:
            merged["active_artist_slot"] = migrated_slots[0]["id"]
    else:
        try:
            normalized_slots = normalize_artist_slots(raw_slots)
        except ValueError as exc:
            logger.warning(
                "Invalid stored image_gen_config.artist_slots (%s); falling back to default 6 slots",
                exc,
            )
            normalized_slots = build_default_artist_slots()
        merged["artist_slots"] = normalized_slots
        valid_ids = {slot["id"] for slot in normalized_slots}
        if raw_active_slot in valid_ids:
            merged["active_artist_slot"] = raw_active_slot
        else:
            if raw_active_slot:
                logger.warning(
                    "Stored image_gen_config.active_artist_slot=%r not found in artist_slots; falling back to %r",
                    raw_active_slot,
                    normalized_slots[0]["id"],
                )
            merged["active_artist_slot"] = normalized_slots[0]["id"]

    return merged


def _atomic_write_binary(path: Path, data: bytes, mode: int = 0o600) -> None:
    """Atomically write binary bytes with fsync and restrictive permissions (cross-platform binary safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{py_secrets.token_hex(4)}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(str(tmp_path), flags, mode)
    try:
        try:
            view = memoryview(data)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.chmod(tmp_path, mode)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _compute_weak_etag(data: bytes) -> str:
    digest = hashlib.sha256(data).hexdigest()[:32]
    return f'W/"{digest}"'


def _normalize_ext(ext: str | None) -> str:
    cleaned = (ext or "png").strip().lower().lstrip(".")
    if cleaned == "jpeg":
        return "jpg"
    if cleaned not in _EXT_TO_MIME:
        return "png"
    return cleaned


def etag_matches(if_none_match: str | None, etag: str) -> bool:
    """RFC 9110 weak ETag comparison supporting comma-separated If-None-Match headers."""
    if not if_none_match or not etag:
        return False
    raw_value = if_none_match.strip()
    if raw_value == "*":
        return True
    target = etag.strip().removeprefix("W/").removeprefix("w/").strip().strip('"')
    if not target:
        return False
    for part in raw_value.split(","):
        candidate = part.strip().removeprefix("W/").removeprefix("w/").strip().strip('"')
        if candidate == target:
            return True
    return False


class ImageGenService:
    """Manages encrypted multi-backend image generation config, generation execution,
    atomic asset storage, weak ETag serving, and pinned-safe LRU eviction."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        secrets: SecretManager | None = None,
        *,
        transport: Any = None,
        provider_factory: Callable[[str, dict[str, Any]], ImageGenProvider] | None = None,
        cache_max_bytes_override: int | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self._secrets = secrets
        self._transport = transport
        self._provider_factory = provider_factory
        self._cache_max_bytes_override = cache_max_bytes_override
        self._last_access_ns: dict[str, int] = {}
        self._last_tick_ns: int = 0

    @property
    def secrets(self) -> SecretManager:
        if self._secrets is None:
            self._secrets = SecretManager(self.settings.secret_path)
        return self._secrets

    # ------------------------------------------------------------------
    # Configuration persistence (AES-256-GCM encrypted, 4 independent channels)
    # ------------------------------------------------------------------

    def _decrypt_optional(self, ciphertext: str | None, *, label: str) -> str:
        if not ciphertext:
            return ""
        try:
            return self.secrets.decrypt(str(ciphertext))
        except Exception:
            logger.warning("Failed to decrypt image_gen_config %s", label)
            return ""

    def _mask_encrypted_secret(self, ciphertext: str | None, *, label: str) -> tuple[bool, str | None]:
        if not ciphertext:
            return False, None
        plaintext = self._decrypt_optional(ciphertext, label=label)
        return True, (mask_secret_tail(plaintext) if plaintext else "****")

    async def get_raw_config(self) -> dict[str, Any]:
        """Load full merged internal config (contains ``*_enc``; never expose directly)."""
        stored = await self.db.get_config(IMAGE_GEN_CONFIG_KEY)
        return _normalize_stored_config(stored if isinstance(stored, dict) else None)

    async def get_cache_stats(self) -> dict[str, int]:
        try:
            row = await self.db.fetchone(
                "SELECT COUNT(*) AS cnt, COALESCE(SUM(byte_size), 0) AS total_bytes FROM generated_images"
            )
            return {
                "cache_files": int(row["cnt"]) if row is not None else 0,
                "cache_bytes": int(row["total_bytes"]) if row is not None else 0,
            }
        except Exception as exc:
            logger.warning("Failed querying generated_images cache stats: %r", exc)
            return {"cache_files": 0, "cache_bytes": 0}

    def get_presets(self) -> dict[str, Any]:
        artists = [dict(item) for item in DEFAULT_ARTIST_PRESETS]
        relay_urls = [
            {
                "id": str(item["id"]),
                "label": str(item["label"]),
                "base_url": str(item["url"]),
                "url": str(item["url"]),
            }
            for item in NAI_QUICK_BASE_URLS
        ]
        moss_relay_urls = [
            {
                "id": str(item["id"]),
                "label": str(item["label"]),
                "base_url": str(item["url"]),
                "url": str(item["url"]),
            }
            for item in MOSS_QUICK_BASE_URLS
        ]
        return {
            "backends": list(IMAGE_GEN_BACKENDS),
            "artists": artists,
            "artist_presets": artists,
            "default_artist_slots": build_default_artist_slots(),
            "default_negative_prompt": DEFAULT_NEGATIVE_PROMPT,
            "nai_models": list(NAI_MODELS),
            "sta1n_models": list(STA1N_MODELS),
            "sta1n_size_tiers": list(STA1N_SIZE_TIERS),
            "resolutions": list(NAI_RESOLUTION_PRESETS),
            "nai_resolutions": list(NAI_RESOLUTION_PRESETS),
            "samplers": list(NAI_SAMPLERS),
            "nai_samplers": list(NAI_SAMPLERS),
            "noise_schedules": list(NAI_NOISE_SCHEDULES),
            "nai_noise_schedules": list(NAI_NOISE_SCHEDULES),
            "nai_protocol_modes": list(NAI_PROTOCOL_MODES),
            "nai_relay_urls": relay_urls,
            "gpt_image_models": list(GPT_IMAGE_MODELS),
            "gpt_image_api_modes": list(GPT_IMAGE_API_MODES),
            "gpt_image_sizes": list(GPT_IMAGE_SIZES),
            "gpt_image_qualities": list(GPT_IMAGE_QUALITIES),
            "gpt_image_formats": list(GPT_IMAGE_OUTPUT_FORMATS),
            "gpt_image_output_formats": list(GPT_IMAGE_OUTPUT_FORMATS),
            "gpt_image_backgrounds": list(GPT_IMAGE_BACKGROUNDS),
            "moss_models": list(MOSS_MODELS),
            "moss_sizes": list(MOSS_SIZE_PRESETS),
            "moss_qualities": list(MOSS_QUALITIES),
            "moss_samplers": list(MOSS_SAMPLERS),
            "moss_schedulers": list(MOSS_SCHEDULERS),
            "moss_quality_presets": list(MOSS_QUALITY_PRESETS),
            "moss_negative_presets": list(MOSS_NEGATIVE_PRESETS),
            "moss_relay_urls": moss_relay_urls,
            "default_proxy_url": DEFAULT_IMAGE_GEN_PROXY_URL,
        }

    async def get_public_config(self) -> dict[str, Any]:
        """Return redacted public config + static UI presets + cache statistics."""
        cfg = await self.get_raw_config()
        stats = await self.get_cache_stats()

        sta1n_raw = cfg["sta1n"]
        nai_raw = cfg["nai_native"]
        gpt_raw = cfg["gpt_image"]
        moss_raw = cfg["moss_image"]

        has_sta1n_token, sta1n_token_hint = self._mask_encrypted_secret(
            sta1n_raw.get("token_enc"), label="sta1n.token_enc"
        )
        has_nai_key, nai_key_hint = self._mask_encrypted_secret(
            nai_raw.get("api_key_enc"), label="nai_native.api_key_enc"
        )
        has_nai_backup_key, nai_backup_key_hint = self._mask_encrypted_secret(
            nai_raw.get("backup_api_key_enc"), label="nai_native.backup_api_key_enc"
        )
        has_gpt_key, gpt_key_hint = self._mask_encrypted_secret(
            gpt_raw.get("api_key_enc"), label="gpt_image.api_key_enc"
        )
        has_moss_key, moss_key_hint = self._mask_encrypted_secret(
            moss_raw.get("api_key_enc"), label="moss_image.api_key_enc"
        )

        return {
            "enabled": bool(cfg["enabled"]),
            "active_backend": str(cfg["active_backend"]),
            "cache_max_mb": int(cfg["cache_max_mb"]),
            "request_timeout": int(cfg["request_timeout"]),
            "sta1n": {
                "base_url": str(sta1n_raw["base_url"]),
                "has_token": has_sta1n_token,
                "token_hint": sta1n_token_hint,
                "model": str(sta1n_raw["model"]),
                "size_tier": str(sta1n_raw["size_tier"]),
                "bypass_system_proxy": bool(sta1n_raw["bypass_system_proxy"]),
            },
            "nai_native": {
                "base_url": str(nai_raw["base_url"]),
                "has_api_key": has_nai_key,
                "api_key_hint": nai_key_hint,
                "model": str(nai_raw["model"]),
                "protocol_mode": str(nai_raw["protocol_mode"]),
                "proxy_url": str(nai_raw["proxy_url"]),
                "enable_fallback": bool(nai_raw["enable_fallback"]),
                "backup_base_url": str(nai_raw["backup_base_url"]),
                "has_backup_api_key": has_nai_backup_key,
                "backup_api_key_hint": nai_backup_key_hint,
                "enable_char_reference": bool(nai_raw["enable_char_reference"]),
                "enable_user_char_reference": bool(nai_raw["enable_user_char_reference"]),
                "char_reference_strength": float(nai_raw["char_reference_strength"]),
                "char_reference_fidelity": float(nai_raw["char_reference_fidelity"]),
            },
            "gpt_image": {
                "base_url": str(gpt_raw["base_url"]),
                "has_api_key": has_gpt_key,
                "api_key_hint": gpt_key_hint,
                "model": str(gpt_raw["model"]),
                "api_mode": str(gpt_raw["api_mode"]),
                "size": str(gpt_raw["size"]),
                "quality": str(gpt_raw["quality"]),
                "output_format": str(gpt_raw["output_format"]),
                "background": str(gpt_raw["background"]),
                "proxy_url": str(gpt_raw["proxy_url"]),
            },
            "moss_image": {
                "base_url": str(moss_raw["base_url"]),
                "has_api_key": has_moss_key,
                "api_key_hint": moss_key_hint,
                "model": str(moss_raw["model"]),
                "group": str(moss_raw["group"]),
                "size": str(moss_raw["size"]),
                "quality": str(moss_raw["quality"]),
                "quality_preset": str(moss_raw["quality_preset"]),
                "negative_preset": str(moss_raw["negative_preset"]),
                "negative_prompt": str(moss_raw["negative_prompt"]),
                "seed": int(moss_raw["seed"]),
                "steps": moss_raw["steps"],
                "cfg": moss_raw["cfg"],
                "shift": moss_raw["shift"],
                "sampler": str(moss_raw["sampler"]),
                "scheduler": str(moss_raw["scheduler"]),
                "detail_amount": moss_raw["detail_amount"],
                "post": dict(moss_raw["post"]),
                "edit_strength": moss_raw["edit_strength"],
                "auto_high_on_edit": bool(moss_raw["auto_high_on_edit"]),
                "enable_char_reference": bool(moss_raw["enable_char_reference"]),
                "enable_user_char_reference": bool(moss_raw["enable_user_char_reference"]),
                "loras": [dict(item) for item in moss_raw["loras"]],
                "lora_catalog_version": str(moss_raw["lora_catalog_version"]),
                "proxy_url": str(moss_raw["proxy_url"]),
            },
            "configured_backends": {
                "nai_native": bool(has_nai_key),
                "sta1n": bool(has_sta1n_token and str(sta1n_raw.get("base_url") or "").strip()),
                "gpt_image": bool(has_gpt_key),
                "moss_image": bool(has_moss_key),
            },
            "enable_artist_slots": bool(cfg["enable_artist_slots"]),
            "artist_slots": [dict(slot) for slot in cfg["artist_slots"]],
            "active_artist_slot": str(cfg["active_artist_slot"]),
            "artist_preset": str(cfg["artist_preset"]),
            "custom_artist": str(cfg["custom_artist"]),
            "negative_prompt": str(cfg["negative_prompt"]),
            "resolution": str(cfg["resolution"]),
            "steps": int(cfg["steps"]),
            "scale": float(cfg["scale"]),
            "cfg_rescale": float(cfg["cfg_rescale"]),
            "sampler": str(cfg["sampler"]),
            "noise_schedule": str(cfg["noise_schedule"]),
            "seed": int(cfg["seed"]),
            "cache_files": stats["cache_files"],
            "cache_bytes": stats["cache_bytes"],
            "cache_stats": {
                "cache_files": stats["cache_files"],
                "cache_bytes": stats["cache_bytes"],
                "cache_max_mb": int(cfg["cache_max_mb"]),
                "cache_max_bytes": int(cfg["cache_max_mb"]) * 1024 * 1024,
            },
            "presets": self.get_presets(),
        }

    def _apply_secret_patch(
        self,
        target: dict[str, Any],
        patch: dict[str, Any],
        *,
        plain_key: str,
        enc_key: str,
        clear_key: str,
    ) -> None:
        if bool(patch.get(clear_key, False)):
            target[enc_key] = ""
        else:
            raw_secret = patch.get(plain_key)
            if isinstance(raw_secret, str) and raw_secret.strip():
                target[enc_key] = self.secrets.encrypt(raw_secret.strip())

    def _apply_sta1n_patch(self, target: dict[str, Any], patch: dict[str, Any]) -> None:
        if "base_url" in patch and patch["base_url"] is not None:
            target["base_url"] = _validate_http_url(
                patch["base_url"], field_label="sta1n Base URL", allow_empty=True
            )
        if "model" in patch and patch["model"] is not None:
            target["model"] = _validate_model_name(patch["model"], label="sta1n 模型")
        if "size_tier" in patch and patch["size_tier"] is not None:
            target["size_tier"] = _validate_choice(
                patch["size_tier"], tuple(STA1N_SIZE_TIERS), label="sta1n 尺寸档位"
            )
        if "bypass_system_proxy" in patch and patch["bypass_system_proxy"] is not None:
            target["bypass_system_proxy"] = bool(patch["bypass_system_proxy"])
        self._apply_secret_patch(
            target, patch, plain_key="token", enc_key="token_enc", clear_key="clear_token"
        )

    def _apply_nai_native_patch(self, target: dict[str, Any], patch: dict[str, Any]) -> None:
        if "base_url" in patch and patch["base_url"] is not None:
            target["base_url"] = _validate_http_url(patch["base_url"], field_label="NAI Base URL")
        if "model" in patch and patch["model"] is not None:
            target["model"] = _validate_model_name(patch["model"], label="NAI 模型")
        if "protocol_mode" in patch and patch["protocol_mode"] is not None:
            target["protocol_mode"] = _validate_choice(
                patch["protocol_mode"], tuple(NAI_PROTOCOL_MODES), label="NAI 协议模式"
            )
        if "proxy_url" in patch and patch["proxy_url"] is not None:
            target["proxy_url"] = _validate_proxy_url(patch["proxy_url"])
        if "enable_fallback" in patch and patch["enable_fallback"] is not None:
            target["enable_fallback"] = bool(patch["enable_fallback"])
        if "backup_base_url" in patch and patch["backup_base_url"] is not None:
            target["backup_base_url"] = _validate_http_url(
                patch["backup_base_url"], field_label="备选渠道 Base URL", allow_empty=True
            )
        if "enable_char_reference" in patch and patch["enable_char_reference"] is not None:
            if not isinstance(patch["enable_char_reference"], bool):
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    "NAI 角色参考开关 enable_char_reference 必须为布尔值",
                    status_code=400,
                )
            target["enable_char_reference"] = patch["enable_char_reference"]
        if "enable_user_char_reference" in patch and patch["enable_user_char_reference"] is not None:
            if not isinstance(patch["enable_user_char_reference"], bool):
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    "NAI 主角参考图开关 enable_user_char_reference 必须为布尔值",
                    status_code=400,
                )
            target["enable_user_char_reference"] = patch["enable_user_char_reference"]
        if "char_reference_strength" in patch and patch["char_reference_strength"] is not None:
            target["char_reference_strength"] = _validate_float_range(
                patch["char_reference_strength"],
                lo=NAI_CHAR_REF_STRENGTH_MIN,
                hi=NAI_CHAR_REF_STRENGTH_MAX,
                label="角色参考强度 char_reference_strength",
            )
        if "char_reference_fidelity" in patch and patch["char_reference_fidelity"] is not None:
            target["char_reference_fidelity"] = _validate_float_range(
                patch["char_reference_fidelity"],
                lo=NAI_CHAR_REF_FIDELITY_MIN,
                hi=NAI_CHAR_REF_FIDELITY_MAX,
                label="角色参考保真度 char_reference_fidelity",
            )
        self._apply_secret_patch(
            target, patch, plain_key="api_key", enc_key="api_key_enc", clear_key="clear_api_key"
        )
        self._apply_secret_patch(
            target,
            patch,
            plain_key="backup_api_key",
            enc_key="backup_api_key_enc",
            clear_key="clear_backup_api_key",
        )

    def _apply_gpt_image_patch(self, target: dict[str, Any], patch: dict[str, Any]) -> None:
        if "base_url" in patch and patch["base_url"] is not None:
            target["base_url"] = _validate_http_url(patch["base_url"], field_label="GPT Image Base URL")
        if "model" in patch and patch["model"] is not None:
            target["model"] = _validate_model_name(patch["model"], label="GPT Image 模型")
        if "api_mode" in patch and patch["api_mode"] is not None:
            target["api_mode"] = _validate_choice(
                patch["api_mode"], tuple(GPT_IMAGE_API_MODES), label="GPT Image 接口模式"
            )
        if "size" in patch and patch["size"] is not None:
            target["size"] = _validate_gpt_size(patch["size"])
        if "quality" in patch and patch["quality"] is not None:
            target["quality"] = _validate_choice(
                patch["quality"], tuple(GPT_IMAGE_QUALITIES), label="GPT Image 质量"
            )
        if "output_format" in patch and patch["output_format"] is not None:
            target["output_format"] = _validate_choice(
                patch["output_format"], tuple(GPT_IMAGE_OUTPUT_FORMATS), label="GPT Image 输出格式"
            )
        if "background" in patch and patch["background"] is not None:
            target["background"] = _validate_choice(
                patch["background"], tuple(GPT_IMAGE_BACKGROUNDS), label="GPT Image 背景"
            )
        if "proxy_url" in patch and patch["proxy_url"] is not None:
            target["proxy_url"] = _validate_proxy_url(patch["proxy_url"])
        self._apply_secret_patch(
            target, patch, plain_key="api_key", enc_key="api_key_enc", clear_key="clear_api_key"
        )

    def _apply_moss_image_patch(
        self,
        target: dict[str, Any],
        patch: dict[str, Any],
        *,
        check_budget: bool = True,
        saved_base_url: str | None = None,
        top_level_clear_api_key: bool = False,
    ) -> None:
        prev_had_key = bool(str(target.get("api_key_enc") or "").strip())
        prev_base_url = (
            saved_base_url
            if saved_base_url is not None
            else str(target.get("base_url") or DEFAULT_MOSS_BASE_URL)
        )
        if "base_url" in patch and patch["base_url"] is not None:
            target["base_url"] = _validate_http_url(
                patch["base_url"], field_label="MOSS Image Base URL"
            )
        if "model" in patch and patch["model"] is not None:
            target["model"] = _validate_model_name(patch["model"], label="MOSS Image 模型")
        if "group" in patch and patch["group"] is not None:
            target["group"] = _validate_moss_group(patch["group"])
        if "size" in patch and patch["size"] is not None:
            try:
                norm_size, _, _ = validate_moss_size(patch["size"])
            except ValueError as exc:
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", str(exc), status_code=400) from exc
            target["size"] = norm_size
        if "quality" in patch and patch["quality"] is not None:
            raw_quality = patch["quality"].strip().lower() if isinstance(patch["quality"], str) else patch["quality"]
            target["quality"] = _validate_choice(
                raw_quality, tuple(MOSS_QUALITIES), label="MOSS 质量档位"
            )
        if "quality_preset" in patch and patch["quality_preset"] is not None:
            raw_qp = (
                patch["quality_preset"].strip().lower()
                if isinstance(patch["quality_preset"], str)
                else patch["quality_preset"]
            )
            target["quality_preset"] = _validate_choice(
                raw_qp, tuple(MOSS_QUALITY_PRESETS), label="MOSS 质量词预设"
            )
        if "negative_preset" in patch and patch["negative_preset"] is not None:
            raw_np = (
                patch["negative_preset"].strip().lower()
                if isinstance(patch["negative_preset"], str)
                else patch["negative_preset"]
            )
            target["negative_preset"] = _validate_choice(
                raw_np, tuple(MOSS_NEGATIVE_PRESETS), label="MOSS 负面词预设"
            )
        if "negative_prompt" in patch and patch["negative_prompt"] is not None:
            if not isinstance(patch["negative_prompt"], str):
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    "MOSS 负面提示词必须为字符串",
                    status_code=400,
                )
            if len(patch["negative_prompt"]) > MOSS_MAX_NEGATIVE_CHARS:
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    f"MOSS 负面提示词长度不能超过 {MOSS_MAX_NEGATIVE_CHARS} 字符",
                    status_code=400,
                )
            target["negative_prompt"] = patch["negative_prompt"]
        if "seed" in patch and patch["seed"] is not None:
            raw_seed = patch["seed"]
            if isinstance(raw_seed, str) and not raw_seed.strip():
                target["seed"] = -1
            else:
                target["seed"] = _validate_int_range(
                    raw_seed, lo=-1, hi=MOSS_MAX_SEED, label="MOSS 随机种子 seed"
                )
        if "steps" in patch:
            target["steps"] = _validate_optional_moss_int(
                patch["steps"], lo=MOSS_STEPS_MIN, hi=MOSS_STEPS_MAX, label="MOSS 步数 steps"
            )
        if "cfg" in patch:
            target["cfg"] = _validate_optional_moss_float(
                patch["cfg"], lo=MOSS_CFG_MIN, hi=MOSS_CFG_MAX, label="MOSS CFG"
            )
        if "shift" in patch:
            target["shift"] = _validate_optional_moss_float(
                patch["shift"], lo=MOSS_SHIFT_MIN, hi=MOSS_SHIFT_MAX, label="MOSS shift"
            )
        if "sampler" in patch:
            raw_sampler = patch["sampler"]
            if raw_sampler is None:
                target["sampler"] = ""
            elif not isinstance(raw_sampler, str):
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    "MOSS 采样器 sampler 必须为字符串",
                    status_code=400,
                )
            else:
                cleaned_sampler = raw_sampler.strip()
                if cleaned_sampler and cleaned_sampler not in MOSS_SAMPLERS:
                    raise AppError(
                        "ERR_IMAGE_GEN_INVALID_CONFIG",
                        f"不支持的 MOSS 采样器：{raw_sampler}",
                        status_code=400,
                        detail={"allowed": list(MOSS_SAMPLERS)},
                    )
                target["sampler"] = cleaned_sampler
        if "scheduler" in patch:
            raw_scheduler = patch["scheduler"]
            if raw_scheduler is None:
                target["scheduler"] = ""
            elif not isinstance(raw_scheduler, str):
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    "MOSS 调度器 scheduler 必须为字符串",
                    status_code=400,
                )
            else:
                cleaned_scheduler = raw_scheduler.strip()
                if cleaned_scheduler and cleaned_scheduler not in MOSS_SCHEDULERS:
                    raise AppError(
                        "ERR_IMAGE_GEN_INVALID_CONFIG",
                        f"不支持的 MOSS 调度器：{raw_scheduler}",
                        status_code=400,
                        detail={"allowed": list(MOSS_SCHEDULERS)},
                    )
                target["scheduler"] = cleaned_scheduler
        if "detail_amount" in patch:
            target["detail_amount"] = _validate_optional_moss_float(
                patch["detail_amount"],
                lo=MOSS_DETAIL_MIN,
                hi=MOSS_DETAIL_MAX,
                label="MOSS 细节增强 detail_amount",
            )
        if "post" in patch:
            try:
                target["post"] = normalize_moss_post(patch["post"])
            except ValueError as exc:
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", str(exc), status_code=400) from exc
        if "edit_strength" in patch:
            target["edit_strength"] = _validate_optional_moss_float(
                patch["edit_strength"],
                lo=0.0,
                hi=MOSS_EDIT_STRENGTH_MAX,
                label="MOSS 编辑强度 edit_strength",
                exclusive_min=True,
            )
        for bool_key, bool_label in (
            ("auto_high_on_edit", "MOSS 编辑自动升档 auto_high_on_edit"),
            ("enable_char_reference", "MOSS 角色参考开关 enable_char_reference"),
            ("enable_user_char_reference", "MOSS 主角参考图开关 enable_user_char_reference"),
        ):
            if bool_key in patch and patch[bool_key] is not None:
                if not isinstance(patch[bool_key], bool):
                    raise AppError(
                        "ERR_IMAGE_GEN_INVALID_CONFIG",
                        f"{bool_label} 必须为布尔值",
                        status_code=400,
                    )
                target[bool_key] = patch[bool_key]
        if "loras" in patch and patch["loras"] is not None:
            try:
                target["loras"] = normalize_moss_loras(patch["loras"], strict_single_edit=True)
            except ValueError as exc:
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", str(exc), status_code=400) from exc
        if "lora_catalog_version" in patch and patch["lora_catalog_version"] is not None:
            target["lora_catalog_version"] = _validate_moss_catalog_version(
                patch["lora_catalog_version"]
            )
        if "proxy_url" in patch and patch["proxy_url"] is not None:
            target["proxy_url"] = _validate_proxy_url(patch["proxy_url"])

        self._apply_secret_patch(
            target, patch, plain_key="api_key", enc_key="api_key_enc", clear_key="clear_api_key"
        )

        if saved_base_url is not None and prev_had_key:
            next_base_url = str(target.get("base_url") or "")
            provided_new_key = isinstance(patch.get("api_key"), str) and bool(patch["api_key"].strip())
            cleared_key = bool(patch.get("clear_api_key", False)) or bool(top_level_clear_api_key)
            if (
                not provided_new_key
                and not cleared_key
                and not _is_same_or_trusted_moss_origin(prev_base_url, next_base_url)
            ):
                logger.warning(
                    "Blocked cross-origin MOSS base_url update without new/cleared API key (%s -> %s)",
                    _normalize_http_origin(prev_base_url),
                    _normalize_http_origin(next_base_url),
                )
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    "切换 MOSS 接口地址到新域名时，请重新填写对应的新 API Key 或先清除旧密钥",
                    status_code=400,
                    detail={"backend": "moss_image", "reason": "cross_origin_requires_new_api_key"},
                )

        if check_budget:
            try:
                budget_info = evaluate_moss_sampling_budget(
                    quality=str(target["quality"]),
                    steps=target["steps"],
                    cfg=target["cfg"],
                    sampler=str(target["sampler"]) or None,
                    is_edit=False,
                )
            except ValueError as exc:
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", str(exc), status_code=400) from exc
            if budget_info["over_budget"]:
                suggested = budget_info["suggested_tier"]
                hint = (
                    f"建议切换至 {suggested} 档位或降低步数/CFG"
                    if suggested
                    else "已超过最高 max 档预算上限（477），请降低步数、CFG 或改用一阶采样器"
                )
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    (
                        f"MOSS 采样算力超限：当前 {budget_info['tier']} 档算力 W={budget_info['work']} "
                        f"超过上限 {budget_info['budget']}（steps={budget_info['steps']}, "
                        f"cfg={budget_info['cfg']}, sampler={budget_info['sampler']}），{hint}"
                    ),
                    status_code=400,
                    detail=budget_info,
                )

    def _apply_artist_slots_patch(self, target: dict[str, Any], patch: dict[str, Any]) -> None:
        if "enable_artist_slots" in patch and patch["enable_artist_slots"] is not None:
            if not isinstance(patch["enable_artist_slots"], bool):
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    "启用自定义画风槽位开关必须为布尔值",
                    status_code=400,
                )
            target["enable_artist_slots"] = patch["enable_artist_slots"]

        slots_updated = False
        if "artist_slots" in patch and patch["artist_slots"] is not None:
            try:
                target["artist_slots"] = normalize_artist_slots(patch["artist_slots"])
            except ValueError as exc:
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    str(exc),
                    status_code=400,
                ) from exc
            slots_updated = True

        valid_ids = {slot["id"] for slot in target["artist_slots"]}
        fallback_id = target["artist_slots"][0]["id"]

        if "active_artist_slot" in patch and patch["active_artist_slot"] is not None:
            raw_active = patch["active_artist_slot"]
            if not isinstance(raw_active, str):
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    "激活画风槽位 ID 必须为字符串",
                    status_code=400,
                )
            requested_active = raw_active.strip()
            if requested_active in valid_ids:
                target["active_artist_slot"] = requested_active
            elif slots_updated:
                logger.warning(
                    "Requested active_artist_slot=%r not found in updated artist_slots; falling back to %r",
                    requested_active,
                    fallback_id,
                )
                target["active_artist_slot"] = fallback_id
            else:
                raise AppError(
                    "ERR_IMAGE_GEN_INVALID_CONFIG",
                    f"指定的激活画风槽位不存在：{requested_active or '(空)'}",
                    status_code=400,
                    detail={"valid_slot_ids": [slot["id"] for slot in target["artist_slots"]]},
                )
        elif str(target.get("active_artist_slot") or "") not in valid_ids:
            logger.info(
                "Previous active_artist_slot=%r removed from artist_slots; falling back to %r",
                target.get("active_artist_slot"),
                fallback_id,
            )
            target["active_artist_slot"] = fallback_id

    def _apply_nai_shared_patch(self, target: dict[str, Any], patch: dict[str, Any]) -> None:
        self._apply_artist_slots_patch(target, patch)
        if "artist_preset" in patch and patch["artist_preset"] is not None:
            target["artist_preset"] = _validate_artist_preset(patch["artist_preset"])
        if "custom_artist" in patch and patch["custom_artist"] is not None:
            if not isinstance(patch["custom_artist"], str):
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "自定义画师串必须为字符串", status_code=400)
            if len(patch["custom_artist"]) > 4000:
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "自定义画师串长度不能超过 4000 字符", status_code=400)
            target["custom_artist"] = patch["custom_artist"]
        if "negative_prompt" in patch and patch["negative_prompt"] is not None:
            if not isinstance(patch["negative_prompt"], str):
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "负面提示词必须为字符串", status_code=400)
            if len(patch["negative_prompt"]) > 8000:
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "负面提示词长度不能超过 8000 字符", status_code=400)
            target["negative_prompt"] = patch["negative_prompt"]
        if "resolution" in patch and patch["resolution"] is not None:
            target["resolution"] = _validate_resolution(patch["resolution"])
        if "steps" in patch and patch["steps"] is not None:
            target["steps"] = _validate_int_range(
                patch["steps"], lo=NAI_STEPS_MIN, hi=NAI_STEPS_MAX, label="出图步数 steps"
            )
        if "scale" in patch and patch["scale"] is not None:
            target["scale"] = _validate_float_range(
                patch["scale"], lo=NAI_SCALE_MIN, hi=NAI_SCALE_MAX, label="提示词相关性 scale"
            )
        if "cfg_rescale" in patch and patch["cfg_rescale"] is not None:
            target["cfg_rescale"] = _validate_float_range(
                patch["cfg_rescale"],
                lo=NAI_CFG_RESCALE_MIN,
                hi=NAI_CFG_RESCALE_MAX,
                label="CFG Rescale",
            )
        if "sampler" in patch and patch["sampler"] is not None:
            target["sampler"] = _validate_choice(
                patch["sampler"], tuple(NAI_SAMPLERS), label="采样器 sampler"
            )
        if "noise_schedule" in patch and patch["noise_schedule"] is not None:
            target["noise_schedule"] = _validate_choice(
                patch["noise_schedule"], tuple(NAI_NOISE_SCHEDULES), label="噪声调度 noise_schedule"
            )
        if "seed" in patch and patch["seed"] is not None:
            target["seed"] = _validate_int_range(
                patch["seed"], lo=NAI_SEED_MIN, hi=NAI_SEED_MAX, label="随机种子 seed"
            )

    async def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Partially validate and persist multi-backend image generation configuration.

        Switching ``active_backend`` or editing one backend never drops credentials
        or parameters belonging to the other two backends.
        """
        if not isinstance(patch, dict):
            raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "生图配置更新体必须为 JSON 对象", status_code=400)

        current = await self.get_raw_config()
        next_cfg = copy.deepcopy(current)
        cache_limit_updated = False

        if "enabled" in patch and patch["enabled"] is not None:
            next_cfg["enabled"] = bool(patch["enabled"])
        if "active_backend" in patch and patch["active_backend"] is not None:
            next_cfg["active_backend"] = _validate_choice(
                patch["active_backend"], tuple(IMAGE_GEN_BACKENDS), label="生图渠道 active_backend"
            )
        if "cache_max_mb" in patch and patch["cache_max_mb"] is not None:
            next_cfg["cache_max_mb"] = _validate_int_range(
                patch["cache_max_mb"],
                lo=CACHE_MAX_MB_MIN,
                hi=CACHE_MAX_MB_MAX,
                label="图片缓存上限 cache_max_mb",
            )
            cache_limit_updated = True
        if "request_timeout" in patch and patch["request_timeout"] is not None:
            next_cfg["request_timeout"] = _validate_int_range(
                patch["request_timeout"],
                lo=REQUEST_TIMEOUT_MIN,
                hi=REQUEST_TIMEOUT_MAX,
                label="请求超时 request_timeout",
            )

        if "sta1n" in patch and patch["sta1n"] is not None:
            if not isinstance(patch["sta1n"], dict):
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "sta1n 配置必须为 JSON 对象", status_code=400)
            self._apply_sta1n_patch(next_cfg["sta1n"], patch["sta1n"])
        if bool(patch.get("clear_token", False)):
            next_cfg["sta1n"]["token_enc"] = ""

        if "nai_native" in patch and patch["nai_native"] is not None:
            if not isinstance(patch["nai_native"], dict):
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "nai_native 配置必须为 JSON 对象", status_code=400)
            self._apply_nai_native_patch(next_cfg["nai_native"], patch["nai_native"])
        if bool(patch.get("clear_backup_api_key", False)):
            next_cfg["nai_native"]["backup_api_key_enc"] = ""

        if "gpt_image" in patch and patch["gpt_image"] is not None:
            if not isinstance(patch["gpt_image"], dict):
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "gpt_image 配置必须为 JSON 对象", status_code=400)
            self._apply_gpt_image_patch(next_cfg["gpt_image"], patch["gpt_image"])

        if "moss_image" in patch and patch["moss_image"] is not None:
            if not isinstance(patch["moss_image"], dict):
                raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "moss_image 配置必须为 JSON 对象", status_code=400)
            top_level_clear_moss_key = (
                bool(patch.get("clear_api_key", False))
                and str(next_cfg["active_backend"]) == "moss_image"
            )
            self._apply_moss_image_patch(
                next_cfg["moss_image"],
                patch["moss_image"],
                check_budget=True,
                saved_base_url=str(current["moss_image"].get("base_url") or DEFAULT_MOSS_BASE_URL),
                top_level_clear_api_key=top_level_clear_moss_key,
            )

        if bool(patch.get("clear_api_key", False)):
            active = str(next_cfg["active_backend"])
            if active == "nai_native":
                next_cfg["nai_native"]["api_key_enc"] = ""
            elif active == "gpt_image":
                next_cfg["gpt_image"]["api_key_enc"] = ""
            elif active == "moss_image":
                next_cfg["moss_image"]["api_key_enc"] = ""

        for nested_nai_key in ("nai_params", "nai"):
            if nested_nai_key in patch and patch[nested_nai_key] is not None:
                if not isinstance(patch[nested_nai_key], dict):
                    raise AppError(
                        "ERR_IMAGE_GEN_INVALID_CONFIG",
                        f"{nested_nai_key} 必须为 JSON 对象",
                        status_code=400,
                    )
                self._apply_nai_shared_patch(next_cfg, patch[nested_nai_key])
        self._apply_nai_shared_patch(next_cfg, patch)

        for section_name in ("sta1n", "nai_native", "gpt_image", "moss_image"):
            sec = next_cfg[section_name]
            for forbidden in (
                "token",
                "api_key",
                "backup_api_key",
                "clear_token",
                "clear_api_key",
                "clear_backup_api_key",
            ):
                sec.pop(forbidden, None)

        await self.db.set_config(IMAGE_GEN_CONFIG_KEY, next_cfg)
        clear_v5_caption_capability_cache()

        if cache_limit_updated:
            await self.enforce_lru_limit()

        return await self.get_public_config()

    # ------------------------------------------------------------------
    # Provider construction & image generation + atomic persistence
    # ------------------------------------------------------------------

    def _build_effective_config(
        self,
        base_cfg: dict[str, Any],
        overrides: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Merge non-destructive per-call overrides without persisting anything to DB."""
        eff = copy.deepcopy(base_cfg)
        secret_overrides: dict[str, str] = {}
        saved_moss_base_url = str(
            (base_cfg.get("moss_image") or {}).get("base_url") or DEFAULT_MOSS_BASE_URL
        )
        if not overrides:
            return eff, secret_overrides
        if not isinstance(overrides, dict):
            raise AppError("ERR_IMAGE_GEN_INVALID_CONFIG", "overrides 必须为 JSON 对象", status_code=400)

        if overrides.get("request_timeout") is not None:
            eff["request_timeout"] = _validate_int_range(
                overrides["request_timeout"],
                lo=REQUEST_TIMEOUT_MIN,
                hi=REQUEST_TIMEOUT_MAX,
                label="请求超时 request_timeout",
            )

        target_backend = str(overrides.get("backend") or eff["active_backend"]).strip()
        if target_backend != "moss_image":
            self._apply_nai_shared_patch(eff, overrides)

        if isinstance(overrides.get("sta1n"), dict):
            sec = overrides["sta1n"]
            self._apply_sta1n_patch(eff["sta1n"], {k: v for k, v in sec.items() if k != "token"})
            if isinstance(sec.get("token"), str) and sec["token"].strip():
                secret_overrides["sta1n_token"] = sec["token"].strip()

        if isinstance(overrides.get("nai_native"), dict):
            sec = overrides["nai_native"]
            self._apply_nai_native_patch(
                eff["nai_native"], {k: v for k, v in sec.items() if k not in ("api_key", "backup_api_key")}
            )
            if isinstance(sec.get("api_key"), str) and sec["api_key"].strip():
                secret_overrides["nai_api_key"] = sec["api_key"].strip()
            if isinstance(sec.get("backup_api_key"), str) and sec["backup_api_key"].strip():
                secret_overrides["nai_backup_api_key"] = sec["backup_api_key"].strip()

        if isinstance(overrides.get("gpt_image"), dict):
            sec = overrides["gpt_image"]
            self._apply_gpt_image_patch(eff["gpt_image"], {k: v for k, v in sec.items() if k != "api_key"})
            if isinstance(sec.get("api_key"), str) and sec["api_key"].strip():
                secret_overrides["gpt_api_key"] = sec["api_key"].strip()

        if isinstance(overrides.get("moss_image"), dict):
            sec = overrides["moss_image"]
            self._apply_moss_image_patch(
                eff["moss_image"],
                {k: v for k, v in sec.items() if k != "api_key"},
                check_budget=False,
            )
            if isinstance(sec.get("api_key"), str) and sec["api_key"].strip():
                secret_overrides["moss_api_key"] = sec["api_key"].strip()

        if target_backend in ("sta1n", "nai_native", "gpt_image"):
            flat_sec: dict[str, Any] = {}
            for key in (
                "base_url",
                "model",
                "size_tier",
                "bypass_system_proxy",
                "protocol_mode",
                "proxy_url",
                "enable_fallback",
                "backup_base_url",
                "enable_char_reference",
                "enable_user_char_reference",
                "char_reference_strength",
                "char_reference_fidelity",
                "api_mode",
                "size",
                "quality",
                "output_format",
                "background",
            ):
                if key in overrides and overrides[key] is not None:
                    flat_sec[key] = overrides[key]
            if flat_sec:
                if target_backend == "sta1n":
                    self._apply_sta1n_patch(eff["sta1n"], flat_sec)
                elif target_backend == "nai_native":
                    self._apply_nai_native_patch(eff["nai_native"], flat_sec)
                elif target_backend == "gpt_image":
                    self._apply_gpt_image_patch(eff["gpt_image"], flat_sec)
            if isinstance(overrides.get("token"), str) and overrides["token"].strip():
                secret_overrides["sta1n_token"] = overrides["token"].strip()
            if isinstance(overrides.get("api_key"), str) and overrides["api_key"].strip():
                if target_backend == "nai_native":
                    secret_overrides["nai_api_key"] = overrides["api_key"].strip()
                elif target_backend == "gpt_image":
                    secret_overrides["gpt_api_key"] = overrides["api_key"].strip()
            if isinstance(overrides.get("backup_api_key"), str) and overrides["backup_api_key"].strip():
                secret_overrides["nai_backup_api_key"] = overrides["backup_api_key"].strip()
        elif target_backend == "moss_image":
            flat_moss: dict[str, Any] = {}
            for key in (
                "base_url",
                "model",
                "group",
                "size",
                "quality",
                "quality_preset",
                "negative_preset",
                "negative_prompt",
                "seed",
                "sampler",
                "scheduler",
                "post",
                "auto_high_on_edit",
                "enable_char_reference",
                "enable_user_char_reference",
                "loras",
                "lora_catalog_version",
                "proxy_url",
            ):
                if key in overrides and overrides[key] is not None:
                    flat_moss[key] = overrides[key]
            for nullable_key in _MOSS_NULLABLE_NUMERIC_KEYS:
                if nullable_key in overrides:
                    flat_moss[nullable_key] = overrides[nullable_key]
            for alias_key, canonical_key in (
                ("moss_group", "group"),
                ("moss_quality_preset", "quality_preset"),
                ("moss_negative_preset", "negative_preset"),
                ("moss_loras", "loras"),
                ("moss_catalog_version", "lora_catalog_version"),
            ):
                if (
                    canonical_key not in flat_moss
                    and alias_key in overrides
                    and overrides[alias_key] is not None
                ):
                    flat_moss[canonical_key] = overrides[alias_key]
            if flat_moss:
                self._apply_moss_image_patch(eff["moss_image"], flat_moss, check_budget=False)
            if isinstance(overrides.get("api_key"), str) and overrides["api_key"].strip():
                secret_overrides["moss_api_key"] = overrides["api_key"].strip()

        eff_moss = eff.get("moss_image")
        if isinstance(eff_moss, dict):
            eff_moss_base_url = str(eff_moss.get("base_url") or "")
            if (
                bool(str(eff_moss.get("api_key_enc") or "").strip())
                and not secret_overrides.get("moss_api_key")
                and not _is_same_or_trusted_moss_origin(saved_moss_base_url, eff_moss_base_url)
            ):
                logger.warning(
                    "Blocked reusing saved MOSS API key across different origin (%s -> %s)",
                    _normalize_http_origin(saved_moss_base_url),
                    _normalize_http_origin(eff_moss_base_url),
                )
                eff_moss["api_key_enc"] = ""
                eff_moss["_cross_origin_key_blocked"] = True

        return eff, secret_overrides

    def validate_backend_configured(
        self,
        raw_cfg: dict[str, Any],
        *,
        backend: str | None = None,
        secret_overrides: dict[str, str] | None = None,
    ) -> str:
        """Fail fast with HTTP 400 when the active/target backend lacks credentials or Base URL."""
        target = str(backend or raw_cfg.get("active_backend") or "sta1n").strip() or "sta1n"
        if target not in IMAGE_GEN_BACKENDS:
            raise AppError(
                "ERR_IMAGE_GEN_UNSUPPORTED_BACKEND",
                f"不支持的生图渠道：{target}",
                status_code=400,
                detail={"allowed": list(IMAGE_GEN_BACKENDS)},
            )
        if self._provider_factory is not None:
            return target

        overrides = secret_overrides or {}
        if target == "sta1n":
            sec = raw_cfg.get("sta1n") or {}
            token = overrides.get("sta1n_token") or self._decrypt_optional(
                sec.get("token_enc"), label="sta1n.token_enc"
            )
            if not token:
                raise ImageGenConfigError(
                    "sta1n 渠道尚未配置 Token，请先在「模型与设置 → 生图引擎」填写并保存 Token",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "sta1n"},
                )
            if not str(sec.get("base_url") or "").strip():
                raise ImageGenConfigError(
                    "请先在生图设置中填写中转接口地址 (Base URL)",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "sta1n"},
                )
            return target

        if target == "nai_native":
            sec = raw_cfg.get("nai_native") or {}
            api_key = overrides.get("nai_api_key") or self._decrypt_optional(
                sec.get("api_key_enc"), label="nai_native.api_key_enc"
            )
            if not api_key:
                raise ImageGenConfigError(
                    "NAI 原生渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "nai_native"},
                )
            if not str(sec.get("base_url") or "").strip():
                raise ImageGenConfigError(
                    "请先在生图设置中填写中转接口地址 (Base URL)",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "nai_native"},
                )
            return target

        if target == "gpt_image":
            sec = raw_cfg.get("gpt_image") or {}
            api_key = overrides.get("gpt_api_key") or self._decrypt_optional(
                sec.get("api_key_enc"), label="gpt_image.api_key_enc"
            )
            if not api_key:
                raise ImageGenConfigError(
                    "GPT Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "gpt_image"},
                )
            if not str(sec.get("base_url") or "").strip():
                raise ImageGenConfigError(
                    "请先在生图设置中填写中转接口地址 (Base URL)",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "gpt_image"},
                )
            return target

        if target == "moss_image":
            sec = raw_cfg.get("moss_image") or {}
            if bool(sec.get("_cross_origin_key_blocked")) and not overrides.get("moss_api_key"):
                raise ImageGenConfigError(
                    "目标接口地址与已保存密钥的站点不同，请填写新地址的 API Key 后再试",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "moss_image", "reason": "cross_origin_requires_new_api_key"},
                )
            api_key = overrides.get("moss_api_key") or self._decrypt_optional(
                sec.get("api_key_enc"), label="moss_image.api_key_enc"
            )
            if not api_key:
                raise ImageGenConfigError(
                    "MOSS Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "moss_image"},
                )
            if not str(sec.get("base_url") or "").strip():
                raise ImageGenConfigError(
                    "请先在生图设置中填写 MOSS Image 接口地址 (Base URL)",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "moss_image"},
                )
            return target

        return target

    def _create_provider(
        self,
        backend: str,
        eff: dict[str, Any],
        secret_overrides: dict[str, str],
        *,
        transport: Any = None,
        poll_interval: float | None = None,
    ) -> ImageGenProvider:
        effective_transport = transport if transport is not None else self._transport
        request_timeout = float(eff["request_timeout"])

        if self._provider_factory is not None:
            return self._provider_factory(
                backend,
                {
                    "config": eff,
                    "secret_overrides": secret_overrides,
                    "transport": effective_transport,
                },
            )

        if backend == "sta1n":
            sec = eff["sta1n"]
            token = secret_overrides.get("sta1n_token") or self._decrypt_optional(
                sec.get("token_enc"), label="sta1n.token_enc"
            )
            if not token:
                raise ImageGenConfigError(
                    "sta1n 渠道尚未配置 Token，请先在「模型与设置 → 生图引擎」填写并保存 Token",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "sta1n"},
                )
            sta1n_base_url = str(sec.get("base_url") or "").strip()
            if not sta1n_base_url:
                raise ImageGenConfigError(
                    "请先在生图设置中填写中转接口地址 (Base URL)",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "sta1n"},
                )
            kwargs: dict[str, Any] = {
                "base_url": sta1n_base_url,
                "token": token,
                "model": str(sec["model"]),
                "size_tier": str(sec["size_tier"]),
                "request_timeout": request_timeout,
                "bypass_system_proxy": bool(sec.get("bypass_system_proxy", True)),
                "transport": effective_transport,
            }
            if poll_interval is not None:
                kwargs["poll_interval"] = float(poll_interval)
            return Sta1nProvider(**kwargs)

        if backend == "nai_native":
            sec = eff["nai_native"]
            api_key = secret_overrides.get("nai_api_key") or self._decrypt_optional(
                sec.get("api_key_enc"), label="nai_native.api_key_enc"
            )
            if not api_key:
                raise ImageGenConfigError(
                    "NAI 原生渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "nai_native"},
                )
            backup_api_key = secret_overrides.get("nai_backup_api_key") or self._decrypt_optional(
                sec.get("backup_api_key_enc"), label="nai_native.backup_api_key_enc"
            )
            return NaiNativeProvider(
                base_url=str(sec["base_url"]),
                api_key=api_key,
                model=str(sec["model"]),
                request_timeout=request_timeout,
                proxy_url=str(sec.get("proxy_url") or ""),
                protocol_mode=str(sec.get("protocol_mode") or "native_ai"),
                enable_fallback=bool(sec.get("enable_fallback", False)),
                backup_base_url=str(sec.get("backup_base_url") or ""),
                backup_api_key=backup_api_key,
                enable_char_reference=bool(sec.get("enable_char_reference", True)),
                enable_user_char_reference=bool(sec.get("enable_user_char_reference", False)),
                char_reference_strength=float(
                    sec.get("char_reference_strength", NAI_CHAR_REF_DEFAULT_STRENGTH)
                ),
                char_reference_fidelity=float(
                    sec.get("char_reference_fidelity", NAI_CHAR_REF_DEFAULT_FIDELITY)
                ),
                transport=effective_transport,
            )

        if backend == "gpt_image":
            sec = eff["gpt_image"]
            api_key = secret_overrides.get("gpt_api_key") or self._decrypt_optional(
                sec.get("api_key_enc"), label="gpt_image.api_key_enc"
            )
            if not api_key:
                raise ImageGenConfigError(
                    "GPT Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "gpt_image"},
                )
            return GptImageProvider(
                base_url=str(sec["base_url"]),
                api_key=api_key,
                model=str(sec["model"]),
                api_mode=str(sec.get("api_mode") or "images_api"),
                size=str(sec["size"]),
                quality=str(sec["quality"]),
                output_format=str(sec["output_format"]),
                background=str(sec["background"]),
                request_timeout=request_timeout,
                proxy_url=str(sec.get("proxy_url") or ""),
                transport=effective_transport,
            )

        if backend == "moss_image":
            sec = eff["moss_image"]
            if bool(sec.get("_cross_origin_key_blocked")) and not secret_overrides.get("moss_api_key"):
                raise ImageGenConfigError(
                    "目标接口地址与已保存密钥的站点不同，请填写新地址的 API Key 后再试",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "moss_image", "reason": "cross_origin_requires_new_api_key"},
                )
            api_key = secret_overrides.get("moss_api_key") or self._decrypt_optional(
                sec.get("api_key_enc"), label="moss_image.api_key_enc"
            )
            if not api_key:
                raise ImageGenConfigError(
                    "MOSS Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」配置后再试",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "moss_image"},
                )
            moss_base_url = str(sec.get("base_url") or "").strip()
            if not moss_base_url:
                raise ImageGenConfigError(
                    "请先在生图设置中填写 MOSS Image 接口地址 (Base URL)",
                    code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                    detail={"backend": "moss_image"},
                )
            return MossImageProvider(
                base_url=moss_base_url,
                api_key=api_key,
                model=str(sec["model"]),
                group=str(sec.get("group") or ""),
                size=str(sec["size"]),
                quality=str(sec["quality"]),
                quality_preset=str(sec.get("quality_preset") or "none"),
                negative_preset=str(sec.get("negative_preset") or "none"),
                negative_prompt=str(sec.get("negative_prompt") or ""),
                seed=int(sec.get("seed", -1)),
                steps=sec.get("steps"),
                cfg=sec.get("cfg"),
                shift=sec.get("shift"),
                sampler=str(sec.get("sampler") or ""),
                scheduler=str(sec.get("scheduler") or ""),
                detail_amount=sec.get("detail_amount"),
                post=dict(sec.get("post") or {}),
                edit_strength=sec.get("edit_strength"),
                auto_high_on_edit=bool(sec.get("auto_high_on_edit", True)),
                enable_char_reference=bool(sec.get("enable_char_reference", True)),
                enable_user_char_reference=bool(sec.get("enable_user_char_reference", False)),
                loras=[dict(item) for item in (sec.get("loras") or [])],
                lora_catalog_version=str(sec.get("lora_catalog_version") or ""),
                request_timeout=request_timeout,
                proxy_url=str(sec.get("proxy_url") or ""),
                transport=effective_transport,
            )

        raise AppError(
            "ERR_IMAGE_GEN_UNSUPPORTED_BACKEND",
            f"不支持的生图渠道：{backend}",
            status_code=400,
            detail={"allowed": list(IMAGE_GEN_BACKENDS)},
        )

    async def _recheck_ref_permissions_after_guard(
        self,
        *,
        target_backend: str,
        req: ImageGenRequest,
        provider: ImageGenProvider,
        merged_overrides: dict[str, Any],
        params_snapshot: dict[str, Any],
        pre_dispatch_guard: Callable[[], Any],
    ) -> None:
        """Re-read live reference permissions after ``pre_dispatch_guard`` and enforce strict
        monotonic revocation (always intersecting with live DB permissions even when request
        overrides were supplied) while preserving the world-switch incarnation barrier."""
        _ = merged_overrides
        gen_before = get_world_switch_generation(self.db)

        try:
            latest_cfg = await self.get_raw_config()
            latest_sec = latest_cfg.get(target_backend) if isinstance(latest_cfg, dict) else None
            if not isinstance(latest_sec, dict):
                raise ValueError(f"missing {target_backend} section")
            db_enable_char_ref = bool(latest_sec.get("enable_char_reference", True))
            db_enable_user_ref = bool(latest_sec.get("enable_user_char_reference", False))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed re-reading %s reference permissions after pre_dispatch_guard (%s); "
                "failing closed on user_persona reference",
                target_backend,
                type(exc).__name__,
            )
            db_enable_char_ref = True
            db_enable_user_ref = False

        prev_char_ref = bool(getattr(provider, "enable_char_reference", True))
        prev_user_ref = bool(getattr(provider, "enable_user_char_reference", False))
        live_enable_char_ref = prev_char_ref and db_enable_char_ref
        live_enable_user_ref = prev_user_ref and db_enable_user_ref

        if not live_enable_char_ref:
            logger.warning(
                "Revoking all reference images for %s after pre_dispatch_guard "
                "(enable_char_reference disabled mid-flight)",
                target_backend,
            )
            req.reference_specs = None
            req.reference_images = []
            req.user_reference_included = False
            if hasattr(provider, "enable_char_reference"):
                provider.enable_char_reference = False
            if hasattr(provider, "enable_user_char_reference"):
                provider.enable_user_char_reference = False
            if "enable_char_reference" in params_snapshot:
                params_snapshot["enable_char_reference"] = False
            if "enable_user_char_reference" in params_snapshot:
                params_snapshot["enable_user_char_reference"] = False
        elif not live_enable_user_ref:
            if hasattr(provider, "enable_user_char_reference"):
                provider.enable_user_char_reference = False
            if "enable_user_char_reference" in params_snapshot:
                params_snapshot["enable_user_char_reference"] = False

            stripped_user_ref = False
            if req.reference_specs is not None:
                kept_specs: list[ReferenceImageSpec] = []
                for spec in req.reference_specs:
                    if str(getattr(spec, "source_tag", "") or "").strip() == "user_persona":
                        stripped_user_ref = True
                        continue
                    kept_specs.append(spec)
                if stripped_user_ref:
                    req.reference_specs = kept_specs if kept_specs else None
                elif req.user_reference_included:
                    if len(kept_specs) <= 1:
                        req.reference_specs = None
                    else:
                        req.reference_specs = kept_specs[:-1]
                    stripped_user_ref = True

            if req.reference_images:
                if req.reference_specs is not None:
                    req.reference_images = [
                        (spec.image_bytes, spec.mime or "image/png")
                        for spec in req.reference_specs
                    ]
                elif stripped_user_ref and req.reference_specs is None:
                    req.reference_images = []
                elif req.user_reference_included:
                    if len(req.reference_images) <= 1:
                        req.reference_images = []
                    else:
                        req.reference_images = list(req.reference_images[:-1])
                    stripped_user_ref = True

            if req.user_reference_included or stripped_user_ref:
                req.user_reference_included = False
                logger.warning(
                    "Revoked user_persona reference image for %s after pre_dispatch_guard "
                    "(enable_user_char_reference disabled mid-flight; stripped=%s)",
                    target_backend,
                    stripped_user_ref,
                )

        if get_world_switch_generation(self.db) != gen_before:
            logger.warning(
                "World switch detected during post-guard reference permission refresh for %s; "
                "re-running pre_dispatch_guard",
                target_backend,
            )
            guard_res_2 = pre_dispatch_guard()
            if inspect.isawaitable(guard_res_2):
                await guard_res_2

    async def generate_image(
        self,
        prompt: str | ImageGenRequest | None = None,
        *,
        request: ImageGenRequest | None = None,
        backend: str | None = None,
        backend_override: str | None = None,
        negative_prompt: str | None = None,
        overrides: dict[str, Any] | None = None,
        character_id: str | None = None,
        message_id: int | None = None,
        kind: str | None = None,
        reference_images: list[tuple[bytes, str]] | None = None,
        reference_specs: list[ReferenceImageSpec] | None = None,
        char_captions: list[dict[str, Any]] | None = None,
        char_reference_strength_override: float | None = None,
        includes_protagonist: bool | None = None,
        user_reference_included: bool | None = None,
        extra: dict[str, Any] | None = None,
        allow_when_disabled: bool = False,
        pinned: bool = False,
        transport: Any = None,
        pre_dispatch_guard: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        """Generate image(s) via the active/overridden backend, persist atomically,
        record in ``generated_images``, and enforce pinned-safe LRU cache limits.

        Accepts either ``prompt: str`` or an ``ImageGenRequest`` (positonally or via ``request=``).
        """
        req_obj: ImageGenRequest | None = None
        if isinstance(prompt, ImageGenRequest):
            req_obj = prompt
            effective_prompt = req_obj.prompt
        elif isinstance(request, ImageGenRequest):
            req_obj = request
            effective_prompt = req_obj.prompt
        else:
            effective_prompt = prompt if isinstance(prompt, str) else ""

        base_cfg = await self.get_raw_config()
        if not allow_when_disabled and not base_cfg["enabled"]:
            raise AppError(
                "ERR_IMAGE_GEN_DISABLED",
                "生图引擎未启用，请先在设置页开启生图引擎开关",
                status_code=400,
            )

        if not isinstance(effective_prompt, str) or not effective_prompt.strip():
            raise AppError("ERR_IMAGE_GEN_EMPTY_PROMPT", "生图提示词不能为空", status_code=400)

        merged_overrides = dict(overrides) if isinstance(overrides, dict) else {}
        moss_override_sec = (
            merged_overrides.get("moss_image")
            if isinstance(merged_overrides.get("moss_image"), dict)
            else {}
        )
        if req_obj is not None:
            if req_obj.model and "model" not in moss_override_sec:
                merged_overrides.setdefault("model", req_obj.model)
            if req_obj.artist_tags:
                merged_overrides.setdefault("artist_tags", req_obj.artist_tags)
            if req_obj.negative_prompt and "negative_prompt" not in moss_override_sec:
                merged_overrides.setdefault("negative_prompt", req_obj.negative_prompt)
            if req_obj.size_tier:
                merged_overrides.setdefault("size_tier", req_obj.size_tier)
            if req_obj.size and "size" not in moss_override_sec:
                merged_overrides.setdefault("size", req_obj.size)
            if req_obj.quality and "quality" not in moss_override_sec:
                merged_overrides.setdefault("quality", req_obj.quality)
            if req_obj.output_format:
                merged_overrides.setdefault("output_format", req_obj.output_format)
            if req_obj.background:
                merged_overrides.setdefault("background", req_obj.background)
            if req_obj.seed is not None and int(req_obj.seed) >= 0 and "seed" not in moss_override_sec:
                merged_overrides.setdefault("seed", int(req_obj.seed))
            if (int(req_obj.width), int(req_obj.height)) != (832, 1216):
                merged_overrides.setdefault("resolution", f"{int(req_obj.width)}x{int(req_obj.height)}")
            if (
                req_obj.moss_loras
                and "loras" not in merged_overrides
                and "moss_loras" not in merged_overrides
                and "loras" not in moss_override_sec
            ):
                merged_overrides["loras"] = [dict(item) for item in req_obj.moss_loras]
            if (
                req_obj.moss_group
                and "group" not in merged_overrides
                and "moss_group" not in merged_overrides
                and "group" not in moss_override_sec
            ):
                merged_overrides["group"] = req_obj.moss_group
            if (
                req_obj.moss_quality_preset
                and "quality_preset" not in merged_overrides
                and "moss_quality_preset" not in merged_overrides
                and "quality_preset" not in moss_override_sec
            ):
                merged_overrides["quality_preset"] = req_obj.moss_quality_preset
            if (
                req_obj.moss_negative_preset
                and "negative_preset" not in merged_overrides
                and "moss_negative_preset" not in merged_overrides
                and "negative_preset" not in moss_override_sec
            ):
                merged_overrides["negative_preset"] = req_obj.moss_negative_preset
            if (
                req_obj.moss_catalog_version
                and "lora_catalog_version" not in merged_overrides
                and "moss_catalog_version" not in merged_overrides
                and "lora_catalog_version" not in moss_override_sec
            ):
                merged_overrides["lora_catalog_version"] = req_obj.moss_catalog_version

        explicit_backend = (
            (backend_override.strip() if isinstance(backend_override, str) and backend_override.strip() else None)
            or (backend.strip() if isinstance(backend, str) and backend.strip() else None)
            or (
                req_obj.backend_override.strip()
                if req_obj is not None and isinstance(req_obj.backend_override, str) and req_obj.backend_override.strip()
                else None
            )
            or (
                str(merged_overrides.get("backend")).strip()
                if merged_overrides.get("backend") is not None and str(merged_overrides.get("backend")).strip()
                else None
            )
        )
        if explicit_backend is not None:
            merged_overrides["backend"] = explicit_backend
        if negative_prompt is not None:
            merged_overrides["negative_prompt"] = negative_prompt

        target_backend = _validate_choice(
            explicit_backend or base_cfg["active_backend"],
            tuple(IMAGE_GEN_BACKENDS),
            label="生图渠道 backend",
        )
        raw_kind = (
            kind
            if (isinstance(kind, str) and kind.strip())
            else (req_obj.kind if req_obj is not None else "unknown")
        )
        resolved_kind = str(raw_kind or "unknown").strip() or "unknown"
        if reference_images is not None:
            resolved_ref_images = list(reference_images)
        elif req_obj is not None and req_obj.reference_images:
            resolved_ref_images = list(req_obj.reference_images)
        else:
            resolved_ref_images = []

        resolved_ref_specs: list[ReferenceImageSpec] | None
        if reference_specs is not None:
            if isinstance(reference_specs, (list, tuple)):
                resolved_ref_specs = list(reference_specs)
            else:
                logger.warning(
                    "Ignoring non-list reference_specs (%s) in ImageGenService.generate_image",
                    type(reference_specs).__name__,
                )
                resolved_ref_specs = None
        elif req_obj is not None and req_obj.reference_specs is not None:
            resolved_ref_specs = list(req_obj.reference_specs)
        else:
            resolved_ref_specs = None

        if char_captions is not None:
            if isinstance(char_captions, (list, tuple)):
                resolved_char_captions = list(char_captions)
            else:
                logger.warning(
                    "Ignoring non-list char_captions (%s) in ImageGenService.generate_image",
                    type(char_captions).__name__,
                )
                resolved_char_captions = []
        elif req_obj is not None and req_obj.char_captions:
            resolved_char_captions = list(req_obj.char_captions)
        elif isinstance(merged_overrides.get("char_captions"), (list, tuple)):
            resolved_char_captions = list(merged_overrides["char_captions"])
        else:
            resolved_char_captions = []

        raw_strength_override: Any = None
        if char_reference_strength_override is not None:
            raw_strength_override = char_reference_strength_override
        elif req_obj is not None and req_obj.char_reference_strength_override is not None:
            raw_strength_override = req_obj.char_reference_strength_override
        elif merged_overrides.get("char_reference_strength_override") is not None:
            raw_strength_override = merged_overrides["char_reference_strength_override"]

        resolved_strength_override: float | None = None
        if raw_strength_override is not None:
            if isinstance(raw_strength_override, bool):
                logger.warning(
                    "Ignoring boolean char_reference_strength_override=%r in ImageGenService.generate_image",
                    raw_strength_override,
                )
            else:
                try:
                    parsed_override = float(raw_strength_override)
                    if math.isfinite(parsed_override):
                        resolved_strength_override = parsed_override
                    else:
                        logger.warning(
                            "Ignoring non-finite char_reference_strength_override=%r in ImageGenService.generate_image",
                            raw_strength_override,
                        )
                except (TypeError, ValueError):
                    logger.warning(
                        "Ignoring non-numeric char_reference_strength_override=%r in ImageGenService.generate_image",
                        raw_strength_override,
                    )

        resolved_includes_protagonist = (
            bool(includes_protagonist)
            if includes_protagonist is not None
            else bool(req_obj.includes_protagonist if req_obj is not None else False)
        )
        resolved_user_ref_included = (
            bool(user_reference_included)
            if user_reference_included is not None
            else bool(req_obj.user_reference_included if req_obj is not None else False)
        )

        resolved_extra: dict[str, Any] = {}
        if req_obj is not None and isinstance(req_obj.extra, dict):
            resolved_extra.update(req_obj.extra)
        if isinstance(merged_overrides.get("extra"), dict):
            resolved_extra.update(merged_overrides["extra"])
        if isinstance(extra, dict):
            resolved_extra.update(extra)

        eff, secret_overrides = self._build_effective_config(base_cfg, merged_overrides)

        active_slot: dict[str, str] | None = None
        artist_tags = ""
        has_model_override = _has_explicit_model_override(merged_overrides, target_backend)

        if target_backend in ("sta1n", "nai_native"):
            has_artist_tags_override = (
                "artist_tags" in merged_overrides and merged_overrides["artist_tags"] is not None
            )
            if has_artist_tags_override:
                if not isinstance(merged_overrides["artist_tags"], str):
                    raise AppError(
                        "ERR_IMAGE_GEN_INVALID_CONFIG",
                        "overrides.artist_tags 必须为字符串",
                        status_code=400,
                    )
                artist_tags = normalize_prompt(merged_overrides["artist_tags"])

            if eff["enable_artist_slots"]:
                active_slot = _find_active_artist_slot(
                    eff["artist_slots"], str(eff["active_artist_slot"])
                )
                if not has_artist_tags_override:
                    artist_tags = (
                        normalize_prompt(active_slot["artists"]) if active_slot is not None else ""
                    )
                if not has_model_override and active_slot is not None:
                    slot_model = active_slot["model"].strip()
                    if slot_model:
                        if target_backend == "sta1n" and slot_model not in STA1N_MODELS:
                            logger.warning(
                                "Active artist slot %r (%s) specifies unsupported sta1n model %r (supported=%s)",
                                active_slot["id"],
                                active_slot["name"],
                                slot_model,
                                STA1N_MODELS,
                            )
                            raise AppError(
                                "ERR_IMAGE_GEN_INVALID_MODEL",
                                (
                                    f"当前画风槽位「{active_slot['name']}」指定了模型 {slot_model}，"
                                    f"但 sta1n 渠道仅支持 {', '.join(STA1N_MODELS)}。"
                                    "请切换其他画风槽位，或在设置中将该槽位的适用模型留空以沿用渠道默认模型。"
                                ),
                                status_code=400,
                                detail={
                                    "backend": "sta1n",
                                    "slot_id": active_slot["id"],
                                    "slot_name": active_slot["name"],
                                    "model": slot_model,
                                    "supported_models": list(STA1N_MODELS),
                                },
                            )
                        eff[target_backend]["model"] = slot_model
            elif not has_artist_tags_override:
                artist_tags = resolve_artist_tags(str(eff["artist_preset"]), str(eff["custom_artist"]))

        poll_interval_raw = merged_overrides.get("poll_interval")
        poll_interval = float(poll_interval_raw) if poll_interval_raw is not None else None

        provider = self._create_provider(
            target_backend,
            eff,
            secret_overrides,
            transport=transport,
            poll_interval=poll_interval,
        )

        width, height = _parse_resolution_safe(str(eff["resolution"]))
        resolved_negative = str(eff["negative_prompt"])
        seed_val = int(eff["seed"])

        if target_backend == "sta1n":
            resolved_model = str(eff["sta1n"]["model"])
            req = ImageGenRequest(
                prompt=effective_prompt,
                negative_prompt=resolved_negative,
                artist_tags=artist_tags,
                model=resolved_model,
                width=width,
                height=height,
                size_tier=str(eff["sta1n"]["size_tier"]),
                steps=int(eff["steps"]),
                scale=float(eff["scale"]),
                cfg_rescale=float(eff["cfg_rescale"]),
                sampler=str(eff["sampler"]),
                noise_schedule=str(eff["noise_schedule"]),
                seed=seed_val,
                extra=resolved_extra,
                kind=resolved_kind,
                backend_override=explicit_backend,
                reference_images=resolved_ref_images,
                reference_specs=resolved_ref_specs,
                char_captions=resolved_char_captions,
                char_reference_strength_override=resolved_strength_override,
                includes_protagonist=resolved_includes_protagonist,
                user_reference_included=resolved_user_ref_included,
            )
            params_snapshot: dict[str, Any] = {
                "raw_prompt": effective_prompt,
                "kind": resolved_kind,
                "enable_artist_slots": bool(eff["enable_artist_slots"]),
                "active_artist_slot": active_slot["id"] if active_slot is not None else None,
                "active_artist_slot_name": active_slot["name"] if active_slot is not None else None,
                "artist_preset": eff["artist_preset"],
                "size_tier": eff["sta1n"]["size_tier"],
                "steps": int(eff["steps"]),
                "scale": float(eff["scale"]),
                "cfg_rescale": float(eff["cfg_rescale"]),
                "sampler": eff["sampler"],
                "noise_schedule": eff["noise_schedule"],
            }
        elif target_backend == "nai_native":
            resolved_model = str(eff["nai_native"]["model"])
            req = ImageGenRequest(
                prompt=effective_prompt,
                negative_prompt=resolved_negative,
                artist_tags=artist_tags,
                model=resolved_model,
                width=width,
                height=height,
                steps=int(eff["steps"]),
                scale=float(eff["scale"]),
                cfg_rescale=float(eff["cfg_rescale"]),
                sampler=str(eff["sampler"]),
                noise_schedule=str(eff["noise_schedule"]),
                seed=seed_val,
                extra=resolved_extra,
                kind=resolved_kind,
                backend_override=explicit_backend,
                reference_images=resolved_ref_images,
                reference_specs=resolved_ref_specs,
                char_captions=resolved_char_captions,
                char_reference_strength_override=resolved_strength_override,
                includes_protagonist=resolved_includes_protagonist,
                user_reference_included=resolved_user_ref_included,
            )
            params_snapshot = {
                "raw_prompt": effective_prompt,
                "kind": resolved_kind,
                "enable_artist_slots": bool(eff["enable_artist_slots"]),
                "active_artist_slot": active_slot["id"] if active_slot is not None else None,
                "active_artist_slot_name": active_slot["name"] if active_slot is not None else None,
                "artist_preset": eff["artist_preset"],
                "resolution": eff["resolution"],
                "protocol_mode": eff["nai_native"]["protocol_mode"],
                "steps": int(eff["steps"]),
                "scale": float(eff["scale"]),
                "cfg_rescale": float(eff["cfg_rescale"]),
                "sampler": eff["sampler"],
                "noise_schedule": eff["noise_schedule"],
            }
        elif target_backend == "moss_image":
            moss_sec = eff["moss_image"]
            resolved_model = str(moss_sec["model"])
            moss_size = str(moss_sec["size"])
            moss_quality = str(moss_sec["quality"])
            moss_group = str(moss_sec.get("group") or "")
            moss_quality_preset = str(moss_sec.get("quality_preset") or "none")
            moss_negative_preset = str(moss_sec.get("negative_preset") or "none")
            moss_catalog_version = str(moss_sec.get("lora_catalog_version") or "")
            moss_loras = [dict(item) for item in (moss_sec.get("loras") or [])]

            raw_disable_edit_loras: Any = None
            if (
                "moss_disable_edit_loras" in merged_overrides
                and merged_overrides["moss_disable_edit_loras"] is not None
            ):
                raw_disable_edit_loras = merged_overrides["moss_disable_edit_loras"]
            elif (
                "disable_edit_loras" in merged_overrides
                and merged_overrides["disable_edit_loras"] is not None
            ):
                raw_disable_edit_loras = merged_overrides["disable_edit_loras"]
            elif (
                "moss_disable_edit_loras" in moss_override_sec
                and moss_override_sec["moss_disable_edit_loras"] is not None
            ):
                raw_disable_edit_loras = moss_override_sec["moss_disable_edit_loras"]
            elif (
                "disable_edit_loras" in moss_override_sec
                and moss_override_sec["disable_edit_loras"] is not None
            ):
                raw_disable_edit_loras = moss_override_sec["disable_edit_loras"]
            elif req_obj is not None:
                raw_disable_edit_loras = req_obj.moss_disable_edit_loras
            resolved_moss_disable_edit_loras = bool(raw_disable_edit_loras)

            resolved_moss_params: dict[str, Any] = {}
            if moss_sec.get("steps") is not None:
                resolved_moss_params["steps"] = moss_sec["steps"]
            if moss_sec.get("cfg") is not None:
                resolved_moss_params["cfg"] = moss_sec["cfg"]
            if moss_sec.get("shift") is not None:
                resolved_moss_params["shift"] = moss_sec["shift"]
            if str(moss_sec.get("sampler") or "").strip():
                resolved_moss_params["sampler"] = str(moss_sec["sampler"]).strip()
            if str(moss_sec.get("scheduler") or "").strip():
                resolved_moss_params["scheduler"] = str(moss_sec["scheduler"]).strip()
            if moss_sec.get("detail_amount") is not None:
                resolved_moss_params["detail_amount"] = moss_sec["detail_amount"]
            if moss_sec.get("post"):
                resolved_moss_params["post"] = dict(moss_sec["post"])
            if moss_sec.get("edit_strength") is not None:
                resolved_moss_params["edit_strength"] = moss_sec["edit_strength"]
            if req_obj is not None and isinstance(req_obj.moss_params, dict) and req_obj.moss_params:
                for pkey, pval in req_obj.moss_params.items():
                    if pkey not in merged_overrides and pkey not in moss_override_sec:
                        resolved_moss_params[pkey] = pval
            if isinstance(merged_overrides.get("moss_params"), dict) and merged_overrides["moss_params"]:
                resolved_moss_params.update(merged_overrides["moss_params"])

            req = ImageGenRequest(
                prompt=effective_prompt,
                negative_prompt=str(moss_sec.get("negative_prompt") or ""),
                artist_tags="",
                model=resolved_model,
                n=1,
                size=moss_size,
                quality=moss_quality,
                seed=int(moss_sec.get("seed", -1)),
                moss_loras=moss_loras,
                moss_params=resolved_moss_params,
                moss_group=moss_group,
                moss_quality_preset=moss_quality_preset,
                moss_negative_preset=moss_negative_preset,
                moss_catalog_version=moss_catalog_version,
                moss_disable_edit_loras=resolved_moss_disable_edit_loras,
                extra=resolved_extra,
                kind=resolved_kind,
                backend_override=explicit_backend,
                reference_images=resolved_ref_images,
                reference_specs=resolved_ref_specs,
                includes_protagonist=resolved_includes_protagonist,
                user_reference_included=resolved_user_ref_included,
            )
            params_snapshot = {
                "raw_prompt": effective_prompt,
                "kind": resolved_kind,
                "size": moss_size,
                "quality": moss_quality,
                "group": moss_group,
                "quality_preset": moss_quality_preset,
                "negative_preset": moss_negative_preset,
                "loras_count": len(moss_loras),
                "auto_high_on_edit": bool(moss_sec.get("auto_high_on_edit", True)),
                "enable_char_reference": bool(moss_sec.get("enable_char_reference", True)),
                "enable_user_char_reference": bool(moss_sec.get("enable_user_char_reference", False)),
            }
        else:
            gpt_sec = eff["gpt_image"]
            resolved_model = str(gpt_sec["model"])
            req = ImageGenRequest(
                prompt=effective_prompt,
                negative_prompt="",
                model=resolved_model,
                n=1,
                size=str(gpt_sec["size"]),
                quality=str(gpt_sec["quality"]),
                output_format=str(gpt_sec["output_format"]),
                background=str(gpt_sec["background"]),
                extra=resolved_extra,
                kind=resolved_kind,
                backend_override=explicit_backend,
                reference_images=resolved_ref_images,
                reference_specs=resolved_ref_specs,
                char_captions=resolved_char_captions,
                char_reference_strength_override=resolved_strength_override,
                includes_protagonist=resolved_includes_protagonist,
                user_reference_included=resolved_user_ref_included,
            )
            params_snapshot = {
                "raw_prompt": effective_prompt,
                "kind": resolved_kind,
                "api_mode": gpt_sec["api_mode"],
                "size": gpt_sec["size"],
                "quality": gpt_sec["quality"],
                "output_format": gpt_sec["output_format"],
                "background": gpt_sec["background"],
            }

        try:
            if pre_dispatch_guard is not None:
                guard_res = pre_dispatch_guard()
                if inspect.isawaitable(guard_res):
                    await guard_res
                if target_backend in ("moss_image", "nai_native") and (
                    req.reference_specs or req.reference_images or req.user_reference_included
                ):
                    await self._recheck_ref_permissions_after_guard(
                        target_backend=target_backend,
                        req=req,
                        provider=provider,
                        merged_overrides=merged_overrides,
                        params_snapshot=params_snapshot,
                        pre_dispatch_guard=pre_dispatch_guard,
                    )
            result = await provider.generate(req)
        except ImageGenError as exc:
            mapped_status = (
                502
                if target_backend == "moss_image" and exc.status_code in (401, 403)
                else exc.status_code
            )
            logger.warning(
                "Image generation failed (backend=%s, model=%s, code=%s, status=%s): %s",
                target_backend,
                resolved_model,
                exc.code,
                mapped_status,
                exc.message,
            )
            raise AppError(
                exc.code,
                exc.message,
                status_code=mapped_status,
                detail=exc.detail,
            ) from exc
        finally:
            close_fn = getattr(provider, "aclose", None)
            if callable(close_fn):
                await close_fn()

        if not result.images:
            raise AppError(
                "ERR_IMAGE_GEN_EMPTY_RESULT",
                "生图引擎未返回有效图片数据",
                status_code=502,
            )

        self.settings.ensure_data_dirs()
        saved_images: list[dict[str, Any]] = []
        newly_created_ids: set[str] = set()
        candidate_bound_ids: set[str] = set()
        now = utc_now_iso()

        # Merge provider execution metadata (especially char_reference_* runtime outcome)
        # into params_snapshot BEFORE persisting generated_images.params_json.
        result_meta = result.meta if isinstance(result.meta, dict) else {}
        for key in _CHAR_REF_META_KEYS:
            if key in result_meta:
                params_snapshot[key] = result_meta[key]
        if target_backend == "moss_image":
            params_snapshot["moss_applied_loras"] = (
                list(result_meta["applied_loras"])
                if isinstance(result_meta.get("applied_loras"), list)
                else []
            )
            for moss_meta_key in (
                "moss_size",
                "moss_quality",
                "moss_requested_quality",
                "moss_auto_upgraded_quality",
                "moss_budget_work",
                "moss_budget_limit",
                "edit_lora_filtered",
                "edit_lora_filter_reasons",
                "moss_catalog_version",
            ):
                if moss_meta_key in result_meta:
                    params_snapshot[moss_meta_key] = result_meta[moss_meta_key]
        params_snapshot.setdefault("char_reference_count", 0)
        params_snapshot.setdefault("user_reference_included", False)
        scene_framing_mode = req.extra.get("scene_framing_mode") if isinstance(req.extra, dict) else None
        if isinstance(scene_framing_mode, str) and scene_framing_mode.strip():
            params_snapshot["scene_framing_mode"] = scene_framing_mode.strip()
            params_snapshot["includes_protagonist"] = resolved_includes_protagonist
        elif resolved_includes_protagonist:
            params_snapshot["includes_protagonist"] = True
        char_ref_status = _extract_char_ref_status(params_snapshot)

        params_json = json.dumps(params_snapshot, ensure_ascii=False)
        resolved_char_id = (
            character_id.strip() if isinstance(character_id, str) and character_id.strip() else None
        )

        try:
            for img in result.images:
                raw_bytes = img.data
                if not raw_bytes:
                    continue
                detected = detect_image_magic(raw_bytes)
                if detected is None:
                    logger.warning(
                        "Rejected non-image bytes returned by image_gen backend=%s head=%s",
                        target_backend,
                        raw_bytes[:12].hex(),
                    )
                    raise AppError(
                        "ERR_IMAGE_GEN_INVALID_IMAGE",
                        "上游返回的数据不是有效的图片格式（仅支持 PNG/JPEG/WEBP/GIF）",
                        status_code=502,
                    )

                mime, ext = detected
                img_w, img_h = img.width, img.height
                if img_w is None or img_h is None:
                    parsed_w, parsed_h = extract_image_dimensions(raw_bytes)
                    img_w = img_w if img_w is not None else parsed_w
                    img_h = img_h if img_h is not None else parsed_h

                asset_id = f"gen_{py_secrets.token_hex(8)}"
                etag = _compute_weak_etag(raw_bytes)
                byte_size = len(raw_bytes)
                target_path = self._resolve_disk_path(asset_id, ext)

                try:
                    _atomic_write_binary(target_path, raw_bytes, mode=0o600)
                except Exception as exc:
                    try:
                        target_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    logger.error("Atomic write failed for generated image %s: %r", asset_id, exc)
                    raise AppError(
                        "ERR_IMAGE_GEN_STORAGE_FAILED",
                        "生成图片落盘失败",
                        status_code=500,
                        detail={"reason": str(exc)},
                    ) from exc

                # P2-R12-02: Register candidate asset_id BEFORE entering write_transaction so
                # cancellation during SQLite COMMIT still triggers message_id cleanup.
                if message_id is not None:
                    candidate_bound_ids.add(asset_id)
                try:
                    async with self.db.write_transaction() as conn:
                        await conn.execute(
                            """
                            INSERT INTO generated_images (
                              id, character_id, message_id, kind, backend_type, model_id,
                              prompt, negative_prompt, params_json, file_ext, mime,
                              byte_size, etag, width, height, seed, pinned, created_at
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                asset_id,
                                resolved_char_id,
                                message_id,
                                resolved_kind,
                                str(result.backend or target_backend),
                                str(result.model or resolved_model),
                                str(result.final_prompt or effective_prompt),
                                str(result.negative_prompt or ""),
                                params_json,
                                ext,
                                mime,
                                byte_size,
                                etag,
                                img_w,
                                img_h,
                                result.seed,
                                1 if pinned else 0,
                                now,
                            ),
                        )
                except Exception:
                    try:
                        target_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise

                self._touch_asset(asset_id, target_path)
                newly_created_ids.add(asset_id)
                saved_images.append(
                    {
                        "asset_id": asset_id,
                        "url": f"/api/image-gen/assets/{asset_id}",
                        "etag": etag,
                        "width": img_w,
                        "height": img_h,
                        "mime_type": mime,
                        "file_ext": ext,
                        "bytes": byte_size,
                    }
                )

            if not saved_images:
                raise AppError(
                    "ERR_IMAGE_GEN_EMPTY_RESULT",
                    "生图引擎返回的图片数据为空",
                    status_code=502,
                )

            await self.enforce_lru_limit(exclude_asset_ids=newly_created_ids)
        except BaseException:
            # P2-R11-01 / P2-R12-02: If a multi-image batch fails or is cancelled partway through
            # (including cancellation arriving right at SQLite COMMIT), shield-unbind message_id on
            # every candidate/persisted asset from this batch so query_history() never retains stale
            # message bindings.
            cleanup_ids = sorted(newly_created_ids | candidate_bound_ids)
            if cleanup_ids and message_id is not None:
                placeholders = ",".join("?" for _ in cleanup_ids)

                async def _unbind_partial_batch() -> None:
                    await self.db.execute_write(
                        f"UPDATE generated_images SET message_id = NULL WHERE id IN ({placeholders})",
                        tuple(cleanup_ids),
                    )

                cleanup_task = asyncio.ensure_future(_unbind_partial_batch())
                while not cleanup_task.done():
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        continue
                    except Exception as cleanup_exc:  # noqa: BLE001
                        logger.warning(
                            "Failed unbinding partial-batch generated_images.message_id for assets=%s: %s",
                            cleanup_ids,
                            cleanup_exc,
                        )
                        break
                if cleanup_task.done() and not cleanup_task.cancelled():
                    task_exc = cleanup_task.exception()
                    if isinstance(task_exc, Exception):
                        logger.warning(
                            "Failed unbinding partial-batch generated_images.message_id for assets=%s: %s",
                            cleanup_ids,
                            task_exc,
                        )
            raise

        first_img = saved_images[0]
        return GeneratedImageResponse(
            {
                "ok": True,
                "asset_id": first_img["asset_id"],
                "asset_url": first_img["url"],
                "file_ext": first_img["file_ext"],
                "mime_type": first_img["mime_type"],
                "kind": resolved_kind,
                "backend": str(result.backend or target_backend),
                "model": str(result.model or resolved_model),
                "final_prompt": str(result.final_prompt or effective_prompt),
                "negative_prompt": str(result.negative_prompt or ""),
                "seed": result.seed,
                "elapsed_ms": int(result.elapsed_ms),
                "images": saved_images,
                **char_ref_status,
            }
        )

    async def fetch_sta1n_quota(
        self,
        overrides: dict[str, Any] | None = None,
        *,
        transport: Any = None,
    ) -> dict[str, Any]:
        """Query sta1n account balance / remaining points via ``POST /api/api/getUser``."""
        base_cfg = await self.get_raw_config()
        merged_overrides = dict(overrides) if isinstance(overrides, dict) else {}
        merged_overrides["backend"] = "sta1n"
        eff, secret_overrides = self._build_effective_config(base_cfg, merged_overrides)

        provider = self._create_provider(
            "sta1n",
            eff,
            secret_overrides,
            transport=transport,
        )
        assert isinstance(provider, Sta1nProvider) or hasattr(provider, "fetch_quota")
        try:
            quota = await provider.fetch_quota()
        except ImageGenError as exc:
            raise AppError(
                exc.code,
                exc.message,
                status_code=exc.status_code,
                detail=exc.detail,
            ) from exc
        finally:
            close_fn = getattr(provider, "aclose", None)
            if callable(close_fn):
                await close_fn()

        return {
            "ok": bool(quota.ok),
            "value": quota.value,
            "balance": quota.balance,
            "enabled": quota.enabled,
            "message": str(quota.message or ""),
        }

    async def fetch_moss_loras(
        self,
        *,
        overrides: dict[str, Any] | None = None,
        transport: Any = None,
    ) -> dict[str, Any]:
        """Fetch the free Starbridge MOSS LoRA catalog via ``GET /v1/loras?model=...``.

        Supports unsaved ``overrides`` (``base_url``, ``api_key``, ``model``, ``group``,
        ``proxy_url``, ``moss_image``) without persisting temporary credentials to DB.
        """
        base_cfg = await self.get_raw_config()
        merged_overrides = dict(overrides) if isinstance(overrides, dict) else {}
        merged_overrides["backend"] = "moss_image"
        eff, secret_overrides = self._build_effective_config(base_cfg, merged_overrides)

        sec = eff["moss_image"]
        if bool(sec.get("_cross_origin_key_blocked")) and not secret_overrides.get("moss_api_key"):
            raise ImageGenConfigError(
                "目标接口地址与已保存密钥的站点不同，请填写新地址的 API Key 后再拉取目录",
                code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                detail={"backend": "moss_image", "reason": "cross_origin_requires_new_api_key"},
            )
        api_key = secret_overrides.get("moss_api_key") or self._decrypt_optional(
            sec.get("api_key_enc"), label="moss_image.api_key_enc"
        )
        if not api_key:
            raise ImageGenConfigError(
                "MOSS Image 渠道尚未配置 API Key，请先在「模型与设置 → 生图引擎」填写或保存密钥后再拉取 LoRA 目录",
                code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                detail={"backend": "moss_image"},
            )
        base_url = str(sec.get("base_url") or "").strip()
        if not base_url:
            raise ImageGenConfigError(
                "请先在生图设置中填写 MOSS Image 接口地址 (Base URL)",
                code="ERR_IMAGE_GEN_NOT_CONFIGURED",
                detail={"backend": "moss_image"},
            )

        effective_transport = transport if transport is not None else self._transport
        try:
            return await _moss_image_mod.fetch_moss_loras(
                base_url=base_url,
                api_key=api_key,
                model=str(sec.get("model") or DEFAULT_MOSS_MODEL),
                group=str(sec.get("group") or ""),
                proxy_url=str(sec.get("proxy_url") or ""),
                transport=effective_transport,
            )
        except ImageGenError as exc:
            mapped_status = 502 if exc.status_code in (401, 403) else exc.status_code
            raise AppError(
                exc.code,
                exc.message,
                status_code=mapped_status,
                detail=exc.detail,
            ) from exc

    # ------------------------------------------------------------------
    # Safe asset path resolution, history, deletion & pinned-safe LRU eviction
    # ------------------------------------------------------------------

    def _validate_asset_id(self, asset_id: str) -> str:
        if not isinstance(asset_id, str) or not _SAFE_ASSET_ID_RE.fullmatch(asset_id):
            raise AppError(
                "ERR_INVALID_IMAGE_ASSET_ID",
                "无效的图片资产 ID",
                status_code=400,
                detail={"asset_id": asset_id},
            )
        return asset_id

    def _resolve_disk_path(self, asset_id: str, ext: str) -> Path:
        self._validate_asset_id(asset_id)
        safe_ext = _normalize_ext(ext)
        root = self.settings.generated_images_dir.resolve()
        candidate = (root / f"{asset_id}.{safe_ext}").resolve()
        if candidate.parent != root:
            raise AppError("ERR_INVALID_IMAGE_ASSET_ID", "图片资产路径越界被拒绝", status_code=400)
        return candidate

    def _touch_asset(self, asset_id: str, path: Path | None = None) -> None:
        now_ns = max(time.time_ns(), self._last_tick_ns + 1)
        self._last_tick_ns = now_ns
        self._last_access_ns[asset_id] = now_ns
        if path is not None and path.is_file():
            try:
                os.utime(path, ns=(now_ns, now_ns))
            except OSError:
                pass

    def _get_asset_access_ns(self, row: Any) -> int:
        asset_id = str(row["id"])
        in_mem = self._last_access_ns.get(asset_id)
        if in_mem is not None:
            return in_mem
        try:
            candidate = self._resolve_disk_path(asset_id, str(row["file_ext"]))
            if candidate.is_file():
                return int(candidate.stat().st_mtime_ns)
        except (AppError, OSError):
            pass
        return _parse_iso_ns(row["created_at"])

    async def resolve_asset(self, asset_id: str) -> tuple[Path, str, str]:
        """Validate ``asset_id`` and resolve its on-disk path, MIME type, and weak ETag."""
        self._validate_asset_id(asset_id)
        row = await self.db.fetchone(
            "SELECT id, file_ext, mime, etag, byte_size FROM generated_images WHERE id = ?",
            (asset_id,),
        )
        if row is None:
            raise AppError("ERR_IMAGE_ASSET_NOT_FOUND", f"图片资产不存在：{asset_id}", status_code=404)

        ext = _normalize_ext(row["file_ext"])
        candidate = self._resolve_disk_path(asset_id, ext)
        if not candidate.is_file() or candidate.is_symlink():
            raise AppError("ERR_IMAGE_ASSET_NOT_FOUND", f"图片文件不存在：{asset_id}", status_code=404)

        mime = str(row["mime"] or _EXT_TO_MIME.get(ext, "image/png"))
        etag = str(row["etag"] or "")
        return candidate, mime, etag

    async def load_asset(self, asset_id: str) -> tuple[bytes, str, str]:
        """Load image asset bytes, MIME type, and weak ETag; updates LRU access time."""
        path, mime, etag = await self.resolve_asset(asset_id)
        try:
            raw = path.read_bytes()
        except OSError as exc:
            logger.error("Failed reading generated image asset %s: %r", asset_id, exc)
            raise AppError("ERR_IMAGE_ASSET_NOT_FOUND", f"读取图片文件失败：{asset_id}", status_code=404) from exc
        if not raw:
            raise AppError("ERR_IMAGE_ASSET_NOT_FOUND", f"图片文件为空：{asset_id}", status_code=404)

        self._touch_asset(asset_id, path)
        effective_etag = etag if etag.startswith(('W/"', '"')) else _compute_weak_etag(raw)
        return raw, mime, effective_etag

    async def read_asset_bytes(self, asset_id: str) -> tuple[bytes, str] | None:
        """Read raw bytes and MIME type for ``asset_id`` (updating LRU), or return ``None`` if missing/invalid."""
        if not isinstance(asset_id, str) or not _SAFE_ASSET_ID_RE.fullmatch(asset_id):
            logger.warning("read_asset_bytes rejected invalid asset_id=%r", asset_id)
            return None
        try:
            raw, mime, _etag = await self.load_asset(asset_id)
            return raw, mime
        except AppError as exc:
            logger.warning(
                "read_asset_bytes failed for asset_id=%s (code=%s): %s",
                asset_id,
                exc.code,
                exc.message,
            )
            return None

    @staticmethod
    def _escape_like(term: str) -> str:
        return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    @staticmethod
    def _row_to_history_item(row: Any) -> dict[str, Any]:
        keys = row.keys()
        aid = str(row["id"])
        asset_url = f"/api/image-gen/assets/{aid}"
        backend_type = str(row["backend_type"])
        model_id = str(row["model_id"] or "")
        byte_size = int(row["byte_size"] or 0)
        msg_recalled = bool(row["message_recalled_at"] is not None) if "message_recalled_at" in keys else False
        parsed_params = (
            _parse_params_json_safe(row["params_json"], asset_id=aid)
            if "params_json" in keys
            else {}
        )
        char_ref_status = _extract_char_ref_status(parsed_params)
        return {
            "id": aid,
            "asset_id": aid,
            "asset_url": asset_url,
            "url": asset_url,
            "etag": str(row["etag"] or ""),
            "character_id": row["character_id"],
            "character_name": row["character_name"] if "character_name" in keys else None,
            "message_id": row["message_id"],
            "room_key": row["room_key"] if "room_key" in keys else None,
            "message_recalled": msg_recalled,
            "kind": str(row["kind"] or "unknown") if "kind" in keys else "unknown",
            "backend_type": backend_type,
            "backend": backend_type,
            "model_id": model_id,
            "model": model_id,
            "prompt": str(row["prompt"]),
            "negative_prompt": str(row["negative_prompt"] or ""),
            "width": row["width"],
            "height": row["height"],
            "seed": row["seed"],
            "mime_type": str(row["mime"]),
            "byte_size": byte_size,
            "bytes": byte_size,
            "pinned": bool(row["pinned"]),
            "created_at": str(row["created_at"]),
            **char_ref_status,
        }

    async def query_history(
        self,
        *,
        limit: int = 24,
        offset: int = 0,
        character_id: str | None = None,
        kind: str | None = None,
        backend_type: str | None = None,
        pinned: bool | None = None,
        q: str | None = None,
    ) -> dict[str, Any]:
        """Query generated images gallery with pagination, multi-facet filters, and joined metadata."""
        safe_limit = max(1, min(100, int(limit)))
        safe_offset = max(0, int(offset))

        conditions: list[str] = []
        params: list[Any] = []

        if isinstance(character_id, str) and character_id.strip():
            conditions.append("gi.character_id = ?")
            params.append(character_id.strip())
        if isinstance(kind, str) and kind.strip():
            conditions.append("gi.kind = ?")
            params.append(kind.strip())
        if isinstance(backend_type, str) and backend_type.strip():
            conditions.append("gi.backend_type = ?")
            params.append(backend_type.strip())
        if pinned is not None:
            conditions.append("gi.pinned = ?")
            params.append(1 if pinned else 0)
        if isinstance(q, str) and q.strip():
            escaped = self._escape_like(q.strip().lower())
            like_pat = f"%{escaped}%"
            conditions.append(
                "(LOWER(gi.prompt) LIKE ? ESCAPE '\\' OR LOWER(COALESCE(c.name, '')) LIKE ? ESCAPE '\\')"
            )
            params.extend([like_pat, like_pat])

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        count_row = await self.db.fetchone(
            f"""
            SELECT COUNT(*) AS total
            FROM generated_images gi
            LEFT JOIN characters c ON c.id = gi.character_id
            {where_sql}
            """,
            tuple(params),
        )
        total = int(count_row["total"]) if count_row is not None else 0
        stats = await self.get_cache_stats()

        rows = await self.db.fetchall(
            f"""
            SELECT gi.id, gi.character_id, gi.message_id, gi.kind, gi.backend_type, gi.model_id,
                   gi.prompt, gi.negative_prompt, gi.params_json, gi.file_ext, gi.mime, gi.byte_size,
                   gi.etag, gi.width, gi.height, gi.seed, gi.pinned, gi.created_at,
                   c.name AS character_name,
                   tm.room_key AS room_key,
                   tm.recalled_at AS message_recalled_at
            FROM generated_images gi
            LEFT JOIN characters c ON c.id = gi.character_id
            LEFT JOIN timeline_messages tm ON tm.id = gi.message_id
            {where_sql}
            ORDER BY gi.created_at DESC, gi.rowid DESC
            LIMIT ? OFFSET ?
            """,
            (*params, safe_limit, safe_offset),
        )
        items = [self._row_to_history_item(row) for row in rows]
        return {
            "items": items,
            "total": total,
            "has_more": (safe_offset + len(items)) < total,
            "total_bytes": stats["cache_bytes"],
            "count": stats["cache_files"],
        }

    async def list_history(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        character_id: str | None = None,
        kind: str | None = None,
        backend_type: str | None = None,
        pinned: bool | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        """List recent generated images newest-first (backward-compatible list helper)."""
        result = await self.query_history(
            limit=limit,
            offset=offset,
            character_id=character_id,
            kind=kind,
            backend_type=backend_type,
            pinned=pinned,
            q=q,
        )
        return result["items"]

    async def update_asset(self, asset_id: str, *, pinned: bool) -> dict[str, Any]:
        """Update pinned/favorite status for a generated image asset and return the latest gallery item."""
        self._validate_asset_id(asset_id)
        if not isinstance(pinned, bool):
            raise AppError(
                "ERR_IMAGE_GEN_INVALID_CONFIG",
                "pinned 必须为布尔值",
                status_code=400,
            )

        existing = await self.db.fetchone(
            "SELECT id FROM generated_images WHERE id = ?",
            (asset_id,),
        )
        if existing is None:
            raise AppError("ERR_IMAGE_ASSET_NOT_FOUND", f"图片资产不存在：{asset_id}", status_code=404)

        async with self.db.write_transaction() as conn:
            await conn.execute(
                "UPDATE generated_images SET pinned = ? WHERE id = ?",
                (1 if pinned else 0, asset_id),
            )

        row = await self.db.fetchone(
            """
            SELECT gi.id, gi.character_id, gi.message_id, gi.kind, gi.backend_type, gi.model_id,
                   gi.prompt, gi.negative_prompt, gi.params_json, gi.file_ext, gi.mime, gi.byte_size,
                   gi.etag, gi.width, gi.height, gi.seed, gi.pinned, gi.created_at,
                   c.name AS character_name,
                   tm.room_key AS room_key,
                   tm.recalled_at AS message_recalled_at
            FROM generated_images gi
            LEFT JOIN characters c ON c.id = gi.character_id
            LEFT JOIN timeline_messages tm ON tm.id = gi.message_id
            WHERE gi.id = ?
            """,
            (asset_id,),
        )
        if row is None:
            raise AppError("ERR_IMAGE_ASSET_NOT_FOUND", f"图片资产不存在：{asset_id}", status_code=404)
        return self._row_to_history_item(row)

    @staticmethod
    async def _strip_message_attachments_tx(
        conn: Any,
        msg_asset_map: dict[int, set[str]],
    ) -> int:
        """Remove deleted generated-image attachment entries from linked timeline_messages atomically."""
        updated_messages = 0
        for msg_id, asset_ids in msg_asset_map.items():
            if not asset_ids:
                continue
            async with conn.execute(
                "SELECT attachments_json FROM timeline_messages WHERE id = ?",
                (int(msg_id),),
            ) as cur:
                msg_row = await cur.fetchone()
            if msg_row is None:
                continue
            raw_json = msg_row["attachments_json"] or "[]"
            try:
                parsed = json.loads(raw_json)
            except (TypeError, ValueError):
                logger.warning(
                    "Corrupted attachments_json on timeline_messages.id=%s while detaching assets=%s",
                    msg_id,
                    sorted(asset_ids),
                )
                continue
            if not isinstance(parsed, list):
                continue

            target_urls = {f"/api/image-gen/assets/{aid}" for aid in asset_ids}
            kept: list[Any] = []
            removed = 0
            for item in parsed:
                if isinstance(item, dict):
                    item_asset_id = str(item.get("asset_id") or "").strip()
                    item_id = str(item.get("id") or "").strip()
                    item_url = str(item.get("url") or "").strip()
                    if (
                        item_asset_id in asset_ids
                        or item_id in asset_ids
                        or item_url in target_urls
                    ):
                        removed += 1
                        continue
                kept.append(item)

            if removed > 0:
                await conn.execute(
                    "UPDATE timeline_messages SET attachments_json = ? WHERE id = ?",
                    (json.dumps(kept, ensure_ascii=False), int(msg_id)),
                )
                updated_messages += 1
                logger.info(
                    "Detached %d deleted image attachment(s) from timeline_messages.id=%s (assets=%s)",
                    removed,
                    msg_id,
                    sorted(asset_ids),
                )
        return updated_messages

    async def delete_asset(self, asset_id: str) -> dict[str, Any]:
        """Delete a single generated image asset from DB and disk, stripping linked chat attachments."""
        self._validate_asset_id(asset_id)
        row = await self.db.fetchone(
            "SELECT id, file_ext, byte_size, message_id FROM generated_images WHERE id = ?",
            (asset_id,),
        )
        if row is None:
            raise AppError("ERR_IMAGE_ASSET_NOT_FOUND", f"图片资产不存在：{asset_id}", status_code=404)

        byte_size = int(row["byte_size"])
        ext = _normalize_ext(row["file_ext"])
        linked_msg_id = row["message_id"]

        detached_messages = 0
        async with self.db.write_transaction() as conn:
            if linked_msg_id is not None:
                detached_messages = await self._strip_message_attachments_tx(
                    conn, {int(linked_msg_id): {asset_id}}
                )
            await conn.execute("DELETE FROM generated_images WHERE id = ?", (asset_id,))

        self._last_access_ns.pop(asset_id, None)
        try:
            path = self._resolve_disk_path(asset_id, ext)
            if path.exists() and not path.is_symlink():
                path.unlink(missing_ok=True)
        except (AppError, OSError) as exc:
            logger.warning("Failed removing generated image file %s: %r", asset_id, exc)

        return {
            "ok": True,
            "deleted": True,
            "asset_id": asset_id,
            "freed_bytes": byte_size,
            "detached_messages": detached_messages,
        }

    async def clear_assets(self, *, include_pinned: bool = False) -> dict[str, Any]:
        """Clear generated image cache; strips linked chat attachments and preserves ``pinned = 1`` unless forced."""
        if include_pinned:
            rows = await self.db.fetchall("SELECT id, file_ext, byte_size, message_id FROM generated_images")
            pinned_ids: set[str] = set()
        else:
            rows = await self.db.fetchall(
                "SELECT id, file_ext, byte_size, message_id FROM generated_images WHERE pinned = 0"
            )
            pinned_rows = await self.db.fetchall("SELECT id FROM generated_images WHERE pinned != 0")
            pinned_ids = {str(r["id"]) for r in pinned_rows}

        deleted_count = len(rows)
        freed_bytes = sum(int(r["byte_size"]) for r in rows)
        msg_asset_map: dict[int, set[str]] = {}
        for r in rows:
            if r["message_id"] is not None:
                msg_asset_map.setdefault(int(r["message_id"]), set()).add(str(r["id"]))

        detached_messages = 0
        async with self.db.write_transaction() as conn:
            if msg_asset_map:
                detached_messages = await self._strip_message_attachments_tx(conn, msg_asset_map)
            if include_pinned:
                await conn.execute("DELETE FROM generated_images")
            else:
                await conn.execute("DELETE FROM generated_images WHERE pinned = 0")

        root = self.settings.generated_images_dir.resolve()
        for row in rows:
            aid = str(row["id"])
            self._last_access_ns.pop(aid, None)
            try:
                path = self._resolve_disk_path(aid, str(row["file_ext"]))
                if path.exists() and not path.is_symlink():
                    path.unlink(missing_ok=True)
            except (AppError, OSError) as exc:
                logger.warning("Failed deleting generated image file %s: %r", aid, exc)

        if root.is_dir():
            for child in root.iterdir():
                if (
                    child.is_file()
                    and not child.is_symlink()
                    and child.parent.resolve() == root
                    and child.suffix.lstrip(".").lower() in _EXT_TO_MIME
                    and child.stem not in pinned_ids
                ):
                    try:
                        child.unlink(missing_ok=True)
                    except OSError as exc:
                        logger.warning("Failed sweeping orphan image file %s: %r", child, exc)

        logger.info(
            "Cleared generated image cache (deleted=%d, freed=%d bytes, kept_pinned=%d, detached_msgs=%d)",
            deleted_count,
            freed_bytes,
            len(pinned_ids),
            detached_messages,
        )
        return {
            "ok": True,
            "cleared": True,
            "deleted_count": deleted_count,
            "freed_bytes": freed_bytes,
            "kept_pinned": len(pinned_ids),
            "detached_messages": detached_messages,
        }

    async def enforce_lru_limit(
        self,
        *,
        exclude_asset_ids: set[str] | None = None,
        max_bytes_override: int | None = None,
    ) -> dict[str, Any]:
        """Evict least-recently-used unpinned images when total size exceeds ``cache_max_mb``.

        Assets with ``pinned = 1`` are strictly immune to LRU eviction.
        """
        if max_bytes_override is not None:
            max_bytes = int(max_bytes_override)
        elif self._cache_max_bytes_override is not None:
            max_bytes = int(self._cache_max_bytes_override)
        else:
            cfg = await self.get_raw_config()
            max_bytes = int(cfg["cache_max_mb"]) * 1024 * 1024

        rows = await self.db.fetchall(
            "SELECT id, file_ext, byte_size, pinned, message_id, created_at FROM generated_images"
        )
        total_bytes = sum(int(r["byte_size"]) for r in rows)
        if total_bytes <= max_bytes:
            return {
                "evicted_count": 0,
                "freed_bytes": 0,
                "remaining_bytes": total_bytes,
                "max_bytes": max_bytes,
            }

        excluded = exclude_asset_ids or set()
        candidates = [
            row
            for row in rows
            if int(row["pinned"]) == 0 and str(row["id"]) not in excluded
        ]
        ordered = sorted(
            candidates,
            key=lambda r: (self._get_asset_access_ns(r), str(r["created_at"]), str(r["id"])),
        )

        victims: list[Any] = []
        freed_bytes = 0
        for row in ordered:
            if total_bytes - freed_bytes <= max_bytes:
                break
            victims.append(row)
            freed_bytes += int(row["byte_size"])

        if not victims:
            logger.info(
                "Generated images total %d bytes exceeds limit %d bytes, but all remaining assets are pinned or active",
                total_bytes,
                max_bytes,
            )
            return {
                "evicted_count": 0,
                "freed_bytes": 0,
                "remaining_bytes": total_bytes,
                "max_bytes": max_bytes,
            }

        victim_msg_map: dict[int, set[str]] = {}
        for row in victims:
            if row["message_id"] is not None:
                victim_msg_map.setdefault(int(row["message_id"]), set()).add(str(row["id"]))

        async with self.db.write_transaction() as conn:
            if victim_msg_map:
                await self._strip_message_attachments_tx(conn, victim_msg_map)
            for row in victims:
                await conn.execute("DELETE FROM generated_images WHERE id = ?", (str(row["id"]),))

        for row in victims:
            aid = str(row["id"])
            self._last_access_ns.pop(aid, None)
            try:
                path = self._resolve_disk_path(aid, str(row["file_ext"]))
                if path.exists() and not path.is_symlink():
                    path.unlink(missing_ok=True)
            except (AppError, OSError) as exc:
                logger.warning("Failed removing LRU-evicted image file %s: %r", aid, exc)

        remaining_bytes = max(0, total_bytes - freed_bytes)
        logger.info(
            "Evicted %d generated image(s) via LRU (freed=%d bytes, remaining=%d/%d bytes)",
            len(victims),
            freed_bytes,
            remaining_bytes,
            max_bytes,
        )
        return {
            "evicted_count": len(victims),
            "freed_bytes": freed_bytes,
            "remaining_bytes": remaining_bytes,
            "max_bytes": max_bytes,
        }
