"""Starbridge MOSS Image (``moss-image``) provider and LoRA catalog fetcher."""

from __future__ import annotations

import io
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from app.chat.timeline_service import detect_image_magic
from app.image_gen.base import (
    PRE_REQUEST_CONNECT_ERRORS,
    ImageGenError,
    ImageGenProvider,
    build_image_httpx_client,
    decode_base64_image,
    redact_url_secrets,
    safe_error_snippet,
)
from app.image_gen.types import (
    DEFAULT_MOSS_BASE_URL,
    DEFAULT_MOSS_MODEL,
    DEFAULT_MOSS_QUALITY,
    DEFAULT_MOSS_SIZE,
    MOSS_CFG_MAX,
    MOSS_CFG_MIN,
    MOSS_DETAIL_MAX,
    MOSS_DETAIL_MIN,
    MOSS_EDIT_STRENGTH_MAX,
    MOSS_MAX_MIX,
    MOSS_MAX_PROMPT_CHARS,
    MOSS_MAX_REFERENCES,
    MOSS_MAX_SEED,
    MOSS_POST_KEYS,
    MOSS_QUALITIES,
    MOSS_REF_MAX_SINGLE_BYTES,
    MOSS_REF_MAX_TOTAL_BYTES,
    MOSS_SAMPLERS,
    MOSS_SCHEDULERS,
    MOSS_SERVER_MANAGED_KEYS,
    MOSS_SHIFT_MAX,
    MOSS_SHIFT_MIN,
    MOSS_STEPS_MAX,
    MOSS_STEPS_MIN,
    GeneratedImageBytes,
    ImageGenRequest,
    ImageGenResult,
    ReferenceImageSpec,
    compose_moss_prompt_and_negative,
    evaluate_moss_sampling_budget,
    extract_image_dimensions,
    is_moss_4k_size,
    normalize_moss_loras,
    normalize_moss_post,
    validate_moss_size,
)
from app.tts.fish_audio import normalize_proxy_url

logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT = 180.0
DEFAULT_CONNECT_TIMEOUT = 15.0
DEFAULT_LORA_FETCH_TIMEOUT = 20.0

_SAFE_FAILOVER_STATUS_CODES: frozenset[int] = frozenset({401, 403, 429, 502, 503})
_ALLOWED_REF_MIMES: frozenset[str] = frozenset({"image/png", "image/jpeg", "image/webp"})
_REF_MIN_SIDE = 32
_REF_MAX_SIDE = 12_000
_REF_MAX_PIXELS = 24_000_000
_REF_MAX_ASPECT_RATIO = 32.0

_STRIPPABLE_MOSS_SUFFIXES: tuple[str, ...] = (
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/loras",
    "/images/generations",
    "/images/edits",
    "/loras",
    "/v1",
)

_FORBIDDEN_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "stream",
        "background",
        "partial_images",
        "output_compression",
        "quality_preset",
        "negative_preset",
    }
)

_PREFIXED_SECRET_RE = re.compile(r"\b(?:sk|pst)-[A-Za-z0-9._~+/-]{8,}\b")


@dataclass(slots=True)
class _PreparedMossRef:
    """Validated MOSS edit reference image ready for multipart upload."""

    data: bytes
    mime: str
    ext: str
    role: str = "character"
    source_tag: str = ""
    width: int | None = None
    height: int | None = None


def _encode_group_header(group: str) -> str:
    """URL percent-encode ``X-New-API-Group`` per Starbridge spec (UTF-8, safe ``-_.~``).

    Keeps ASCII group names like ``MOSS`` verbatim, encodes Chinese names such as
    ``自部署`` -> ``%E8%87%AA%E9%83%A8%E7%BD%B2`` and spaces -> ``%20``, and rejects
    control characters to prevent HTTP header injection.
    """
    cleaned = (group or "").strip()
    if not cleaned:
        return ""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            "MOSS 分组名称不能包含换行或控制字符",
            status_code=400,
        )
    return quote(cleaned, safe="-_.~", encoding="utf-8")


def _encode_catalog_version_header(version: str) -> str:
    """Safely format ``X-Moss-Catalog-Version`` as an ASCII HTTP header value."""
    cleaned = (version or "").strip()
    if not cleaned:
        return ""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        logger.warning("Ignored MOSS catalog_version containing control characters")
        return ""
    if all(0x21 <= ord(ch) <= 0x7E for ch in cleaned):
        return cleaned
    encoded = quote(cleaned, safe="-_.~:", encoding="utf-8")
    logger.info("Percent-encoded non-ASCII/spaced MOSS catalog_version for HTTP header")
    return encoded


def _redact_moss_snippet(
    raw: bytes | str,
    *,
    api_key: str = "",
    limit: int = 360,
) -> str:
    """Return a bounded, secret-redacted error preview that never leaks caller credentials."""
    if not raw:
        return ""
    if isinstance(raw, bytes):
        text = raw[: max(limit * 4, 2048)].decode("utf-8", errors="replace").strip()
    else:
        text = str(raw).strip()
    if not text:
        return ""
    if api_key and len(api_key) >= 6:
        text = text.replace(api_key, "***")
    text = safe_error_snippet(text, limit=max(limit * 2, 1024))
    text = _PREFIXED_SECRET_RE.sub("***", text)
    text = re.sub(r"[\r\n]+", " ", text).strip()
    if len(text) > limit:
        return f"{text[:limit]}..."
    return text


def normalize_moss_v1_base(base_url: str) -> str:
    """Normalize a Starbridge MOSS base URL into ``{root}/v1`` without ever producing ``/v1/v1``.

    Accepts bare origins, ``/v1``, ``/v1/images/generations``, ``/v1/images/edits``,
    or ``/v1/loras`` (with or without trailing slashes).
    """
    cleaned = (base_url or DEFAULT_MOSS_BASE_URL).strip().rstrip("/")
    if not cleaned:
        cleaned = DEFAULT_MOSS_BASE_URL
    if any(ch.isspace() for ch in cleaned):
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            "MOSS Image Base URL 不能包含空白字符",
            status_code=400,
        )
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            "MOSS Image Base URL 必须为有效的 http:// 或 https:// 地址",
            status_code=400,
        )

    root = cleaned
    changed = True
    while changed:
        changed = False
        lower_root = root.lower()
        for suffix in _STRIPPABLE_MOSS_SUFFIXES:
            if lower_root.endswith(suffix):
                root = root[: len(root) - len(suffix)].rstrip("/")
                changed = True
                break

    if not root:
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            "MOSS Image Base URL 格式无效",
            status_code=400,
        )
    return f"{root}/v1"


def _extract_upstream_error_info(response: httpx.Response, *, api_key: str = "") -> tuple[str, str, str]:
    """Extract ``(error_code, error_type, redacted_message)`` from an upstream HTTP error response."""
    snippet = _redact_moss_snippet(response.content, api_key=api_key)
    err_code = ""
    err_type = ""
    err_msg = ""
    try:
        parsed = response.json()
    except ValueError:
        parsed = None

    if isinstance(parsed, dict):
        err_obj = parsed.get("error")
        if isinstance(err_obj, dict):
            err_code = str(err_obj.get("code") or "").strip()
            err_type = str(err_obj.get("type") or "").strip()
            err_msg = str(err_obj.get("message") or "").strip()
        elif isinstance(err_obj, str):
            err_msg = err_obj.strip()
        if not err_code and isinstance(parsed.get("code"), str):
            err_code = parsed["code"].strip()
        if not err_msg and isinstance(parsed.get("message"), str):
            err_msg = parsed["message"].strip()

    redacted_msg = _redact_moss_snippet(err_msg or snippet, api_key=api_key)
    return err_code, err_type, redacted_msg


def _map_moss_upstream_error(
    response: httpx.Response,
    *,
    api_key: str,
    context: str,
) -> ImageGenError:
    """Map Starbridge MOSS HTTP error responses to structured Chinese ``ImageGenError`` codes."""
    status_code = response.status_code
    err_code, err_type, redacted_msg = _extract_upstream_error_info(response, api_key=api_key)
    combined = f"{err_code} {err_type} {redacted_msg}".lower()
    detail: dict[str, Any] = {
        "context": context,
        "upstream_status": status_code,
        "upstream_code": err_code or None,
        "upstream_type": err_type or None,
        "upstream_snippet": redacted_msg,
    }
    safe_failover = status_code in _SAFE_FAILOVER_STATUS_CODES

    # Upstream auth/permission failures ALWAYS map to 502 ERR_MOSS_AUTH_FAILED
    # ahead of any LoRA string matching so app HTTP 401 is reserved for local login auth.
    if status_code == 401:
        return ImageGenError(
            "ERR_MOSS_AUTH_FAILED",
            "MOSS Image API Key 无效或已过期，请检查密钥设置",
            status_code=502,
            safe_to_failover=True,
            detail=detail,
        )

    if status_code == 403:
        return ImageGenError(
            "ERR_MOSS_AUTH_FAILED",
            "MOSS Image 密钥或当前分组无权限访问该资源（使用隐藏 LoRA 请检查分组是否为 MOSS）",
            status_code=502,
            safe_to_failover=True,
            detail=detail,
        )

    if status_code == 409 or "lora_catalog_changed" in combined:
        return ImageGenError(
            "ERR_MOSS_LORA_CATALOG_CHANGED",
            "MOSS LoRA 目录已更新重排，请重新拉取 LoRA 目录并确认所选槽位",
            status_code=409,
            safe_to_failover=False,
            detail=detail,
        )

    if "lora_catalog_unavailable" in combined or (status_code == 503 and context == "loras"):
        return ImageGenError(
            "ERR_MOSS_LORA_CATALOG_UNAVAILABLE",
            "MOSS LoRA 目录服务暂时不可用，请稍后重试",
            status_code=503,
            safe_to_failover=True,
            detail=detail,
        )

    if "lora_mode_conflict" in combined:
        return ImageGenError(
            "ERR_MOSS_LORA_MODE_CONFLICT",
            "MOSS LoRA 与当前生成模式冲突（人物一致性编辑 LoRA 需带参考图且不支持 4K 或蒙版）",
            status_code=400,
            safe_to_failover=False,
            detail=detail,
        )

    if "lora_unavailable" in combined:
        return ImageGenError(
            "ERR_MOSS_LORA_UNAVAILABLE",
            "所选 MOSS LoRA 当前不可用，请检查密钥与分组权限（隐藏项需使用 MOSS 分组）并刷新目录",
            status_code=400,
            safe_to_failover=False,
            detail=detail,
        )

    if status_code == 429:
        return ImageGenError(
            "ERR_MOSS_RATE_LIMITED",
            "MOSS Image 上游请求过于频繁或并发已满，请稍后重试",
            status_code=429,
            safe_to_failover=True,
            detail=detail,
        )

    mapped_status = (
        504
        if status_code == 504
        else (502 if status_code >= 500 or status_code in (401, 403) else status_code)
    )
    action_label = "拉取 MOSS LoRA 目录" if context == "loras" else "MOSS Image 生图"
    suffix = f"：{redacted_msg}" if redacted_msg else ""
    return ImageGenError(
        "ERR_MOSS_IMAGE_UPSTREAM_ERROR" if context != "loras" else "ERR_MOSS_LORA_UPSTREAM_ERROR",
        f"{action_label}失败（HTTP {status_code}）{suffix}",
        status_code=mapped_status,
        safe_to_failover=safe_failover,
        detail=detail,
    )


def _parse_optional_pos_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = int(raw)
        return val if val >= 1 else None
    except (TypeError, ValueError):
        return None


async def fetch_moss_loras(
    *,
    base_url: str = DEFAULT_MOSS_BASE_URL,
    api_key: str = "",
    model: str = DEFAULT_MOSS_MODEL,
    group: str = "",
    proxy_url: str = "",
    bypass_system_proxy: bool = True,
    timeout_seconds: float = DEFAULT_LORA_FETCH_TIMEOUT,
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch the free Starbridge MOSS LoRA catalog via ``GET {v1_base}/loras?model={model}``.

    Sends ``X-New-API-Group`` ONLY when ``group.strip()`` is non-empty so fixed-group keys
    naturally use their bound group while fusion keys can explicitly select ``MOSS``.
    """
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise ImageGenError(
            "ERR_IMAGE_NOT_CONFIGURED",
            "未配置 MOSS Image API Key，请先填写或保存密钥后再拉取 LoRA 目录",
            status_code=400,
        )

    v1_base = normalize_moss_v1_base(base_url)
    endpoint = f"{v1_base}/loras"
    cleaned_model = (model or DEFAULT_MOSS_MODEL).strip() or DEFAULT_MOSS_MODEL
    cleaned_group = (group or "").strip()

    headers: dict[str, str] = {"Authorization": f"Bearer {cleaned_key}"}
    encoded_group = _encode_group_header(cleaned_group)
    if encoded_group:
        headers["X-New-API-Group"] = encoded_group

    safe_endpoint = redact_url_secrets(endpoint)
    async with build_image_httpx_client(
        timeout_seconds=max(2.0, float(timeout_seconds)),
        connect_timeout=max(0.5, float(connect_timeout)),
        proxy_url=proxy_url,
        bypass_system_proxy=bypass_system_proxy,
        base_url=v1_base,
        transport=transport,
    ) as client:
        try:
            response = await client.get(
                endpoint,
                params={"model": cleaned_model},
                headers=headers,
            )
        except PRE_REQUEST_CONNECT_ERRORS as exc:
            logger.warning(
                "MOSS LoRA catalog connection failed (endpoint=%s, err=%s)",
                safe_endpoint,
                type(exc).__name__,
            )
            raise ImageGenError(
                "ERR_MOSS_LORA_CONNECT_FAILED",
                f"连接 MOSS LoRA 目录失败（{type(exc).__name__}）",
                status_code=502,
                safe_to_failover=True,
                detail={"error_type": type(exc).__name__},
            ) from exc
        except httpx.ReadTimeout as exc:
            logger.warning("MOSS LoRA catalog request timed out (endpoint=%s)", safe_endpoint)
            raise ImageGenError(
                "ERR_MOSS_LORA_TIMEOUT",
                "拉取 MOSS LoRA 目录超时，请稍后重试",
                status_code=504,
                safe_to_failover=False,
                detail={"error_type": "ReadTimeout"},
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning(
                "MOSS LoRA catalog HTTP error (endpoint=%s, err=%s)",
                safe_endpoint,
                type(exc).__name__,
            )
            raise ImageGenError(
                "ERR_MOSS_LORA_NETWORK_ERROR",
                f"拉取 MOSS LoRA 目录网络异常（{type(exc).__name__}）",
                status_code=502,
                safe_to_failover=False,
                detail={"error_type": type(exc).__name__},
            ) from exc

    if 300 <= response.status_code < 400:
        raise ImageGenError(
            "ERR_MOSS_REDIRECT_BLOCKED",
            f"MOSS LoRA 目录接口返回了被禁止的重定向（HTTP {response.status_code}）",
            status_code=502,
            safe_to_failover=False,
        )

    if response.status_code != 200:
        logger.warning(
            "MOSS LoRA catalog rejected request (endpoint=%s, status=%d, group=%r)",
            safe_endpoint,
            response.status_code,
            cleaned_group,
        )
        raise _map_moss_upstream_error(response, api_key=cleaned_key, context="loras")

    try:
        body = response.json()
    except ValueError as exc:
        raise ImageGenError(
            "ERR_MOSS_INVALID_RESPONSE",
            "MOSS LoRA 目录响应不是有效的 JSON",
            status_code=502,
            safe_to_failover=False,
            detail={"upstream_snippet": _redact_moss_snippet(response.content, api_key=cleaned_key)},
        ) from exc

    if not isinstance(body, dict):
        raise ImageGenError(
            "ERR_MOSS_INVALID_RESPONSE",
            "MOSS LoRA 目录响应结构异常",
            status_code=502,
            safe_to_failover=False,
        )

    raw_data = body.get("data")
    if not isinstance(raw_data, list):
        fallback_items = body.get("items")
        if isinstance(fallback_items, list):
            raw_data = fallback_items
        else:
            raise ImageGenError(
                "ERR_MOSS_INVALID_RESPONSE",
                "MOSS LoRA 目录响应缺少 data 列表",
                status_code=502,
                safe_to_failover=False,
            )

    catalog_version = str(body.get("catalog_version") or "").strip()
    raw_max_mix = _parse_optional_pos_int(body.get("max_mix"))
    max_mix = min(MOSS_MAX_MIX, raw_max_mix) if raw_max_mix is not None else MOSS_MAX_MIX

    items: list[dict[str, Any]] = []
    seen_slots: set[int] = set()
    for idx, entry in enumerate(raw_data):
        if not isinstance(entry, dict):
            logger.warning(
                "Skipped malformed MOSS LoRA catalog entry at index %d (type=%s)",
                idx,
                type(entry).__name__,
            )
            continue
        slot = _parse_optional_pos_int(entry.get("slot"))
        if slot is None or slot in seen_slots:
            logger.warning(
                "Skipped MOSS LoRA catalog entry at index %d with invalid/duplicate slot=%r",
                idx,
                entry.get("slot"),
            )
            continue
        seen_slots.add(slot)

        raw_default_strength = entry.get("default_strength", 0.6)
        default_strength = 0.6
        if not isinstance(raw_default_strength, bool) and raw_default_strength is not None:
            try:
                parsed_str = float(raw_default_strength)
                if math.isfinite(parsed_str) and -2.0 <= parsed_str <= 2.0 and parsed_str != 0.0:
                    default_strength = round(parsed_str, 4)
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid default_strength=%r on MOSS LoRA #%d; falling back to 0.6",
                    raw_default_strength,
                    slot,
                )

        name = str(entry.get("name") or f"LoRA #{slot}").strip() or f"LoRA #{slot}"
        available = bool(entry.get("available", True))
        scope = str(entry.get("scope") or "public").strip().lower() or "public"
        kind = str(entry.get("kind") or "standard").strip().lower() or "standard"

        raw_edit_format = entry.get("edit_format")
        edit_format = (
            raw_edit_format.strip()
            if isinstance(raw_edit_format, str) and raw_edit_format.strip()
            else None
        )
        min_references = _parse_optional_pos_int(entry.get("min_references"))
        max_references = _parse_optional_pos_int(entry.get("max_references"))

        raw_incompat = entry.get("incompatible")
        incompatible = (
            [str(x).strip() for x in raw_incompat if isinstance(x, str) and x.strip()]
            if isinstance(raw_incompat, list)
            else []
        )

        items.append(
            {
                "slot": slot,
                "name": name,
                "available": available,
                "default_strength": default_strength,
                "scope": scope,
                "kind": kind,
                "edit_format": edit_format,
                "min_references": min_references,
                "max_references": max_references,
                "incompatible": incompatible,
            }
        )

    total = len(items)
    public_count = sum(1 for item in items if item["scope"] == "public")
    hidden_count = sum(1 for item in items if item["scope"] == "hidden")
    edit_count = sum(1 for item in items if item["kind"] == "edit")

    logger.info(
        "Fetched MOSS LoRA catalog (model=%s, group=%r, total=%d, public=%d, hidden=%d, edit=%d, version=%s)",
        cleaned_model,
        cleaned_group,
        total,
        public_count,
        hidden_count,
        edit_count,
        catalog_version[:12] if catalog_version else "",
    )

    return {
        "ok": True,
        "model": str(body.get("model") or cleaned_model),
        "group": cleaned_group,
        "catalog_version": catalog_version,
        "max_mix": max_mix,
        "total": total,
        "public_count": public_count,
        "hidden_count": hidden_count,
        "edit_count": edit_count,
        "items": items,
        "message": "",
    }


def _convert_gif_to_static_png(raw: bytes) -> bytes | None:
    """Convert the first frame of a GIF image to static PNG bytes using Pillow."""
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        logger.warning(
            "Pillow not installed; cannot convert GIF reference image to static PNG for MOSS edit"
        )
        return None
    try:
        with Image.open(io.BytesIO(raw)) as img:
            img.seek(0)
            if img.mode in ("RGBA", "LA", "PA", "RGBa") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                out_img = bg
            else:
                out_img = img.convert("RGB")
            buf = io.BytesIO()
            out_img.save(buf, format="PNG")
            converted = buf.getvalue()
            logger.info(
                "Converted GIF reference image to static PNG for MOSS edit (%d -> %d bytes)",
                len(raw),
                len(converted),
            )
            return converted
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Failed to convert GIF reference image to static PNG for MOSS edit: %s",
            type(exc).__name__,
        )
        return None


def _coerce_moss_reference_specs(req: ImageGenRequest) -> list[ReferenceImageSpec]:
    """Coalesce ``req.reference_specs`` (preferred) or ``req.reference_images`` into specs."""
    if req.reference_specs is not None:
        specs: list[ReferenceImageSpec] = []
        for idx, item in enumerate(req.reference_specs):
            if isinstance(item, ReferenceImageSpec):
                specs.append(item)
            else:
                logger.warning(
                    "Skipped malformed MOSS reference_specs[%d] of type %s",
                    idx,
                    type(item).__name__,
                )
        return specs

    if not req.reference_images:
        return []

    legacy_specs: list[ReferenceImageSpec] = []
    for idx, item in enumerate(req.reference_images):
        if isinstance(item, ReferenceImageSpec):
            legacy_specs.append(item)
        elif isinstance(item, (bytes, bytearray)):
            legacy_specs.append(ReferenceImageSpec(image_bytes=bytes(item), role="character"))
        elif isinstance(item, (tuple, list)) and len(item) >= 1 and isinstance(item[0], (bytes, bytearray)):
            mime = str(item[1]) if len(item) >= 2 and item[1] else ""
            legacy_specs.append(
                ReferenceImageSpec(image_bytes=bytes(item[0]), role="character", mime=mime)
            )
        else:
            logger.warning(
                "Skipped malformed MOSS reference_images[%d] of type %s",
                idx,
                type(item).__name__,
            )
    return legacy_specs


def _prepare_moss_references(
    specs: list[ReferenceImageSpec],
) -> tuple[list[_PreparedMossRef], bool, str | None]:
    """Validate and bound reference images for Starbridge MOSS ``/v1/images/edits``.

    Enforces:
    - Magic bytes in PNG/JPEG/WebP (auto-converting GIF first frame to static PNG when possible).
    - Single image <= 16 MiB, total <= 32 MiB, max 4 images.
    - Dimensions in 32..12000 px, <= 24 MP, aspect ratio <= 32:1 (when extractable).
    """
    prepared: list[_PreparedMossRef] = []
    degraded = False
    degrade_reasons: list[str] = []
    total_bytes = 0

    for idx, spec in enumerate(specs):
        if len(prepared) >= MOSS_MAX_REFERENCES:
            logger.warning(
                "Truncating MOSS reference images to max %d (received %d)",
                MOSS_MAX_REFERENCES,
                len(specs),
            )
            degraded = True
            if "max_references_exceeded" not in degrade_reasons:
                degrade_reasons.append("max_references_exceeded")
            break

        raw = spec.image_bytes
        if not raw or not isinstance(raw, (bytes, bytearray)):
            logger.warning("Skipped empty MOSS reference image at index %d", idx)
            degraded = True
            if "invalid_reference_image" not in degrade_reasons:
                degrade_reasons.append("invalid_reference_image")
            continue

        data = bytes(raw)
        detected = detect_image_magic(data)
        if detected is None:
            logger.warning(
                "Skipped MOSS reference image[%d] with unrecognized magic bytes (bytes=%d)",
                idx,
                len(data),
            )
            degraded = True
            if "unsupported_reference_format" not in degrade_reasons:
                degrade_reasons.append("unsupported_reference_format")
            continue

        mime, ext = detected
        if mime == "image/gif":
            converted = _convert_gif_to_static_png(data)
            if converted is None:
                logger.warning("Skipped GIF MOSS reference image[%d] after conversion failure", idx)
                degraded = True
                if "gif_conversion_failed" not in degrade_reasons:
                    degrade_reasons.append("gif_conversion_failed")
                continue
            data = converted
            mime = "image/png"
            ext = "png"
        elif mime not in _ALLOWED_REF_MIMES:
            logger.warning(
                "Skipped MOSS reference image[%d] with unsupported mime=%s",
                idx,
                mime,
            )
            degraded = True
            if "unsupported_reference_format" not in degrade_reasons:
                degrade_reasons.append("unsupported_reference_format")
            continue

        if len(data) > MOSS_REF_MAX_SINGLE_BYTES:
            logger.warning(
                "Skipped MOSS reference image[%d]: %d bytes exceeds single limit %d bytes",
                idx,
                len(data),
                MOSS_REF_MAX_SINGLE_BYTES,
            )
            degraded = True
            if "single_reference_too_large" not in degrade_reasons:
                degrade_reasons.append("single_reference_too_large")
            continue

        w, h = extract_image_dimensions(data)
        if w is not None and h is not None:
            aspect = max(w / float(h), h / float(w))
            if (
                w < _REF_MIN_SIDE
                or h < _REF_MIN_SIDE
                or w > _REF_MAX_SIDE
                or h > _REF_MAX_SIDE
                or (w * h) > _REF_MAX_PIXELS
                or aspect > _REF_MAX_ASPECT_RATIO
            ):
                logger.warning(
                    "Skipped MOSS reference image[%d] with out-of-range dimensions %dx%d",
                    idx,
                    w,
                    h,
                )
                degraded = True
                if "reference_dimensions_out_of_range" not in degrade_reasons:
                    degrade_reasons.append("reference_dimensions_out_of_range")
                continue

        if total_bytes + len(data) > MOSS_REF_MAX_TOTAL_BYTES:
            logger.warning(
                "Skipped MOSS reference image[%d]: cumulative size %d + %d exceeds 32 MiB limit",
                idx,
                total_bytes,
                len(data),
            )
            degraded = True
            if "total_references_too_large" not in degrade_reasons:
                degrade_reasons.append("total_references_too_large")
            continue

        total_bytes += len(data)
        prepared.append(
            _PreparedMossRef(
                data=data,
                mime=mime,
                ext=ext,
                role=str(spec.role or "character").strip().lower() or "character",
                source_tag=str(spec.source_tag or "").strip(),
                width=w,
                height=h,
            )
        )

    reason_str = ",".join(degrade_reasons) if degrade_reasons else None
    return prepared, degraded, reason_str


def _validate_optional_int(value: Any, *, lo: int, hi: int, label: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", f"{label} 必须为整数", status_code=400)
    try:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("non-integer")
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", f"{label} 必须为整数", status_code=400) from exc
    if not (lo <= parsed <= hi):
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            f"{label} 必须在 {lo} 到 {hi} 之间（收到 {parsed}）",
            status_code=400,
        )
    return parsed


def _validate_optional_float(
    value: Any,
    *,
    lo: float,
    hi: float,
    label: str,
    exclusive_min: bool = False,
) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", f"{label} 必须为数值", status_code=400)
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", f"{label} 必须为数值", status_code=400) from exc
    too_low = (parsed <= lo) if exclusive_min else (parsed < lo)
    if not math.isfinite(parsed) or too_low or parsed > hi:
        bound_desc = f"({lo:g}, {hi:g}]" if exclusive_min else f"[{lo:g}, {hi:g}]"
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            f"{label} 必须在 {bound_desc} 范围内（收到 {value!r}）",
            status_code=400,
        )
    return round(parsed, 4)


class MossImageProvider(ImageGenProvider):
    """Starbridge MOSS Image provider supporting JSON T2I and multipart reference-image edits."""

    backend_name = "moss_image"

    def __init__(
        self,
        base_url: str = DEFAULT_MOSS_BASE_URL,
        api_key: str = "",
        *,
        model: str = DEFAULT_MOSS_MODEL,
        group: str = "",
        size: str = DEFAULT_MOSS_SIZE,
        quality: str = DEFAULT_MOSS_QUALITY,
        quality_preset: str = "none",
        negative_preset: str = "none",
        negative_prompt: str = "",
        seed: int = -1,
        steps: int | None = None,
        cfg: float | None = None,
        shift: float | None = None,
        sampler: str = "",
        scheduler: str = "",
        detail_amount: float | None = None,
        post: dict[str, Any] | None = None,
        edit_strength: float | None = None,
        auto_high_on_edit: bool = True,
        enable_char_reference: bool = True,
        enable_user_char_reference: bool = False,
        loras: list[dict[str, Any]] | None = None,
        lora_catalog_version: str = "",
        timeout_seconds: float | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        proxy_url: str = "",
        bypass_system_proxy: bool = True,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise ImageGenError(
                "ERR_IMAGE_NOT_CONFIGURED",
                "未配置 MOSS Image API Key，请先在生图设置中保存密钥",
                status_code=400,
            )

        v1_base = normalize_moss_v1_base(base_url)

        try:
            cleaned_proxy = normalize_proxy_url(proxy_url)
        except ValueError as exc:
            raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc

        try:
            norm_size, _, _ = validate_moss_size((size or DEFAULT_MOSS_SIZE).strip() or DEFAULT_MOSS_SIZE)
        except ValueError as exc:
            raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc

        cleaned_quality = (quality or DEFAULT_MOSS_QUALITY).strip().lower() or DEFAULT_MOSS_QUALITY
        if cleaned_quality == "auto":
            cleaned_quality = DEFAULT_MOSS_QUALITY
        if cleaned_quality not in MOSS_QUALITIES:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 MOSS 质量档位：{quality!r}（仅支持 medium / high / max）",
                status_code=400,
                detail={"supported_qualities": list(MOSS_QUALITIES)},
            )

        try:
            norm_post = normalize_moss_post(post)
        except ValueError as exc:
            raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc

        try:
            norm_loras = normalize_moss_loras(loras, strict_single_edit=False)
        except ValueError as exc:
            raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc

        self.base_url = (base_url or DEFAULT_MOSS_BASE_URL).strip().rstrip("/")
        self._v1_base = v1_base
        self._generations_endpoint = f"{v1_base}/images/generations"
        self._edits_endpoint = f"{v1_base}/images/edits"
        self._api_key = cleaned_key

        self.model = (model or DEFAULT_MOSS_MODEL).strip() or DEFAULT_MOSS_MODEL
        self.group = (group or "").strip()
        self.size = norm_size
        self.quality = cleaned_quality
        self.quality_preset = (quality_preset or "none").strip().lower() or "none"
        self.negative_preset = (negative_preset or "none").strip().lower() or "none"
        self.negative_prompt = str(negative_prompt or "")
        self.seed = int(seed) if seed is not None and not isinstance(seed, bool) else -1
        if self.seed > MOSS_MAX_SEED:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"MOSS 随机种子不能超过 {MOSS_MAX_SEED}",
                status_code=400,
            )
        self.steps = _validate_optional_int(steps, lo=MOSS_STEPS_MIN, hi=MOSS_STEPS_MAX, label="MOSS steps")
        self.cfg = _validate_optional_float(cfg, lo=MOSS_CFG_MIN, hi=MOSS_CFG_MAX, label="MOSS cfg")
        self.shift = _validate_optional_float(shift, lo=MOSS_SHIFT_MIN, hi=MOSS_SHIFT_MAX, label="MOSS shift")
        self.sampler = (sampler or "").strip()
        if self.sampler and self.sampler not in MOSS_SAMPLERS:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 MOSS 采样器：{self.sampler!r}",
                status_code=400,
            )
        self.scheduler = (scheduler or "").strip()
        if self.scheduler and self.scheduler not in MOSS_SCHEDULERS:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 MOSS 调度器：{self.scheduler!r}",
                status_code=400,
            )
        self.detail_amount = _validate_optional_float(
            detail_amount,
            lo=MOSS_DETAIL_MIN,
            hi=MOSS_DETAIL_MAX,
            label="MOSS detail_amount",
        )
        self.post = norm_post
        self.edit_strength = _validate_optional_float(
            edit_strength,
            lo=0.0,
            hi=MOSS_EDIT_STRENGTH_MAX,
            label="MOSS edit_strength",
            exclusive_min=True,
        )
        self.auto_high_on_edit = bool(auto_high_on_edit)
        self.enable_char_reference = bool(enable_char_reference)
        self.enable_user_char_reference = bool(enable_user_char_reference)
        self.loras = norm_loras
        self.lora_catalog_version = (lora_catalog_version or "").strip()

        effective_timeout = timeout_seconds if timeout_seconds is not None else request_timeout
        self.request_timeout = max(5.0, float(effective_timeout))
        self.timeout_seconds = self.request_timeout
        self.connect_timeout = max(0.5, float(connect_timeout))
        self.proxy_url = cleaned_proxy
        self.bypass_system_proxy = bool(bypass_system_proxy)
        self._transport = transport

    def _merge_moss_params(
        self,
        req: ImageGenRequest,
        *,
        is_edit: bool,
    ) -> tuple[
        int | None,
        float | None,
        float | None,
        str,
        str,
        float | None,
        dict[str, float],
        float | None,
    ]:
        """Merge provider defaults with ``req.moss_params`` while stripping server-managed keys."""
        raw_override = req.moss_params if isinstance(req.moss_params, dict) else {}
        if req.moss_params and not isinstance(req.moss_params, dict):
            logger.warning(
                "Ignored malformed req.moss_params of type %s (expected dict)",
                type(req.moss_params).__name__,
            )

        override: dict[str, Any] = {}
        for key, value in raw_override.items():
            if key in MOSS_SERVER_MANAGED_KEYS or key in _FORBIDDEN_TOP_LEVEL_KEYS:
                logger.warning(
                    "Stripped disallowed/server-managed MOSS parameter %r from request",
                    key,
                )
                continue
            override[key] = value

        # Also check req.extra defensively so server-managed keys never slip through.
        if isinstance(req.extra, dict):
            for key in list(req.extra.keys()):
                if key in MOSS_SERVER_MANAGED_KEYS or key in _FORBIDDEN_TOP_LEVEL_KEYS:
                    logger.warning(
                        "Ignored disallowed/server-managed MOSS key %r present in req.extra",
                        key,
                    )

        steps = (
            _validate_optional_int(override["steps"], lo=MOSS_STEPS_MIN, hi=MOSS_STEPS_MAX, label="MOSS steps")
            if "steps" in override
            else self.steps
        )
        cfg = (
            _validate_optional_float(override["cfg"], lo=MOSS_CFG_MIN, hi=MOSS_CFG_MAX, label="MOSS cfg")
            if "cfg" in override
            else self.cfg
        )
        shift = (
            _validate_optional_float(override["shift"], lo=MOSS_SHIFT_MIN, hi=MOSS_SHIFT_MAX, label="MOSS shift")
            if "shift" in override
            else self.shift
        )

        if "sampler" in override:
            sampler = str(override.get("sampler") or "").strip()
            if sampler and sampler not in MOSS_SAMPLERS:
                raise ImageGenError(
                    "ERR_IMAGE_INVALID_CONFIG",
                    f"不支持的 MOSS 采样器：{sampler!r}",
                    status_code=400,
                )
        else:
            sampler = self.sampler

        if "scheduler" in override:
            scheduler = str(override.get("scheduler") or "").strip()
            if scheduler and scheduler not in MOSS_SCHEDULERS:
                raise ImageGenError(
                    "ERR_IMAGE_INVALID_CONFIG",
                    f"不支持的 MOSS 调度器：{scheduler!r}",
                    status_code=400,
                )
        else:
            scheduler = self.scheduler

        detail_amount = (
            _validate_optional_float(
                override["detail_amount"],
                lo=MOSS_DETAIL_MIN,
                hi=MOSS_DETAIL_MAX,
                label="MOSS detail_amount",
            )
            if "detail_amount" in override
            else self.detail_amount
        )

        if "post" in override:
            try:
                post = normalize_moss_post(override["post"])
            except ValueError as exc:
                raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc
        else:
            post = dict(self.post)

        raw_edit_strength = override["edit_strength"] if "edit_strength" in override else self.edit_strength
        edit_strength = _validate_optional_float(
            raw_edit_strength,
            lo=0.0,
            hi=MOSS_EDIT_STRENGTH_MAX,
            label="MOSS edit_strength",
            exclusive_min=True,
        )
        if edit_strength is not None and not is_edit:
            logger.info(
                "Omitting MOSS edit_strength=%s on text-to-image request (no reference images)",
                edit_strength,
            )
            edit_strength = None

        return steps, cfg, shift, sampler, scheduler, detail_amount, post, edit_strength

    async def _send_request(
        self,
        *,
        endpoint: str,
        headers: dict[str, str],
        json_payload: dict[str, Any] | None = None,
        form_data: dict[str, str] | None = None,
        files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
        context: str,
    ) -> dict[str, Any]:
        safe_endpoint = redact_url_secrets(endpoint)
        async with build_image_httpx_client(
            timeout_seconds=self.request_timeout,
            connect_timeout=self.connect_timeout,
            proxy_url=self.proxy_url,
            bypass_system_proxy=self.bypass_system_proxy,
            base_url=self._v1_base,
            transport=self._transport,
        ) as client:
            try:
                if json_payload is not None:
                    response = await client.post(endpoint, headers=headers, json=json_payload)
                else:
                    response = await client.post(endpoint, headers=headers, data=form_data, files=files)
            except PRE_REQUEST_CONNECT_ERRORS as exc:
                logger.warning(
                    "MOSS Image connection failed (endpoint=%s, context=%s, err=%s)",
                    safe_endpoint,
                    context,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_MOSS_IMAGE_CONNECT_FAILED",
                    f"MOSS Image 连接失败（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=True,
                    detail={"context": context, "error_type": type(exc).__name__},
                ) from exc
            except httpx.ReadTimeout as exc:
                logger.error(
                    "MOSS Image ReadTimeout (endpoint=%s, context=%s); refusing retry to prevent duplicate billing",
                    safe_endpoint,
                    context,
                )
                raise ImageGenError(
                    "ERR_MOSS_IMAGE_READ_TIMEOUT",
                    "MOSS Image 请求读取超时，为防止重复扣费未重试",
                    status_code=504,
                    safe_to_failover=False,
                    detail={"context": context, "error_type": "ReadTimeout"},
                ) from exc
            except httpx.HTTPError as exc:
                logger.error(
                    "MOSS Image HTTP error (endpoint=%s, context=%s, err=%s)",
                    safe_endpoint,
                    context,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_MOSS_IMAGE_NETWORK_ERROR",
                    f"MOSS Image 网络异常（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=False,
                    detail={"context": context, "error_type": type(exc).__name__},
                ) from exc

        status_code = response.status_code
        if 300 <= status_code < 400:
            raise ImageGenError(
                "ERR_MOSS_REDIRECT_BLOCKED",
                f"MOSS Image 上游返回了被禁止的重定向（HTTP {status_code}）",
                status_code=502,
                safe_to_failover=False,
            )

        if status_code not in (200, 201):
            logger.warning(
                "MOSS Image upstream rejected request (endpoint=%s, status=%d, context=%s)",
                safe_endpoint,
                status_code,
                context,
            )
            raise _map_moss_upstream_error(response, api_key=self._api_key, context=context)

        try:
            body = response.json()
        except ValueError as exc:
            raise ImageGenError(
                "ERR_MOSS_INVALID_RESPONSE",
                "MOSS Image 响应不是有效的 JSON",
                status_code=502,
                safe_to_failover=False,
                detail={"upstream_snippet": _redact_moss_snippet(response.content, api_key=self._api_key)},
            ) from exc

        if not isinstance(body, dict):
            raise ImageGenError(
                "ERR_MOSS_INVALID_RESPONSE",
                "MOSS Image 响应结构异常",
                status_code=502,
                safe_to_failover=False,
            )
        return body

    def _parse_response_images(self, body: dict[str, Any]) -> list[GeneratedImageBytes]:
        """Strictly decode ``data[*].b64_json`` without ever fetching arbitrary external URLs."""
        raw_data = body.get("data")
        images: list[GeneratedImageBytes] = []
        saw_external_url = False

        if isinstance(raw_data, list):
            for item in raw_data:
                if not isinstance(item, dict):
                    continue
                b64_val = item.get("b64_json")
                if isinstance(b64_val, str) and b64_val.strip():
                    images.append(decode_base64_image(b64_val, source="moss_image"))
                elif isinstance(item.get("url"), str) or isinstance(item.get("download_url"), str):
                    saw_external_url = True

        if not images and (
            isinstance(body.get("download_url"), str) or isinstance(body.get("url"), str)
        ):
            saw_external_url = True

        if not images:
            if saw_external_url:
                logger.warning(
                    "Rejected MOSS Image response containing external url/download_url without b64_json "
                    "(outbound URL fetching is disabled to prevent SSRF)"
                )
            raise ImageGenError(
                "ERR_MOSS_IMAGE_NO_IMAGES",
                "MOSS Image 响应缺少有效的 b64_json 图片数据",
                status_code=502,
                safe_to_failover=False,
            )
        return images

    async def generate(self, req: ImageGenRequest) -> ImageGenResult:
        """Generate an image via Starbridge MOSS JSON T2I or multipart reference-image edit."""
        started = time.monotonic()

        model = (req.model or self.model or DEFAULT_MOSS_MODEL).strip() or DEFAULT_MOSS_MODEL
        group = (req.moss_group if req.moss_group else self.group).strip()

        size_input = (req.size or self.size or DEFAULT_MOSS_SIZE).strip() or DEFAULT_MOSS_SIZE
        try:
            size_str, _, _ = validate_moss_size(size_input)
        except ValueError as exc:
            raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc
        is_4k = is_moss_4k_size(size_str)

        raw_quality = (req.quality or self.quality or DEFAULT_MOSS_QUALITY).strip().lower()
        if not raw_quality or raw_quality == "auto":
            requested_quality = DEFAULT_MOSS_QUALITY
        elif raw_quality in MOSS_QUALITIES:
            requested_quality = raw_quality
        else:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                f"不支持的 MOSS 质量档位：{req.quality!r}（仅支持 medium / high / max）",
                status_code=400,
                detail={"supported_qualities": list(MOSS_QUALITIES)},
            )

        # Prompt + local preset composition (never prepend NAI artist strings).
        quality_preset = (req.moss_quality_preset or self.quality_preset or "none").strip().lower()
        negative_preset = (req.moss_negative_preset or self.negative_preset or "none").strip().lower()
        base_negative = req.negative_prompt if req.negative_prompt else self.negative_prompt
        final_prompt, final_negative = compose_moss_prompt_and_negative(
            req.prompt,
            negative_prompt=base_negative,
            quality_preset=quality_preset,
            negative_preset=negative_preset,
        )
        if not final_prompt:
            raise ImageGenError(
                "ERR_IMAGE_EMPTY_PROMPT",
                "生图提示词不能为空",
                status_code=400,
            )
        if len(final_prompt) > MOSS_MAX_PROMPT_CHARS:
            logger.info(
                "Truncated MOSS prompt from %d to %d chars",
                len(final_prompt),
                MOSS_MAX_PROMPT_CHARS,
            )
            final_prompt = final_prompt[:MOSS_MAX_PROMPT_CHARS].rstrip()

        # Reference image resolution & validation.
        raw_specs = _coerce_moss_reference_specs(req)
        char_ref_requested = len(raw_specs) > 0
        prepared_refs: list[_PreparedMossRef] = []
        char_ref_degraded = False
        char_ref_degrade_reason: str | None = None

        if char_ref_requested and not self.enable_char_reference:
            logger.info(
                "Skipping %d MOSS reference image(s) because enable_char_reference=False",
                len(raw_specs),
            )
        elif char_ref_requested:
            filtered_specs = list(raw_specs)
            user_ref_stripped = False
            if not self.enable_user_char_reference:
                stripped_tagged_user = False
                kept_specs: list[ReferenceImageSpec] = []
                for idx, spec in enumerate(filtered_specs):
                    if (spec.source_tag or "").strip().lower() == "user_persona":
                        logger.warning(
                            "Stripped user_persona MOSS reference image[%d] at provider boundary "
                            "because enable_user_char_reference=False",
                            idx,
                        )
                        stripped_tagged_user = True
                        user_ref_stripped = True
                        continue
                    kept_specs.append(spec)
                filtered_specs = kept_specs

                if req.user_reference_included and not stripped_tagged_user and filtered_specs:
                    if len(filtered_specs) == 1:
                        logger.warning(
                            "Dropped sole untagged MOSS reference image (fail-closed) at provider boundary "
                            "because enable_user_char_reference=False and user_reference_included=True"
                        )
                        filtered_specs = []
                        user_ref_stripped = True
                    else:
                        logger.warning(
                            "Dropped trailing untagged user MOSS reference image (%d -> %d) at provider boundary "
                            "because enable_user_char_reference=False and user_reference_included=True",
                            len(filtered_specs),
                            len(filtered_specs) - 1,
                        )
                        filtered_specs = filtered_specs[:-1]
                        user_ref_stripped = True

            if filtered_specs:
                prepared_refs, char_ref_degraded, char_ref_degrade_reason = _prepare_moss_references(
                    filtered_specs
                )
            if user_ref_stripped and not prepared_refs:
                char_ref_degraded = True
                char_ref_degrade_reason = (
                    f"{char_ref_degrade_reason},user_reference_disabled"
                    if char_ref_degrade_reason
                    else "user_reference_disabled"
                )
            elif not prepared_refs:
                logger.warning(
                    "All %d MOSS reference image(s) were rejected (%s); degrading to text-to-image",
                    len(raw_specs),
                    char_ref_degrade_reason,
                )
                char_ref_degraded = True
                if not char_ref_degrade_reason:
                    char_ref_degrade_reason = "all_references_rejected"

        is_edit = len(prepared_refs) > 0

        # Resolve & filter LoRAs according to T2I / 4K / edit-mode compatibility rules.
        raw_loras = req.moss_loras if req.moss_loras else self.loras
        try:
            norm_loras = normalize_moss_loras(raw_loras, strict_single_edit=False)
        except ValueError as exc:
            raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc

        selected_loras: list[dict[str, Any]] = []
        active_edit_lora: dict[str, Any] | None = None
        edit_lora_filtered = False
        edit_lora_filter_reasons: list[str] = []

        for lora in norm_loras:
            if lora["kind"] != "edit":
                selected_loras.append(lora)
                continue
            if not is_edit:
                logger.info(
                    "Filtered MOSS edit LoRA #%d (%s) on text-to-image request (no reference images)",
                    lora["slot"],
                    lora["name"],
                )
                edit_lora_filtered = True
                if "no_reference_image" not in edit_lora_filter_reasons:
                    edit_lora_filter_reasons.append("no_reference_image")
                continue
            if is_4k:
                logger.info(
                    "Filtered MOSS edit LoRA #%d (%s) because output size=%s is 4K (>2048x2048)",
                    lora["slot"],
                    lora["name"],
                    size_str,
                )
                edit_lora_filtered = True
                if "4k_not_supported" not in edit_lora_filter_reasons:
                    edit_lora_filter_reasons.append("4k_not_supported")
                continue
            if req.moss_disable_edit_loras:
                logger.info(
                    "Filtered MOSS edit LoRA #%d (%s) because req.moss_disable_edit_loras=True",
                    lora["slot"],
                    lora["name"],
                )
                edit_lora_filtered = True
                if "disabled_by_request" not in edit_lora_filter_reasons:
                    edit_lora_filter_reasons.append("disabled_by_request")
                continue
            if active_edit_lora is not None:
                logger.warning(
                    "Skipped extra MOSS edit LoRA #%d (%s): at most 1 edit LoRA is allowed per request",
                    lora["slot"],
                    lora["name"],
                )
                edit_lora_filtered = True
                if "extra_edit_lora_skipped" not in edit_lora_filter_reasons:
                    edit_lora_filter_reasons.append("extra_edit_lora_skipped")
                continue
            active_edit_lora = lora
            selected_loras.append(lora)

        # Enforce single-reference restriction for ai-toolkit / max_references==1 edit LoRAs.
        is_ai_toolkit_edit = False
        if active_edit_lora is not None and is_edit:
            edit_fmt = str(active_edit_lora.get("edit_format") or "").strip().lower()
            max_refs_cap = active_edit_lora.get("max_references")
            is_ai_toolkit_edit = edit_fmt == "ai-toolkit"
            if (is_ai_toolkit_edit or max_refs_cap == 1) and len(prepared_refs) > 1:
                logger.warning(
                    "Trimming MOSS reference images from %d to 1 for edit LoRA #%d "
                    "(edit_format=%r, max_references=%r)",
                    len(prepared_refs),
                    active_edit_lora["slot"],
                    edit_fmt,
                    max_refs_cap,
                )
                prepared_refs = prepared_refs[:1]
                char_ref_degraded = True
                if char_ref_degrade_reason:
                    if "edit_lora_single_ref_limit" not in char_ref_degrade_reason:
                        char_ref_degrade_reason = f"{char_ref_degrade_reason},edit_lora_single_ref_limit"
                else:
                    char_ref_degrade_reason = "edit_lora_single_ref_limit"

        # Merge moss sampling/post parameters.
        steps, cfg, shift, sampler, scheduler, detail_amount, post, edit_strength = (
            self._merge_moss_params(req, is_edit=is_edit)
        )

        # Auto-upgrade medium -> high on edit unless custom sampling overrides conflict or ai-toolkit defers to server.
        effective_quality = requested_quality
        auto_upgraded_quality = False
        if is_edit and self.auto_high_on_edit and requested_quality == "medium":
            if is_ai_toolkit_edit:
                logger.info(
                    "Keeping requested quality='medium' for ai-toolkit edit LoRA #%d "
                    "(server auto-upgrades to max with sgm_uniform)",
                    active_edit_lora["slot"] if active_edit_lora else 0,
                )
            else:
                has_explicit_steps_or_cfg = (steps is not None) or (cfg is not None)
                high_check = evaluate_moss_sampling_budget(
                    quality="high",
                    steps=steps,
                    cfg=cfg,
                    sampler=sampler or None,
                    is_edit=True,
                )
                if not has_explicit_steps_or_cfg and not high_check["over_budget"]:
                    effective_quality = "high"
                    auto_upgraded_quality = True
                    logger.info(
                        "Auto-upgraded MOSS quality from 'medium' to 'high' for reference-image edit"
                    )
                else:
                    logger.info(
                        "Skipping MOSS auto_high_on_edit because explicit steps/cfg/sampler override is set "
                        "(steps=%r, cfg=%r, sampler=%r, high_over_budget=%s)",
                        steps,
                        cfg,
                        sampler,
                        high_check["over_budget"],
                    )

        # Pre-flight sampling work budget guard (never hit upstream when guaranteed to fail).
        try:
            budget_info = evaluate_moss_sampling_budget(
                quality=effective_quality,
                steps=steps,
                cfg=cfg,
                sampler=sampler or None,
                is_edit=is_edit,
            )
        except ValueError as exc:
            raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc

        if budget_info["over_budget"]:
            suggested = budget_info["suggested_tier"]
            suggestion_hint = (
                f"建议切换至 {suggested} 档位或降低步数/CFG"
                if suggested
                else "已超过最高 max 档预算上限（477），请降低步数、CFG 或改用一阶采样器"
            )
            logger.warning(
                "Blocked over-budget MOSS request before upstream call: "
                "tier=%s work=%d budget=%d steps=%d cfg=%s sampler=%s suggested=%r",
                budget_info["tier"],
                budget_info["work"],
                budget_info["budget"],
                budget_info["steps"],
                budget_info["cfg"],
                budget_info["sampler"],
                suggested,
            )
            raise ImageGenError(
                "ERR_MOSS_BUDGET_EXCEEDED",
                (
                    f"MOSS 采样算力超限：当前 {budget_info['tier']} 档算力 W={budget_info['work']} "
                    f"超过上限 {budget_info['budget']}（steps={budget_info['steps']}, "
                    f"cfg={budget_info['cfg']}, sampler={budget_info['sampler']}），{suggestion_hint}"
                ),
                status_code=400,
                safe_to_failover=False,
                detail=budget_info,
            )

        # Seed handling (optional; negative means random on upstream).
        effective_seed: int | None = None
        raw_seed = req.seed if (req.seed is not None and not isinstance(req.seed, bool) and int(req.seed) >= 0) else self.seed
        if raw_seed is not None and not isinstance(raw_seed, bool) and int(raw_seed) >= 0:
            seed_int = int(raw_seed)
            if seed_int > MOSS_MAX_SEED:
                raise ImageGenError(
                    "ERR_IMAGE_INVALID_CONFIG",
                    f"MOSS 随机种子不能超过 {MOSS_MAX_SEED}",
                    status_code=400,
                )
            effective_seed = seed_int

        # Assemble clean `moss` sub-object (only explicit non-empty keys, never server-managed keys).
        moss_obj: dict[str, Any] = {}
        if steps is not None:
            moss_obj["steps"] = steps
        if cfg is not None:
            moss_obj["cfg"] = cfg
        if shift is not None:
            moss_obj["shift"] = shift
        if sampler:
            moss_obj["sampler"] = sampler
        if scheduler:
            moss_obj["scheduler"] = scheduler
        if detail_amount is not None:
            moss_obj["detail_amount"] = detail_amount
        if post:
            moss_obj["post"] = {k: post[k] for k in MOSS_POST_KEYS if k in post and post[k] > 0}
        if edit_strength is not None and is_edit:
            moss_obj["edit_strength"] = edit_strength

        # Defensive final scrub ensuring none of the 12 server-managed keys can ever be transmitted.
        for forbidden_key in list(moss_obj.keys()):
            if forbidden_key in MOSS_SERVER_MANAGED_KEYS:
                moss_obj.pop(forbidden_key, None)

        # Serialize wire LoRAs strictly as [{"slot": int, "strength": float}].
        wire_loras: list[dict[str, Any]] = [
            {"slot": int(item["slot"]), "strength": float(item["strength"])}
            for item in selected_loras
        ]

        catalog_version = (req.moss_catalog_version or self.lora_catalog_version or "").strip()

        headers: dict[str, str] = {"Authorization": f"Bearer {self._api_key}"}
        encoded_group = _encode_group_header(group)
        if encoded_group:
            headers["X-New-API-Group"] = encoded_group
        if wire_loras and catalog_version:
            encoded_catalog_ver = _encode_catalog_version_header(catalog_version)
            if encoded_catalog_ver:
                headers["X-Moss-Catalog-Version"] = encoded_catalog_ver

        if is_edit:
            form_data: dict[str, str] = {
                "model": model,
                "prompt": final_prompt,
                "size": size_str,
                "quality": effective_quality,
                "n": "1",
                "response_format": "b64_json",
                "output_format": "png",
            }
            if effective_seed is not None:
                form_data["seed"] = str(effective_seed)
            if final_negative:
                form_data["negative_prompt"] = final_negative
            if wire_loras:
                form_data["loras"] = json.dumps(wire_loras, ensure_ascii=False, separators=(",", ":"))
            if moss_obj:
                form_data["moss"] = json.dumps(moss_obj, ensure_ascii=False, separators=(",", ":"))

            # Strict Starbridge multipart contract:
            # 1 reference -> "image"; 2..4 references -> repeated "image[]", NEVER mixed.
            if len(prepared_refs) == 1:
                ref0 = prepared_refs[0]
                files = [("image", (f"ref1.{ref0.ext}", ref0.data, ref0.mime))]
            else:
                files = [
                    ("image[]", (f"ref{idx}.{ref.ext}", ref.data, ref.mime))
                    for idx, ref in enumerate(prepared_refs, start=1)
                ]

            body = await self._send_request(
                endpoint=self._edits_endpoint,
                headers=headers,
                form_data=form_data,
                files=files,
                context="edits",
            )
        else:
            headers["Content-Type"] = "application/json"
            payload: dict[str, Any] = {
                "model": model,
                "prompt": final_prompt,
                "size": size_str,
                "quality": effective_quality,
                "n": 1,
                "response_format": "b64_json",
                "output_format": "png",
            }
            if effective_seed is not None:
                payload["seed"] = effective_seed
            if final_negative:
                payload["negative_prompt"] = final_negative
            if wire_loras:
                payload["loras"] = wire_loras
            if moss_obj:
                payload["moss"] = moss_obj

            body = await self._send_request(
                endpoint=self._generations_endpoint,
                headers=headers,
                json_payload=payload,
                context="generations",
            )

        images = self._parse_response_images(body)
        elapsed_ms = int((time.monotonic() - started) * 1000)

        resp_seed = body.get("seed")
        if isinstance(resp_seed, int) and not isinstance(resp_seed, bool):
            result_seed: int | None = resp_seed
        else:
            result_seed = effective_seed

        upstream_applied_loras = body.get("applied_loras")
        applied_loras = upstream_applied_loras if isinstance(upstream_applied_loras, list) else wire_loras

        kept_user_ref = bool(
            self.enable_user_char_reference
            and req.user_reference_included
            and is_edit
            and any(
                ref.source_tag == "user_persona" or len(prepared_refs) >= 2
                for ref in prepared_refs
            )
        )

        meta: dict[str, Any] = {
            "moss_size": str(body.get("size") or size_str),
            "moss_quality": str(body.get("quality") or effective_quality),
            "moss_requested_quality": requested_quality,
            "moss_auto_upgraded_quality": auto_upgraded_quality,
            "moss_group": group,
            "moss_budget_work": budget_info["work"],
            "moss_budget_limit": budget_info["budget"],
            "applied_loras": applied_loras,
            "edit_lora_filtered": edit_lora_filtered,
            "char_reference_requested": char_ref_requested,
            "char_reference_used": is_edit,
            "char_reference_count": len(prepared_refs),
            "char_reference_mode": (
                "moss_edit"
                if is_edit
                else ("disabled" if char_ref_requested and not self.enable_char_reference else "none")
            ),
            "char_reference_degraded": char_ref_degraded,
            "char_reference_degrade_reason": char_ref_degrade_reason,
            "char_ref_roles": [ref.role for ref in prepared_refs],
            "char_ref_sources": [ref.source_tag for ref in prepared_refs if ref.source_tag],
            "user_reference_included": kept_user_ref,
        }
        if edit_lora_filter_reasons:
            meta["edit_lora_filter_reasons"] = edit_lora_filter_reasons
        if catalog_version and wire_loras:
            meta["moss_catalog_version"] = catalog_version

        return ImageGenResult(
            backend=self.backend_name,
            model=str(body.get("model") or model),
            final_prompt=final_prompt,
            negative_prompt=final_negative,
            seed=result_seed,
            elapsed_ms=elapsed_ms,
            images=images,
            meta=meta,
        )
