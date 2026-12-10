"""NovelAI official & relay native ``/ai/`` provider."""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import re
import secrets
import time
import zipfile
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit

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
    validate_and_wrap_image,
)
from app.image_gen.types import (
    DEFAULT_NAI_BASE_URL,
    MAX_DIRECTOR_REFERENCE_IMAGES,
    NAI_CHAR_REF_DEFAULT_FIDELITY,
    NAI_CHAR_REF_DEFAULT_STRENGTH,
    NAI_CHAR_REF_FIDELITY_MAX,
    NAI_CHAR_REF_FIDELITY_MIN,
    NAI_PROTOCOL_MODES,
    REFERENCE_IMAGE_ROLES,
    GeneratedImageBytes,
    ImageGenRequest,
    ImageGenResult,
    ReferenceImageRole,
    ReferenceImageSpec,
    compose_nai_prompt,
    extract_image_dimensions,
    normalize_nai_char_captions,
    normalize_nai_size,
    normalize_prompt,
    supports_nai_char_reference,
)
from app.tts.fish_audio import normalize_proxy_url

logger = logging.getLogger(__name__)

DEFAULT_NAI_MODEL = "nai-diffusion-4-5-full"
DEFAULT_REQUEST_TIMEOUT = 180.0
DEFAULT_CONNECT_TIMEOUT = 15.0

MAX_ZIP_IMAGES = 6
MAX_ZIP_TOTAL_BYTES = 128 * 1024 * 1024  # 128 MB decompressed ceiling
_MAX_ZIP_ENTRIES = 64
_ZIP_READ_CHUNK_SIZE = 64 * 1024
_ZIP_MAGIC = b"PK\x03\x04"

# Anti-duplicate-billing failover policy (site_failover.py v3.0.2):
# - Failover ONLY on pre-billing connection failures or explicit safe HTTP codes.
# - NEVER failover on ReadTimeout or 504 (upstream may already have billed).
SAFE_FAILOVER_STATUS_CODES: frozenset[int] = frozenset({401, 403, 429, 502, 503})
CHAR_REF_CLIENT_ERROR_STATUS_CODES: frozenset[int] = frozenset({400, 422})
NAI_V5_CHAR_REF_STRENGTH_MIN = 0.0
NAI_V5_CHAR_REF_STRENGTH_MAX = 5.0
NAI_V45_MAINOUTFIT_MIN_FIDELITY = 0.88

V5_CAPTION_CAPABILITY_TTL_SECONDS: float = 86400.0
_V5_CAPTION_CAPABILITY_MAX_ENTRIES: int = 512
_V5_EXTENDED_CAPTION_ROLES: frozenset[str] = frozenset({"character_mainoutfit", "costume"})
# Key: (endpoint_origin, model_name_lower, caption_role) -> (supported, expires_at_monotonic)
_V5_CAPTION_CAPABILITY_CACHE: dict[tuple[str, str, str], tuple[bool, float]] = {}


def clear_v5_caption_capability_cache() -> None:
    """Clear the 24h in-memory NAI V5 director-reference caption capability cache."""
    _V5_CAPTION_CAPABILITY_CACHE.clear()


def _normalize_endpoint_origin(url: str) -> str:
    """Normalize an endpoint/base URL into its lowercase ``scheme://netloc`` origin."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    parsed = urlsplit(cleaned)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    return cleaned.rstrip("/").lower()


def _get_v5_caption_capability(
    endpoint_origin: str,
    model: str,
    caption_role: str,
) -> bool | None:
    """Return cached capability flag for ``(origin, model, role)``, or ``None`` if missing/expired."""
    key = (
        _normalize_endpoint_origin(endpoint_origin),
        (model or "").strip().lower(),
        (caption_role or "").strip().lower(),
    )
    entry = _V5_CAPTION_CAPABILITY_CACHE.get(key)
    if entry is None:
        return None
    supported, expires_at = entry
    if time.monotonic() >= expires_at:
        _V5_CAPTION_CAPABILITY_CACHE.pop(key, None)
        return None
    return supported


def _set_v5_caption_capability(
    endpoint_origin: str,
    model: str,
    caption_role: str,
    supported: bool,
) -> None:
    """Store support flag for ``(origin, model, role)`` with a 24h monotonic TTL."""
    key = (
        _normalize_endpoint_origin(endpoint_origin),
        (model or "").strip().lower(),
        (caption_role or "").strip().lower(),
    )
    now = time.monotonic()
    if (
        len(_V5_CAPTION_CAPABILITY_CACHE) >= _V5_CAPTION_CAPABILITY_MAX_ENTRIES
        and key not in _V5_CAPTION_CAPABILITY_CACHE
    ):
        expired_keys = [k for k, (_s, exp) in _V5_CAPTION_CAPABILITY_CACHE.items() if now >= exp]
        for expired_key in expired_keys:
            _V5_CAPTION_CAPABILITY_CACHE.pop(expired_key, None)
        if len(_V5_CAPTION_CAPABILITY_CACHE) >= _V5_CAPTION_CAPABILITY_MAX_ENTRIES:
            oldest_key = min(
                _V5_CAPTION_CAPABILITY_CACHE,
                key=lambda k: _V5_CAPTION_CAPABILITY_CACHE[k][1],
            )
            _V5_CAPTION_CAPABILITY_CACHE.pop(oldest_key, None)
    _V5_CAPTION_CAPABILITY_CACHE[key] = (bool(supported), now + V5_CAPTION_CAPABILITY_TTL_SECONDS)


@dataclass(slots=True)
class _PreparedReference:
    """Validated, canvas-padded reference image with role, strength, fidelity, and local audit tag."""

    image_bytes: bytes
    mime: str
    role: ReferenceImageRole = "character"
    strength: float | None = None
    fidelity: float | None = None
    source_tag: str = ""
    padded_size: str | None = None
    orig_index: int = 0


@dataclass(slots=True)
class _SiteRefRequestOutcome:
    """Structured outcome from one site's director_reference request and HTTP 400/422 fallback ladder."""

    images: list[GeneratedImageBytes]
    response_format: str
    char_ref_used: bool = False
    char_ref_mode: str = "none"
    char_ref_degraded: bool = False
    char_ref_degrade_reason: str | None = None
    used_refs: list[_PreparedReference] = field(default_factory=list)
    used_wire_roles: list[str] = field(default_factory=list)
    used_strengths: list[float] = field(default_factory=list)
    user_ref_dropped_on_400: bool = False
    v5_caption_degraded: bool = False


def _is_nai_v5_model(model: str) -> bool:
    """Return True if ``model`` targets NovelAI Diffusion V5 (e.g. ``nai-diffusion-5-full``)."""
    return "nai-diffusion-5" in (model or "").strip().lower()


_DIRECTOR_REFERENCE_PARAM_KEYS: tuple[str, ...] = (
    "director_reference_images",
    "director_reference_strength_values",
    "director_reference_secondary_strength_values",
    "director_reference_information_extracted",
    "director_reference_descriptions",
)

_SECRET_QUOTED_KV_RE = re.compile(
    r'(?i)(["\']?(?:api[-_]?key|apikey|access[-_]?token|authorization|secret[-_]?key|token)["\']?\s*[:=]\s*)'
    r'(["\'])(?:\\.|(?!\2).)*\2'
)
_SECRET_BARE_KV_RE = re.compile(
    r'(?i)(["\']?(?:api[-_]?key|apikey|access[-_]?token|authorization|secret[-_]?key|token)["\']?\s*[:=]\s*)'
    r'([^\s,}\]&"\']+)'
)
_PREFIXED_SECRET_RE = re.compile(r"\b(?:pst|sk)-[A-Za-z0-9._~+/-]{8,}\b")


def _redact_upstream_snippet(
    raw: bytes | str,
    *,
    secrets_to_mask: tuple[str, ...] = (),
    limit: int = 500,
) -> str:
    """Return a bounded, secret-redacted upstream error snippet safe for logs and metadata."""
    if not raw:
        return ""
    decode_ceiling = max(limit * 4, 2048)
    if isinstance(raw, bytes):
        text = raw[:decode_ceiling].decode("utf-8", errors="replace").strip()
    else:
        text = str(raw).strip()
    if not text:
        return ""
    # Scrub exact caller secrets before truncation so partial key prefixes never leak.
    for secret in secrets_to_mask:
        if isinstance(secret, str) and len(secret) >= 6:
            text = text.replace(secret, "***")
    text = safe_error_snippet(text, limit=decode_ceiling)
    text = _SECRET_QUOTED_KV_RE.sub(r"\1\2***\2", text)
    text = _SECRET_BARE_KV_RE.sub(r"\1***", text)
    text = _PREFIXED_SECRET_RE.sub("***", text)
    text = re.sub(r"[\r\n]+", " ", text).strip()
    if len(text) > limit:
        return f"{text[:limit]}..."
    return text


def _preprocess_single_reference_image(
    raw: bytes,
    declared_mime: str = "",
) -> tuple[bytes, str, str | None] | None:
    """Validate and resize/pad a character reference image onto a standard black PNG canvas for NAI."""
    if not raw or not isinstance(raw, (bytes, bytearray)):
        logger.warning("Skipped empty or non-bytes NAI director_reference image")
        return None
    data = bytes(raw)
    detected = detect_image_magic(data)
    if detected is None:
        logger.warning(
            "Skipped NAI director_reference image with invalid magic bytes (bytes=%d, declared_mime=%r)",
            len(data),
            declared_mime,
        )
        return None

    detected_mime, _ext = detected
    try:
        from PIL import Image, ImageOps  # type: ignore[import-not-found]
    except ImportError:
        logger.warning(
            "Pillow not installed; skipping NAI director_reference canvas pad preprocessing "
            "(1024x1536 / 1536x1024 / 1472x1472) and sending raw image verbatim (mime=%s, bytes=%d)",
            detected_mime,
            len(data),
        )
        return data, detected_mime, None

    try:
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            w, h = img.size
            if w <= 0 or h <= 0:
                logger.warning(
                    "Invalid dimensions (%dx%d) for NAI director_reference image; using raw bytes",
                    w,
                    h,
                )
                return data, detected_mime, None

            ratio = w / float(h)
            if ratio < 0.85:
                canvas_w, canvas_h = 1024, 1536
            elif ratio > 1.18:
                canvas_w, canvas_h = 1536, 1024
            else:
                canvas_w, canvas_h = 1472, 1472

            if img.mode in ("RGBA", "LA", "PA", "RGBa") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (0, 0, 0))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            else:
                rgb = img.convert("RGB")

            scale = min(canvas_w / float(w), canvas_h / float(h))
            new_w = min(canvas_w, max(1, int(round(w * scale))))
            new_h = min(canvas_h, max(1, int(round(h * scale))))
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            resized = rgb.resize((new_w, new_h), resampling)

            canvas = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))
            offset_x = (canvas_w - new_w) // 2
            offset_y = (canvas_h - new_h) // 2
            canvas.paste(resized, (offset_x, offset_y))

            out = io.BytesIO()
            canvas.save(out, format="PNG")
            out_bytes = out.getvalue()
            padded_size = f"{canvas_w}x{canvas_h}"
            logger.info(
                "Preprocessed NAI director_reference image with Pillow: %dx%d -> %s "
                "(scaled=%dx%d, mime=%s -> image/png, bytes=%d -> %d)",
                w,
                h,
                padded_size,
                new_w,
                new_h,
                detected_mime,
                len(data),
                len(out_bytes),
            )
            return out_bytes, "image/png", padded_size
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Pillow preprocessing failed for NAI director_reference (%s); using raw validated bytes",
            type(exc).__name__,
        )
        return data, detected_mime, None


def _format_padded_sizes(padded_sizes: list[str | None]) -> str | None:
    valid = [s for s in padded_sizes if s]
    if not valid:
        return None
    if len(set(valid)) == 1:
        return valid[0]
    return ",".join(valid)


def _normalize_reference_role(raw_role: Any) -> ReferenceImageRole:
    """Validate and normalize a reference image role, falling back to ``"character"`` with a warning."""
    cleaned = str(raw_role or "character").strip().lower()
    if cleaned in REFERENCE_IMAGE_ROLES:
        return cleaned  # type: ignore[return-value]
    logger.warning(
        "Unknown NAI director_reference role=%r; falling back to 'character'",
        raw_role,
    )
    return "character"


def _coerce_request_reference_specs(req: ImageGenRequest) -> list[ReferenceImageSpec]:
    """Coalesce ``req.reference_specs`` (preferred) or legacy ``req.reference_images`` into specs."""
    if req.reference_specs is not None:
        specs: list[ReferenceImageSpec] = []
        for item in req.reference_specs:
            if isinstance(item, ReferenceImageSpec):
                specs.append(item)
            else:
                logger.warning(
                    "Skipped malformed NAI reference_specs entry of type %s (expected ReferenceImageSpec)",
                    type(item).__name__,
                )
        return specs

    if not req.reference_images:
        return []

    legacy_specs: list[ReferenceImageSpec] = []
    for item in req.reference_images:
        if isinstance(item, ReferenceImageSpec):
            legacy_specs.append(item)
        elif isinstance(item, (bytes, bytearray)):
            legacy_specs.append(ReferenceImageSpec(image_bytes=bytes(item), role="character"))
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            raw_bytes = item[0]
            mime = str(item[1]) if len(item) >= 2 and item[1] else ""
            legacy_specs.append(
                ReferenceImageSpec(
                    image_bytes=raw_bytes,
                    role="character",
                    mime=mime,
                )
            )
        else:
            logger.warning("Skipped malformed NAI director_reference entry of type %s", type(item).__name__)
    return legacy_specs


def _preprocess_reference_specs(
    raw_specs: list[ReferenceImageSpec] | None,
    *,
    model: str,
) -> list[_PreparedReference]:
    """Validate, model-filter, and canvas-pad reference specs up to ``MAX_DIRECTOR_REFERENCE_IMAGES``."""
    if not raw_specs:
        return []
    is_v5 = _is_nai_v5_model(model)
    prepared: list[_PreparedReference] = []
    for orig_idx, spec in enumerate(raw_specs):
        role = _normalize_reference_role(spec.role)
        source_tag = str(spec.source_tag or "").strip()

        if not is_v5 and role == "costume":
            logger.info(
                "Skipping NAI director_reference 'costume' image on non-V5 model=%s (index=%d, source_tag=%r)",
                model,
                orig_idx,
                source_tag,
            )
            continue

        if len(prepared) >= MAX_DIRECTOR_REFERENCE_IMAGES:
            logger.warning(
                "Truncating NAI director_reference_images to max %d items (received %d)",
                MAX_DIRECTOR_REFERENCE_IMAGES,
                len(raw_specs),
            )
            break

        processed = _preprocess_single_reference_image(spec.image_bytes, spec.mime)
        if processed is None:
            continue
        proc_bytes, proc_mime, padded_size = processed
        prepared.append(
            _PreparedReference(
                image_bytes=proc_bytes,
                mime=proc_mime,
                role=role,
                strength=spec.strength,
                fidelity=spec.fidelity,
                source_tag=source_tag,
                padded_size=padded_size,
                orig_index=orig_idx,
            )
        )
    return prepared


def _is_char_ref_client_reject(exc: ImageGenError) -> bool:
    """Return True ONLY for explicit HTTP 400/422 upstream client-format errors (never ReadTimeout/5xx)."""
    if exc.code != "ERR_NAI_UPSTREAM_ERROR":
        return False
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    return detail.get("upstream_status") in CHAR_REF_CLIENT_ERROR_STATUS_CODES

_STRIPPABLE_ENDPOINT_SUFFIXES: tuple[str, ...] = (
    "/ai/generate-image",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1",
)


def normalize_nai_endpoint(base_url: str, protocol_mode: str = "native_ai") -> str:
    """Normalize a NovelAI / relay base URL into the target generation endpoint.

    Strips trailing ``/ai/generate-image``, ``/v1/images/generations``,
    ``/v1/images/edits``, and ``/v1`` before appending the active protocol path:
    - ``native_ai``: ``{root}/ai/generate-image``
    - ``legacy_openai``: ``{root}/v1/images/generations``
    """
    cleaned = (base_url or "").strip().rstrip("/")
    if not cleaned:
        raise ImageGenError(
            "ERR_IMAGE_NOT_CONFIGURED",
            "请先在生图设置中填写中转接口地址 (Base URL)",
            status_code=400,
        )
    if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            "NAI Base URL 必须以 http:// 或 https:// 开头",
            status_code=400,
        )

    mode = (protocol_mode or "native_ai").strip()
    if mode not in NAI_PROTOCOL_MODES:
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            f"不支持的 NAI 协议模式：{mode}",
            status_code=400,
            detail={"supported_protocol_modes": list(NAI_PROTOCOL_MODES)},
        )

    root = cleaned
    changed = True
    while changed:
        changed = False
        lower_root = root.lower()
        for suffix in _STRIPPABLE_ENDPOINT_SUFFIXES:
            if lower_root.endswith(suffix):
                root = root[: len(root) - len(suffix)].rstrip("/")
                changed = True
                break

    if mode == "legacy_openai":
        return f"{root}/v1/images/generations"
    return f"{root}/ai/generate-image"


def extract_zip_images(
    raw: bytes,
    *,
    max_images: int = MAX_ZIP_IMAGES,
    max_total_bytes: int = MAX_ZIP_TOTAL_BYTES,
) -> list[GeneratedImageBytes]:
    """Safely unpack images from a NovelAI ZIP archive with strict zip-bomb defenses.

    - Enforces maximum total decompressed bytes (default 128 MB) via streaming reads
      so spoofed ZIP headers cannot bypass the ceiling.
    - Enforces maximum image count (default 6) and entry count (64).
    - Filters out non-image archive entries using ``detect_image_magic``.
    """
    if not raw or raw[:4] != _ZIP_MAGIC:
        raise ImageGenError(
            "ERR_NAI_BAD_ZIP",
            "NAI 响应不是有效的 ZIP 压缩包",
            status_code=502,
            safe_to_failover=False,
        )

    images: list[GeneratedImageBytes] = []
    total_decompressed = 0
    entry_count = 0

    try:
        with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
            infos = zf.infolist()
            if len(infos) > _MAX_ZIP_ENTRIES:
                logger.warning(
                    "Rejected NAI ZIP with excessive entry count: %d > %d",
                    len(infos),
                    _MAX_ZIP_ENTRIES,
                )
                raise ImageGenError(
                    "ERR_NAI_ZIP_BOMB",
                    f"NAI ZIP 压缩包条目数超过安全上限（{len(infos)} > {_MAX_ZIP_ENTRIES}）",
                    status_code=502,
                    safe_to_failover=False,
                )

            for info in infos:
                if info.is_dir():
                    continue
                entry_count += 1

                # Fast pre-check against declared size before allocating/reading.
                if info.file_size > max_total_bytes or (total_decompressed + info.file_size) > max_total_bytes:
                    logger.warning(
                        "Rejected NAI ZIP exceeding decompressed ceiling (declared=%d, total=%d, limit=%d)",
                        info.file_size,
                        total_decompressed,
                        max_total_bytes,
                    )
                    raise ImageGenError(
                        "ERR_NAI_ZIP_BOMB",
                        f"NAI ZIP 解压体积超过安全上限（最大 {max_total_bytes // (1024 * 1024)} MB）",
                        status_code=502,
                        safe_to_failover=False,
                    )

                chunks: list[bytes] = []
                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(_ZIP_READ_CHUNK_SIZE)
                        if not chunk:
                            break
                        total_decompressed += len(chunk)
                        if total_decompressed > max_total_bytes:
                            logger.warning(
                                "Aborted NAI ZIP stream exceeding decompressed ceiling (%d > %d)",
                                total_decompressed,
                                max_total_bytes,
                            )
                            raise ImageGenError(
                                "ERR_NAI_ZIP_BOMB",
                                f"NAI ZIP 实际解压体积超过安全上限（最大 {max_total_bytes // (1024 * 1024)} MB）",
                                status_code=502,
                                safe_to_failover=False,
                            )
                        chunks.append(chunk)

                entry_bytes = b"".join(chunks)
                detected = detect_image_magic(entry_bytes)
                if detected is None:
                    logger.debug(
                        "Skipped non-image entry in NAI ZIP: name=%r bytes=%d",
                        info.filename,
                        len(entry_bytes),
                    )
                    continue

                if len(images) >= max_images:
                    logger.warning(
                        "Rejected NAI ZIP exceeding max image count (%d)",
                        max_images,
                    )
                    raise ImageGenError(
                        "ERR_NAI_ZIP_BOMB",
                        f"NAI ZIP 图片数量超过安全上限（最多 {max_images} 张）",
                        status_code=502,
                        safe_to_failover=False,
                    )

                mime, ext = detected
                width, height = extract_image_dimensions(entry_bytes)
                images.append(
                    GeneratedImageBytes(
                        data=entry_bytes,
                        mime=mime,
                        ext=ext,
                        width=width,
                        height=height,
                    )
                )
    except ImageGenError:
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, RuntimeError, EOFError) as exc:
        logger.warning("Failed to unpack NAI ZIP response: %s", type(exc).__name__)
        raise ImageGenError(
            "ERR_NAI_BAD_ZIP",
            f"NAI ZIP 压缩包损坏或无法解压（{type(exc).__name__}）",
            status_code=502,
            safe_to_failover=False,
        ) from exc

    if not images:
        logger.warning("NAI ZIP contained %d non-directory entries but zero valid images", entry_count)
        raise ImageGenError(
            "ERR_NAI_EMPTY_ZIP",
            "NAI ZIP 压缩包中未包含有效图片",
            status_code=502,
            safe_to_failover=False,
        )

    return images


class NaiNativeProvider(ImageGenProvider):
    """NovelAI official / relay provider supporting native ``/ai/generate-image`` & safe dual-site failover."""

    backend_name = "nai_native"

    def __init__(
        self,
        base_url: str = DEFAULT_NAI_BASE_URL,
        api_key: str = "",
        *,
        model: str = DEFAULT_NAI_MODEL,
        timeout_seconds: float | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
        proxy_url: str = "",
        bypass_system_proxy: bool = True,
        backup_base_url: str = "",
        backup_api_key: str = "",
        enable_fallback: bool = False,
        protocol_mode: str = "native_ai",
        enable_char_reference: bool = True,
        char_reference_strength: float = NAI_CHAR_REF_DEFAULT_STRENGTH,
        char_reference_fidelity: float = NAI_CHAR_REF_DEFAULT_FIDELITY,
        enable_user_char_reference: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise ImageGenError(
                "ERR_IMAGE_NOT_CONFIGURED",
                "未配置 NAI API Key，请先在生图设置中保存密钥",
                status_code=400,
            )

        cleaned_mode = (protocol_mode or "native_ai").strip()
        primary_endpoint = normalize_nai_endpoint(base_url or DEFAULT_NAI_BASE_URL, cleaned_mode)

        cleaned_backup_url = (backup_base_url or "").strip()
        cleaned_backup_key = (backup_api_key or "").strip()
        backup_endpoint = ""
        if cleaned_backup_url:
            backup_endpoint = normalize_nai_endpoint(cleaned_backup_url, cleaned_mode)

        try:
            cleaned_proxy = normalize_proxy_url(proxy_url)
        except ValueError as exc:
            raise ImageGenError(
                "ERR_IMAGE_INVALID_CONFIG",
                str(exc),
                status_code=400,
            ) from exc

        self.base_url = (base_url or DEFAULT_NAI_BASE_URL).strip().rstrip("/")
        self._api_key = cleaned_key
        self._primary_endpoint = primary_endpoint
        self.backup_base_url = cleaned_backup_url.rstrip("/")
        self._backup_api_key = cleaned_backup_key
        self._backup_endpoint = backup_endpoint
        self.enable_fallback = bool(enable_fallback)
        self.protocol_mode = cleaned_mode
        self.enable_char_reference = bool(enable_char_reference)
        self.enable_user_char_reference = bool(enable_user_char_reference)
        raw_strength = float(char_reference_strength)
        if not math.isfinite(raw_strength):
            raw_strength = NAI_CHAR_REF_DEFAULT_STRENGTH
        self.char_reference_strength = max(
            NAI_V5_CHAR_REF_STRENGTH_MIN,
            min(NAI_V5_CHAR_REF_STRENGTH_MAX, raw_strength),
        )
        raw_fidelity = float(char_reference_fidelity)
        if not math.isfinite(raw_fidelity):
            raw_fidelity = NAI_CHAR_REF_DEFAULT_FIDELITY
        self.char_reference_fidelity = max(
            NAI_CHAR_REF_FIDELITY_MIN,
            min(NAI_CHAR_REF_FIDELITY_MAX, raw_fidelity),
        )
        self.model = (model or DEFAULT_NAI_MODEL).strip() or DEFAULT_NAI_MODEL
        effective_timeout = timeout_seconds if timeout_seconds is not None else request_timeout
        self.request_timeout = max(5.0, float(effective_timeout))
        self.timeout_seconds = self.request_timeout
        self.connect_timeout = max(0.5, float(connect_timeout))
        self.proxy_url = cleaned_proxy
        self.bypass_system_proxy = bool(bypass_system_proxy)
        self._transport = transport

    def _build_payload(self, req: ImageGenRequest) -> tuple[dict[str, Any], str, str, str, int, int, int]:
        full_prompt = compose_nai_prompt(req.prompt, req.artist_tags)
        if not full_prompt:
            raise ImageGenError(
                "ERR_IMAGE_EMPTY_PROMPT",
                "生图提示词不能为空",
                status_code=400,
            )

        neg_prompt = normalize_prompt(req.negative_prompt)
        model = (req.model or self.model or DEFAULT_NAI_MODEL).strip()
        model_lower = model.lower()
        is_v5 = _is_nai_v5_model(model)
        is_v3 = "nai-diffusion-3" in model_lower or "nai-diffusion-furry-3" in model_lower

        try:
            width, height = normalize_nai_size(req.width, req.height)
        except ValueError as exc:
            raise ImageGenError("ERR_IMAGE_INVALID_CONFIG", str(exc), status_code=400) from exc

        steps = max(1, min(50, int(req.steps)))
        scale = max(0.0, min(10.0, float(req.scale)))
        cfg_rescale = max(0.0, min(1.0, float(req.cfg_rescale)))
        n_samples = max(1, min(4, int(req.n)))
        sampler = (req.sampler or "k_dpmpp_2m_sde").strip() or "k_dpmpp_2m_sde"
        noise_schedule = (req.noise_schedule or "karras").strip() or "karras"

        if is_v5 and noise_schedule != "karras":
            logger.info(
                "Forcing NAI V5 noise_schedule '%s' -> 'karras' for model=%s",
                noise_schedule,
                model,
            )
            noise_schedule = "karras"

        seed = int(req.seed) if (req.seed is not None and int(req.seed) >= 0) else secrets.randbits(32)

        parameters: dict[str, Any] = {
            "params_version": 3,
            "width": width,
            "height": height,
            "n_samples": n_samples,
            "steps": steps,
            "scale": scale,
            "sampler": sampler,
            "noise_schedule": noise_schedule,
            "seed": seed,
            "negative_prompt": neg_prompt,
            "cfg_rescale": cfg_rescale,
            "ucPreset": 3,
            "qualityToggle": False,
        }
        if not is_v3:
            pos_char_captions, neg_char_captions, use_coords = normalize_nai_char_captions(
                req.char_captions
            )
            parameters["v4_prompt"] = {
                "caption": {
                    "base_caption": full_prompt,
                    "char_captions": pos_char_captions,
                },
                "use_coords": use_coords,
                "use_order": True,
            }
            parameters["v4_negative_prompt"] = {
                "caption": {
                    "base_caption": neg_prompt,
                    "char_captions": neg_char_captions,
                },
            }
            if pos_char_captions:
                logger.info(
                    "Injected %d NAI char_captions slot(s) (model=%s, use_coords=%s, use_order=True)",
                    len(pos_char_captions),
                    model,
                    use_coords,
                )
        elif req.char_captions:
            logger.info(
                "Skipping NAI char_captions (%d slot(s)): model=%s does not support v4_prompt",
                len(req.char_captions),
                model,
            )

        if self.protocol_mode == "legacy_openai":
            payload: dict[str, Any] = {
                "model": model,
                "prompt": full_prompt,
                "n": n_samples,
                "size": f"{width}x{height}",
                "parameters": parameters,
            }
        else:
            payload = {
                "model": model,
                "input": full_prompt,
                "action": "generate",
                "parameters": parameters,
            }

        return payload, model, full_prompt, neg_prompt, seed, width, height

    def _resolve_effective_char_ref_strength(
        self,
        model: str,
        strength_override: float | None = None,
        *,
        spec_strength: float | None = None,
    ) -> float:
        """Resolve and clamp the effective ``director_reference`` strength for ``model`` without mutating config."""
        raw_strength: float | None = None
        for label, candidate in (
            ("spec.strength", spec_strength),
            ("char_reference_strength_override", strength_override),
        ):
            if candidate is None:
                continue
            if isinstance(candidate, bool):
                logger.warning(
                    "Ignoring boolean %s=%r; using fallback strength",
                    label,
                    candidate,
                )
                continue
            try:
                parsed = float(candidate)
                if math.isfinite(parsed):
                    raw_strength = parsed
                    break
                logger.warning(
                    "Ignoring non-finite %s=%r; using fallback strength",
                    label,
                    candidate,
                )
            except (TypeError, ValueError):
                logger.warning(
                    "Ignoring non-numeric %s=%r; using fallback strength",
                    label,
                    candidate,
                )

        if raw_strength is None:
            raw_strength = float(self.char_reference_strength)
            if not math.isfinite(raw_strength):
                raw_strength = NAI_CHAR_REF_DEFAULT_STRENGTH

        if _is_nai_v5_model(model):
            return round(
                max(NAI_V5_CHAR_REF_STRENGTH_MIN, min(NAI_V5_CHAR_REF_STRENGTH_MAX, raw_strength)),
                3,
            )
        return round(max(0.0, min(1.0, raw_strength)), 3)

    def _resolve_effective_char_ref_fidelity(
        self,
        *,
        role: str,
        spec_fidelity: float | None = None,
    ) -> float:
        """Resolve per-image V4/V4.5 fidelity, boosting ``character_mainoutfit`` to >= 0.88."""
        raw_fidelity: float | None = None
        if spec_fidelity is not None:
            if isinstance(spec_fidelity, bool):
                logger.warning(
                    "Ignoring boolean spec.fidelity=%r; using configured fidelity",
                    spec_fidelity,
                )
            else:
                try:
                    parsed = float(spec_fidelity)
                    if math.isfinite(parsed):
                        raw_fidelity = parsed
                    else:
                        logger.warning(
                            "Ignoring non-finite spec.fidelity=%r; using configured fidelity",
                            spec_fidelity,
                        )
                except (TypeError, ValueError):
                    logger.warning(
                        "Ignoring non-numeric spec.fidelity=%r; using configured fidelity",
                        spec_fidelity,
                    )

        if raw_fidelity is None:
            raw_fidelity = float(self.char_reference_fidelity)
            if not math.isfinite(raw_fidelity):
                raw_fidelity = NAI_CHAR_REF_DEFAULT_FIDELITY

        clamped = max(NAI_CHAR_REF_FIDELITY_MIN, min(NAI_CHAR_REF_FIDELITY_MAX, raw_fidelity))
        if role == "character_mainoutfit":
            return max(clamped, NAI_V45_MAINOUTFIT_MIN_FIDELITY)
        return clamped

    @staticmethod
    def _coerce_prepared_refs(
        prepared_refs: list[_PreparedReference] | list[ReferenceImageSpec] | list[tuple[bytes, str]],
    ) -> list[_PreparedReference]:
        coerced: list[_PreparedReference] = []
        for idx, item in enumerate(prepared_refs):
            if isinstance(item, _PreparedReference):
                coerced.append(item)
            elif isinstance(item, ReferenceImageSpec):
                coerced.append(
                    _PreparedReference(
                        image_bytes=item.image_bytes,
                        mime=item.mime or "image/png",
                        role=_normalize_reference_role(item.role),
                        strength=item.strength,
                        fidelity=item.fidelity,
                        source_tag=str(item.source_tag or "").strip(),
                        orig_index=idx,
                    )
                )
            elif isinstance(item, (tuple, list)) and len(item) >= 1:
                coerced.append(
                    _PreparedReference(
                        image_bytes=item[0],
                        mime=str(item[1]) if len(item) >= 2 and item[1] else "image/png",
                        role="character",
                        orig_index=idx,
                    )
                )
        return coerced

    def _build_director_references_payload(
        self,
        base_payload: dict[str, Any],
        prepared_refs: list[_PreparedReference] | list[ReferenceImageSpec] | list[tuple[bytes, str]],
        encoding_mode: str,
        *,
        strength_override: float | None = None,
    ) -> tuple[dict[str, Any], list[str], list[float]]:
        """Build a shallow-copied payload with the 5 equal-length NAI ``director_reference_*`` arrays.

        Returns ``(payload, wire_roles, strength_values)``. ``source_tag`` is strictly local
        for audit/logging and is never serialized into the outbound payload.
        """
        effective_model = str(base_payload.get("model") or self.model or DEFAULT_NAI_MODEL).strip()
        is_v5 = _is_nai_v5_model(effective_model)
        coerced = self._coerce_prepared_refs(prepared_refs)

        if not is_v5:
            filtered: list[_PreparedReference] = []
            for ref in coerced:
                if ref.role == "costume":
                    logger.info(
                        "Filtered unsupported 'costume' director_reference on non-V5 model=%s (source_tag=%r)",
                        effective_model,
                        ref.source_tag,
                    )
                    continue
                filtered.append(ref)
            coerced = filtered

        encoded_images: list[str] = []
        strength_values: list[float] = []
        for ref in coerced:
            b64 = base64.b64encode(ref.image_bytes).decode("ascii")
            if encoding_mode == "data_uri":
                effective_mime = ref.mime if ref.mime.startswith("image/") else "image/png"
                encoded_images.append(f"data:{effective_mime};base64,{b64}")
            else:
                encoded_images.append(b64)
            strength_values.append(
                self._resolve_effective_char_ref_strength(
                    effective_model,
                    strength_override,
                    spec_strength=ref.strength,
                )
            )

        n = len(encoded_images)
        params = dict(base_payload["parameters"])
        if n == 0:
            for key in _DIRECTOR_REFERENCE_PARAM_KEYS:
                params.pop(key, None)
            out = dict(base_payload)
            out["parameters"] = params
            return out, [], []

        params["director_reference_images"] = encoded_images
        params["director_reference_strength_values"] = strength_values
        wire_roles: list[str] = []

        if is_v5:
            # NovelAI V5 / compatible relay contract:
            # - per-image strength must be a finite number in [0.0, 5.0]
            # - information_extracted is fixed to int 1
            # - secondary_strength is fixed to int 0
            # - base_caption carries the per-image V5 role verbatim
            wire_roles = [ref.role for ref in coerced]
            params["director_reference_secondary_strength_values"] = [0] * n
            params["director_reference_information_extracted"] = [1] * n
            strength_summary = (
                str(strength_values[0]) if len(set(strength_values)) == 1 else str(strength_values)
            )
            logger.info(
                "Applying NAI V5 director_reference parameter mode "
                "(model=%s, encoding=%s, refs=%d, roles=%s, strength=%s, info_extracted=1, secondary_strength=0, override=%s)",
                effective_model,
                encoding_mode,
                n,
                wire_roles,
                strength_summary,
                strength_override is not None or any(r.strength is not None for r in coerced),
            )
        else:
            # NovelAI V4/V4.5 API semantics for director_reference_secondary_strength_values are
            # inverted relative to user-facing fidelity: 0.0 = highest fidelity (strictest match),
            # 1.0 = lowest fidelity (loosest match). role=="character_mainoutfit" maps to "character"
            # with fidelity boosted to >= 0.88.
            secondary_values: list[float] = []
            mapped_mainoutfit = False
            for ref in coerced:
                if ref.role == "character_mainoutfit":
                    wire_roles.append("character")
                    mapped_mainoutfit = True
                else:
                    wire_roles.append(ref.role)
                eff_fidelity = self._resolve_effective_char_ref_fidelity(
                    role=ref.role,
                    spec_fidelity=ref.fidelity,
                )
                secondary_values.append(round(max(0.0, min(1.0, 1.0 - eff_fidelity)), 3))
            params["director_reference_secondary_strength_values"] = secondary_values
            params["director_reference_information_extracted"] = [1.0] * n
            if mapped_mainoutfit or strength_override is not None or any(
                r.strength is not None or r.fidelity is not None for r in coerced
            ):
                logger.info(
                    "Applying NAI V4/V4.5 director_reference parameters "
                    "(model=%s, encoding=%s, refs=%d, roles=%s, strengths=%s, secondary_strengths=%s, mainoutfit_mapped=%s)",
                    effective_model,
                    encoding_mode,
                    n,
                    wire_roles,
                    strength_values,
                    secondary_values,
                    mapped_mainoutfit,
                )

        params["director_reference_descriptions"] = [
            {
                "caption": {
                    "base_caption": wire_role,
                    "char_captions": [],
                },
                "legacy_uc": False,
            }
            for wire_role in wire_roles
        ]

        out = dict(base_payload)
        out["parameters"] = params
        return out, wire_roles, strength_values

    def _with_director_references(
        self,
        base_payload: dict[str, Any],
        prepared_refs: list[_PreparedReference] | list[ReferenceImageSpec] | list[tuple[bytes, str]],
        encoding_mode: str,
        *,
        strength_override: float | None = None,
    ) -> dict[str, Any]:
        """Return a shallow-copied payload with the 5 equal-length NAI ``director_reference_*`` arrays."""
        payload, _wire_roles, _strengths = self._build_director_references_payload(
            base_payload,
            prepared_refs,
            encoding_mode,
            strength_override=strength_override,
        )
        return payload

    @staticmethod
    def _build_clean_t2i_payload(base_payload: dict[str, Any]) -> dict[str, Any]:
        clean_payload = dict(base_payload)
        clean_params = dict(base_payload["parameters"])
        for key in _DIRECTOR_REFERENCE_PARAM_KEYS:
            clean_params.pop(key, None)
        clean_payload["parameters"] = clean_params
        return clean_payload

    @staticmethod
    def _format_degrade_reason(status: int | None, snippet: str) -> str:
        brief = (snippet or "").strip()
        if len(brief) > 200:
            brief = f"{brief[:200]}..."
        return f"HTTP {status}: {brief}" if brief else f"HTTP {status}"

    @staticmethod
    def _apply_v5_caption_cache(
        refs: list[_PreparedReference],
        *,
        site_label: str,
        endpoint_origin: str,
        effective_model: str,
    ) -> tuple[list[_PreparedReference], bool]:
        """Pre-adapt V5 extended roles using the 24h capability cache before sending HTTP."""
        active_refs = list(refs)
        degraded = False
        if (
            any(r.role == "costume" for r in active_refs)
            and _get_v5_caption_capability(endpoint_origin, effective_model, "costume") is False
        ):
            active_refs = [r for r in active_refs if r.role != "costume"]
            degraded = True
            logger.info(
                "NAI %s site skipped V5 'costume' director_reference via 24h capability cache "
                "(origin=%s, model=%s, remaining_refs=%d)",
                site_label,
                endpoint_origin,
                effective_model,
                len(active_refs),
            )
        if (
            any(r.role == "character_mainoutfit" for r in active_refs)
            and _get_v5_caption_capability(endpoint_origin, effective_model, "character_mainoutfit")
            is False
        ):
            active_refs = [
                replace(r, role="character") if r.role == "character_mainoutfit" else r
                for r in active_refs
            ]
            degraded = True
            logger.info(
                "NAI %s site mapped V5 'character_mainoutfit' -> 'character' via 24h capability cache "
                "(origin=%s, model=%s, refs=%d)",
                site_label,
                endpoint_origin,
                effective_model,
                len(active_refs),
            )
        return active_refs, degraded

    async def _request_site_with_char_ref_fallback(
        self,
        *,
        site_label: str,
        endpoint: str,
        origin_base_url: str,
        api_key: str,
        base_payload: dict[str, Any],
        prepared_refs: list[_PreparedReference],
        strength_override: float | None = None,
        user_reference_included: bool = False,
    ) -> _SiteRefRequestOutcome:
        """Send request to one site with V5 caption capability cache and stepped HTTP 400/422 fallback.

        Ladder (STRICTLY on HTTP 400/422 client rejects ONLY — NEVER retries ReadTimeout/ConnectError/5xx):
        0. (V5 only) Apply 24h capability cache pre-adaptation, then optimistically send extended V5 roles
           (``"costume"`` / ``"character_mainoutfit"``); on 400/422 defer negative caching until the
           degraded caption succeeds at the same encoding (and NOT after multi-ref itself also fails),
           stepping down ``costume`` (drop) -> ``character_mainoutfit`` (map to ``"character"``).
        1. If ``len(active_refs) > 1``, try all refs with primary encoding; on 400/422 discard any
           pending V5 extended-caption negative cache (since multi-ref itself failed), step down to
           primary-character-only ``active_refs[:1]``, and set ``user_ref_dropped_on_400=True`` ONLY
           when a dropped reference is actually the user persona reference.
        2. On single ref, try primary encoding; on 400/422 retry once with alternate encoding.
        3. If single ref still returns 400/422, degrade once to pure text-to-image (0 refs).
        """
        if not prepared_refs:
            images, response_format = await self._request_site(
                site_label=site_label,
                endpoint=endpoint,
                origin_base_url=origin_base_url,
                api_key=api_key,
                payload=base_payload,
            )
            return _SiteRefRequestOutcome(images=images, response_format=response_format)

        effective_model = str(base_payload.get("model") or self.model or DEFAULT_NAI_MODEL).strip()
        is_v5 = _is_nai_v5_model(effective_model)
        endpoint_origin = _normalize_endpoint_origin(origin_base_url or endpoint)
        primary_enc = "data_uri" if self.protocol_mode == "legacy_openai" else "bare_b64"
        alt_enc = "bare_b64" if primary_enc == "data_uri" else "data_uri"

        active_refs: list[_PreparedReference] = list(prepared_refs)
        user_ref_dropped_on_400 = False
        v5_caption_degraded = False
        pending_v5_neg_roles: list[str] = []

        def _commit_pending_v5_neg_roles() -> None:
            if not is_v5 or not pending_v5_neg_roles:
                return
            for role_name in pending_v5_neg_roles:
                _set_v5_caption_capability(endpoint_origin, effective_model, role_name, False)
                logger.info(
                    "NAI %s site confirmed V5 '%s' unsupported after degraded retry succeeded; "
                    "cached negative capability for 24h (origin=%s, model=%s)",
                    site_label,
                    role_name,
                    endpoint_origin,
                    effective_model,
                )
            pending_v5_neg_roles.clear()

        if is_v5:
            active_refs, v5_caption_degraded = self._apply_v5_caption_cache(
                active_refs,
                site_label=site_label,
                endpoint_origin=endpoint_origin,
                effective_model=effective_model,
            )
            if not active_refs:
                images, response_format = await self._request_site(
                    site_label=site_label,
                    endpoint=endpoint,
                    origin_base_url=origin_base_url,
                    api_key=api_key,
                    payload=self._build_clean_t2i_payload(base_payload),
                )
                return _SiteRefRequestOutcome(
                    images=images,
                    response_format=response_format,
                    v5_caption_degraded=v5_caption_degraded,
                )

        # Step 0: Optimistic V5 extended caption probe (costume / character_mainoutfit)
        v5_probe_status: int | None = None
        v5_probe_snippet = ""
        while is_v5 and active_refs and any(r.role in _V5_EXTENDED_CAPTION_ROLES for r in active_refs):
            v5_payload, v5_roles, v5_strengths = self._build_director_references_payload(
                base_payload,
                active_refs,
                primary_enc,
                strength_override=strength_override,
            )
            try:
                images, response_format = await self._request_site(
                    site_label=site_label,
                    endpoint=endpoint,
                    origin_base_url=origin_base_url,
                    api_key=api_key,
                    payload=v5_payload,
                )
                _commit_pending_v5_neg_roles()
                for extended_role in ("costume", "character_mainoutfit"):
                    if extended_role in v5_roles:
                        _set_v5_caption_capability(endpoint_origin, effective_model, extended_role, True)
                return _SiteRefRequestOutcome(
                    images=images,
                    response_format=response_format,
                    char_ref_used=True,
                    char_ref_mode=primary_enc,
                    used_refs=active_refs,
                    used_wire_roles=v5_roles,
                    used_strengths=v5_strengths,
                    v5_caption_degraded=v5_caption_degraded,
                )
            except ImageGenError as exc_v5:
                if not _is_char_ref_client_reject(exc_v5):
                    raise
                detail_v5 = exc_v5.detail if isinstance(exc_v5.detail, dict) else {}
                v5_probe_status = detail_v5.get("upstream_status", exc_v5.status_code)
                v5_probe_snippet = str(detail_v5.get("upstream_snippet", "") or "").strip()
                if any(r.role == "costume" for r in active_refs):
                    if "costume" not in pending_v5_neg_roles:
                        pending_v5_neg_roles.append("costume")
                    v5_caption_degraded = True
                    active_refs = [r for r in active_refs if r.role != "costume"]
                    logger.info(
                        "NAI %s site rejected V5 'costume' director_reference with HTTP %s "
                        "(origin=%s, model=%s, upstream_snippet=%s); deferring 24h negative cache "
                        "until degraded retry succeeds (remaining=%d)",
                        site_label,
                        v5_probe_status,
                        endpoint_origin,
                        effective_model,
                        v5_probe_snippet or "<empty>",
                        len(active_refs),
                    )
                else:
                    if "character_mainoutfit" not in pending_v5_neg_roles:
                        pending_v5_neg_roles.append("character_mainoutfit")
                    v5_caption_degraded = True
                    active_refs = [
                        replace(r, role="character") if r.role == "character_mainoutfit" else r
                        for r in active_refs
                    ]
                    logger.info(
                        "NAI %s site rejected V5 'character_mainoutfit' director_reference with HTTP %s "
                        "(origin=%s, model=%s, upstream_snippet=%s); deferring 24h negative cache "
                        "and retrying with role='character'",
                        site_label,
                        v5_probe_status,
                        endpoint_origin,
                        effective_model,
                        v5_probe_snippet or "<empty>",
                    )

        if not active_refs:
            degrade_reason = self._format_degrade_reason(v5_probe_status, v5_probe_snippet)
            images, response_format = await self._request_site(
                site_label=site_label,
                endpoint=endpoint,
                origin_base_url=origin_base_url,
                api_key=api_key,
                payload=self._build_clean_t2i_payload(base_payload),
            )
            _commit_pending_v5_neg_roles()
            return _SiteRefRequestOutcome(
                images=images,
                response_format=response_format,
                char_ref_mode="degraded_t2i",
                char_ref_degraded=True,
                char_ref_degrade_reason=degrade_reason,
                v5_caption_degraded=v5_caption_degraded,
            )

        multi_status: int | None = None
        multi_snippet = ""

        # Step 1: When multiple reference images are supplied (e.g. [primary_char_ref, user_ref]),
        # try multi-ref first; on HTTP 400/422 step down to primary character reference only.
        if len(active_refs) > 1:
            multi_payload, multi_roles, multi_strengths = self._build_director_references_payload(
                base_payload,
                active_refs,
                primary_enc,
                strength_override=strength_override,
            )
            try:
                images, response_format = await self._request_site(
                    site_label=site_label,
                    endpoint=endpoint,
                    origin_base_url=origin_base_url,
                    api_key=api_key,
                    payload=multi_payload,
                )
                _commit_pending_v5_neg_roles()
                return _SiteRefRequestOutcome(
                    images=images,
                    response_format=response_format,
                    char_ref_used=True,
                    char_ref_mode=primary_enc,
                    used_refs=active_refs,
                    used_wire_roles=multi_roles,
                    used_strengths=multi_strengths,
                    v5_caption_degraded=v5_caption_degraded,
                )
            except ImageGenError as exc_multi:
                if not _is_char_ref_client_reject(exc_multi):
                    raise
                detail_m = exc_multi.detail if isinstance(exc_multi.detail, dict) else {}
                multi_status = detail_m.get("upstream_status", exc_multi.status_code)
                multi_snippet = str(detail_m.get("upstream_snippet", "") or "").strip()
                if pending_v5_neg_roles:
                    logger.info(
                        "NAI %s site also rejected plain multi-ref director_reference (HTTP %s); "
                        "discarding unconfirmed V5 negative capability candidates %s so single-ref "
                        "caption capability stays unpolluted",
                        site_label,
                        multi_status,
                        pending_v5_neg_roles,
                    )
                    pending_v5_neg_roles.clear()
                logger.warning(
                    "NAI %s site rejected multi-ref director_reference (refs=%d, %s) with HTTP %s "
                    "(upstream_snippet=%s); stepping down to primary character reference only (refs=1)",
                    site_label,
                    len(active_refs),
                    primary_enc,
                    multi_status,
                    multi_snippet or "<empty>",
                )
                dropped_refs = active_refs[1:]
                active_refs = active_refs[:1]
                if any(r.source_tag == "user_persona" for r in dropped_refs) or (
                    bool(user_reference_included)
                    and not any(r.source_tag == "user_persona" for r in active_refs)
                ):
                    user_ref_dropped_on_400 = True

        # Step 2: Single-ref attempt with primary encoding -> alternate encoding -> pure t2i
        primary_payload, primary_roles, primary_strengths = self._build_director_references_payload(
            base_payload,
            active_refs,
            primary_enc,
            strength_override=strength_override,
        )
        primary_status: int | None = None
        primary_snippet = ""
        try:
            images, response_format = await self._request_site(
                site_label=site_label,
                endpoint=endpoint,
                origin_base_url=origin_base_url,
                api_key=api_key,
                payload=primary_payload,
            )
            _commit_pending_v5_neg_roles()
            return _SiteRefRequestOutcome(
                images=images,
                response_format=response_format,
                char_ref_used=True,
                char_ref_mode=primary_enc,
                used_refs=active_refs,
                used_wire_roles=primary_roles,
                used_strengths=primary_strengths,
                user_ref_dropped_on_400=user_ref_dropped_on_400,
                v5_caption_degraded=v5_caption_degraded,
            )
        except ImageGenError as exc1:
            if not _is_char_ref_client_reject(exc1):
                raise
            if pending_v5_neg_roles:
                logger.info(
                    "NAI %s site also rejected plain single-ref director_reference (%s); "
                    "discarding unconfirmed V5 negative capability candidates %s",
                    site_label,
                    primary_enc,
                    pending_v5_neg_roles,
                )
                pending_v5_neg_roles.clear()
            detail1 = exc1.detail if isinstance(exc1.detail, dict) else {}
            primary_status = detail1.get("upstream_status", exc1.status_code)
            primary_snippet = str(detail1.get("upstream_snippet", "") or "").strip()
            logger.warning(
                "NAI %s site rejected director_reference (%s) with HTTP %s (upstream_snippet=%s); "
                "retrying once with %s encoding",
                site_label,
                primary_enc,
                primary_status,
                primary_snippet or "<empty>",
                alt_enc,
            )

        alt_payload, alt_roles, alt_strengths = self._build_director_references_payload(
            base_payload,
            active_refs,
            alt_enc,
            strength_override=strength_override,
        )
        try:
            images, response_format = await self._request_site(
                site_label=site_label,
                endpoint=endpoint,
                origin_base_url=origin_base_url,
                api_key=api_key,
                payload=alt_payload,
            )
            return _SiteRefRequestOutcome(
                images=images,
                response_format=response_format,
                char_ref_used=True,
                char_ref_mode=alt_enc,
                used_refs=active_refs,
                used_wire_roles=alt_roles,
                used_strengths=alt_strengths,
                user_ref_dropped_on_400=user_ref_dropped_on_400,
                v5_caption_degraded=v5_caption_degraded,
            )
        except ImageGenError as exc2:
            if not _is_char_ref_client_reject(exc2):
                raise
            detail2 = exc2.detail if isinstance(exc2.detail, dict) else {}
            upstream_status2 = detail2.get("upstream_status", exc2.status_code)
            upstream_snippet2 = str(detail2.get("upstream_snippet", "") or "").strip()
            logger.warning(
                "NAI %s site also rejected director_reference (%s) with HTTP %s (upstream_snippet=%s); "
                "degrading once to pure text-to-image without director_reference_*",
                site_label,
                alt_enc,
                upstream_status2,
                upstream_snippet2 or "<empty>",
            )
            # Preserve the primary attempt's error (e.g. bare_b64 semantic rejection in native_ai)
            # so an alternate-encoding format rejection (e.g. data_uri decode error) never masks
            # the true root cause in char_reference_degrade_reason.
            if primary_snippet:
                reason_status = primary_status if primary_status is not None else upstream_status2
                brief_snippet = primary_snippet
            elif upstream_snippet2:
                reason_status = upstream_status2
                brief_snippet = upstream_snippet2
            elif multi_snippet:
                reason_status = multi_status if multi_status is not None else upstream_status2
                brief_snippet = multi_snippet
            elif v5_probe_snippet:
                reason_status = v5_probe_status if v5_probe_status is not None else upstream_status2
                brief_snippet = v5_probe_snippet
            else:
                reason_status = primary_status if primary_status is not None else upstream_status2
                brief_snippet = ""
            degrade_reason = self._format_degrade_reason(reason_status, brief_snippet)

        images, response_format = await self._request_site(
            site_label=site_label,
            endpoint=endpoint,
            origin_base_url=origin_base_url,
            api_key=api_key,
            payload=self._build_clean_t2i_payload(base_payload),
        )
        return _SiteRefRequestOutcome(
            images=images,
            response_format=response_format,
            char_ref_mode="degraded_t2i",
            char_ref_degraded=True,
            char_ref_degrade_reason=degrade_reason,
            user_ref_dropped_on_400=user_ref_dropped_on_400,
            v5_caption_degraded=v5_caption_degraded,
        )

    async def _download_image_url(
        self,
        url: str,
        *,
        origin_base_url: str,
        api_key: str,
    ) -> GeneratedImageBytes:
        cleaned_url = (url or "").strip()
        if not cleaned_url.startswith(("http://", "https://")):
            raise ImageGenError(
                "ERR_NAI_INVALID_URL",
                "NAI 响应包含无效的图片下载链接",
                status_code=502,
                safe_to_failover=False,
            )

        headers: dict[str, str] = {}
        if urlsplit(cleaned_url).netloc == urlsplit(origin_base_url).netloc:
            headers["Authorization"] = f"Bearer {api_key}"

        async with build_image_httpx_client(
            timeout_seconds=min(60.0, self.request_timeout),
            connect_timeout=self.connect_timeout,
            proxy_url=self.proxy_url,
            bypass_system_proxy=self.bypass_system_proxy,
            base_url=cleaned_url,
            transport=self._transport,
        ) as client:
            try:
                resp = await client.get(cleaned_url, headers=headers)
            except httpx.HTTPError as exc:
                logger.error(
                    "NAI image URL download failed (url=%s, err=%s)",
                    redact_url_secrets(cleaned_url),
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_NAI_DOWNLOAD_FAILED",
                    f"NAI 下载图片链接失败（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=False,
                ) from exc

        if resp.status_code != 200:
            raise ImageGenError(
                "ERR_NAI_DOWNLOAD_FAILED",
                f"NAI 下载图片链接失败（HTTP {resp.status_code}）",
                status_code=502,
                safe_to_failover=False,
                detail={"upstream_status": resp.status_code, "upstream_snippet": safe_error_snippet(resp.content)},
            )

        return validate_and_wrap_image(resp.content, source="nai_native")

    async def _parse_response_bytes(
        self,
        raw: bytes,
        *,
        origin_base_url: str,
        api_key: str,
    ) -> tuple[list[GeneratedImageBytes], str]:
        if not raw:
            raise ImageGenError(
                "ERR_NAI_EMPTY_RESPONSE",
                "NAI 返回了空响应体",
                status_code=502,
                safe_to_failover=False,
            )

        # 1. ZIP response (NovelAI official & compatible relay passthrough)
        if raw[:4] == _ZIP_MAGIC:
            return extract_zip_images(raw), "zip"

        # 2. Direct binary image (PNG/JPEG/WebP/GIF)
        if detect_image_magic(raw) is not None:
            return [validate_and_wrap_image(raw, source="nai_native")], "raw_image"

        # 3. JSON response (relay images[].image, OpenAI data[].b64_json / data[].url)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            logger.warning(
                "NAI returned unrecognized non-image/non-JSON body (bytes=%d, head=%s)",
                len(raw),
                raw[:16].hex(),
            )
            raise ImageGenError(
                "ERR_NAI_INVALID_RESPONSE",
                "NAI 返回了无法识别的响应格式（非 ZIP / 图片 / JSON）",
                status_code=502,
                safe_to_failover=False,
                detail={"upstream_snippet": safe_error_snippet(raw)},
            ) from exc

        if not isinstance(parsed, dict):
            raise ImageGenError(
                "ERR_NAI_INVALID_RESPONSE",
                "NAI JSON 响应结构异常",
                status_code=502,
                safe_to_failover=False,
            )

        images: list[GeneratedImageBytes] = []

        # Relay-style `images`: list of {"image": ...} / {"b64_json": ...} / {"url": ...} / str
        raw_images = parsed.get("images")
        if isinstance(raw_images, list):
            for entry in raw_images:
                if isinstance(entry, str) and entry.strip():
                    images.append(decode_base64_image(entry, source="nai_native"))
                elif isinstance(entry, dict):
                    b64_val = entry.get("image") or entry.get("b64_json")
                    url_val = entry.get("url")
                    if isinstance(b64_val, str) and b64_val.strip():
                        images.append(decode_base64_image(b64_val, source="nai_native"))
                    elif isinstance(url_val, str) and url_val.strip():
                        images.append(
                            await self._download_image_url(
                                url_val, origin_base_url=origin_base_url, api_key=api_key
                            )
                        )

        # OpenAI-style `data`: list of {"b64_json": ...} / {"url": ...} / {"image": ...}
        if not images:
            raw_data = parsed.get("data")
            if isinstance(raw_data, list):
                for entry in raw_data:
                    if not isinstance(entry, dict):
                        continue
                    b64_val = entry.get("b64_json") or entry.get("image")
                    url_val = entry.get("url")
                    if isinstance(b64_val, str) and b64_val.strip():
                        images.append(decode_base64_image(b64_val, source="nai_native"))
                    elif isinstance(url_val, str) and url_val.strip():
                        images.append(
                            await self._download_image_url(
                                url_val, origin_base_url=origin_base_url, api_key=api_key
                            )
                        )

        # Fallback single top-level `image` field
        if not images and isinstance(parsed.get("image"), str) and parsed["image"].strip():
            images.append(decode_base64_image(parsed["image"], source="nai_native"))

        if not images:
            err_hint = safe_error_snippet(
                str(parsed.get("message") or parsed.get("error") or "")
            )
            raise ImageGenError(
                "ERR_NAI_NO_IMAGES",
                f"NAI JSON 响应中未包含有效图片{f'（{err_hint}）' if err_hint else ''}",
                status_code=502,
                safe_to_failover=False,
                detail={"upstream_snippet": safe_error_snippet(raw)},
            )

        return images, "json"

    async def _request_site(
        self,
        *,
        site_label: str,
        endpoint: str,
        origin_base_url: str,
        api_key: str,
        payload: dict[str, Any],
    ) -> tuple[list[GeneratedImageBytes], str]:
        safe_endpoint = redact_url_secrets(endpoint)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "*/*",
        }

        async with build_image_httpx_client(
            timeout_seconds=self.request_timeout,
            connect_timeout=self.connect_timeout,
            proxy_url=self.proxy_url,
            bypass_system_proxy=self.bypass_system_proxy,
            base_url=origin_base_url,
            transport=self._transport,
        ) as client:
            try:
                response = await client.post(endpoint, headers=headers, json=payload)
            except PRE_REQUEST_CONNECT_ERRORS as exc:
                logger.warning(
                    "NAI %s site connection failed before send (endpoint=%s, err=%s)",
                    site_label,
                    safe_endpoint,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_NAI_CONNECT_FAILED",
                    f"NAI 连接失败（{type(exc).__name__}）",
                    status_code=502,
                    safe_to_failover=True,
                    detail={"site": site_label, "error_type": type(exc).__name__},
                ) from exc
            except httpx.ReadTimeout as exc:
                # CRITICAL anti-duplicate-billing rule: paid POST ReadTimeout MUST NOT retry or failover!
                logger.error(
                    "NAI %s site ReadTimeout (endpoint=%s); refusing failover to prevent duplicate billing",
                    site_label,
                    safe_endpoint,
                )
                raise ImageGenError(
                    "ERR_NAI_READ_TIMEOUT",
                    "NAI 生图请求读取超时，为防止重复扣费已中止且未切换备选渠道",
                    status_code=504,
                    safe_to_failover=False,
                    detail={"site": site_label, "error_type": "ReadTimeout", "retried": False},
                ) from exc
            except httpx.HTTPError as exc:
                logger.error(
                    "NAI %s site non-failover-safe HTTP error (endpoint=%s, err=%s)",
                    site_label,
                    safe_endpoint,
                    type(exc).__name__,
                )
                raise ImageGenError(
                    "ERR_NAI_NETWORK_ERROR",
                    f"NAI 网络传输异常（{type(exc).__name__}），为防止重复扣费未切换备选渠道",
                    status_code=502,
                    safe_to_failover=False,
                    detail={"site": site_label, "error_type": type(exc).__name__, "retried": False},
                ) from exc

        status_code = response.status_code
        if 300 <= status_code < 400:
            logger.warning(
                "NAI %s site returned blocked redirect HTTP %d (endpoint=%s)",
                site_label,
                status_code,
                safe_endpoint,
            )
            raise ImageGenError(
                "ERR_NAI_REDIRECT_BLOCKED",
                f"NAI 上游返回了被禁止的重定向响应（HTTP {status_code}）",
                status_code=502,
                safe_to_failover=False,
                detail={"site": site_label, "upstream_status": status_code},
            )

        if status_code not in (200, 201):
            snippet = _redact_upstream_snippet(
                response.content,
                secrets_to_mask=(api_key, self._api_key, self._backup_api_key),
                limit=500,
            )
            safe_failover = status_code in SAFE_FAILOVER_STATUS_CODES
            logger.warning(
                "NAI %s site returned HTTP %d (endpoint=%s, safe_to_failover=%s, upstream_snippet=%s)",
                site_label,
                status_code,
                safe_endpoint,
                safe_failover,
                snippet or "<empty>",
            )
            mapped_status = 504 if status_code == 504 else (502 if status_code >= 500 else status_code)
            raise ImageGenError(
                "ERR_NAI_UPSTREAM_ERROR",
                f"NAI 上游返回错误（HTTP {status_code}）",
                status_code=mapped_status,
                safe_to_failover=safe_failover,
                detail={
                    "site": site_label,
                    "upstream_status": status_code,
                    "upstream_snippet": snippet,
                },
            )

        # Always read raw bytes first; NEVER call response.json() blindly!
        return await self._parse_response_bytes(
            response.content,
            origin_base_url=origin_base_url,
            api_key=api_key,
        )

    async def generate(self, req: ImageGenRequest) -> ImageGenResult:
        """Generate image(s) via NAI native ``/ai/generate-image`` (or ``legacy_openai``) with safe failover."""
        started = time.monotonic()
        base_payload, model, full_prompt, neg_prompt, seed, width, height = self._build_payload(req)

        input_specs = _coerce_request_reference_specs(req)
        char_ref_requested = bool(input_specs) and self.enable_char_reference
        prepared_refs: list[_PreparedReference] = []
        if input_specs:
            if not self.enable_char_reference:
                logger.info(
                    "Skipping NAI director_reference: enable_char_reference=False (model=%s)",
                    model,
                )
            elif not supports_nai_char_reference(model):
                logger.info(
                    "Skipping NAI director_reference: model=%s does not support 4.5+/5 character reference",
                    model,
                )
            else:
                prepared_refs = _preprocess_reference_specs(input_specs, model=model)

        has_backup = bool(self.enable_fallback and self._backup_endpoint and self._backup_api_key)
        failover_used = False
        primary_error_code: str | None = None
        active_site = "primary"

        try:
            outcome = await self._request_site_with_char_ref_fallback(
                site_label="primary",
                endpoint=self._primary_endpoint,
                origin_base_url=self.base_url,
                api_key=self._api_key,
                base_payload=base_payload,
                prepared_refs=prepared_refs,
                strength_override=req.char_reference_strength_override,
                user_reference_included=req.user_reference_included,
            )
        except ImageGenError as primary_exc:
            if primary_exc.safe_to_failover and has_backup:
                logger.warning(
                    "NAI primary channel failed with failover-safe error (%s); switching to backup %s",
                    primary_exc.code,
                    redact_url_secrets(self.backup_base_url),
                )
                failover_used = True
                primary_error_code = primary_exc.code
                active_site = "backup"
                outcome = await self._request_site_with_char_ref_fallback(
                    site_label="backup",
                    endpoint=self._backup_endpoint,
                    origin_base_url=self.backup_base_url,
                    api_key=self._backup_api_key,
                    base_payload=base_payload,
                    prepared_refs=prepared_refs,
                    strength_override=req.char_reference_strength_override,
                    user_reference_included=req.user_reference_included,
                )
            else:
                if has_backup and not primary_exc.safe_to_failover:
                    logger.warning(
                        "NAI primary channel failed with non-failover-safe error (%s); refusing backup failover to prevent duplicate billing",
                        primary_exc.code,
                    )
                raise

        v4_prompt_obj = base_payload["parameters"].get("v4_prompt")
        char_captions_count = (
            len(v4_prompt_obj["caption"]["char_captions"])
            if isinstance(v4_prompt_obj, dict)
            and isinstance(v4_prompt_obj.get("caption"), dict)
            and isinstance(v4_prompt_obj["caption"].get("char_captions"), list)
            else 0
        )
        char_ref_used = outcome.char_ref_used
        char_ref_count = len(outcome.used_refs) if char_ref_used else 0
        char_ref_roles = list(outcome.used_wire_roles) if char_ref_used else []
        char_ref_sources = [r.source_tag for r in outcome.used_refs] if char_ref_used else []
        effective_char_ref_strength: float | None = (
            outcome.used_strengths[0] if (char_ref_used and outcome.used_strengths) else None
        )
        active_padded_sizes = (
            [r.padded_size for r in outcome.used_refs]
            if char_ref_used
            else [r.padded_size for r in prepared_refs]
        )
        char_ref_padded_size = _format_padded_sizes(active_padded_sizes)

        used_orig_indices = {r.orig_index for r in outcome.used_refs}
        user_ref_in_used = any(r.source_tag == "user_persona" for r in outcome.used_refs) or bool(
            req.user_reference_included
            and input_specs
            and (len(input_specs) - 1) in used_orig_indices
        )
        effective_user_ref_included = bool(
            char_ref_used and user_ref_in_used and not outcome.user_ref_dropped_on_400
        )

        elapsed_ms = int((time.monotonic() - started) * 1000)
        meta: dict[str, Any] = {
            "protocol_mode": self.protocol_mode,
            "response_format": outcome.response_format,
            "site": active_site,
            "failover_used": failover_used,
            "width": width,
            "height": height,
            "char_reference_requested": char_ref_requested,
            "char_reference_used": char_ref_used,
            "char_reference_count": char_ref_count,
            "char_reference_mode": outcome.char_ref_mode,
            "char_reference_degraded": outcome.char_ref_degraded,
            "char_reference_degrade_reason": outcome.char_ref_degrade_reason,
            "char_reference_padded_size": char_ref_padded_size,
            "char_reference_strength": effective_char_ref_strength,
            "char_ref_roles": char_ref_roles,
            "char_ref_sources": char_ref_sources,
            "v5_caption_degraded": outcome.v5_caption_degraded,
            "char_captions_count": char_captions_count,
            "user_reference_included": effective_user_ref_included,
            "user_reference_dropped_on_400": outcome.user_ref_dropped_on_400,
        }
        if primary_error_code is not None:
            meta["primary_error_code"] = primary_error_code

        return ImageGenResult(
            backend=self.backend_name,
            model=model,
            final_prompt=full_prompt,
            negative_prompt=neg_prompt,
            seed=seed,
            elapsed_ms=elapsed_ms,
            images=outcome.images,
            meta=meta,
        )
