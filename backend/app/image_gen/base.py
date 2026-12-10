"""Base provider contract, structured error type, and hardened HTTP client factory."""

from __future__ import annotations

import base64
import binascii
import ipaddress
import logging
import re
from abc import ABC, abstractmethod
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from app.chat.timeline_service import detect_image_magic
from app.config import AppError
from app.image_gen.types import (
    GeneratedImageBytes,
    ImageGenRequest,
    ImageGenResult,
    extract_image_dimensions,
)
from app.tts.fish_audio import normalize_proxy_url, redact_proxy_url

logger = logging.getLogger(__name__)

MAX_SINGLE_IMAGE_BYTES = 64 * 1024 * 1024  # 64 MB safety ceiling per downloaded image

PRE_REQUEST_CONNECT_ERRORS: tuple[type[BaseException], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
    httpx.ProxyError,
)

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {"token", "api_key", "apikey", "key", "touserid", "access_token", "authorization"}
)
_DATA_URI_PREFIX_RE = re.compile(
    r"^\s*data:image/[a-zA-Z0-9.+-]+;base64,",
    re.IGNORECASE,
)
_BEARER_SNIPPET_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{6,}")
_TOKEN_PARAM_SNIPPET_RE = re.compile(
    r"(?i)([?&](?:token|api_key|apikey|key|toUserId)=)[^&\s\"']+"
)


class ImageGenError(AppError):
    """Structured error raised by image generation providers with failover safety metadata."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 502,
        safe_to_failover: bool = False,
        detail: Any = None,
    ) -> None:
        super().__init__(code=code, message=message, status_code=status_code, detail=detail)
        self.safe_to_failover = bool(safe_to_failover)


def _is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    cleaned = hostname.strip().lower().rstrip(".")
    if cleaned == "localhost" or cleaned.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def is_loopback_url(url: str | None) -> bool:
    """Return True if ``url`` points to a loopback address (localhost, 127.0.0.0/8, ::1)."""
    if not url:
        return False
    try:
        host = urlsplit(url.strip()).hostname
    except ValueError:
        return False
    return _is_loopback_host(host)


def redact_url_secrets(url: str | None) -> str:
    """Mask embedded credentials and sensitive query parameters (e.g. ``token=***``) in URLs."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    masked = redact_proxy_url(cleaned)
    try:
        parsed = urlsplit(masked)
    except ValueError:
        return _TOKEN_PARAM_SNIPPET_RE.sub(r"\1***", masked)
    if not parsed.query:
        return masked

    redacted_pairs: list[tuple[str, str]] = []
    changed = False
    for key, val in parse_qsl(parsed.query, keep_blank_values=True):
        if key.lower() in _SENSITIVE_QUERY_KEYS:
            redacted_pairs.append((key, "***"))
            changed = True
        else:
            redacted_pairs.append((key, val))
    if not changed:
        return masked
    new_query = urlencode(redacted_pairs, safe="*")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_query, parsed.fragment))


def safe_error_snippet(raw: bytes | str, limit: int = 240) -> str:
    """Return a bounded, secret-redacted UTF-8 error preview safe for logs and API details."""
    if not raw:
        return ""
    if isinstance(raw, bytes):
        text = raw[: limit * 2].decode("utf-8", errors="replace").strip()
    else:
        text = str(raw).strip()
    text = _BEARER_SNIPPET_RE.sub("Bearer ***", text)
    text = _TOKEN_PARAM_SNIPPET_RE.sub(r"\1***", text)
    if len(text) > limit:
        return f"{text[:limit]}..."
    return text


def validate_and_wrap_image(
    raw: bytes,
    *,
    source: str = "upstream",
    max_bytes: int = MAX_SINGLE_IMAGE_BYTES,
) -> GeneratedImageBytes:
    """Strictly verify magic bytes, enforce size ceiling, and extract dimensions."""
    if not raw:
        logger.warning("Rejected empty image bytes from %s", source)
        raise ImageGenError(
            "ERR_IMAGE_EMPTY_DATA",
            f"{source} 返回了空图片数据",
            status_code=502,
            safe_to_failover=False,
        )
    if len(raw) > max_bytes:
        logger.warning(
            "Rejected oversized image from %s: bytes=%d max=%d",
            source,
            len(raw),
            max_bytes,
        )
        raise ImageGenError(
            "ERR_IMAGE_TOO_LARGE",
            f"{source} 返回的图片体积超过安全上限（{max_bytes // (1024 * 1024)} MB）",
            status_code=502,
            safe_to_failover=False,
        )

    detected = detect_image_magic(raw)
    if detected is None:
        logger.warning(
            "Rejected invalid image magic bytes from %s: bytes=%d head=%s",
            source,
            len(raw),
            raw[:16].hex(),
        )
        raise ImageGenError(
            "ERR_IMAGE_INVALID_DATA",
            f"{source} 返回的数据不是有效的图片格式（仅支持 PNG/JPEG/WEBP/GIF）",
            status_code=502,
            safe_to_failover=False,
            detail={"source": source, "head_hex": raw[:12].hex()},
        )

    mime, ext = detected
    width, height = extract_image_dimensions(raw)
    return GeneratedImageBytes(
        data=raw,
        mime=mime,
        ext=ext,
        width=width,
        height=height,
    )


def decode_base64_image(raw_b64: str, *, source: str = "upstream") -> GeneratedImageBytes:
    """Decode a base64 image string (with optional ``data:image/...;base64,`` prefix) and validate magic."""
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ImageGenError(
            "ERR_IMAGE_INVALID_BASE64",
            f"{source} 返回了空的 Base64 图片字段",
            status_code=502,
            safe_to_failover=False,
        )
    cleaned = _DATA_URI_PREFIX_RE.sub("", raw_b64).strip()
    cleaned = re.sub(r"\s+", "", cleaned)
    # Pad base64 length if relay omitted trailing '=' padding.
    pad_rem = len(cleaned) % 4
    if pad_rem:
        cleaned += "=" * (4 - pad_rem)
    try:
        raw = base64.b64decode(cleaned, validate=False)
    except (ValueError, binascii.Error) as exc:
        logger.warning("Failed to decode base64 image from %s: %s", source, type(exc).__name__)
        raise ImageGenError(
            "ERR_IMAGE_INVALID_BASE64",
            f"{source} 返回的 Base64 图片解码失败",
            status_code=502,
            safe_to_failover=False,
        ) from exc
    return validate_and_wrap_image(raw, source=source)


def build_image_httpx_client(
    *,
    timeout_seconds: float,
    connect_timeout: float = 15.0,
    proxy_url: str = "",
    bypass_system_proxy: bool = True,
    base_url: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
    extra_headers: dict[str, str] | None = None,
) -> httpx.AsyncClient:
    """Create a hardened ``httpx.AsyncClient`` for image generation upstreams.

    - Strictly sets ``follow_redirects=False`` (blocks redirect traps/SSRF).
    - Strictly disables keep-alive pooling (``max_keepalive_connections=0`` and
      ``Connection: close``) to avoid relay keep-alive stalls.
    - Automatically bypasses proxies for loopback ``base_url`` targets.
    - Passes ``proxy`` ONLY when ``transport is None and effective_proxy`` to preserve
      full compatibility with ``httpx.MockTransport`` in tests.
    """
    try:
        cleaned_proxy = normalize_proxy_url(proxy_url)
    except ValueError as exc:
        raise ImageGenError(
            "ERR_IMAGE_INVALID_CONFIG",
            str(exc),
            status_code=400,
        ) from exc

    loopback_target = is_loopback_url(base_url)
    effective_proxy = cleaned_proxy
    if effective_proxy and loopback_target:
        logger.info(
            "Bypassing image-gen proxy (%s) for loopback target=%s",
            redact_proxy_url(effective_proxy),
            redact_url_secrets(base_url),
        )
        effective_proxy = ""

    trust_env = (not bypass_system_proxy) and (not loopback_target) and (not effective_proxy)

    headers: dict[str, str] = {"Connection": "close"}
    if extra_headers:
        headers.update(extra_headers)
        headers["Connection"] = "close"

    timeout = httpx.Timeout(
        max(1.0, float(timeout_seconds)),
        connect=max(0.5, float(connect_timeout)),
    )
    limits = httpx.Limits(max_keepalive_connections=0)

    client_kwargs: dict[str, Any] = {
        "timeout": timeout,
        "limits": limits,
        "headers": headers,
        "follow_redirects": False,
        "trust_env": trust_env,
    }
    if transport is not None:
        client_kwargs["transport"] = transport
    elif effective_proxy:
        client_kwargs["proxy"] = effective_proxy

    return httpx.AsyncClient(**client_kwargs)


class ImageGenProvider(ABC):
    """Abstract base protocol for image generation backends."""

    backend_name: str = ""

    @abstractmethod
    async def generate(self, req: ImageGenRequest) -> ImageGenResult:
        """Generate image(s) for ``req`` and return validated image bytes & metadata."""

    async def aclose(self) -> None:
        """Optional lifecycle hook to release persistent resources."""
