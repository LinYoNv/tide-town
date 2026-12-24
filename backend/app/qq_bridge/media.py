"""SSRF-safe QQ bridge media helpers for inbound uploads and outbound image/audio encoding."""

from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import ipaddress
import logging
import math
import re
import socket
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from app.chat.timeline_service import validate_and_save_upload
from app.config import AppError, Settings

logger = logging.getLogger(__name__)

ERR_QQ_MEDIA_SSRF_BLOCKED = "ERR_QQ_MEDIA_SSRF_BLOCKED"
ERR_QQ_MEDIA_TOO_LARGE = "ERR_QQ_MEDIA_TOO_LARGE"
ERR_QQ_MEDIA_DOWNLOAD_FAILED = "ERR_QQ_MEDIA_DOWNLOAD_FAILED"

DEFAULT_MAX_REDIRECTS = 3
DEFAULT_DOWNLOAD_TIMEOUT_S = 15.0
_STREAM_CHUNK_SIZE = 65536
_MAX_GENERATED_IMAGE_READ_BYTES = 25 * 1024 * 1024

_SAFE_GEN_IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_ALLOWED_IMAGE_EXTS: tuple[str, ...] = ("png", "jpg", "jpeg", "webp", "gif")
_DATA_IMAGE_BASE64_RE = re.compile(
    r"^data:image/[A-Za-z0-9.+-]+(?:;[^,;]+)*;base64,",
    re.IGNORECASE,
)
_DATA_URI_RE = re.compile(r"^data:", re.IGNORECASE)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_CROSS_HOST_HEADERS: frozenset[str] = frozenset(
    {"authorization", "proxy-authorization", "cookie"}
)

# Defense-in-depth non-public address ranges beyond stdlib flags
_IPV4_BLOCKED_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("100.64.0.0/10"),  # CGNAT / RFC 6598
    ipaddress.IPv4Network("127.0.0.0/8"),
    ipaddress.IPv4Network("169.254.0.0/16"),  # Link-local / cloud metadata
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.0.0.0/24"),
    ipaddress.IPv4Network("192.0.2.0/24"),
    ipaddress.IPv4Network("192.168.0.0/16"),
    ipaddress.IPv4Network("198.18.0.0/15"),
    ipaddress.IPv4Network("198.51.100.0/24"),
    ipaddress.IPv4Network("203.0.113.0/24"),
    ipaddress.IPv4Network("224.0.0.0/4"),  # Multicast
    ipaddress.IPv4Network("240.0.0.0/4"),  # Reserved / broadcast
)

_IPV6_BLOCKED_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::/128"),  # Unspecified
    ipaddress.IPv6Network("::1/128"),  # Loopback
    ipaddress.IPv6Network("64:ff9b::/96"),  # NAT64 well-known
    ipaddress.IPv6Network("64:ff9b:1::/48"),  # NAT64 local-use
    ipaddress.IPv6Network("100::/64"),  # Discard-only
    ipaddress.IPv6Network("2001::/32"),  # Teredo
    ipaddress.IPv6Network("2001:db8::/32"),  # Documentation
    ipaddress.IPv6Network("2002::/16"),  # 6to4
    ipaddress.IPv6Network("fc00::/7"),  # Unique local
    ipaddress.IPv6Network("fe80::/10"),  # Link-local
    ipaddress.IPv6Network("fec0::/10"),  # Deprecated site-local
    ipaddress.IPv6Network("ff00::/8"),  # Multicast
)

_LOCAL_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
        "metadata",
    }
)
_LOCAL_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
)


def is_public_ip(ip_str: str) -> bool:
    """Return True iff ``ip_str`` is a globally routable public IPv4 or IPv6 address."""
    if not isinstance(ip_str, str):
        return False
    cleaned = ip_str.strip()
    if not cleaned:
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    if "%" in cleaned:
        return False
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_public_ip(str(ip.ipv4_mapped))
        if ip.sixtofour is not None or ip.teredo is not None:
            return False
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or ip.is_site_local
            or not ip.is_global
        ):
            return False
        for net in _IPV6_BLOCKED_NETWORKS:
            if ip in net:
                return False
        return True

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return False
    for net in _IPV4_BLOCKED_NETWORKS:
        if ip in net:
            return False
    return True


def _normalize_host(host: str) -> str:
    return host.strip().lower().rstrip(".")


def _safe_url_log_label(url: str) -> str:
    """Return scheme + host + path without query strings (which may hold QQ rkey tokens)."""
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        path = parsed.path or "/"
        return f"{parsed.scheme}://{host}{path}"
    except Exception:  # noqa: BLE001
        return "<invalid-url>"


async def _resolve_host_ips(hostname: str, port: int) -> list[str]:
    """Resolve all unique A/AAAA IP strings for ``hostname`` via thread-offloaded getaddrinfo."""
    addr_infos = await asyncio.to_thread(
        socket.getaddrinfo,
        hostname,
        port,
        socket.AF_UNSPEC,
        socket.SOCK_STREAM,
    )
    resolved: list[str] = []
    seen: set[str] = set()
    for _family, _socktype, _proto, _canonname, sockaddr in addr_infos:
        if not sockaddr:
            continue
        ip_candidate = str(sockaddr[0])
        if ip_candidate not in seen:
            seen.add(ip_candidate)
            resolved.append(ip_candidate)
    return resolved


async def validate_and_resolve_qq_media_url(url: str) -> tuple[str, str, int]:
    """Strictly validate URL scheme, credentials, host, and resolved public IPs.

    Returns ``(pinned_public_ip, hostname, port)``.
    Raises ``AppError(ERR_QQ_MEDIA_SSRF_BLOCKED, ..., status_code=400)`` on any violation.
    """
    if not isinstance(url, str) or not url.strip():
        logger.warning("QQ media SSRF blocked: empty URL")
        raise AppError(ERR_QQ_MEDIA_SSRF_BLOCKED, "无效的空图片链接", status_code=400)

    raw_url = url.strip()
    if _CONTROL_CHAR_RE.search(raw_url):
        logger.warning("QQ media SSRF blocked: control characters in URL")
        raise AppError(ERR_QQ_MEDIA_SSRF_BLOCKED, "图片链接包含非法控制字符", status_code=400)

    parsed = urlsplit(raw_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        logger.warning("QQ media SSRF blocked: disallowed scheme %r", scheme)
        raise AppError(
            ERR_QQ_MEDIA_SSRF_BLOCKED,
            f"仅允许 http/https 图片链接，已拒绝：{scheme or 'empty'}",
            status_code=400,
        )

    if parsed.username is not None or parsed.password is not None or "@" in (parsed.netloc or ""):
        logger.warning("QQ media SSRF blocked: embedded credentials in URL")
        raise AppError(
            ERR_QQ_MEDIA_SSRF_BLOCKED,
            "禁止在图片链接中携带认证凭据",
            status_code=400,
        )

    raw_hostname = parsed.hostname
    if not raw_hostname:
        logger.warning("QQ media SSRF blocked: missing hostname")
        raise AppError(ERR_QQ_MEDIA_SSRF_BLOCKED, "图片链接缺少有效主机名", status_code=400)

    hostname = _normalize_host(raw_hostname)
    if not hostname or any(ch.isspace() for ch in hostname):
        logger.warning("QQ media SSRF blocked: malformed hostname %r", raw_hostname)
        raise AppError(ERR_QQ_MEDIA_SSRF_BLOCKED, "图片链接主机名格式非法", status_code=400)

    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        logger.warning("QQ media SSRF blocked: invalid port for host=%r (%s)", hostname, exc)
        raise AppError(ERR_QQ_MEDIA_SSRF_BLOCKED, "图片链接端口非法", status_code=400) from exc

    if not (1 <= port <= 65535):
        logger.warning("QQ media SSRF blocked: port out of range %d", port)
        raise AppError(ERR_QQ_MEDIA_SSRF_BLOCKED, "图片链接端口超出合法范围", status_code=400)

    # IP literal check
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if not is_public_ip(str(ip_literal)):
            logger.warning("QQ media SSRF blocked: non-public IP literal %r", hostname)
            raise AppError(
                ERR_QQ_MEDIA_SSRF_BLOCKED,
                f"禁止访问内网或保留地址：{hostname}",
                status_code=400,
            )
        canonical_ip = (
            str(ip_literal.ipv4_mapped)
            if isinstance(ip_literal, ipaddress.IPv6Address) and ip_literal.ipv4_mapped is not None
            else str(ip_literal)
        )
        return canonical_ip, hostname, port

    # Block obvious local hostnames before DNS lookup
    if hostname in _LOCAL_HOSTNAMES or hostname.endswith(_LOCAL_HOST_SUFFIXES):
        logger.warning("QQ media SSRF blocked: local hostname %r", hostname)
        raise AppError(
            ERR_QQ_MEDIA_SSRF_BLOCKED,
            f"禁止访问本地或内网主机：{hostname}",
            status_code=400,
        )

    # DNS lookup: validate ALL returned records to defeat mixed-DNS poisoning
    try:
        resolved_ips = await _resolve_host_ips(hostname, port)
    except (socket.gaierror, OSError) as exc:
        logger.warning("QQ media SSRF blocked: DNS resolution failed for %r: %s", hostname, exc)
        raise AppError(
            ERR_QQ_MEDIA_SSRF_BLOCKED,
            f"图片域名解析失败：{hostname}",
            status_code=400,
        ) from exc

    if not resolved_ips:
        logger.warning("QQ media SSRF blocked: DNS returned no records for %r", hostname)
        raise AppError(
            ERR_QQ_MEDIA_SSRF_BLOCKED,
            f"图片域名未解析到有效地址：{hostname}",
            status_code=400,
        )

    for ip_candidate in resolved_ips:
        if not is_public_ip(ip_candidate):
            logger.warning(
                "QQ media SSRF blocked: host %r resolved to non-public IP %r (all=%r)",
                hostname,
                ip_candidate,
                resolved_ips,
            )
            raise AppError(
                ERR_QQ_MEDIA_SSRF_BLOCKED,
                f"图片域名解析包含非公网地址，已拦截：{hostname}",
                status_code=400,
            )

    pinned_ip = next((ip for ip in resolved_ips if ":" not in ip), resolved_ips[0])
    parsed_pinned = ipaddress.ip_address(pinned_ip)
    if isinstance(parsed_pinned, ipaddress.IPv6Address) and parsed_pinned.ipv4_mapped is not None:
        pinned_ip = str(parsed_pinned.ipv4_mapped)
    return pinned_ip, hostname, port


def _build_pinned_request_target(
    url: str,
    pinned_ip: str,
    hostname: str,
    port: int,
) -> tuple[str, str, dict[str, Any]]:
    """Build pinned-IP request URL, ``Host`` header, and TLS SNI extension."""
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    default_port = 443 if scheme == "https" else 80

    ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    pinned_netloc = ip_host if port == default_port else f"{ip_host}:{port}"
    path = parsed.path or "/"
    pinned_url = urlunsplit((scheme, pinned_netloc, path, parsed.query, ""))

    host_label = f"[{hostname}]" if ":" in hostname else hostname
    host_header = host_label if port == default_port else f"{host_label}:{port}"
    extensions: dict[str, Any] = {"sni_hostname": hostname} if scheme == "https" else {}
    return pinned_url, host_header, extensions


def _is_mock_or_test_client(http_client: httpx.AsyncClient, *, allow_test_transport: bool) -> bool:
    if allow_test_transport:
        return True
    transport = getattr(http_client, "_transport", None)
    return isinstance(transport, httpx.MockTransport)


async def download_qq_image_to_upload(
    settings: Settings,
    url: str,
    *,
    http_client: httpx.AsyncClient | None = None,
    filename_hint: str = "qq_image",
    timeout_s: float = DEFAULT_DOWNLOAD_TIMEOUT_S,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    allow_test_transport: bool = False,
) -> dict[str, Any]:
    """Download an inbound QQ image with strict per-hop SSRF defense and size cap, then save as upload."""
    max_bytes = int(getattr(settings, "upload_max_bytes", 10 * 1024 * 1024))
    if max_bytes <= 0:
        raise ValueError("settings.upload_max_bytes must be positive")
    if max_redirects < 0:
        raise ValueError("max_redirects must be non-negative")

    try:
        eff_timeout_s = float(timeout_s)
        if not math.isfinite(eff_timeout_s) or eff_timeout_s <= 0:
            eff_timeout_s = DEFAULT_DOWNLOAD_TIMEOUT_S
    except (TypeError, ValueError):
        eff_timeout_s = DEFAULT_DOWNLOAD_TIMEOUT_S
    req_timeout = httpx.Timeout(eff_timeout_s)

    if http_client is not None and getattr(http_client, "is_closed", False):
        logger.warning("QQ media download aborted: provided http_client is closed")
        raise AppError(
            ERR_QQ_MEDIA_DOWNLOAD_FAILED,
            "图片下载客户端已关闭",
            status_code=502,
        )

    safe_filename = (filename_hint or "").strip() or "qq_image"
    current_url = url.strip() if isinstance(url, str) else ""
    prev_hostname: str | None = None
    base_headers: dict[str, str] = {
        "User-Agent": "TideTown-QQBridge/1.0",
        "Accept-Encoding": "identity",
    }

    for hop in range(max_redirects + 1):
        pinned_ip, hostname, port = await validate_and_resolve_qq_media_url(current_url)
        pinned_url, host_header, extensions = _build_pinned_request_target(
            current_url,
            pinned_ip,
            hostname,
            port,
        )
        cross_host = prev_hostname is not None and prev_hostname != hostname

        req_headers: dict[str, str] = {}
        for k, v in base_headers.items():
            if cross_host and k.lower() in _SENSITIVE_CROSS_HOST_HEADERS:
                continue
            req_headers[k] = v

        owned_client: httpx.AsyncClient | None = None
        if http_client is None:
            owned_client = httpx.AsyncClient(
                follow_redirects=False,
                trust_env=False,
                timeout=req_timeout,
            )
            client = owned_client
            target_url = pinned_url
            req_headers["Host"] = host_header
            req_extensions = extensions
        else:
            client = http_client
            if _is_mock_or_test_client(http_client, allow_test_transport=allow_test_transport):
                target_url = current_url
                req_extensions = {}
            else:
                target_url = pinned_url
                req_headers["Host"] = host_header
                req_extensions = extensions

        try:
            async with client.stream(
                "GET",
                target_url,
                headers=req_headers,
                extensions=req_extensions,
                follow_redirects=False,
                timeout=req_timeout,
            ) as resp:
                if resp.status_code in _REDIRECT_STATUS_CODES:
                    location = resp.headers.get("location")
                    if not location or not location.strip():
                        logger.warning(
                            "QQ media SSRF blocked: redirect %d without Location (%s)",
                            resp.status_code,
                            _safe_url_log_label(current_url),
                        )
                        raise AppError(
                            ERR_QQ_MEDIA_SSRF_BLOCKED,
                            f"图片重定向响应 ({resp.status_code}) 缺少目标地址",
                            status_code=400,
                        )
                    if hop >= max_redirects:
                        logger.warning(
                            "QQ media SSRF blocked: exceeded max_redirects=%d (%s)",
                            max_redirects,
                            _safe_url_log_label(url),
                        )
                        raise AppError(
                            ERR_QQ_MEDIA_SSRF_BLOCKED,
                            f"图片链接重定向次数超过上限（{max_redirects}）",
                            status_code=400,
                        )
                    next_url = urljoin(current_url, location.strip())
                    logger.debug(
                        "QQ media redirect hop %d: %s -> %s",
                        hop + 1,
                        hostname,
                        _safe_url_log_label(next_url),
                    )
                    prev_hostname = hostname
                    current_url = next_url
                    continue

                if resp.status_code < 200 or resp.status_code >= 300:
                    logger.warning(
                        "QQ media download failed with HTTP %d (%s)",
                        resp.status_code,
                        _safe_url_log_label(current_url),
                    )
                    raise AppError(
                        ERR_QQ_MEDIA_DOWNLOAD_FAILED,
                        f"下载 QQ 图片失败（HTTP {resp.status_code}）",
                        status_code=502,
                        detail={"status_code": resp.status_code},
                    )

                content_length_raw = resp.headers.get("content-length")
                if content_length_raw is not None:
                    try:
                        declared_len = int(content_length_raw.strip())
                    except ValueError:
                        declared_len = -1
                    if declared_len > max_bytes:
                        logger.warning(
                            "QQ media rejected declared Content-Length=%d > max_bytes=%d (%s)",
                            declared_len,
                            max_bytes,
                            _safe_url_log_label(current_url),
                        )
                        raise AppError(
                            ERR_QQ_MEDIA_TOO_LARGE,
                            f"图片体积超过上限（最大 {max_bytes} 字节）",
                            status_code=413,
                            detail={"bytes": declared_len, "max_bytes": max_bytes},
                        )

                stream_chunk_size = min(_STREAM_CHUNK_SIZE, max_bytes + 1)
                buf = bytearray()
                async for chunk in resp.aiter_bytes(chunk_size=stream_chunk_size):
                    if not chunk:
                        continue
                    if len(buf) + len(chunk) > max_bytes:
                        logger.warning(
                            "QQ media stream aborted: exceeded max_bytes=%d (%s)",
                            max_bytes,
                            _safe_url_log_label(current_url),
                        )
                        raise AppError(
                            ERR_QQ_MEDIA_TOO_LARGE,
                            f"图片体积超过上限（最大 {max_bytes} 字节）",
                            status_code=413,
                            detail={"max_bytes": max_bytes},
                        )
                    buf.extend(chunk)

                return validate_and_save_upload(settings, safe_filename, bytes(buf))
        except AppError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            logger.warning(
                "QQ media download network error (%s) for %s",
                type(exc).__name__,
                _safe_url_log_label(current_url),
            )
            raise AppError(
                ERR_QQ_MEDIA_DOWNLOAD_FAILED,
                f"下载 QQ 图片失败：{type(exc).__name__}",
                status_code=502,
            ) from exc
        finally:
            if owned_client is not None:
                await owned_client.aclose()

    raise AppError(
        ERR_QQ_MEDIA_SSRF_BLOCKED,
        f"图片链接重定向次数超过上限（{max_redirects}）",
        status_code=400,
    )


def decode_base64_image_to_upload(
    settings: Settings,
    b64_str: str,
    *,
    filename_hint: str = "qq_image",
) -> dict[str, Any]:
    """Decode base64 image (supporting ``base64://`` and ``data:image/...;base64,``) and save upload."""
    if not isinstance(b64_str, str) or not b64_str.strip():
        logger.warning("Rejected empty base64 image payload")
        raise AppError("ERR_INVALID_IMAGE", "Base64 图片数据为空", status_code=400)

    max_bytes = int(getattr(settings, "upload_max_bytes", 10 * 1024 * 1024))
    if max_bytes <= 0:
        raise ValueError("settings.upload_max_bytes must be positive")

    cleaned = b64_str.strip()
    if cleaned.lower().startswith("base64://"):
        payload = cleaned[len("base64://") :]
    elif _DATA_IMAGE_BASE64_RE.match(cleaned):
        payload = _DATA_IMAGE_BASE64_RE.sub("", cleaned, count=1)
    elif _DATA_URI_RE.match(cleaned):
        logger.warning("Rejected non-image or non-base64 data URI for QQ image")
        raise AppError(
            "ERR_INVALID_IMAGE",
            "仅支持 image/* 的 Base64 数据 URI",
            status_code=400,
        )
    else:
        payload = cleaned

    max_b64_chars = ((max_bytes + 2) // 3) * 4
    # Reject grossly oversized input prior to whitespace compaction to guard memory
    if len(payload) > max_b64_chars * 2 + 1024:
        logger.warning(
            "Rejected grossly oversized base64 image input: raw_chars=%d max_bytes=%d",
            len(payload),
            max_bytes,
        )
        raise AppError(
            ERR_QQ_MEDIA_TOO_LARGE,
            f"图片体积超过上限（最大 {max_bytes} 字节）",
            status_code=413,
            detail={"max_bytes": max_bytes},
        )

    compact = _WHITESPACE_RE.sub("", payload)
    if not compact:
        logger.warning("Rejected whitespace-only base64 image payload")
        raise AppError("ERR_INVALID_IMAGE", "Base64 图片数据为空", status_code=400)

    if len(compact) > max_b64_chars:
        logger.warning(
            "Rejected oversized base64 image payload: b64_chars=%d max_b64_chars=%d",
            len(compact),
            max_b64_chars,
        )
        raise AppError(
            ERR_QQ_MEDIA_TOO_LARGE,
            f"图片体积超过上限（最大 {max_bytes} 字节）",
            status_code=413,
            detail={"max_bytes": max_bytes},
        )

    remainder = len(compact) % 4
    if remainder == 1:
        logger.warning("Rejected malformed base64 image payload (invalid length mod 4 == 1)")
        raise AppError("ERR_INVALID_IMAGE", "Base64 图片数据格式无效", status_code=400)
    if remainder in (2, 3):
        compact = compact + ("=" * (4 - remainder))

    try:
        raw_bytes = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        logger.warning("Rejected invalid base64 image payload: %s", exc)
        raise AppError("ERR_INVALID_IMAGE", "Base64 图片数据解码失败", status_code=400) from exc

    if len(raw_bytes) > max_bytes:
        logger.warning(
            "Rejected oversized decoded base64 image: bytes=%d max_bytes=%d",
            len(raw_bytes),
            max_bytes,
        )
        raise AppError(
            ERR_QQ_MEDIA_TOO_LARGE,
            f"图片体积超过上限（最大 {max_bytes} 字节）",
            status_code=413,
            detail={"bytes": len(raw_bytes), "max_bytes": max_bytes},
        )

    safe_filename = (filename_hint or "").strip() or "qq_image"
    return validate_and_save_upload(settings, safe_filename, raw_bytes)


def load_generated_image_base64(
    settings: Settings,
    asset_id: str,
    file_ext: str | None = None,
) -> str | None:
    """Safely read a generated image under ``settings.generated_images_dir`` as raw base64.

    Strictly validates ``asset_id``, blocks symlinks and directory traversal, and returns
    a standard base64 string (without ``base64://`` prefix), or ``None`` on missing/invalid file.
    """
    if settings is None or not isinstance(asset_id, str):
        logger.warning("QQ bridge refused generated image load: missing settings or non-string asset_id")
        return None

    aid = asset_id.strip()
    if not aid or not _SAFE_GEN_IMAGE_ID_RE.fullmatch(aid):
        logger.warning("QQ bridge rejected unsafe generated image asset_id=%r", asset_id)
        return None

    gen_dir = getattr(settings, "generated_images_dir", None)
    if gen_dir is None:
        logger.warning("QQ bridge generated_images_dir is not configured")
        return None

    try:
        root = Path(gen_dir).resolve()
    except OSError as exc:
        logger.warning("QQ bridge failed to resolve generated_images_dir: %s", exc)
        return None
    if not root.is_dir():
        logger.warning("QQ bridge generated_images_dir does not exist: %s", root)
        return None

    exts: list[str] = []
    if file_ext is not None:
        if not isinstance(file_ext, str):
            logger.warning("QQ bridge rejected non-string file_ext=%r for asset_id=%s", file_ext, aid)
            return None
        cleaned_ext = file_ext.strip().lower().lstrip(".")
        if cleaned_ext:
            if cleaned_ext not in _ALLOWED_IMAGE_EXTS:
                logger.warning(
                    "QQ bridge rejected unsupported file_ext=%r for asset_id=%s",
                    file_ext,
                    aid,
                )
                return None
            if cleaned_ext == "jpeg":
                exts.append("jpg")
            exts.append(cleaned_ext)
    for ext in _ALLOWED_IMAGE_EXTS:
        if ext not in exts:
            exts.append(ext)

    max_read_bytes = max(
        int(getattr(settings, "upload_max_bytes", 10 * 1024 * 1024)),
        _MAX_GENERATED_IMAGE_READ_BYTES,
    )

    for ext in exts:
        raw_candidate = root / f"{aid}.{ext}"
        if raw_candidate.is_symlink():
            logger.warning("QQ bridge blocked symlink generated image asset_id=%s", aid)
            return None
        try:
            candidate = raw_candidate.resolve()
        except OSError as exc:
            logger.warning("QQ bridge failed to resolve generated image %s.%s: %s", aid, ext, exc)
            continue
        if candidate.parent != root or not candidate.is_file() or candidate.is_symlink():
            continue
        try:
            file_size = candidate.stat().st_size
            if file_size <= 0 or file_size > max_read_bytes:
                logger.warning(
                    "QQ bridge skipped out-of-range generated image %s (bytes=%d max=%d)",
                    candidate.name,
                    file_size,
                    max_read_bytes,
                )
                return None
            raw_bytes = candidate.read_bytes()
        except OSError as exc:
            logger.warning("QQ bridge failed reading generated image %s: %s", candidate.name, exc)
            return None
        if not raw_bytes:
            logger.warning("QQ bridge generated image is empty: %s", candidate.name)
            return None
        return base64.b64encode(raw_bytes).decode("ascii")

    logger.warning("QQ bridge generated image asset not found on disk: asset_id=%s", aid)
    return None


async def load_tts_audio_base64(
    tts_service: Any,
    audio_asset_id: str,
) -> str | None:
    """Load TTS audio bytes via ``tts_service.load_audio_asset`` and return standard base64."""
    if tts_service is None:
        logger.warning("QQ bridge skipped TTS audio load: tts_service is None")
        return None
    if not isinstance(audio_asset_id, str) or not audio_asset_id.strip():
        logger.warning("QQ bridge skipped TTS audio load: empty audio_asset_id=%r", audio_asset_id)
        return None

    load_fn = getattr(tts_service, "load_audio_asset", None)
    if not callable(load_fn):
        logger.warning("QQ bridge skipped TTS audio load: tts_service has no load_audio_asset")
        return None

    clean_id = audio_asset_id.strip()
    try:
        result = load_fn(clean_id)
        if inspect.isawaitable(result):
            result = await result
    except AppError as exc:
        logger.warning(
            "QQ bridge failed loading TTS audio asset_id=%s (code=%s): %s",
            clean_id,
            exc.code,
            exc.message,
        )
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "QQ bridge failed loading TTS audio asset_id=%s (%s): %s",
            clean_id,
            type(exc).__name__,
            exc,
        )
        return None

    raw_bytes: bytes | None = None
    if isinstance(result, (bytes, bytearray)):
        raw_bytes = bytes(result)
    elif isinstance(result, (tuple, list)) and result and isinstance(result[0], (bytes, bytearray)):
        raw_bytes = bytes(result[0])

    if not raw_bytes:
        logger.warning(
            "QQ bridge received empty or unrecognized TTS audio payload for asset_id=%s",
            clean_id,
        )
        return None

    return base64.b64encode(raw_bytes).decode("ascii")
