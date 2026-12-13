"""SSRF defense, pinned-IP HTTP fetch, media capability tokens, and risk gating for TV."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import socket
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from app.config import AppError
from app.tv.models import (
    ERR_TV_MEDIA_TOKEN_INVALID,
    ERR_TV_PAYLOAD_TOO_LARGE,
    ERR_TV_SSRF_BLOCKED,
)

logger = logging.getLogger(__name__)

# Trusted upstream media/cover CDN host suffixes (exact host or subdomain match)
BILIBILI_MEDIA_HOST_SUFFIXES: tuple[str, ...] = (
    "bilivideo.com",
    "bilivideo.cn",
    "bilivideo.net",
    "acgvideo.com",
    "hdslb.com",
    "upos-hz-mirrorakam.akamaized.net",
)

DOUYIN_MEDIA_HOST_SUFFIXES: tuple[str, ...] = (
    "douyinvod.com",
    "douyin.com",
    "iesdouyin.com",
    "snssdk.com",
    "zjcdn.com",
    "amemv.com",
    "bytetos.com",
    "bytedance.com",
    "ixigua.com",
)

SAFE_COVER_HOST_SUFFIXES: tuple[str, ...] = (
    "hdslb.com",
    "biliimg.com",
    "bilivideo.com",
    "douyinpic.com",
    "byteimg.com",
    "ibytedtos.com",
    "bytetos.com",
    "pstatp.com",
    "snssdk.com",
    "zjcdn.com",
)

# Explicit non-public address ranges (defense-in-depth beyond stdlib flags)
_IPV4_BLOCKED_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("0.0.0.0/8"),
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("100.64.0.0/10"),  # CGNAT / Shared Address Space (RFC 6598)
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
    ipaddress.IPv6Network("64:ff9b::/96"),  # NAT64 well-known prefix
    ipaddress.IPv6Network("64:ff9b:1::/48"),  # NAT64 local-use prefix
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
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_CROSS_HOST_HEADERS: frozenset[str] = frozenset(
    {"authorization", "proxy-authorization", "cookie"}
)

# Vision refusal and blind-guess heuristics
_VISION_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(无法|不能|没办法|看不了|看不到|看不见|未收到|没有收到|没有提供|未能获取|无权访问)"
        r".{0,10}(图片|图像|画面|截图|视频|视觉|链接|网页)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(我没有|作为|我是).{0,12}(视觉能力|纯文本|文本模型|语言模型|AI\s*助手)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(无法直接观看|无法观看视频|无法识别图片|无法解析图片|无法读取图片|图片无法加载|无法查看此图)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(根据标题推测|仅从标题|单看标题|仅凭标题|在看不到画面|虽然我看不到|由于我看不到|"
        r"纯属猜测|只能猜测|盲猜|我猜测.{0,8}(视频|画面)可能)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b("
        r"cannot\s+(?:view|see|watch|inspect|process|access)\s+(?:the\s+)?(?:images?|pictures?|screenshots?|videos?|links?|urls?)"
        r"|can'?t\s+(?:view|see|watch|inspect|process|access)\s+(?:the\s+)?(?:images?|pictures?|screenshots?|videos?|links?|urls?)"
        r"|unable\s+to\s+(?:view|see|watch|inspect|process|access)\s+(?:the\s+)?(?:images?|pictures?|screenshots?|videos?|links?|urls?)"
        r"|as\s+a\s+text[- ]based\s+(?:ai|model)"
        r"|no\s+image\s+(?:was\s+)?provided"
        r"|without\s+(?:seeing|viewing)\s+the\s+(?:image|video|frame)"
        r"|guessing\s+from\s+the\s+title"
        r"|based\s+solely\s+on\s+the\s+title"
        r")\b",
        re.IGNORECASE,
    ),
)


def is_public_ip(ip_str: str) -> bool:
    """Return True iff ``ip_str`` is a globally routable public IPv4 or IPv6 address.

    Rejects loopback, RFC1918/ULA private ranges, link-local (169.254.0.0/16, fe80::/10),
    CGNAT (100.64.0.0/10), unspecified, multicast, reserved/documentation ranges,
    scoped IPv6 zone IDs, and IPv4-mapped IPv6 addresses embedding non-public IPv4s.
    """
    if not isinstance(ip_str, str):
        return False
    cleaned = ip_str.strip()
    if not cleaned:
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    # Reject IPv6 zone identifiers (e.g. fe80::1%eth0)
    if "%" in cleaned:
        return False
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address):
        # Unwrap IPv4-mapped IPv6 addresses (e.g. ::ffff:127.0.0.1) and validate inner IPv4.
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

    # IPv4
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


def host_matches_allowlist(
    hostname: str,
    *,
    allowed_hosts: set[str] | None = None,
    allowed_host_suffixes: tuple[str, ...] | None = None,
) -> bool:
    """Check whether ``hostname`` satisfies optional exact-host / suffix allowlists."""
    if allowed_hosts is None and allowed_host_suffixes is None:
        return True
    norm_host = _normalize_host(hostname)
    if not norm_host:
        return False
    if allowed_hosts:
        normalized_allowed = {_normalize_host(h) for h in allowed_hosts if h and h.strip()}
        if norm_host in normalized_allowed:
            return True
    if allowed_host_suffixes:
        for raw_suffix in allowed_host_suffixes:
            suffix = _normalize_host(raw_suffix).lstrip(".")
            if not suffix:
                continue
            if norm_host == suffix or norm_host.endswith("." + suffix):
                return True
    return False


async def resolve_and_validate_url(
    url: str,
    *,
    allowed_hosts: set[str] | None = None,
    allowed_host_suffixes: tuple[str, ...] | None = None,
) -> tuple[str, str, int]:
    """Validate URL scheme/host/allowlist and DNS-resolve every A/AAAA record as public IP.

    Returns ``(pinned_public_ip, hostname, port)``.
    Raises ``AppError(ERR_TV_SSRF_BLOCKED, ..., status_code=400)`` on any policy violation.
    """
    if not isinstance(url, str) or not url.strip():
        logger.warning("SSRF blocked: empty URL")
        raise AppError(ERR_TV_SSRF_BLOCKED, "无效的空链接", status_code=400)

    raw_url = url.strip()
    if _CONTROL_CHAR_RE.search(raw_url):
        logger.warning("SSRF blocked: control characters in URL")
        raise AppError(ERR_TV_SSRF_BLOCKED, "链接包含非法控制字符", status_code=400)

    parsed = urlsplit(raw_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        logger.warning("SSRF blocked: disallowed scheme %r", scheme)
        raise AppError(
            ERR_TV_SSRF_BLOCKED,
            f"仅允许 http/https 协议，已拒绝: {scheme or 'empty'}",
            status_code=400,
        )

    if parsed.username is not None or parsed.password is not None:
        logger.warning("SSRF blocked: URL contains embedded userinfo")
        raise AppError(ERR_TV_SSRF_BLOCKED, "禁止在链接中携带认证信息", status_code=400)

    raw_hostname = parsed.hostname
    if not raw_hostname:
        logger.warning("SSRF blocked: missing hostname in URL %r", raw_url)
        raise AppError(ERR_TV_SSRF_BLOCKED, "链接缺少有效主机名", status_code=400)

    hostname = _normalize_host(raw_hostname)
    if not hostname or any(ch.isspace() for ch in hostname):
        logger.warning("SSRF blocked: malformed hostname %r", raw_hostname)
        raise AppError(ERR_TV_SSRF_BLOCKED, "链接主机名格式非法", status_code=400)

    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        logger.warning("SSRF blocked: invalid port in URL %r (%s)", raw_url, exc)
        raise AppError(ERR_TV_SSRF_BLOCKED, "链接端口非法", status_code=400) from exc

    if not (1 <= port <= 65535):
        logger.warning("SSRF blocked: port out of range %d", port)
        raise AppError(ERR_TV_SSRF_BLOCKED, "链接端口超出合法范围", status_code=400)

    if not host_matches_allowlist(
        hostname,
        allowed_hosts=allowed_hosts,
        allowed_host_suffixes=allowed_host_suffixes,
    ):
        logger.warning("SSRF blocked: host %r not in allowlist", hostname)
        raise AppError(
            ERR_TV_SSRF_BLOCKED,
            f"目标主机不在允许范围内: {hostname}",
            status_code=400,
        )

    # Check if hostname is already an IP literal
    try:
        ip_literal = ipaddress.ip_address(hostname)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if not is_public_ip(str(ip_literal)):
            logger.warning("SSRF blocked: non-public IP literal %r", hostname)
            raise AppError(
                ERR_TV_SSRF_BLOCKED,
                f"禁止访问内网或保留地址: {hostname}",
                status_code=400,
            )
        canonical_ip = (
            str(ip_literal.ipv4_mapped)
            if isinstance(ip_literal, ipaddress.IPv6Address) and ip_literal.ipv4_mapped is not None
            else str(ip_literal)
        )
        return canonical_ip, hostname, port

    # Reject obvious local hostnames prior to DNS lookup
    if hostname in _LOCAL_HOSTNAMES or hostname.endswith(_LOCAL_HOST_SUFFIXES):
        logger.warning("SSRF blocked: local hostname %r", hostname)
        raise AppError(
            ERR_TV_SSRF_BLOCKED,
            f"禁止访问本地或内网主机: {hostname}",
            status_code=400,
        )

    # Async DNS lookup (validates ALL returned A/AAAA addresses to defeat mixed-DNS poisoning)
    loop = asyncio.get_running_loop()
    try:
        addr_infos = await loop.getaddrinfo(
            hostname,
            port,
            family=socket.AF_UNSPEC,
            type=socket.SOCK_STREAM,
        )
    except (socket.gaierror, OSError) as exc:
        logger.warning("SSRF blocked: DNS resolution failed for %r: %s", hostname, exc)
        raise AppError(
            ERR_TV_SSRF_BLOCKED,
            f"域名解析失败: {hostname}",
            status_code=400,
        ) from exc

    resolved_ips: list[str] = []
    seen_ips: set[str] = set()
    for _family, _socktype, _proto, _canonname, sockaddr in addr_infos:
        if not sockaddr:
            continue
        ip_candidate = str(sockaddr[0])
        if ip_candidate not in seen_ips:
            seen_ips.add(ip_candidate)
            resolved_ips.append(ip_candidate)

    if not resolved_ips:
        logger.warning("SSRF blocked: DNS returned no records for %r", hostname)
        raise AppError(
            ERR_TV_SSRF_BLOCKED,
            f"域名未解析到任何有效地址: {hostname}",
            status_code=400,
        )

    for ip_candidate in resolved_ips:
        if not is_public_ip(ip_candidate):
            logger.warning(
                "SSRF blocked: host %r resolved to non-public IP %r (all=%r)",
                hostname,
                ip_candidate,
                resolved_ips,
            )
            raise AppError(
                ERR_TV_SSRF_BLOCKED,
                f"目标域名解析包含非公网地址，已拦截: {hostname}",
                status_code=400,
            )

    # Prefer IPv4 when both IPv4 and IPv6 public addresses are returned
    pinned_ip = next((ip for ip in resolved_ips if ":" not in ip), resolved_ips[0])
    parsed_pinned = ipaddress.ip_address(pinned_ip)
    if isinstance(parsed_pinned, ipaddress.IPv6Address) and parsed_pinned.ipv4_mapped is not None:
        pinned_ip = str(parsed_pinned.ipv4_mapped)
    return pinned_ip, hostname, port


def build_pinned_request_target(
    url: str,
    pinned_ip: str,
    hostname: str,
    port: int,
) -> tuple[str, str, dict[str, Any]]:
    """Construct pinned-IP request URL, ``Host`` header, and TLS SNI extensions."""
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


def _prepare_hop_headers(
    base_headers: dict[str, str] | None,
    *,
    host_header: str,
    cross_host_redirect: bool,
) -> dict[str, str]:
    prepared: dict[str, str] = {}
    for key, val in (base_headers or {}).items():
        lower_k = key.lower()
        if lower_k == "host":
            continue
        if cross_host_redirect and lower_k in _SENSITIVE_CROSS_HOST_HEADERS:
            logger.debug("Stripped sensitive header %r across redirect host boundary", key)
            continue
        prepared[key] = val
    prepared["Host"] = host_header
    return prepared


async def safe_fetch_bytes(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    max_bytes: int = 2_000_000,
    timeout_s: float = 12.0,
    allowed_hosts: set[str] | None = None,
    allowed_host_suffixes: tuple[str, ...] | None = None,
    max_redirects: int = 4,
    trust_env: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[bytes, str, str]:
    """Fetch bytes via pinned public IP with manual per-hop redirect validation and size cap.

    Defends against DNS rebinding by connecting directly to the validated ``pinned_ip`` while
    sending the original ``Host`` header and TLS ``sni_hostname`` extension, using a fresh
    client per hop to avoid cross-SNI connection-pool reuse.

    Returns ``(raw_bytes, content_type, final_url)``.
    """
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if max_redirects < 0:
        raise ValueError("max_redirects must be non-negative")

    current_url = url.strip()
    prev_hostname: str | None = None
    timeout = httpx.Timeout(timeout_s)

    for hop in range(max_redirects + 1):
        pinned_ip, hostname, port = await resolve_and_validate_url(
            current_url,
            allowed_hosts=allowed_hosts,
            allowed_host_suffixes=allowed_host_suffixes,
        )
        pinned_url, host_header, extensions = build_pinned_request_target(
            current_url,
            pinned_ip,
            hostname,
            port,
        )
        cross_host = prev_hostname is not None and prev_hostname != hostname
        req_headers = _prepare_hop_headers(
            headers,
            host_header=host_header,
            cross_host_redirect=cross_host,
        )

        client_kwargs: dict[str, Any] = {
            "follow_redirects": False,
            "trust_env": trust_env,
            "timeout": timeout,
        }
        if transport is not None:
            client_kwargs["transport"] = transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            async with client.stream(
                "GET",
                pinned_url,
                headers=req_headers,
                extensions=extensions,
            ) as resp:
                if resp.status_code in _REDIRECT_STATUS_CODES:
                    location = resp.headers.get("location")
                    if not location:
                        logger.warning(
                            "Redirect status %d without Location header for %s",
                            resp.status_code,
                            current_url,
                        )
                        raise AppError(
                            ERR_TV_SSRF_BLOCKED,
                            f"重定向响应 ({resp.status_code}) 缺少目标地址",
                            status_code=400,
                        )
                    if hop >= max_redirects:
                        logger.warning(
                            "SSRF blocked: exceeded max_redirects=%d starting from %s",
                            max_redirects,
                            url,
                        )
                        raise AppError(
                            ERR_TV_SSRF_BLOCKED,
                            f"链接重定向次数超过上限 ({max_redirects})",
                            status_code=400,
                        )
                    next_url = urljoin(current_url, location.strip())
                    logger.debug(
                        "safe_fetch_bytes redirect hop %d: %s -> %s",
                        hop + 1,
                        hostname,
                        next_url,
                    )
                    prev_hostname = hostname
                    current_url = next_url
                    continue

                resp.raise_for_status()

                content_length_raw = resp.headers.get("content-length")
                if content_length_raw is not None:
                    try:
                        declared_len = int(content_length_raw.strip())
                    except ValueError:
                        declared_len = -1
                    if declared_len > max_bytes:
                        logger.warning(
                            "safe_fetch_bytes rejected declared Content-Length=%d > max_bytes=%d (%s)",
                            declared_len,
                            max_bytes,
                            current_url,
                        )
                        raise AppError(
                            ERR_TV_PAYLOAD_TOO_LARGE,
                            f"远端内容体积超出上限 ({max_bytes} 字节)",
                            status_code=413,
                        )

                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if len(buf) + len(chunk) > max_bytes:
                        logger.warning(
                            "safe_fetch_bytes exceeded streamed max_bytes=%d (%s)",
                            max_bytes,
                            current_url,
                        )
                        raise AppError(
                            ERR_TV_PAYLOAD_TOO_LARGE,
                            f"远端响应体超出上限 ({max_bytes} 字节)",
                            status_code=413,
                        )
                    buf.extend(chunk)

                content_type = resp.headers.get("content-type", "")
                return bytes(buf), content_type, current_url

    raise AppError(
        ERR_TV_SSRF_BLOCKED,
        f"链接重定向次数超过上限 ({max_redirects})",
        status_code=400,
    )


async def resolve_safe_redirect_url(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 10.0,
    allowed_hosts: set[str] | None = None,
    allowed_host_suffixes: tuple[str, ...] | None = None,
    max_redirects: int = 4,
    trust_env: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    """Safely follow HTTP redirects (without downloading final body) and validate every hop."""
    current_url = url.strip()
    prev_hostname: str | None = None
    timeout = httpx.Timeout(timeout_s)

    for hop in range(max_redirects + 1):
        pinned_ip, hostname, port = await resolve_and_validate_url(
            current_url,
            allowed_hosts=allowed_hosts,
            allowed_host_suffixes=allowed_host_suffixes,
        )
        pinned_url, host_header, extensions = build_pinned_request_target(
            current_url,
            pinned_ip,
            hostname,
            port,
        )
        cross_host = prev_hostname is not None and prev_hostname != hostname
        req_headers = _prepare_hop_headers(
            headers,
            host_header=host_header,
            cross_host_redirect=cross_host,
        )

        client_kwargs: dict[str, Any] = {
            "follow_redirects": False,
            "trust_env": trust_env,
            "timeout": timeout,
        }
        if transport is not None:
            client_kwargs["transport"] = transport

        async with httpx.AsyncClient(**client_kwargs) as client:
            async with client.stream(
                "GET",
                pinned_url,
                headers=req_headers,
                extensions=extensions,
            ) as resp:
                if resp.status_code in _REDIRECT_STATUS_CODES:
                    location = resp.headers.get("location")
                    if not location:
                        return current_url
                    if hop >= max_redirects:
                        logger.warning(
                            "SSRF blocked: shortlink redirect exceeded max_redirects=%d (%s)",
                            max_redirects,
                            url,
                        )
                        raise AppError(
                            ERR_TV_SSRF_BLOCKED,
                            f"短链重定向次数超过上限 ({max_redirects})",
                            status_code=400,
                        )
                    next_url = urljoin(current_url, location.strip())
                    prev_hostname = hostname
                    current_url = next_url
                    continue
                return current_url

    raise AppError(
        ERR_TV_SSRF_BLOCKED,
        f"短链重定向次数超过上限 ({max_redirects})",
        status_code=400,
    )


def detect_raster_image_mime(raw: bytes) -> str | None:
    """Detect raster image MIME via magic bytes only (PNG/JPEG/WEBP/GIF); reject SVG/HTML."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 6:
        logger.debug("Rejected image bytes: empty or too short (%d bytes)", len(raw) if raw else 0)
        return None
    head = bytes(raw[:16])
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    logger.warning(
        "Rejected non-raster image payload (magic=%r)",
        head[:12],
    )
    return None


def detect_vision_refusal_or_blind_guess(text: str) -> bool:
    """Return True if VLM output is empty, refuses vision input, or blindly guesses from title."""
    if not isinstance(text, str) or not text.strip():
        logger.info("Vision output flagged as empty")
        return True
    cleaned = text.strip()
    for pattern in _VISION_REFUSAL_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            logger.info(
                "Vision output flagged as refusal/blind-guess (matched=%r)",
                match.group(0),
            )
            return True
    return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * ((4 - len(encoded) % 4) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


class MediaTokenSigner:
    """HMAC-SHA256 short-lived single-resource capability tokens for TV covers and streams."""

    def __init__(self, secret_key: bytes, *, ttl_seconds: int = 1800) -> None:
        if not isinstance(secret_key, (bytes, bytearray)) or not secret_key:
            raise ValueError("secret_key must be non-empty bytes")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._secret_key = bytes(secret_key)
        self._ttl_seconds = int(ttl_seconds)

    def issue(
        self,
        *,
        kind: Literal["cover", "stream"],
        resource_id: str,
        ttl_seconds: int | None = None,
    ) -> str:
        if kind not in ("cover", "stream"):
            raise ValueError(f"Unsupported media token kind: {kind!r}")
        if not isinstance(resource_id, str) or not resource_id.strip():
            raise ValueError("resource_id must be a non-empty string")
        ttl = self._ttl_seconds if ttl_seconds is None else int(ttl_seconds)
        exp = int(time.time()) + ttl
        payload = json.dumps(
            {"k": kind, "r": resource_id, "e": exp},
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        payload_b64 = _b64url_encode(payload)
        sig = hmac.new(self._secret_key, payload_b64.encode("ascii"), hashlib.sha256).digest()
        sig_b64 = _b64url_encode(sig)
        return f"{payload_b64}.{sig_b64}"

    def verify(
        self,
        token: str,
        *,
        expected_kind: Literal["cover", "stream"],
    ) -> str:
        if not isinstance(token, str) or "." not in token:
            logger.warning("Media token rejected: malformed format")
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌无效", status_code=403)
        parts = token.split(".")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            logger.warning("Media token rejected: invalid segment count")
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌格式错误", status_code=403)

        payload_b64, sig_b64 = parts
        try:
            payload_b64_bytes = payload_b64.encode("ascii")
        except UnicodeEncodeError as exc:
            logger.warning("Media token rejected: non-ASCII payload")
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌编码错误", status_code=403) from exc

        expected_sig = hmac.new(self._secret_key, payload_b64_bytes, hashlib.sha256).digest()
        expected_sig_b64 = _b64url_encode(expected_sig)
        if not hmac.compare_digest(expected_sig_b64, sig_b64):
            logger.warning("Media token rejected: signature mismatch")
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌签名校验失败", status_code=403)

        try:
            raw_payload = _b64url_decode(payload_b64)
            data = json.loads(raw_payload.decode("utf-8"))
        except Exception as exc:
            logger.warning("Media token rejected: corrupt payload (%s)", exc)
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌内容损坏", status_code=403) from exc

        if not isinstance(data, dict):
            logger.warning("Media token rejected: non-object payload")
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌无效", status_code=403)

        token_kind = data.get("k")
        resource_id = data.get("r")
        exp = data.get("e")

        if token_kind != expected_kind:
            logger.warning(
                "Media token rejected: kind mismatch (expected=%r got=%r)",
                expected_kind,
                token_kind,
            )
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌类型不匹配", status_code=403)

        if not isinstance(resource_id, str) or not resource_id.strip():
            logger.warning("Media token rejected: empty resource_id")
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌缺少资源标识", status_code=403)

        if not isinstance(exp, (int, float)) or isinstance(exp, bool):
            logger.warning("Media token rejected: invalid expiry field")
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌过期字段非法", status_code=403)

        if time.time() >= float(exp):
            logger.warning("Media token rejected: expired (kind=%s)", expected_kind)
            raise AppError(ERR_TV_MEDIA_TOKEN_INVALID, "媒体访问令牌已过期", status_code=403)

        return resource_id


@dataclass
class _RiskGroupState:
    consecutive_failures: int = 0
    blocked_until: float = 0.0
    last_status_code: int | None = None


class EndpointRiskGate:
    """Per-endpoint-group progressive backoff circuit breaker (30 -> 60 -> 120 -> 300s)."""

    DEFAULT_BACKOFF_SCHEDULE: tuple[float, ...] = (30.0, 60.0, 120.0, 300.0)

    def __init__(
        self,
        *,
        backoff_schedule: tuple[float, ...] = DEFAULT_BACKOFF_SCHEDULE,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not backoff_schedule or any(step <= 0 for step in backoff_schedule):
            raise ValueError("backoff_schedule must contain positive durations")
        self._schedule = tuple(float(s) for s in backoff_schedule)
        self._clock = clock or time.monotonic
        self._states: dict[str, _RiskGroupState] = {}

    def check_available(self, group: str) -> tuple[bool, float]:
        """Return ``(True, 0.0)`` when available, else ``(False, remaining_seconds)``."""
        state = self._states.get(group)
        if state is None:
            return True, 0.0
        now = self._clock()
        remaining = state.blocked_until - now
        if remaining > 0.0:
            return False, remaining
        return True, 0.0

    def record_failure(self, group: str, status_code: int | None = None) -> float:
        """Record an upstream risk/error failure and return the applied cooldown in seconds."""
        state = self._states.setdefault(group, _RiskGroupState())
        state.consecutive_failures += 1
        state.last_status_code = status_code
        idx = min(state.consecutive_failures - 1, len(self._schedule) - 1)
        cooldown = self._schedule[idx]
        state.blocked_until = self._clock() + cooldown
        logger.warning(
            "EndpointRiskGate opened cooldown: group=%s status_code=%s failures=%d cooldown=%.1fs",
            group,
            status_code,
            state.consecutive_failures,
            cooldown,
        )
        return cooldown

    def record_success(self, group: str) -> None:
        """Reset failure streak and clear any active cooldown for ``group``."""
        prev = self._states.pop(group, None)
        if prev is not None and prev.consecutive_failures > 0:
            logger.info(
                "EndpointRiskGate recovered: group=%s after %d failures",
                group,
                prev.consecutive_failures,
            )


__all__ = [
    "BILIBILI_MEDIA_HOST_SUFFIXES",
    "DOUYIN_MEDIA_HOST_SUFFIXES",
    "SAFE_COVER_HOST_SUFFIXES",
    "EndpointRiskGate",
    "MediaTokenSigner",
    "build_pinned_request_target",
    "detect_raster_image_mime",
    "detect_vision_refusal_or_blind_guess",
    "host_matches_allowlist",
    "is_public_ip",
    "resolve_and_validate_url",
    "resolve_safe_redirect_url",
    "safe_fetch_bytes",
]
