"""Fish Audio TTS provider with anti-duplicate-billing retry semantics."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import math
import re
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.config import AppError
from app.tts.base import (
    DEFAULT_TTS_BASE_URL,
    TTSProvider,
    TTSRequest,
    TTSResult,
    adapt_tags,
    normalize_audio_format,
)

logger = logging.getLogger(__name__)

# Anti-duplicate-billing retry policy (M4-02):
# - Only retry before receiving the first audio byte on 429 / 500 / 503 or connection errors.
# - NEVER retry 502 Bad Gateway or 504 Gateway Timeout (upstream may have already billed).
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 503})
NON_RETRYABLE_GATEWAY_CODES: frozenset[int] = frozenset({502, 504})
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_BASE_SECONDS = 0.5
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_CONNECT_TIMEOUT_SECONDS = 10.0
_MAX_RETRY_AFTER_SECONDS = 10.0

ALLOWED_PROXY_SCHEMES: frozenset[str] = frozenset({"http", "https", "socks5", "socks5h"})
_CREDENTIAL_URL_RE = re.compile(r"://[^/\s@]+@")

_PRE_BYTE_CONNECT_ERRORS: tuple[type[BaseException], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.PoolTimeout,
    httpx.ProxyError,
)

_LOCAL_TO_WIRE_FORMAT: dict[str, str] = {
    "ogg": "opus",
    "mp3": "mp3",
    "wav": "wav",
}


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value.strip())
    except ValueError:
        return None
    if parsed < 0:
        return None
    return min(parsed, _MAX_RETRY_AFTER_SECONDS)


def _safe_error_snippet(raw: bytes, limit: int = 240) -> str:
    if not raw:
        return ""
    text = raw[: limit * 2].decode("utf-8", errors="replace").strip()
    if len(text) > limit:
        return f"{text[:limit]}..."
    return text


def _is_loopback_host(hostname: str | None) -> bool:
    """Return True for loopback hostnames/IPs (localhost, 127.0.0.0/8, ::1)."""
    if not hostname:
        return False
    cleaned = hostname.strip().lower().rstrip(".")
    if cleaned == "localhost" or cleaned.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def redact_proxy_url(url: str | None) -> str:
    """Mask embedded credentials (``user:pass@``) in a proxy URL before logging."""
    cleaned = (url or "").strip()
    if not cleaned:
        return ""
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return _CREDENTIAL_URL_RE.sub("://***@", cleaned)
    if "@" not in parsed.netloc:
        return cleaned
    userinfo, hostport = parsed.netloc.rsplit("@", 1)
    masked_userinfo = "***:***" if ":" in userinfo else "***"
    return urlunsplit(
        (parsed.scheme, f"{masked_userinfo}@{hostport}", parsed.path, parsed.query, parsed.fragment)
    )


def normalize_proxy_url(raw: str | None) -> str:
    """Validate and normalize a Fish Audio proxy URL.

    - Empty / whitespace returns ``""`` (direct connection).
    - Only ``http``, ``https``, ``socks5``, ``socks5h`` with a non-empty hostname and
      valid optional port are accepted; otherwise raises ``ValueError`` with a Chinese message.
    - ``socks5://`` is normalized to ``socks5h://`` (with ``logger.info``) so DNS resolution
      runs on the remote proxy side and avoids local DNS pollution.
    """
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise ValueError("代理地址必须为字符串")
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("代理地址不能包含空白字符")

    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise ValueError("代理地址格式无效，请检查协议、主机与端口") from exc

    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_PROXY_SCHEMES:
        shown_scheme = parsed.scheme or "缺失"
        raise ValueError(
            f"不支持的代理协议（{shown_scheme}），仅支持 http://、https://、socks5://、socks5h://"
        )

    if not parsed.netloc or not parsed.hostname:
        raise ValueError("代理地址缺少有效主机名，示例：socks5h://127.0.0.1:1080")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("代理地址端口无效，必须为 1~65535 的整数") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("代理地址端口无效，必须为 1~65535 的整数")

    if scheme == "socks5":
        upgraded = urlunsplit(("socks5h", parsed.netloc, parsed.path, parsed.query, parsed.fragment))
        logger.info(
            "Normalized Fish Audio proxy scheme socks5:// -> socks5h:// (%s) to avoid local DNS pollution",
            redact_proxy_url(upgraded),
        )
        return upgraded

    return urlunsplit((scheme, parsed.netloc, parsed.path, parsed.query, parsed.fragment))


class FishAudioTTSProvider(TTSProvider):
    """Fish Audio ``POST /v1/tts`` adapter with strict anti-duplicate-billing retry rules."""

    provider_name = "fish_audio"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_TTS_BASE_URL,
        proxy_url: str = "",
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        http_client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        cleaned_key = (api_key or "").strip()
        if not cleaned_key:
            raise AppError(
                "ERR_TTS_NOT_CONFIGURED",
                "未配置 Fish Audio API Key，请先在设置页保存密钥",
                status_code=400,
            )
        cleaned_url = (base_url or DEFAULT_TTS_BASE_URL).strip().rstrip("/")
        if not (cleaned_url.startswith("http://") or cleaned_url.startswith("https://")):
            raise AppError(
                "ERR_TTS_INVALID_CONFIG",
                "TTS Base URL 必须以 http:// 或 https:// 开头",
                status_code=400,
            )
        try:
            cleaned_proxy = normalize_proxy_url(proxy_url)
        except ValueError as exc:
            raise AppError(
                "ERR_TTS_INVALID_CONFIG",
                str(exc),
                status_code=400,
            ) from exc

        self._api_key = cleaned_key
        self.base_url = cleaned_url
        self.proxy_url = cleaned_proxy
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.connect_timeout_seconds = max(0.5, float(connect_timeout_seconds))
        self.max_retries = max(0, min(int(max_retries), 2))
        self.backoff_base_seconds = max(0.0, float(backoff_base_seconds))
        self._external_client = http_client
        self._transport = transport
        self._sleep_fn = sleep_fn

    def _resolve_effective_proxy(self) -> tuple[str, str]:
        if not self.proxy_url:
            return "", "direct"
        target_host = urlsplit(self.base_url).hostname
        if _is_loopback_host(target_host):
            logger.info(
                "Bypassing Fish Audio proxy (%s) for loopback base_url=%s",
                redact_proxy_url(self.proxy_url),
                self.base_url,
            )
            return "", "direct(loopback-bypass)"
        return self.proxy_url, redact_proxy_url(self.proxy_url)

    def _compute_backoff(self, attempt: int, retry_after_header: str | None = None) -> float:
        base_delay = self.backoff_base_seconds * (2 ** (attempt - 1))
        if self.backoff_base_seconds == 0.0:
            return 0.0
        retry_after = _parse_retry_after(retry_after_header)
        if retry_after is not None:
            return max(base_delay, retry_after)
        return base_delay

    def _build_request(self, req: TTSRequest) -> tuple[str, dict[str, str], dict[str, Any], str, str]:
        if not req.text or not req.text.strip():
            raise AppError("ERR_TTS_EMPTY_TEXT", "合成文本不能为空", status_code=400)

        fmt = normalize_audio_format(req.format)
        model_id = (req.model_id or "s2.1-pro").strip()
        if not model_id:
            raise AppError("ERR_TTS_INVALID_CONFIG", "TTS 模型 ID 不能为空", status_code=400)

        try:
            speed = float(req.speed)
        except (TypeError, ValueError) as exc:
            raise AppError("ERR_TTS_INVALID_CONFIG", f"无效的语速参数：{req.speed}", status_code=400) from exc
        if isinstance(req.speed, bool) or not math.isfinite(speed) or not (0.5 <= speed <= 2.0):
            raise AppError("ERR_TTS_INVALID_CONFIG", "语速必须在 0.5 到 2.0 之间", status_code=400)

        try:
            volume = float(req.volume)
        except (TypeError, ValueError) as exc:
            raise AppError("ERR_TTS_INVALID_CONFIG", f"无效的音量参数：{req.volume}", status_code=400) from exc
        if isinstance(req.volume, bool) or not math.isfinite(volume) or not (-20.0 <= volume <= 20.0):
            raise AppError("ERR_TTS_INVALID_CONFIG", "音量增益必须在 -20.0 到 20.0 dB 之间", status_code=400)

        # Idempotent tag adaptation: safe both when callers pass already-preprocessed text
        # from TTSCacheService.synthesize() and when FishAudioTTSProvider is invoked directly.
        adapted_text = adapt_tags(req.text, model_id)
        url = f"{self.base_url}/v1/tts"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "model": model_id,
        }
        payload: dict[str, Any] = {
            "text": adapted_text,
            "format": _LOCAL_TO_WIRE_FORMAT[fmt],
            "prosody": {
                "speed": speed,
                "volume": volume,
            },
        }
        voice_id = req.voice_id.strip() if isinstance(req.voice_id, str) and req.voice_id.strip() else None
        if voice_id is not None:
            payload["reference_id"] = voice_id

        return url, headers, payload, fmt, adapted_text

    async def synthesize(self, req: TTSRequest) -> TTSResult:
        url, headers, payload, fmt, adapted_text = self._build_request(req)
        voice_id = payload.get("reference_id")
        model_id = headers["model"]

        effective_proxy, proxy_desc = self._resolve_effective_proxy()
        timeout = httpx.Timeout(
            self.timeout_seconds,
            connect=self.connect_timeout_seconds,
            pool=min(5.0, self.timeout_seconds),
        )

        external_client = self._external_client
        use_external = external_client is not None and not getattr(
            external_client, "is_closed", False
        )
        owns_client = not use_external
        if use_external and external_client is not None:
            client = external_client
        else:
            if external_client is not None:
                logger.warning(
                    "FishAudioTTSProvider external http_client is closed; falling back to temporary client"
                )
            client_kwargs: dict[str, Any] = {
                "timeout": timeout,
                "trust_env": False,
            }
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            elif effective_proxy:
                client_kwargs["proxy"] = effective_proxy
            client = httpx.AsyncClient(**client_kwargs)

        max_attempts = 1 + self.max_retries
        try:
            for attempt in range(1, max_attempts + 1):
                received_first_byte = False
                try:
                    async with client.stream(
                        "POST",
                        url,
                        headers=headers,
                        json=payload,
                        timeout=timeout,
                    ) as response:
                        status_code = response.status_code

                        if status_code == 200:
                            chunks: list[bytes] = []
                            async for chunk in response.aiter_bytes():
                                if chunk:
                                    received_first_byte = True
                                    chunks.append(chunk)
                            audio_bytes = b"".join(chunks)
                            if not audio_bytes:
                                logger.warning(
                                    "Fish Audio returned empty audio body (model=%s, attempt=%d, proxy=%s)",
                                    model_id,
                                    attempt,
                                    proxy_desc,
                                )
                                raise AppError(
                                    "ERR_TTS_EMPTY_AUDIO",
                                    "Fish Audio 返回了空音频数据",
                                    status_code=502,
                                    detail={"attempts": attempt, "model_id": model_id},
                                )
                            return TTSResult(
                                audio_bytes=audio_bytes,
                                format=fmt,
                                provider=self.provider_name,
                                model_id=model_id,
                                voice_id=voice_id,
                                duration_ms=None,
                                adapted_text=adapted_text,
                                attempts=attempt,
                            )

                        raw_err = await response.aread()
                        snippet = _safe_error_snippet(raw_err)

                        # Retry ONLY before first byte on explicit RETRYABLE_STATUS_CODES (429 / 500 / 503).
                        # 502 and 504 are intentionally excluded from RETRYABLE_STATUS_CODES to prevent
                        # duplicate billing (M4-02).
                        if status_code in RETRYABLE_STATUS_CODES:
                            if not received_first_byte and attempt < max_attempts:
                                delay = self._compute_backoff(attempt, response.headers.get("retry-after"))
                                logger.warning(
                                    "Fish Audio pre-first-byte retryable status %d (attempt %d/%d, backoff=%.3fs, proxy=%s)",
                                    status_code,
                                    attempt,
                                    max_attempts,
                                    delay,
                                    proxy_desc,
                                )
                                await self._sleep_fn(delay)
                                continue

                            logger.error(
                                "Fish Audio failed after %d attempts (last status=%d, proxy=%s)",
                                attempt,
                                status_code,
                                proxy_desc,
                            )
                            raise AppError(
                                "ERR_TTS_UPSTREAM_ERROR",
                                f"Fish Audio 合成失败（HTTP {status_code}，共尝试 {attempt} 次）",
                                status_code=502,
                                detail={
                                    "upstream_status": status_code,
                                    "attempts": attempt,
                                    "upstream_snippet": snippet,
                                },
                            )

                        # Hard rule (M4-02): NEVER retry 502 or 504 to prevent duplicate billing.
                        if status_code in NON_RETRYABLE_GATEWAY_CODES:
                            logger.warning(
                                "Fish Audio gateway status %d on attempt %d (proxy=%s) — aborting without retry to prevent duplicate billing",
                                status_code,
                                attempt,
                                proxy_desc,
                            )
                            raise AppError(
                                "ERR_TTS_UPSTREAM_GATEWAY",
                                f"Fish Audio 网关错误 ({status_code})，为防止重复计费已停止自动重试",
                                status_code=502,
                                detail={
                                    "upstream_status": status_code,
                                    "attempts": attempt,
                                    "retried": False,
                                    "upstream_snippet": snippet,
                                },
                            )

                        # All other 4xx/5xx statuses are non-retryable.
                        logger.warning(
                            "Fish Audio non-retryable HTTP %d on attempt %d (proxy=%s)",
                            status_code,
                            attempt,
                            proxy_desc,
                        )
                        raise AppError(
                            "ERR_TTS_UPSTREAM_ERROR",
                            f"Fish Audio 请求被拒绝（HTTP {status_code}）",
                            status_code=502 if status_code >= 500 else 400,
                            detail={
                                "upstream_status": status_code,
                                "attempts": attempt,
                                "upstream_snippet": snippet,
                            },
                        )

                except AppError:
                    raise
                except _PRE_BYTE_CONNECT_ERRORS as exc:
                    if not received_first_byte and attempt < max_attempts:
                        delay = self._compute_backoff(attempt)
                        logger.warning(
                            "Fish Audio connection error before first byte (%s, attempt %d/%d, backoff=%.3fs, proxy=%s)",
                            type(exc).__name__,
                            attempt,
                            max_attempts,
                            delay,
                            proxy_desc,
                        )
                        await self._sleep_fn(delay)
                        continue
                    logger.error(
                        "Fish Audio connection failed after %d attempts (%s, proxy=%s)",
                        attempt,
                        type(exc).__name__,
                        proxy_desc,
                    )
                    raise AppError(
                        "ERR_TTS_NETWORK_ERROR",
                        f"Fish Audio 连接失败（{type(exc).__name__}，共尝试 {attempt} 次）",
                        status_code=502,
                        detail={
                            "error_type": type(exc).__name__,
                            "attempts": attempt,
                            "received_first_byte": received_first_byte,
                        },
                    ) from exc
                except httpx.HTTPError as exc:
                    # Stream interrupted after first byte or ambiguous timeout (e.g. ReadTimeout):
                    # do NOT retry to prevent duplicate billing.
                    logger.error(
                        "Fish Audio non-retryable HTTP/stream error (%s, received_first_byte=%s, attempt=%d, proxy=%s)",
                        type(exc).__name__,
                        received_first_byte,
                        attempt,
                        proxy_desc,
                    )
                    raise AppError(
                        "ERR_TTS_NETWORK_ERROR",
                        f"Fish Audio 传输中断（{type(exc).__name__}），为防止重复计费未重试",
                        status_code=502,
                        detail={
                            "error_type": type(exc).__name__,
                            "attempts": attempt,
                            "received_first_byte": received_first_byte,
                            "retried": False,
                        },
                    ) from exc

            raise AppError("ERR_TTS_UPSTREAM_ERROR", "Fish Audio 合成失败", status_code=502)
        finally:
            if owns_client:
                await client.aclose()
