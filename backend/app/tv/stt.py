"""Independent Speech-to-Text (STT) adapter for optional TV audio clips (Phase 1 & Phase 2).

Supports:
- OpenAI-compatible ``POST {base_url}/audio/transcriptions`` (``openai_chat`` / ``openai_responses``)
- Gemini Native multimodal audio transcription via ``llm_client.complete(..., route_override=...)``

Design invariants:
- Strict 2 MB per-clip cap and audio MIME allowlist (strips codec parameters like ``;codecs=opus``).
- Never silently drops audio when disabled, unconfigured, or unsupported: always returns an explicit
  ``TvSttResult(status="unavailable", reason=...)`` with a clear Chinese explanation.
- Reuses ``resolve_provider_key(..., strict=True)`` and never logs plaintext API keys or raw audio.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
from typing import Any, Awaitable, TypeVar

import httpx

from app.config import AppError
from app.db.crypto import SecretManager
from app.db.database import Database
from app.llm.client import (
    ResolvedRoute,
    _gemini_models_base,
    normalize_gemini_base_url,
    resolve_provider_key,
)
from app.tv.models import TvConfig, TvSttResult

logger = logging.getLogger(__name__)

STT_MAX_AUDIO_BYTES = 2 * 1024 * 1024
STT_DEFAULT_TIMEOUT_S = 30.0
STT_CONNECT_TIMEOUT_S = 10.0

ALLOWED_AUDIO_MIME_TYPES: frozenset[str] = frozenset(
    {
        "audio/webm",
        "audio/mp4",
        "audio/m4a",
        "audio/x-m4a",
        "audio/mpeg",
        "audio/mp3",
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/ogg",
        "audio/flac",
        "audio/aac",
    }
)

_MIME_TO_EXT: dict[str, str] = {
    "audio/webm": "webm",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/x-m4a": "m4a",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
    "audio/aac": "aac",
}

_NO_SPEECH_MARKERS: frozenset[str] = frozenset(
    {
        "[no_speech]",
        "no_speech",
        "[silent]",
        "[silence]",
        "[无语音]",
        "无语音",
        "没有人声",
        "无人声",
    }
)

_GEMINI_STT_SYSTEM_PROMPT = (
    "你是一个忠实的语音转文字转录器。只输出音频中清晰可辨的人声对话或旁白原文，"
    "不要添加时间戳、说话人标签、解释或猜测；如果只有背景音乐、噪声或静音，请只回复 [NO_SPEECH]。"
)
_GEMINI_STT_USER_TEXT = "请将这段视频音频分片中的人声忠实转写为纯文本；无清晰人声时仅输出 [NO_SPEECH]。"

_T = TypeVar("_T")


def normalize_audio_mime(mime_type: str | None) -> str:
    """Normalize an audio MIME type by stripping parameters (e.g. ``audio/webm;codecs=opus``)."""
    raw = str(mime_type or "").strip().lower()
    if not raw:
        return ""
    base = raw.split(";", 1)[0].strip()
    return base


def _parse_extra_headers(raw: Any) -> dict[str, str]:
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items()}
        except (TypeError, ValueError):
            pass
    return {}


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


async def _await_with_cancel(
    coro: Awaitable[_T],
    cancel_event: asyncio.Event | None,
) -> _T:
    """Await ``coro`` while aborting immediately if ``cancel_event`` fires."""
    if cancel_event is None:
        return await coro
    if cancel_event.is_set():
        # Ensure unawaited coroutine is properly closed to prevent RuntimeWarning.
        close_fn = getattr(coro, "close", None)
        if callable(close_fn):
            close_fn()
        raise asyncio.CancelledError("STT transcription cancelled before dispatch")

    work_task = asyncio.ensure_future(coro)
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, pending = await asyncio.wait(
            {work_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if cancel_task in done and work_task not in done:
            work_task.cancel()
            try:
                await work_task
            except asyncio.CancelledError:
                pass
            raise asyncio.CancelledError("STT transcription cancelled")
        return await work_task
    finally:
        if not cancel_task.done():
            cancel_task.cancel()
            try:
                await cancel_task
            except asyncio.CancelledError:
                pass


def _clean_transcript(raw_text: str) -> str:
    cleaned = " ".join(str(raw_text or "").strip().split())
    if not cleaned:
        return ""
    if cleaned.lower() in _NO_SPEECH_MARKERS or cleaned in _NO_SPEECH_MARKERS:
        return ""
    return cleaned


class SttAdapter:
    """Adapter converting short live audio clips into plain text via configured provider protocols."""

    def __init__(
        self,
        *,
        db: Database,
        secrets: SecretManager | None,
        llm_client: Any = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_s: float = STT_DEFAULT_TIMEOUT_S,
    ) -> None:
        self.db = db
        self.secrets = secrets
        self.llm_client = llm_client
        self._http_client = http_client
        self._timeout_s = max(5.0, float(timeout_s))

    async def transcribe(
        self,
        *,
        audio_bytes: bytes,
        mime_type: str,
        config: TvConfig,
        cancel_event: asyncio.Event | None = None,
    ) -> TvSttResult:
        """Transcribe a single audio clip (<= 2 MB) using the configured TV STT provider."""
        if not config.stt_enabled or not config.stt_provider_id or not config.stt_model_id:
            return TvSttResult(
                status="unavailable",
                reason="未开启或未配置语音转文字模型",
            )

        if not audio_bytes:
            return TvSttResult(
                status="empty",
                reason="音频分片为空",
                provider_id=config.stt_provider_id,
                model_id=config.stt_model_id,
            )

        if len(audio_bytes) > STT_MAX_AUDIO_BYTES:
            return TvSttResult(
                status="error",
                reason="单段音频超过 2MB 上限",
                provider_id=config.stt_provider_id,
                model_id=config.stt_model_id,
            )

        clean_mime = normalize_audio_mime(mime_type)
        if clean_mime not in ALLOWED_AUDIO_MIME_TYPES:
            return TvSttResult(
                status="error",
                reason=f"不支持的音频格式：{clean_mime or str(mime_type or '')}",
                provider_id=config.stt_provider_id,
                model_id=config.stt_model_id,
            )

        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("STT transcription cancelled")

        prov_row = await self.db.fetchone(
            "SELECT * FROM providers WHERE id = ?",
            (config.stt_provider_id,),
        )
        if prov_row is None or not prov_row["enabled"]:
            logger.warning(
                "TV STT unavailable: provider '%s' missing or disabled",
                config.stt_provider_id,
            )
            return TvSttResult(
                status="unavailable",
                reason="语音转文字供应商不存在或已禁用",
                provider_id=config.stt_provider_id,
                model_id=config.stt_model_id,
            )

        protocol = str(prov_row["protocol"] or "").strip()
        if protocol in ("openai_chat", "openai_responses"):
            return await self._transcribe_openai_multipart(
                prov_row=prov_row,
                audio_bytes=audio_bytes,
                clean_mime=clean_mime,
                config=config,
                cancel_event=cancel_event,
            )
        if protocol == "gemini_native":
            return await self._transcribe_gemini_native(
                prov_row=prov_row,
                audio_bytes=audio_bytes,
                clean_mime=clean_mime,
                config=config,
                cancel_event=cancel_event,
            )

        logger.warning(
            "TV STT unavailable: unsupported protocol '%s' for provider '%s'",
            protocol,
            config.stt_provider_id,
        )
        return TvSttResult(
            status="unavailable",
            reason=f"供应商协议 '{protocol}' 不支持语音转文字",
            provider_id=config.stt_provider_id,
            model_id=config.stt_model_id,
        )

    async def _transcribe_openai_multipart(
        self,
        *,
        prov_row: Any,
        audio_bytes: bytes,
        clean_mime: str,
        config: TvConfig,
        cancel_event: asyncio.Event | None,
    ) -> TvSttResult:
        provider_id = str(config.stt_provider_id or "")
        model_id = str(config.stt_model_id or "")

        try:
            resolved_key = await resolve_provider_key(
                self.db,
                self.secrets,
                prov_row,
                purpose="tv_stt",
                model_id=model_id,
                requested_key_id=config.stt_provider_key_id,
                strict=True,
            )
        except AppError as exc:
            logger.warning(
                "TV STT key resolution failed (provider=%s, code=%s): %s",
                provider_id,
                exc.code,
                exc.message,
            )
            return TvSttResult(
                status="error",
                reason=exc.message,
                provider_id=provider_id,
                model_id=model_id,
            )

        base_url = str(prov_row["base_url"] or "").strip().rstrip("/")
        if not base_url:
            return TvSttResult(
                status="unavailable",
                reason="语音转文字供应商缺少 Base URL",
                provider_id=provider_id,
                model_id=model_id,
            )
        url = f"{base_url}/audio/transcriptions"

        headers: dict[str, str] = {}
        for hk, hv in _parse_extra_headers(prov_row["extra_headers_json"]).items():
            # Never pass a stale Content-Type header; httpx must set multipart boundary.
            if hk.lower() != "content-type":
                headers[hk] = hv

        api_key = resolved_key.api_key if resolved_key is not None else None
        if api_key and not any(k.lower() == "authorization" for k in headers):
            headers["Authorization"] = f"Bearer {api_key}"

        ext = _MIME_TO_EXT.get(clean_mime, "webm")
        filename = f"tv_clip.{ext}"
        req_timeout = httpx.Timeout(self._timeout_s, connect=STT_CONNECT_TIMEOUT_S)

        owned_client: httpx.AsyncClient | None = None
        client = self._http_client
        if client is None or client.is_closed:
            owned_client = httpx.AsyncClient(timeout=req_timeout)
            client = owned_client

        try:
            resp = await _await_with_cancel(
                client.post(
                    url,
                    headers=headers,
                    data={"model": model_id, "response_format": "json"},
                    files={"file": (filename, audio_bytes, clean_mime)},
                    timeout=req_timeout,
                ),
                cancel_event,
            )
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            logger.warning(
                "TV STT OpenAI request failed (provider=%s, model=%s): %s",
                provider_id,
                model_id,
                type(exc).__name__,
            )
            return TvSttResult(
                status="error",
                reason=f"语音转文字请求网络异常：{type(exc).__name__}",
                provider_id=provider_id,
                model_id=model_id,
            )
        finally:
            if owned_client is not None:
                await owned_client.aclose()

        if resp.status_code in (404, 405, 501):
            logger.warning(
                "TV STT endpoint unsupported by provider=%s (HTTP %d)",
                provider_id,
                resp.status_code,
            )
            return TvSttResult(
                status="unavailable",
                reason=f"所选供应商不支持语音转文字接口（HTTP {resp.status_code}）",
                provider_id=provider_id,
                model_id=model_id,
            )

        if resp.status_code != 200:
            logger.warning(
                "TV STT OpenAI upstream error (provider=%s, model=%s, status=%d)",
                provider_id,
                model_id,
                resp.status_code,
            )
            return TvSttResult(
                status="error",
                reason=f"语音转文字上游返回 HTTP {resp.status_code}",
                provider_id=provider_id,
                model_id=model_id,
            )

        text_raw = ""
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                text_raw = str(payload.get("text") or "")
            elif isinstance(payload, str):
                text_raw = payload
        except ValueError:
            content_type = (resp.headers.get("content-type") or "").lower()
            if "text/plain" in content_type:
                text_raw = resp.text

        cleaned = _clean_transcript(text_raw)
        if not cleaned:
            return TvSttResult(
                status="empty",
                text="",
                reason="未识别到清晰人声",
                provider_id=provider_id,
                model_id=model_id,
            )
        return TvSttResult(
            status="ok",
            text=cleaned,
            provider_id=provider_id,
            model_id=model_id,
        )

    async def _build_explicit_route(
        self,
        *,
        prov_row: Any,
        config: TvConfig,
    ) -> ResolvedRoute:
        provider_id = str(config.stt_provider_id or "")
        model_id = str(config.stt_model_id or "")

        resolve_explicit = getattr(self.llm_client, "resolve_explicit_route", None)
        if callable(resolve_explicit):
            return await resolve_explicit(
                provider_id,
                config.stt_provider_key_id,
                model_id,
                purpose="utility_default",
            )

        resolved_key = await resolve_provider_key(
            self.db,
            self.secrets,
            prov_row,
            purpose="tv_stt",
            model_id=model_id,
            requested_key_id=config.stt_provider_key_id,
            strict=True,
        )
        assert resolved_key is not None
        provider_dict: dict[str, Any] = {
            "id": prov_row["id"],
            "name": prov_row["name"],
            "protocol": prov_row["protocol"],
            "base_url": prov_row["base_url"],
            "api_key": resolved_key.api_key,
            "provider_key_id": resolved_key.provider_key_id,
            "provider_key_name": resolved_key.provider_key_name,
            "is_aether_tunnel": bool(prov_row["is_aether_tunnel"]),
            "extra_headers": _parse_extra_headers(prov_row["extra_headers_json"]),
            "enabled": bool(prov_row["enabled"]),
        }
        return ResolvedRoute(
            provider=provider_dict,
            model_id=model_id,
            params={},
            provider_key_id=resolved_key.provider_key_id,
            provider_key_name=resolved_key.provider_key_name,
        )

    async def _transcribe_gemini_native(
        self,
        *,
        prov_row: Any,
        audio_bytes: bytes,
        clean_mime: str,
        config: TvConfig,
        cancel_event: asyncio.Event | None,
    ) -> TvSttResult:
        provider_id = str(config.stt_provider_id or "")
        model_id = str(config.stt_model_id or "")
        b64_audio = base64.b64encode(audio_bytes).decode("ascii")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _GEMINI_STT_USER_TEXT},
                    {"inline_data": {"mime_type": clean_mime, "data": b64_audio}},
                ],
            }
        ]

        try:
            route = await self._build_explicit_route(prov_row=prov_row, config=config)
        except AppError as exc:
            logger.warning(
                "TV Gemini STT route resolution failed (provider=%s, code=%s): %s",
                provider_id,
                exc.code,
                exc.message,
            )
            return TvSttResult(
                status="error",
                reason=exc.message,
                provider_id=provider_id,
                model_id=model_id,
            )

        complete_fn = getattr(self.llm_client, "complete", None)
        if callable(complete_fn) and _accepts_kwarg(complete_fn, "route_override"):
            try:
                complete_kwargs: dict[str, Any] = {
                    "purpose": "utility_default",
                    "system_prompt": _GEMINI_STT_SYSTEM_PROMPT,
                    "messages": messages,
                    "manifest": {"source": "tv_stt", "mime_type": clean_mime},
                    "params": {
                        "temperature": 0.0,
                        "max_tokens": 256,
                        "timeout_s": self._timeout_s,
                    },
                    "cancel_event": cancel_event,
                    "route_override": route,
                }
                if _accepts_kwarg(complete_fn, "disable_thinking"):
                    complete_kwargs["disable_thinking"] = True
                if _accepts_kwarg(complete_fn, "allow_fallback"):
                    complete_kwargs["allow_fallback"] = False

                llm_res = await complete_fn(**complete_kwargs)
                cleaned = _clean_transcript(str(getattr(llm_res, "content", "") or ""))
                if not cleaned:
                    return TvSttResult(
                        status="empty",
                        text="",
                        reason="未识别到清晰人声",
                        provider_id=provider_id,
                        model_id=model_id,
                    )
                return TvSttResult(
                    status="ok",
                    text=cleaned,
                    provider_id=provider_id,
                    model_id=model_id,
                )
            except asyncio.CancelledError:
                raise
            except AppError as exc:
                logger.warning(
                    "TV Gemini STT via llm_client failed (provider=%s, model=%s, code=%s): %s",
                    provider_id,
                    model_id,
                    exc.code,
                    exc.message,
                )
                return TvSttResult(
                    status="error",
                    reason=f"Gemini 语音转文字失败：{exc.message}",
                    provider_id=provider_id,
                    model_id=model_id,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "TV Gemini STT via llm_client raised %s: %s",
                    type(exc).__name__,
                    exc,
                )
                return TvSttResult(
                    status="error",
                    reason=f"Gemini 语音转文字异常：{type(exc).__name__}",
                    provider_id=provider_id,
                    model_id=model_id,
                )

        # Compatibility path when LLMClient does not yet expose route_override
        return await self._transcribe_gemini_direct_http(
            route=route,
            clean_mime=clean_mime,
            b64_audio=b64_audio,
            cancel_event=cancel_event,
        )

    async def _transcribe_gemini_direct_http(
        self,
        *,
        route: ResolvedRoute,
        clean_mime: str,
        b64_audio: str,
        cancel_event: asyncio.Event | None,
    ) -> TvSttResult:
        provider = route.provider
        provider_id = str(provider.get("id") or "")
        model_id = str(route.model_id or "")
        base_url = normalize_gemini_base_url(str(provider.get("base_url") or ""))
        if not base_url:
            return TvSttResult(
                status="unavailable",
                reason="Gemini 供应商缺少 Base URL",
                provider_id=provider_id,
                model_id=model_id,
            )

        clean_model = model_id[len("models/") :] if model_id.startswith("models/") else model_id
        url = f"{_gemini_models_base(base_url)}/{clean_model}:generateContent"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        for hk, hv in (provider.get("extra_headers") or {}).items():
            headers[str(hk)] = str(hv)
        api_key = provider.get("api_key")
        if api_key and not any(k.lower() == "x-goog-api-key" for k in headers):
            headers["x-goog-api-key"] = str(api_key)

        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": _GEMINI_STT_SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": _GEMINI_STT_USER_TEXT},
                        {"inline_data": {"mime_type": clean_mime, "data": b64_audio}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
        }

        req_timeout = httpx.Timeout(self._timeout_s, connect=STT_CONNECT_TIMEOUT_S)
        owned_client: httpx.AsyncClient | None = None
        client = self._http_client
        if client is None or client.is_closed:
            owned_client = httpx.AsyncClient(timeout=req_timeout)
            client = owned_client

        try:
            resp = await _await_with_cancel(
                client.post(url, headers=headers, json=body, timeout=req_timeout),
                cancel_event,
            )
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            logger.warning(
                "TV Gemini direct STT HTTP failed (provider=%s, model=%s): %s",
                provider_id,
                model_id,
                type(exc).__name__,
            )
            return TvSttResult(
                status="error",
                reason=f"Gemini 语音转文字网络异常：{type(exc).__name__}",
                provider_id=provider_id,
                model_id=model_id,
            )
        finally:
            if owned_client is not None:
                await owned_client.aclose()

        if resp.status_code != 200:
            return TvSttResult(
                status="error",
                reason=f"Gemini 语音转文字上游返回 HTTP {resp.status_code}",
                provider_id=provider_id,
                model_id=model_id,
            )

        try:
            data = resp.json()
        except ValueError:
            return TvSttResult(
                status="error",
                reason="Gemini 语音转文字返回非 JSON 负载",
                provider_id=provider_id,
                model_id=model_id,
            )

        text_parts: list[str] = []
        candidates = data.get("candidates") if isinstance(data, dict) else None
        if isinstance(candidates, list) and candidates:
            content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
            parts = content.get("parts") if isinstance(content, dict) else None
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict) and not part.get("thought") and isinstance(part.get("text"), str):
                        text_parts.append(part["text"])

        cleaned = _clean_transcript("".join(text_parts))
        if not cleaned:
            return TvSttResult(
                status="empty",
                text="",
                reason="未识别到清晰人声",
                provider_id=provider_id,
                model_id=model_id,
            )
        return TvSttResult(
            status="ok",
            text=cleaned,
            provider_id=provider_id,
            model_id=model_id,
        )
