"""TTS configuration, on-demand audio synthesis, audio serving, and cache management API."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, ConfigDict

from app.auth.deps import get_container, require_auth
from app.tts.cache import TTSCacheService

router = APIRouter(
    prefix="/api",
    dependencies=[Depends(require_auth)],
    tags=["tts"],
)


class TTSConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    tts_enabled: bool | None = None
    provider: str | None = None
    base_url: str | None = None
    proxy_url: str | None = None
    api_key: str | None = None
    clear_api_key: bool = False
    model_id: str | None = None
    format: str | None = None
    speed: float | None = None
    volume: float | None = None
    auto_voice_in_phone: bool | None = None
    auto_voice_autonomous: bool | None = None
    llm_voice_enabled: bool | None = None
    llm_voice_cooldown_turns: int | None = None
    llm_voice_max_seconds: int | None = None
    llm_voice_max_chars: int | None = None
    allow_default_voice_fallback: bool | None = None
    cache_max_mb: float | None = None
    audio_cache_max_bytes: int | None = None
    text_filter: dict[str, Any] | None = None


class TTSPreviewTextRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str = ""
    model_id: str | None = None
    text_filter: dict[str, Any] | None = None


class TTSSynthesizeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message_id: int | None = None
    character_id: str | None = None
    text: str | None = None
    voice_id: str | None = None
    model_id: str | None = None
    format: str | None = None
    speed: float | None = None
    volume: float | None = None
    target_duration_sec: float | None = None


def _get_tts_service(request: Request) -> TTSCacheService:
    container = get_container(request)
    svc = getattr(container, "tts_service", None)
    if isinstance(svc, TTSCacheService):
        return svc

    cached = getattr(request.app.state, "tts_service", None)
    if isinstance(cached, TTSCacheService) and cached.db is container.db:
        return cached

    svc = TTSCacheService(
        db=container.db,
        settings=container.settings,
        secrets=container.secrets,
    )
    request.app.state.tts_service = svc
    return svc


def _etag_matches(if_none_match: str, etag: str) -> bool:
    raw_value = if_none_match.strip()
    if raw_value == "*":
        return True
    target = etag.removeprefix("W/").strip()
    for part in raw_value.split(","):
        candidate = part.strip().removeprefix("W/").strip()
        if candidate == target:
            return True
    return False


# ---------------------------------------------------------------------------
# TTS configuration endpoints (supply & auto-voice policy decoupled)
# ---------------------------------------------------------------------------


@router.get("/tts/config")
async def get_tts_config(request: Request) -> dict[str, Any]:
    return await _get_tts_service(request).get_public_config()


@router.put("/tts/config")
async def update_tts_config(
    body: TTSConfigUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    updates = body.model_dump(exclude_unset=True)
    return await _get_tts_service(request).update_config(updates)


@router.post("/tts/preview-text")
async def preview_tts_text(
    body: TTSPreviewTextRequest,
    request: Request,
) -> dict[str, Any]:
    return await _get_tts_service(request).preview_text(
        text=body.text,
        model_id=body.model_id,
        text_filter=body.text_filter,
    )


# ---------------------------------------------------------------------------
# On-demand TTS synthesis
# ---------------------------------------------------------------------------


@router.post("/tts/synthesize")
async def synthesize_tts(
    body: TTSSynthesizeRequest,
    request: Request,
) -> dict[str, Any]:
    return await _get_tts_service(request).synthesize(
        message_id=body.message_id,
        character_id=body.character_id,
        text=body.text,
        voice_id=body.voice_id,
        model_id=body.model_id,
        fmt=body.format,
        speed=body.speed,
        volume=body.volume,
        target_duration_sec=body.target_duration_sec,
    )


# ---------------------------------------------------------------------------
# Audio cache management & static serving (static route registered BEFORE /{asset_id})
# ---------------------------------------------------------------------------


@router.delete("/audio/cache")
async def clear_audio_cache(request: Request) -> dict[str, Any]:
    return await _get_tts_service(request).clear_all_cache()


@router.get("/audio/{asset_id}")
async def get_audio_asset(
    asset_id: str,
    request: Request,
) -> Response:
    raw, media_type, etag = await _get_tts_service(request).load_audio_asset(asset_id)
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
    }
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and _etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)

    return Response(content=raw, media_type=media_type, headers=headers)
