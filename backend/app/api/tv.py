"""Optional TV extension REST API: config, sessions, playback/queue, live frame/audio, react, and signed media proxies."""

from __future__ import annotations

import base64
import re
from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import StreamingResponse

from app.auth.deps import get_container, require_auth
from app.config import AppError
from app.image_gen.service import etag_matches
from app.tv.models import (
    ERR_TV_PAYLOAD_TOO_LARGE,
    TvConfigResponse,
    TvConfigUpdateRequest,
    TvLiveAudioRequest,
    TvLiveFrameRequest,
    TvLoadRequest,
    TvReactRequest,
    TvRoomSessionPublic,
    TvRoomTargetRequest,
    TvSyncRequest,
)
from app.tv.service import TV_MAX_FRAME_URI_BYTES, TvService
from app.tv.stt import STT_MAX_AUDIO_BYTES

router = APIRouter(
    prefix="/api/tv",
    tags=["tv"],
)

_protected = APIRouter(
    dependencies=[Depends(require_auth)],
)


def _get_tv_service(request: Request) -> TvService:
    container = get_container(request)
    svc = getattr(container, "tv_service", None)
    if isinstance(svc, TvService):
        return svc

    cached = getattr(request.app.state, "tv_service", None)
    if isinstance(cached, TvService) and cached.db is container.db:
        return cached

    svc = TvService(
        db=container.db,
        settings=container.settings,
        secrets=container.secrets,
        llm_client=getattr(container, "llm_client", None),
        ws_hub=getattr(container, "ws_hub", None),
        turn_orchestrator=getattr(container, "turn_orchestrator", None),
        http_client=getattr(request.app.state, "shared_http_client", None),
        decision_client=getattr(container, "decision_client", None),
    )
    request.app.state.tv_service = svc
    return svc


def _assert_frame_payload_size(image_data_uri: str | None) -> None:
    if not image_data_uri:
        return
    byte_len = len(image_data_uri.encode("utf-8"))
    if byte_len > TV_MAX_FRAME_URI_BYTES:
        raise AppError(
            ERR_TV_PAYLOAD_TOO_LARGE,
            "上传的画面帧体积超过 380KB 上限，请降低分辨率或画质后重试",
            status_code=413,
            detail={"max_bytes": TV_MAX_FRAME_URI_BYTES, "actual_bytes": byte_len},
        )


def _assert_audio_payload_size(audio_base64: str) -> None:
    cleaned = str(audio_base64 or "").strip()
    if cleaned.startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1]
    cleaned = re.sub(r"\s+", "", cleaned)
    if len(cleaned) > ((STT_MAX_AUDIO_BYTES * 4) // 3) + 64:
        raise AppError(
            ERR_TV_PAYLOAD_TOO_LARGE,
            "上传的音频分片体积超过 2MB 上限",
            status_code=413,
            detail={"max_bytes": STT_MAX_AUDIO_BYTES},
        )
    if cleaned:
        try:
            decoded = base64.b64decode(cleaned, validate=True)
        except Exception as exc:  # noqa: BLE001
            raise AppError("ERR_TV_INVALID_AUDIO", "音频 base64 格式无效", status_code=400) from exc
        if len(decoded) > STT_MAX_AUDIO_BYTES:
            raise AppError(
                ERR_TV_PAYLOAD_TOO_LARGE,
                "上传的音频分片解码后超过 2MB 上限",
                status_code=413,
                detail={"max_bytes": STT_MAX_AUDIO_BYTES, "actual_bytes": len(decoded)},
            )


# ---------------------------------------------------------------------------
# Authenticated Business Endpoints (require_auth enforced via _protected)
# ---------------------------------------------------------------------------


@_protected.get("/config", response_model=TvConfigResponse)
async def get_tv_config(request: Request) -> TvConfigResponse:
    return await _get_tv_service(request).get_config_response()


@_protected.put("/config", response_model=TvConfigResponse)
async def update_tv_config(
    body: TvConfigUpdateRequest,
    request: Request,
) -> TvConfigResponse:
    return await _get_tv_service(request).update_config(body)


@_protected.get("/session", response_model=TvRoomSessionPublic)
async def get_tv_session(
    request: Request,
    room_id: str = Query(..., min_length=1),
    world_id: str | None = Query(default=None),
) -> TvRoomSessionPublic:
    return await _get_tv_service(request).get_session(room_id=room_id, world_id=world_id)


@_protected.post("/open", response_model=TvRoomSessionPublic)
async def open_tv(
    body: TvRoomTargetRequest,
    request: Request,
) -> TvRoomSessionPublic:
    return await _get_tv_service(request).open_tv(room_id=body.room_id, world_id=body.world_id)


@_protected.post("/close", response_model=TvRoomSessionPublic)
async def close_tv(
    body: TvRoomTargetRequest,
    request: Request,
) -> TvRoomSessionPublic:
    return await _get_tv_service(request).close_tv(room_id=body.room_id, world_id=body.world_id)


@_protected.post("/load", response_model=TvRoomSessionPublic)
async def load_tv_media(
    body: TvLoadRequest,
    request: Request,
) -> TvRoomSessionPublic:
    return await _get_tv_service(request).load_media(body, force_enqueue=False)


@_protected.post("/queue", response_model=TvRoomSessionPublic)
async def enqueue_tv_media(
    body: TvLoadRequest,
    request: Request,
) -> TvRoomSessionPublic:
    return await _get_tv_service(request).load_media(body, force_enqueue=True)


# Static /queue/next registered BEFORE parameterized /queue/{item_id}
@_protected.post("/queue/next", response_model=TvRoomSessionPublic)
async def next_tv_queue_item(
    body: TvRoomTargetRequest,
    request: Request,
) -> TvRoomSessionPublic:
    return await _get_tv_service(request).next_queue_item(
        room_id=body.room_id,
        world_id=body.world_id,
    )


@_protected.delete("/queue/{item_id}", response_model=TvRoomSessionPublic)
async def remove_tv_queue_item(
    item_id: str,
    request: Request,
    room_id: str = Query(..., min_length=1),
    world_id: str | None = Query(default=None),
) -> TvRoomSessionPublic:
    return await _get_tv_service(request).remove_queue_item(
        item_id=item_id,
        room_id=room_id,
        world_id=world_id,
    )


@_protected.post("/sync", response_model=TvRoomSessionPublic)
async def sync_tv_state(
    body: TvSyncRequest,
    request: Request,
) -> TvRoomSessionPublic:
    return await _get_tv_service(request).sync_state(body)


@_protected.post("/live/frame", response_model=TvRoomSessionPublic)
async def ingest_tv_live_frame(
    body: TvLiveFrameRequest,
    request: Request,
) -> TvRoomSessionPublic:
    _assert_frame_payload_size(body.image_data_uri)
    return await _get_tv_service(request).ingest_live_frame(body)


@_protected.post("/live/audio")
async def ingest_tv_live_audio(
    body: TvLiveAudioRequest,
    request: Request,
) -> dict[str, Any]:
    _assert_audio_payload_size(body.audio_base64)
    return await _get_tv_service(request).ingest_live_audio(body)


@_protected.post("/react")
async def trigger_tv_react(
    body: TvReactRequest,
    request: Request,
) -> dict[str, Any]:
    _assert_frame_payload_size(body.image_data_uri)
    return await _get_tv_service(request).trigger_react(body, is_auto=False)


router.include_router(_protected)


# ---------------------------------------------------------------------------
# Signed Capability-Token Media Endpoints (Zero Primary Session Token Leakage)
# ---------------------------------------------------------------------------


@router.get("/cover/{media_token}")
async def get_tv_cover(
    media_token: str,
    request: Request,
) -> Response:
    raw, media_type, etag = await _get_tv_service(request).load_cover_by_token(media_token)
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
        "X-Content-Type-Options": "nosniff",
    }
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=raw, media_type=media_type, headers=headers)


@router.get("/stream/{media_token}")
async def get_tv_stream(
    media_token: str,
    request: Request,
) -> StreamingResponse:
    range_header = request.headers.get("range")
    status_code, out_headers, body_iter = await _get_tv_service(request).open_stream_proxy(
        media_token,
        range_header=range_header,
    )
    media_type = out_headers.get("Content-Type", "video/mp4")
    return StreamingResponse(
        body_iter,
        status_code=status_code,
        headers=out_headers,
        media_type=media_type,
    )
