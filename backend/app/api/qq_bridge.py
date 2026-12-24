"""QQ mobile bridge (OneBot v11) REST configuration API and reverse WebSocket endpoints."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict, Field
from starlette.websockets import WebSocketState

from app.auth.deps import get_container, require_auth
from app.config import AppError
from app.qq_bridge.config import load_qq_bridge_config, verify_access_token
from app.qq_bridge.connection import ERR_INVALID_QQ_TARGET
from app.qq_bridge.service import QqBridgeService

logger = logging.getLogger(__name__)

_QQ_ID_RE = re.compile(r"^[1-9][0-9]{4,14}$")

router = APIRouter(
    prefix="/api/qq-bridge",
    tags=["qq-bridge"],
)

_protected = APIRouter(
    dependencies=[Depends(require_auth)],
)


class QqBridgeConfigUpdateRequest(BaseModel):
    """Partial or full update payload for QQ bridge config.

    Uses ``extra="ignore"`` so clients can round-trip GET responses safely without 422.
    Field validation is delegated to ``save_qq_bridge_config`` so invalid inputs consistently
    return HTTP 400 ``ERR_INVALID_QQ_BRIDGE_CONFIG``.
    """

    model_config = ConfigDict(extra="ignore")

    enabled: Any = None
    mode: Any = None
    owner_qq_ids: Any = None
    access_token: Any = None
    clear_access_token: Any = None
    single_bot_qq: Any = None
    single_dm_group_map: Any = None
    single_group_id: Any = None
    single_default_char_id: Any = None
    single_allow_private_switch: Any = None
    multi_bot_accounts: Any = None
    multi_group_id: Any = None
    multi_fallback_bot_qq: Any = None
    receive_images: Any = None
    send_images: Any = None
    send_voice: Any = None
    suppress_ntfy_on_delivered: Any = None
    bypass_same_room_guard: Any = None
    require_at_in_group: Any = None
    prefix_in_group: Any = None
    prefix_in_dm: Any = None


class QqBridgeTestSendRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    target_type: str = Field(..., description="private | group")
    target_id: str = Field(..., min_length=1)
    bot_qq: str | None = None
    message: str | None = Field(default=None, max_length=2000)


def _get_qq_bridge_service(request: Request) -> QqBridgeService:
    container = get_container(request)
    svc = getattr(container, "qq_bridge_service", None)
    if isinstance(svc, QqBridgeService):
        return svc

    cached = getattr(request.app.state, "qq_bridge_service", None)
    if isinstance(cached, QqBridgeService) and cached.db is container.db:
        return cached

    svc = QqBridgeService(
        db=container.db,
        settings=container.settings,
        secrets=container.secrets,
        turn_orchestrator=getattr(container, "turn_orchestrator", None),
        tts_service=getattr(container, "tts_service", None),
        ws_hub=getattr(container, "ws_hub", None),
    )
    container.qq_bridge_service = svc
    request.app.state.qq_bridge_service = svc
    return svc


def _get_qq_bridge_service_for_ws(websocket: WebSocket) -> QqBridgeService | None:
    container = getattr(websocket.app.state, "container", None)
    if container is None:
        return None
    svc = getattr(container, "qq_bridge_service", None)
    if isinstance(svc, QqBridgeService):
        return svc
    cached = getattr(websocket.app.state, "qq_bridge_service", None)
    if isinstance(cached, QqBridgeService) and cached.db is container.db:
        return cached
    return None


def _extract_onebot_ws_token(websocket: WebSocket) -> str | None:
    """Extract OneBot Access Token in priority order: Authorization Bearer/Token -> ?access_token=."""
    auth_header = (websocket.headers.get("authorization") or "").strip()
    if auth_header:
        scheme, sep, token = auth_header.partition(" ")
        if sep and scheme.strip().lower() in ("bearer", "token"):
            return token.strip()
        # Non-empty Authorization header with unsupported scheme does not silently fall back
        return ""

    query_token = websocket.query_params.get("access_token")
    if query_token is not None:
        return query_token.strip()
    return None


async def _verify_live_onebot_auth(
    service: QqBridgeService,
    provided_token: str | None,
) -> tuple[bool, str]:
    """Re-check live DB config (enabled + constant-time token) to prevent TOCTOU bypasses."""
    cfg = await load_qq_bridge_config(
        service.db,
        service.secrets,
        include_decrypted_token=True,
    )
    if not cfg.get("enabled"):
        return False, "bridge_disabled"
    expected_token = cfg.get("_access_token_plaintext")
    if not verify_access_token(expected_token, provided_token):
        return False, "invalid_token"
    return True, "ok"


# ---------------------------------------------------------------------------
# Authenticated Admin REST Endpoints
# ---------------------------------------------------------------------------


@_protected.get("/config")
async def get_qq_bridge_config(request: Request) -> dict[str, Any]:
    return await _get_qq_bridge_service(request).get_config_response()


@_protected.put("/config")
async def update_qq_bridge_config(
    body: QqBridgeConfigUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    updates = body.model_dump(exclude_unset=True)
    return await _get_qq_bridge_service(request).update_config(updates)


@_protected.post("/token/rotate")
async def rotate_qq_bridge_access_token(request: Request) -> dict[str, Any]:
    return await _get_qq_bridge_service(request).rotate_token()


@_protected.get("/status")
async def get_qq_bridge_status(request: Request) -> dict[str, Any]:
    return await _get_qq_bridge_service(request).get_status_response()


@_protected.get("/groups")
async def list_qq_bridge_groups(
    request: Request,
    bot_qq: str | None = Query(default=None),
) -> dict[str, Any]:
    return await _get_qq_bridge_service(request).list_bot_groups(bot_qq=bot_qq)


@_protected.post("/test-send")
async def send_qq_bridge_test_message(
    body: QqBridgeTestSendRequest,
    request: Request,
) -> dict[str, Any]:
    target_type_raw = str(body.target_type or "").strip().lower()
    if target_type_raw not in ("private", "group"):
        raise AppError(
            ERR_INVALID_QQ_TARGET,
            f"target_type 必须为 private 或 group，当前值：{body.target_type!r}",
            status_code=400,
            detail={"target_type": body.target_type},
        )
    target_id = str(body.target_id or "").strip()
    if not _QQ_ID_RE.fullmatch(target_id):
        raise AppError(
            ERR_INVALID_QQ_TARGET,
            f"target_id 必须为 5~15 位不以 0 开头的纯数字 QQ 号或群号，当前值：{body.target_id!r}",
            status_code=400,
            detail={"target_id": body.target_id},
        )
    target_type: Literal["private", "group"] = (
        "private" if target_type_raw == "private" else "group"
    )
    return await _get_qq_bridge_service(request).send_test_message(
        target_type=target_type,
        target_id=target_id,
        bot_qq=body.bot_qq,
        message=body.message,
    )


router.include_router(_protected)


# ---------------------------------------------------------------------------
# OneBot v11 Reverse WebSocket Endpoints (Fail-Closed Access Token Auth)
# ---------------------------------------------------------------------------


async def _handle_onebot_ws(websocket: WebSocket, *, bot_hint: str | None = None) -> None:
    service = _get_qq_bridge_service_for_ws(websocket)
    if service is None:
        await websocket.close(code=1011, reason="Server not initialized")
        return

    provided_token = _extract_onebot_ws_token(websocket)
    auth_ok, auth_reason = await _verify_live_onebot_auth(service, provided_token)
    if not auth_ok:
        logger.warning(
            "Rejected OneBot reverse WS connection (reason=%s token_provided=%s bot_hint=%s)",
            auth_reason,
            bool(provided_token),
            bot_hint or "-",
        )
        await websocket.close(code=4403, reason="Forbidden")
        return

    await websocket.accept()
    # Immediately track accepted socket before any further await so close_all() never misses it
    service.hub.track_websocket(websocket)

    client_info = websocket.client
    remote_addr = f"{client_info.host}:{client_info.port}" if client_info else ""
    registered_bot_qq: str | None = None

    try:
        # Close TOCTOU window if token rotated or bridge disabled while websocket.accept() ran
        post_ok, post_reason = await _verify_live_onebot_auth(service, provided_token)
        if not post_ok:
            logger.warning(
                "Closing OneBot WS immediately after accept due to auth change (reason=%s bot_hint=%s)",
                post_reason,
                bot_hint or "-",
            )
            await websocket.close(code=4403, reason=post_reason)
            return

        header_self_id = (websocket.headers.get("x-self-id") or "").strip()
        if header_self_id:
            registered_bot_qq = header_self_id
            await service.hub.register(registered_bot_qq, websocket, remote_addr=remote_addr)
            service.spawn_fetch_login_info(registered_bot_qq)

        while True:
            raw_text = await websocket.receive_text()
            try:
                frame = json.loads(raw_text)
            except json.JSONDecodeError:
                logger.warning(
                    "Ignored malformed JSON frame from OneBot WS (bot_qq=%s remote=%s)",
                    registered_bot_qq or "-",
                    remote_addr or "-",
                )
                continue

            if not isinstance(frame, dict):
                continue

            # Lazy registration from first frame carrying self_id when X-Self-ID header was omitted
            if registered_bot_qq is None:
                frame_self_id = str(frame.get("self_id") or "").strip()
                if frame_self_id:
                    # Re-verify live auth before delayed registration to eliminate TOCTOU bypass
                    reg_ok, reg_reason = await _verify_live_onebot_auth(service, provided_token)
                    if not reg_ok:
                        logger.warning(
                            "Closing unregistered OneBot WS before delayed register (reason=%s self_id=%s)",
                            reg_reason,
                            frame_self_id,
                        )
                        await websocket.close(code=4403, reason=reg_reason)
                        return
                    registered_bot_qq = frame_self_id
                    await service.hub.register(
                        registered_bot_qq,
                        websocket,
                        remote_addr=remote_addr,
                    )
                    service.spawn_fetch_login_info(registered_bot_qq)

            if registered_bot_qq is not None:
                service.hub.touch_heartbeat(registered_bot_qq, websocket=websocket)

            # 1. OneBot API response frame (echo without post_type) -> resolve synchronously!
            if frame.get("echo") is not None and not frame.get("post_type"):
                service.hub.handle_api_response(frame, bot_qq=registered_bot_qq)
                continue

            post_type = str(frame.get("post_type") or "").strip().lower()
            if post_type == "meta_event":
                logger.debug(
                    "OneBot meta_event=%s sub_type=%s (bot_qq=%s)",
                    frame.get("meta_event_type"),
                    frame.get("sub_type"),
                    registered_bot_qq or "-",
                )
                continue

            # 2. Message event -> MUST spawn off receive loop so call_api never deadlocks!
            if post_type == "message":
                effective_bot = registered_bot_qq or str(frame.get("self_id") or "").strip()
                if not effective_bot:
                    logger.warning("Ignored OneBot message event without self_id")
                    continue
                service.spawn_inbound_event(effective_bot, frame)
                continue

            if post_type:
                logger.debug(
                    "Ignored OneBot event post_type=%r (bot_qq=%s)",
                    post_type,
                    registered_bot_qq or "-",
                )
    except WebSocketDisconnect:
        pass
    except RuntimeError as exc:
        if (
            getattr(websocket, "application_state", None) == WebSocketState.DISCONNECTED
            or getattr(websocket, "client_state", None) == WebSocketState.DISCONNECTED
        ):
            logger.debug(
                "OneBot WS loop exited after disconnect (bot_qq=%s): %r",
                registered_bot_qq or "-",
                exc,
            )
        else:
            raise
    finally:
        if registered_bot_qq is not None:
            await service.hub.unregister(registered_bot_qq, websocket=websocket)
        service.hub.untrack_websocket(websocket)


@router.websocket("/onebot/ws")
async def onebot_reverse_ws(websocket: WebSocket) -> None:
    """OneBot v11 reverse WebSocket entrypoint (/api/qq-bridge/onebot/ws)."""
    await _handle_onebot_ws(websocket)


@router.websocket("/onebot/ws/{bot_hint}")
async def onebot_reverse_ws_with_hint(websocket: WebSocket, bot_hint: str) -> None:
    """OneBot v11 reverse WebSocket entrypoint with optional bot path hint."""
    await _handle_onebot_ws(websocket, bot_hint=bot_hint)
