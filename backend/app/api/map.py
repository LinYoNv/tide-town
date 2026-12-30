"""Two-level town map, places/rooms CRUD, map asset upload/serving, and WebSocket API."""

from __future__ import annotations

import inspect
import json
import logging
import re
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from pydantic import BaseModel, ConfigDict
from starlette.websockets import WebSocketState

from app.auth.deps import get_container, require_auth
from app.auth.service import AuthService, AuthSessionInfo
from app.config import AppError
from app.db.database import utc_now_iso
from app.image_gen.service import ImageGenService
from app.realtime.ws_hub import WSHub
from app.runtime import AppContainer
from app.world.map_service import MAP_ASSET_MAX_BYTES, MapService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["map"])

_SAFE_GALLERY_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_GALLERY_EXT_TO_MIME: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}


class PlaceCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    world_id: str | None = None
    name: str
    description: str = ""
    category: str = "residential"
    map_x: float = 50.0
    map_y: float = 50.0
    cover_image_url: str | None = None
    cover_prompt: str = ""
    icon: str | None = None
    sort_order: int | None = None
    enabled: bool = True


class PlaceUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    description: str | None = None
    category: str | None = None
    map_x: float | None = None
    map_y: float | None = None
    cover_image_url: str | None = None
    cover_prompt: str | None = None
    icon: str | None = None
    sort_order: int | None = None
    enabled: bool | None = None


class FloorItemRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str | None = None
    name: str
    sort_order: int | None = None
    floorplan_prompt: str | None = None


class PlaceFloorsUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    floors: list[FloorItemRequest]


class RoomCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    place_id: str
    floor_id: str | None = None
    name: str
    description: str = ""
    room_role: str = "general"
    auto_schedule_excluded: bool = False
    room_x: float = 50.0
    room_y: float = 50.0
    bg_image_url: str | None = None
    bg_prompt: str = ""
    icon: str | None = None
    sort_order: int | None = None
    enabled: bool = True


class RoomUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    place_id: str | None = None
    floor_id: str | None = None
    name: str | None = None
    description: str | None = None
    room_role: str | None = None
    auto_schedule_excluded: bool | None = None
    room_x: float | None = None
    room_y: float | None = None
    bg_image_url: str | None = None
    bg_prompt: str | None = None
    icon: str | None = None
    sort_order: int | None = None
    enabled: bool | None = None


class MapConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_of_day_override: str | None = None
    day_prompt: str | None = None
    night_prompt: str | None = None
    world_id: str | None = None


class MoveUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    room_id: str


class MapAssetFromGalleryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_image_id: str
    role: str = "town_bg"
    target_id: str | None = None
    floor_id: str | None = None
    world_id: str | None = None


async def _read_gallery_image_bytes(request: Request, generated_image_id: str) -> tuple[bytes, str]:
    """Read raw image bytes + MIME from generated-images via ImageGenService or safe disk fallback."""
    clean_id = (generated_image_id or "").strip()
    if not clean_id:
        raise AppError("ERR_INVALID_INPUT", "generated_image_id 不能为空", status_code=400)
    if not _SAFE_GALLERY_ID_RE.fullmatch(clean_id):
        raise AppError(
            "ERR_IMAGE_ASSET_NOT_FOUND",
            f"无效的生图资产标识：{clean_id}",
            status_code=404,
            detail={"generated_image_id": clean_id},
        )

    container = get_container(request)
    img_svc = getattr(request.app.state, "image_gen_service", None) or getattr(container, "image_gen_service", None)
    if img_svc is None:
        img_svc = ImageGenService(db=container.db, settings=container.settings, secrets=container.secrets)
        container.image_gen_service = img_svc

    read_fn = getattr(img_svc, "read_asset_bytes", None)
    if callable(read_fn):
        res = read_fn(clean_id)
        resolved = await res if inspect.isawaitable(res) else res
        if isinstance(resolved, tuple) and len(resolved) >= 2 and resolved[0]:
            return bytes(resolved[0]), str(resolved[1] or "image/png")

    load_fn = getattr(img_svc, "load_asset", None)
    if callable(load_fn):
        try:
            loaded = load_fn(clean_id)
            loaded = await loaded if inspect.isawaitable(loaded) else loaded
            if isinstance(loaded, tuple) and len(loaded) >= 2 and loaded[0]:
                return bytes(loaded[0]), str(loaded[1] or "image/png")
        except AppError as exc:
            if exc.status_code != 404:
                raise

    gen_root = container.settings.generated_images_dir.resolve()
    if gen_root.is_dir():
        for ext, mime in _GALLERY_EXT_TO_MIME.items():
            cand = (gen_root / f"{clean_id}.{ext}").resolve()
            if cand.parent == gen_root and cand.is_file() and not cand.is_symlink():
                raw = cand.read_bytes()
                if raw:
                    return raw, mime

    raise AppError(
        "ERR_IMAGE_ASSET_NOT_FOUND",
        f"生图记录不存在或图片文件已被清理：{clean_id}",
        status_code=404,
        detail={"generated_image_id": clean_id},
    )


def _get_ws_hub(container: AppContainer) -> WSHub:
    if container.ws_hub is None:
        container.ws_hub = WSHub()
    return container.ws_hub


def _get_map_service(request: Request) -> MapService:
    container = get_container(request)
    if container.map_service is None:
        container.map_service = MapService(
            db=container.db,
            settings=container.settings,
            ws_hub=_get_ws_hub(container),
            transit_service=container.transit_service,
        )
    return container.map_service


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


def _extract_ws_token(websocket: WebSocket, cookie_name: str) -> str | None:
    """Extract raw session token from Authorization Bearer, query ?token=, or Cookie."""
    auth_header = websocket.headers.get("authorization")
    if auth_header:
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
            if token:
                return token

    query_token = websocket.query_params.get("token")
    if query_token and query_token.strip():
        return query_token.strip()

    cookie_token = websocket.cookies.get(cookie_name)
    if cookie_token and cookie_token.strip():
        return cookie_token.strip()

    return None


# ---------------------------------------------------------------------------
# Two-level town map views
# ---------------------------------------------------------------------------


@router.get("/map/town")
async def get_town_map(
    request: Request,
    world_id: str | None = Query(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).get_town_map(world_id=world_id)


@router.put("/map/config")
async def update_map_config(
    body: MapConfigUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    fields = body.model_dump(exclude_unset=True)
    if not fields or set(fields.keys()) == {"world_id"}:
        raise AppError("ERR_INVALID_MAP_CONFIG", "至少需要提供一个可更新的地图配置字段", status_code=400)
    kwargs: dict[str, Any] = {}
    if "time_of_day_override" in fields:
        kwargs["time_of_day_override"] = fields["time_of_day_override"]
    if "day_prompt" in fields:
        kwargs["day_prompt"] = fields["day_prompt"]
    if "night_prompt" in fields:
        kwargs["night_prompt"] = fields["night_prompt"]
    if "world_id" in fields:
        kwargs["world_id"] = fields["world_id"]
    return await _get_map_service(request).update_map_config(**kwargs)


@router.get("/map/places/{place_id}")
async def get_place_detail(
    place_id: str,
    request: Request,
    world_id: str | None = Query(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).get_place_detail(place_id, world_id=world_id)


@router.delete("/map/places/{place_id}/cover")
async def clear_place_cover(
    place_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).clear_place_cover(place_id)


@router.delete("/map/rooms/{room_id}/bg")
async def clear_room_bg(
    room_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).clear_room_bg(room_id)


# ---------------------------------------------------------------------------
# Town places CRUD
# ---------------------------------------------------------------------------


@router.get("/places")
async def list_places(
    request: Request,
    include_disabled: bool = Query(default=False),
    world_id: str | None = Query(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).list_places_with_rooms(
        include_disabled=include_disabled,
        world_id=world_id,
    )


@router.post("/places", status_code=201)
async def create_place(
    body: PlaceCreateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).create_place(
        place_id=body.id,
        world_id=body.world_id,
        name=body.name,
        description=body.description,
        category=body.category,
        map_x=body.map_x,
        map_y=body.map_y,
        cover_image_url=body.cover_image_url,
        cover_prompt=body.cover_prompt,
        icon=body.icon,
        sort_order=body.sort_order,
        enabled=body.enabled,
    )


@router.put("/places/{place_id}")
async def update_place(
    place_id: str,
    body: PlaceUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    updates = body.model_dump(exclude_unset=True)
    return await _get_map_service(request).update_place(place_id, updates)


@router.put("/places/{place_id}/floors")
async def update_place_floors(
    place_id: str,
    body: PlaceFloorsUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Manage floors (add/rename/reorder/delete) for a place, auto-migrating rooms off removed floors."""
    floors_payload = [item.model_dump() for item in body.floors]
    floors = await _get_map_service(request).update_place_floors(place_id, floors_payload)
    return {"place_id": place_id, "floors": floors}


@router.delete("/places/{place_id}")
async def delete_place(
    place_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).delete_place(place_id)


# ---------------------------------------------------------------------------
# Rooms CRUD
# ---------------------------------------------------------------------------


@router.get("/rooms")
async def list_rooms(
    request: Request,
    place_id: str | None = Query(default=None),
    include_disabled: bool = Query(default=False),
    world_id: str | None = Query(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    rooms = await _get_map_service(request).list_rooms(
        place_id=place_id,
        include_disabled=include_disabled,
        world_id=world_id,
    )
    return {"rooms": rooms}


@router.post("/rooms", status_code=201)
async def create_room(
    body: RoomCreateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).create_room(
        room_id=body.id,
        place_id=body.place_id,
        floor_id=body.floor_id,
        name=body.name,
        description=body.description,
        room_role=body.room_role,
        auto_schedule_excluded=body.auto_schedule_excluded,
        room_x=body.room_x,
        room_y=body.room_y,
        bg_image_url=body.bg_image_url,
        bg_prompt=body.bg_prompt,
        icon=body.icon,
        sort_order=body.sort_order,
        enabled=body.enabled,
    )


@router.put("/rooms/{room_id}")
async def update_room(
    room_id: str,
    body: RoomUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    updates = body.model_dump(exclude_unset=True)
    return await _get_map_service(request).update_room(room_id, updates)


@router.delete("/rooms/{room_id}")
async def delete_room(
    room_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).delete_room(room_id)


# ---------------------------------------------------------------------------
# Map image assets & user movement
# ---------------------------------------------------------------------------


@router.post("/map/assets")
async def upload_map_asset(
    request: Request,
    file: UploadFile = File(...),
    role: str = Form(default="town_bg"),
    target_id: str | None = Form(default=None),
    floor_id: str | None = Form(default=None),
    world_id: str | None = Form(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    # Read at most MAX + 1 bytes to prevent unbounded memory consumption on giant uploads.
    raw = await file.read(MAP_ASSET_MAX_BYTES + 1)
    filename = file.filename or "map_asset"
    return await _get_map_service(request).save_map_asset(
        filename=filename,
        content_bytes=raw,
        role=role,
        target_id=target_id,
        floor_id=floor_id,
        world_id=world_id,
    )


@router.post("/map/assets/from-gallery")
async def copy_map_asset_from_gallery(
    body: MapAssetFromGalleryRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Copy a gallery generated image independently into map-assets/ and bind as town/place/floorplan/room art."""
    raw_bytes, resolved_mime = await _read_gallery_image_bytes(request, body.generated_image_id)
    ext = (
        "jpg"
        if "jpeg" in resolved_mime
        else ("webp" if "webp" in resolved_mime else ("gif" if "gif" in resolved_mime else "png"))
    )
    clean_id = body.generated_image_id.strip()
    result = await _get_map_service(request).save_map_asset(
        filename=f"{clean_id}.{ext}",
        content_bytes=raw_bytes,
        role=body.role,
        target_id=body.target_id,
        floor_id=body.floor_id,
        world_id=body.world_id,
    )
    result["source_generated_image_id"] = clean_id
    return _with_town_bg_three_state(result)


def _with_town_bg_three_state(result: dict[str, Any]) -> dict[str, Any]:
    """Ensure town background mutation responses consistently expose three-state fields."""
    map_config = result.get("map_config")
    if isinstance(map_config, dict):
        result.setdefault("bg_mode", map_config.get("bg_mode"))
        result.setdefault("bg_cleared", map_config.get("bg_cleared"))
        result.setdefault("has_preset_bg", map_config.get("has_preset_bg"))
        result.setdefault("has_custom_bg", map_config.get("has_custom_bg"))
    return result


@router.delete("/map/assets/town-bg")
async def clear_town_bg(
    request: Request,
    world_id: str | None = Query(default=None),
    delete_custom: bool = Query(default=False),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Switch town overview background to flat SVG vector mode (bg_cleared=True, bg_mode='svg').

    Non-destructive by default: the custom background asset stays on disk so the user can switch back.
    Pass ``delete_custom=true`` to physically delete the custom background files as well.
    """
    result = await _get_map_service(request).clear_town_bg(world_id=world_id, delete_custom=delete_custom)
    return _with_town_bg_three_state(result)


@router.post("/map/assets/town-bg/restore-preset")
async def restore_preset_town_bg(
    request: Request,
    world_id: str | None = Query(default=None),
    delete_custom: bool = Query(default=False),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Restore built-in watercolor presets (bg_cleared=False, bg_mode='preset').

    Non-destructive by default: the custom background asset stays on disk so the user can switch back.
    Pass ``delete_custom=true`` to physically delete the custom background files as well.
    """
    result = await _get_map_service(request).restore_preset_town_bg(world_id=world_id, delete_custom=delete_custom)
    return _with_town_bg_three_state(result)


@router.delete("/map/assets/floorplan/{place_id}/{floor_id}")
async def clear_place_floorplan(
    place_id: str,
    floor_id: str,
    request: Request,
    delete_custom: bool = Query(default=False),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Switch floor to flat SVG schematic mode (bg_cleared=True, bg_mode='svg').

    Non-destructive by default: the custom floorplan asset stays on disk so the user can switch back.
    Pass ``delete_custom=true`` to physically delete the custom floorplan files as well.
    """
    return await _get_map_service(request).clear_floorplan_asset(
        place_id, floor_id, delete_custom=delete_custom
    )


@router.post("/map/assets/floorplan/{place_id}/{floor_id}/restore-preset")
async def restore_preset_place_floorplan(
    place_id: str,
    floor_id: str,
    request: Request,
    delete_custom: bool = Query(default=False),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Restore built-in watercolor floorplan preset (bg_cleared=False, bg_mode='preset').

    Non-destructive by default: the custom floorplan asset stays on disk so the user can switch back.
    Pass ``delete_custom=true`` to physically delete the custom floorplan files as well.
    """
    return await _get_map_service(request).restore_preset_floorplan(
        place_id, floor_id, delete_custom=delete_custom
    )


@router.get("/map/assets/{asset_id}")
async def get_map_asset(
    asset_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> Response:
    raw, media_type, etag = _get_map_service(request).load_map_asset(asset_id)
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
    }
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and _etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)

    return Response(content=raw, media_type=media_type, headers=headers)


@router.post("/map/move-user")
async def move_user(
    body: MoveUserRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    return await _get_map_service(request).move_user(body.room_id)


# ---------------------------------------------------------------------------
# Realtime WebSocket endpoint
# ---------------------------------------------------------------------------


@router.websocket("/ws")
async def realtime_ws(websocket: WebSocket) -> None:
    """Authenticated bidirectional WebSocket event bus (/api/ws?client=web|android_apk)."""
    container: AppContainer | None = getattr(websocket.app.state, "container", None)
    auth_service: AuthService | None = container.auth_service if container is not None else None
    if container is None or auth_service is None:
        await websocket.close(code=1011, reason="Server not initialized")
        return

    raw_token = _extract_ws_token(websocket, container.settings.session_cookie_name)
    session = await auth_service.verify_token(raw_token) if raw_token else None
    if session is None:
        logger.info("Rejected unauthenticated WebSocket connection")
        await websocket.close(code=4401, reason="Unauthorized")
        return

    client_type = websocket.query_params.get("client", "web")
    ws_hub = _get_ws_hub(container)

    await websocket.accept()
    client = ws_hub.register(websocket, client_type=client_type, session_id=session.session_id)
    try:
        # Close TOCTOU window if session was revoked/expired while handshake was accepting.
        if await auth_service.verify_token(raw_token) is None:
            logger.info("Closing WebSocket immediately: session no longer active (%s)", session.session_id)
            ws_hub.unregister(client)
            await websocket.close(code=4401, reason="session_revoked")
            return

        while True:
            raw_text = await websocket.receive_text()
            if await auth_service.verify_token(raw_token) is None:
                logger.info("Closing WebSocket: session revoked or expired (%s)", session.session_id)
                ws_hub.unregister(client)
                await websocket.close(code=4401, reason="session_revoked")
                return
            ws_hub.touch(client)
            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError:
                logger.warning("Ignored malformed JSON frame from WS client (%s)", client.client_type)
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "ERR_INVALID_WS_MESSAGE",
                        "message": "消息格式必须为合法 JSON",
                        "ts": utc_now_iso(),
                    }
                )
                continue

            if not isinstance(data, dict):
                continue

            msg_type = data.get("type")
            if msg_type == "ping":
                await websocket.send_json({"type": "pong", "ts": utc_now_iso()})
            elif msg_type == "ack":
                await ws_hub.record_ack(data.get("msg_id"), client=client)
            else:
                logger.debug("Unhandled WS message type=%r from client=%s", msg_type, client.client_type)
    except WebSocketDisconnect:
        pass
    except RuntimeError as exc:
        if (
            getattr(websocket, "application_state", None) == WebSocketState.DISCONNECTED
            or getattr(websocket, "client_state", None) == WebSocketState.DISCONNECTED
        ):
            logger.debug("WebSocket loop exited after connection close (%s): %r", session.session_id, exc)
        else:
            raise
    finally:
        ws_hub.unregister(client)
