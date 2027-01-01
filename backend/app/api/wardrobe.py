"""Wardrobe, daily outfit, visual recognition, weather, and Plan B pending gift API endpoints."""

from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import APIRouter, Body, Depends, File, Query, Request, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from app.auth.deps import get_container, require_auth
from app.auth.service import AuthSessionInfo
from app.world import free_dressing as free
from app.config import AppError
from app.image_gen.service import ImageGenService
from app.world.wardrobe_service import WARDROBE_ASSET_MAX_BYTES, WardrobeService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/wardrobe", tags=["wardrobe"])

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------
# Pydantic Request Models
# ---------------------------------------------------------------------------


class WardrobeItemCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str
    name: str
    category: str = "outdoor"
    description: str
    visual_tags: str = ""
    seasons: list[str] = Field(default_factory=list)
    weather_tags: list[str] = Field(default_factory=list)
    image_asset_id: str | None = None
    image_etag: str | None = None
    image_style: str = ""
    source: str = "user"
    source_message_id: int | None = None
    is_favorite: bool = False


class WardrobeBatchItemInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    category: str = "outdoor"
    description: str
    visual_tags: str = ""
    seasons: list[str] = Field(default_factory=list)
    weather_tags: list[str] = Field(default_factory=list)
    image_asset_id: str | None = None
    image_etag: str | None = None
    image_style: str = ""
    source: str | None = None
    is_favorite: bool = False


class WardrobeItemBatchCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str
    items: list[WardrobeBatchItemInput] = Field(default_factory=list)
    source: str = "ai"


class WardrobeItemUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    category: str | None = None
    description: str | None = None
    visual_tags: str | None = None
    seasons: list[str] | None = None
    weather_tags: list[str] | None = None
    image_asset_id: str | None = None
    image_etag: str | None = None
    image_style: str | None = None
    is_favorite: bool | None = None
    archived: bool | None = None


class GenerateStarterRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str


class WearOutfitRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str
    date: str | None = None
    local_date: str | None = None
    hour: int | None = None
    wardrobe_item_id: str | None = None
    name: str = ""
    category: str = "outdoor"
    description: str = ""
    visual_tags: str = ""
    accessories_text: str = ""
    state_note: str = ""
    image_asset_id: str | None = None
    image_etag: str | None = None
    image_style: str | None = None
    locked_by_user: bool | None = None
    source: str = "manual"


class OutfitLockRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str
    locked: bool
    date: str | None = None
    local_date: str | None = None


class TownWeatherUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    weather: str
    date: str | None = None
    local_date: str | None = None


class PendingGiftClaimRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_ids: list[str] = Field(default_factory=list)
    wear_now: bool = False


class GenerateItemRefImageRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    backend_override: str | None = None
    style: str | None = None


class GenerateTryonRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str
    source_image_asset_id: str | None = None
    item_id: str | None = None
    name: str = ""
    description: str = ""
    visual_tags: str = ""
    category: str | None = None
    auto_recognize: bool = True
    backend_override: str | None = None


class GenerateOutfitPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    character_id: str
    backend_override: str | None = None
    date: str | None = None
    local_date: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_wardrobe_service(request: Request) -> WardrobeService:
    container = get_container(request)
    svc = getattr(container, "wardrobe_service", None)
    if svc is None:
        svc = WardrobeService(
            db=container.db,
            settings=container.settings,
            llm_client=container.llm_client,
            ws_hub=container.ws_hub,
            image_gen_service=getattr(container, "image_gen_service", None),
        )
        container.wardrobe_service = svc
    return svc


def _get_image_gen_service(request: Request) -> Any:
    state_svc = getattr(request.app.state, "image_gen_service", None)
    if state_svc is not None:
        return state_svc
    container = get_container(request)
    svc = getattr(container, "image_gen_service", None)
    if svc is not None:
        return svc
    svc = ImageGenService(db=container.db, settings=container.settings, secrets=container.secrets)
    container.image_gen_service = svc
    return svc


def _validate_optional_date(date_str: str | None) -> str | None:
    if date_str is None:
        return None
    cleaned = date_str.strip()
    if not cleaned:
        return None
    if not _DATE_RE.match(cleaned):
        raise AppError(
            "ERR_INVALID_DATE",
            f"非法日期格式: {cleaned}（需 YYYY-MM-DD）",
            status_code=400,
            detail={"date": cleaned},
        )
    return cleaned


def _form_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _parse_bool_flag(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "y", "on"):
            return True
        if low in ("false", "0", "no", "n", "off"):
            return False
    return default


# ---------------------------------------------------------------------------
# Wardrobe Items CRUD + Gift Undo
# ---------------------------------------------------------------------------


@router.get('/free/{character_id}')
async def get_free_dressing(request: Request, character_id: str, _: AuthSessionInfo = Depends(require_auth)):
    db = _get_wardrobe_service(request).db
    return {**await free.preferences(db, character_id), 'pieces': await free.collection(db, character_id)}


@router.put('/free/{character_id}')
async def set_free_dressing(request: Request, character_id: str, body: free.DressingPreference,
                            _: AuthSessionInfo = Depends(require_auth)):
    await free.set_enabled(_get_wardrobe_service(request).db, character_id, body.free_dressing)
    return body


@router.put('/free/{character_id}/ai')
async def set_ai_dressing(request: Request, character_id: str, body: free.AiPreference,
                          _: AuthSessionInfo = Depends(require_auth)):
    await free.set_ai_enabled(_get_wardrobe_service(request).db, character_id, body.ai_dressing)
    return body


@router.post('/free/{character_id}/preview')
async def preview_free_dressing(request: Request, character_id: str, body: free.Draft,
                                _: AuthSessionInfo = Depends(require_auth)):
    await free.require_enabled(_get_wardrobe_service(request).db, character_id)
    pieces = body.compose()
    return {'pieces': pieces, 'set_fields': free.compose_fields(pieces)}


@router.get('/free/{character_id}/current')
async def current_free_dressing(request: Request, character_id: str, _: AuthSessionInfo = Depends(require_auth)):
    from app.world.weather_dressing import describe_weather_status
    db = _get_wardrobe_service(request).db
    current = await free.read_current(db, character_id)
    return {**free.snapshot(current), 'weather_status': await describe_weather_status(db, character_id, current)}


@router.post('/free/{character_id}/wear')
async def wear_free_dressing(request: Request, character_id: str, body: free.ApplyDraft | free.ChangeSlot,
                            _: AuthSessionInfo = Depends(require_auth)):
    from app.world.weather_dressing import describe_weather_status
    service = _get_wardrobe_service(request)
    result = await service.wear_free_dressing(character_id, body)
    try:
        current = await free.read_current(service.db, character_id)
        status = await describe_weather_status(service.db, character_id, current)
    except Exception:
        logger.warning("Weather preview failed after dressing %s", character_id, exc_info=True)
        status = None
    return {**result, 'weather_status': status}


@router.post('/free/{character_id}/pieces')
async def collect_piece(request: Request, character_id: str, body: free.Piece,
                        _: AuthSessionInfo = Depends(require_auth)):
    return await free.collect(_get_wardrobe_service(request).db, character_id, body)


@router.get("/items")
async def list_wardrobe_items_endpoint(
    request: Request,
    character_id: str = Query(..., min_length=1),
    category: str | None = Query(default=None),
    search: str | None = Query(default=None),
    favorite_only: bool = Query(default=False),
    include_archived: bool = Query(default=False),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    items = await svc.list_items(
        character_id.strip(),
        category=category,
        search=search,
        favorite_only=favorite_only,
        include_archived=include_archived,
    )
    return {"items": items}


@router.post("/items", status_code=201)
async def create_wardrobe_item_endpoint(
    body: WardrobeItemCreateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    item = await svc.create_item(
        body.character_id.strip(),
        name=body.name,
        description=body.description,
        category=body.category,
        visual_tags=body.visual_tags,
        seasons=body.seasons,
        weather_tags=body.weather_tags,
        image_asset_id=body.image_asset_id,
        image_etag=body.image_etag,
        image_style=body.image_style,
        source=body.source,
        source_message_id=body.source_message_id,
        is_favorite=body.is_favorite,
    )
    return {"item": item}


@router.post("/items/batch", status_code=201)
async def batch_create_wardrobe_items_endpoint(
    body: WardrobeItemBatchCreateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    payload_items = [item.model_dump(exclude_none=True) for item in body.items]
    items = await svc.batch_create_items(
        body.character_id.strip(),
        payload_items,
        source=body.source,
    )
    return {"items": items}


@router.put("/items/{item_id}")
async def update_wardrobe_item_endpoint(
    item_id: str,
    body: WardrobeItemUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    updates = body.model_dump(exclude_unset=True)
    updated = await svc.update_item(item_id, updates)
    return {"item": updated}


@router.delete("/items/{item_id}")
async def delete_wardrobe_item_endpoint(
    item_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    return await svc.delete_item(item_id)


@router.post("/items/{item_id}/undo-gift")
async def undo_gift_item_endpoint(
    item_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    return await svc.undo_gift_item(item_id)


@router.post("/items/{item_id}/generate-reference-image")
async def generate_wardrobe_item_reference_image_endpoint(
    item_id: str,
    request: Request,
    body: GenerateItemRefImageRequest | None = Body(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    img_svc = _get_image_gen_service(request)
    req_body = body or GenerateItemRefImageRequest()
    return await svc.generate_item_reference_image(
        item_id,
        backend_override=req_body.backend_override,
        style=req_body.style,
        image_gen_service=img_svc,
    )


@router.post("/generate-tryon")
async def generate_wardrobe_tryon_endpoint(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Generate a white-background full-body try-on portrait (supports JSON or multipart/form-data)."""
    content_type = (request.headers.get("content-type") or "").lower()
    character_id = ""
    source_image_asset_id: str | None = None
    source_image_bytes: bytes | None = None
    source_image_mime: str | None = None
    item_id: str | None = None
    name = ""
    description = ""
    visual_tags = ""
    category: str | None = None
    auto_recognize = True
    backend_override: str | None = None

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            source_image_bytes = await upload.read(WARDROBE_ASSET_MAX_BYTES + 1)
            source_image_mime = getattr(upload, "content_type", None)
        character_id = _form_str(form.get("character_id"))
        source_image_asset_id = _form_str(form.get("source_image_asset_id")) or _form_str(form.get("asset_id")) or None
        item_id = _form_str(form.get("item_id")) or None
        name = _form_str(form.get("name"))
        description = _form_str(form.get("description"))
        visual_tags = _form_str(form.get("visual_tags"))
        category = _form_str(form.get("category")) or None
        auto_recognize = _parse_bool_flag(form.get("auto_recognize"), default=True)
        backend_override = _form_str(form.get("backend_override")) or None
    else:
        try:
            raw_body = await request.json()
        except Exception as exc:
            raise AppError(
                "ERR_INVALID_JSON",
                "生成上身图请求体必须为合法 JSON 或 multipart/form-data 表单",
                status_code=400,
            ) from exc
        if not isinstance(raw_body, dict):
            raise AppError("ERR_INVALID_JSON", "生成上身图请求体必须为 JSON 对象", status_code=400)
        try:
            parsed = GenerateTryonRequest.model_validate(raw_body)
        except Exception as exc:
            raise AppError("ERR_INVALID_INPUT", f"生成上身图参数无效：{exc}", status_code=400) from exc
        character_id = parsed.character_id.strip()
        source_image_asset_id = (
            parsed.source_image_asset_id.strip()
            if isinstance(parsed.source_image_asset_id, str) and parsed.source_image_asset_id.strip()
            else None
        )
        item_id = parsed.item_id.strip() if isinstance(parsed.item_id, str) and parsed.item_id.strip() else None
        name = parsed.name
        description = parsed.description
        visual_tags = parsed.visual_tags
        category = parsed.category.strip() if isinstance(parsed.category, str) and parsed.category.strip() else None
        auto_recognize = bool(parsed.auto_recognize)
        backend_override = parsed.backend_override

    if not character_id:
        raise AppError("ERR_INVALID_INPUT", "character_id 不能为空", status_code=400)

    svc = _get_wardrobe_service(request)
    img_svc = _get_image_gen_service(request)
    return await svc.generate_tryon(
        character_id,
        source_image_asset_id=source_image_asset_id,
        source_image_bytes=source_image_bytes,
        source_image_mime=source_image_mime,
        item_id=item_id,
        name=name,
        description=description,
        visual_tags=visual_tags,
        category=category,
        auto_recognize=auto_recognize,
        backend_override=backend_override,
        image_gen_service=img_svc,
    )


# ---------------------------------------------------------------------------
# Wardrobe Image Assets (Upload & Authenticated ETag/304 Serving)
# ---------------------------------------------------------------------------


@router.post("/assets")
async def upload_wardrobe_asset_endpoint(
    request: Request,
    file: UploadFile = File(...),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    raw = await file.read(WARDROBE_ASSET_MAX_BYTES + 1)
    filename = file.filename or "wardrobe_asset.png"
    svc = _get_wardrobe_service(request)
    return svc.save_asset(raw, filename=filename)


@router.get("/assets/{asset_id}")
async def get_wardrobe_asset_endpoint(
    asset_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> Response:
    svc = _get_wardrobe_service(request)
    raw, media_type, etag = svc.load_asset(asset_id)
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
    }
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and svc.etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=raw, media_type=media_type, headers=headers)


# ---------------------------------------------------------------------------
# AI Vision Recognition & Starter Wardrobe Preview
# ---------------------------------------------------------------------------


@router.post("/recognize-image")
async def recognize_outfit_image_endpoint(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Accept either multipart/form-data (file upload) or application/json (asset_id)."""
    content_type = (request.headers.get("content-type") or "").lower()
    raw_bytes: bytes | None = None
    mime: str | None = None
    asset_id: str | None = None
    hint_text = ""
    character_id: str | None = None

    if "multipart/form-data" in content_type or "application/x-www-form-urlencoded" in content_type:
        form = await request.form()
        upload = form.get("file")
        if upload is not None and hasattr(upload, "read"):
            raw_bytes = await upload.read(WARDROBE_ASSET_MAX_BYTES + 1)
            mime = getattr(upload, "content_type", None)
        asset_id = _form_str(form.get("asset_id")) or None
        hint_text = _form_str(form.get("hint_text"))
        character_id = _form_str(form.get("character_id")) or None
    else:
        try:
            body = await request.json()
        except Exception as exc:
            raise AppError(
                "ERR_INVALID_JSON",
                "识图请求体必须为合法 JSON 或 multipart/form-data 表单",
                status_code=400,
            ) from exc
        if not isinstance(body, dict):
            raise AppError("ERR_INVALID_JSON", "识图请求体必须为 JSON 对象", status_code=400)
        raw_aid = body.get("asset_id")
        asset_id = raw_aid.strip() if isinstance(raw_aid, str) and raw_aid.strip() else None
        raw_hint = body.get("hint_text")
        hint_text = raw_hint.strip() if isinstance(raw_hint, str) else ""
        raw_cid = body.get("character_id")
        character_id = raw_cid.strip() if isinstance(raw_cid, str) and raw_cid.strip() else None

    svc = _get_wardrobe_service(request)
    return await svc.recognize_image(
        raw_bytes=raw_bytes,
        mime=mime,
        asset_id=asset_id,
        hint_text=hint_text,
        character_id=character_id,
    )


@router.post("/generate-starter")
async def generate_starter_wardrobe_endpoint(
    body: GenerateStarterRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    char_id = body.character_id.strip()
    if not char_id:
        raise AppError("ERR_INVALID_INPUT", "character_id 不能为空", status_code=400)
    svc = _get_wardrobe_service(request)
    items = await svc.generate_starter(char_id)
    return {
        "character_id": char_id,
        "items": items,
    }


# ---------------------------------------------------------------------------
# Current Outfit, Wear, Lock & Town Weather
# ---------------------------------------------------------------------------


@router.get("/outfit/current")
async def get_current_outfit_endpoint(
    request: Request,
    character_id: str = Query(..., min_length=1),
    date: str | None = Query(default=None),
    log_limit: int = Query(default=20, ge=1, le=100),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    target_date = _validate_optional_date(date)
    svc = _get_wardrobe_service(request)
    return await svc.get_current_outfit_bundle(
        character_id.strip(),
        local_date=target_date,
        log_limit=log_limit,
    )


@router.post("/outfit/wear")
async def wear_outfit_endpoint(
    body: WearOutfitRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    target_date = _validate_optional_date(body.local_date or body.date)
    svc = _get_wardrobe_service(request)
    return await svc.wear_outfit(
        body.character_id.strip(),
        wardrobe_item_id=body.wardrobe_item_id,
        name=body.name,
        category=body.category,
        description=body.description,
        visual_tags=body.visual_tags,
        accessories_text=body.accessories_text,
        state_note=body.state_note,
        image_asset_id=body.image_asset_id,
        image_etag=body.image_etag,
        image_style=body.image_style,
        locked_by_user=body.locked_by_user,
        source=body.source,
        local_date=target_date,
        hour=body.hour,
    )


@router.patch("/outfit/lock")
async def set_outfit_lock_endpoint(
    body: OutfitLockRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    target_date = _validate_optional_date(body.local_date or body.date)
    svc = _get_wardrobe_service(request)
    return await svc.set_outfit_lock(
        body.character_id.strip(),
        body.locked,
        local_date=target_date,
    )


@router.post("/outfit/generate-preview")
async def generate_outfit_preview_endpoint(
    body: GenerateOutfitPreviewRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    target_date = _validate_optional_date(body.local_date or body.date)
    svc = _get_wardrobe_service(request)
    img_svc = _get_image_gen_service(request)
    return await svc.generate_outfit_preview(
        body.character_id.strip(),
        backend_override=body.backend_override,
        local_date=target_date,
        image_gen_service=img_svc,
    )


@router.patch("/weather")
async def update_town_weather_endpoint(
    body: TownWeatherUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    target_date = _validate_optional_date(body.local_date or body.date)
    svc = _get_wardrobe_service(request)
    return await svc.update_town_weather(body.weather, local_date=target_date)


# ---------------------------------------------------------------------------
# Plan B Pending Gifts
# ---------------------------------------------------------------------------


@router.get("/pending-gifts")
async def list_pending_gifts_endpoint(
    request: Request,
    room_key: str | None = Query(default=None),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    gifts = await svc.list_pending_gifts(room_key=room_key)
    return {"pending_gifts": gifts}


@router.post("/pending-gifts/{pending_id}/claim")
async def claim_pending_gift_endpoint(
    pending_id: str,
    body: PendingGiftClaimRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    return await svc.claim_pending_gift(
        pending_id,
        body.character_ids,
        wear_now=body.wear_now,
    )


@router.post("/pending-gifts/{pending_id}/dismiss")
async def dismiss_pending_gift_endpoint(
    pending_id: str,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    svc = _get_wardrobe_service(request)
    return await svc.dismiss_pending_gift(pending_id)
