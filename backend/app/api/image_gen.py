"""Image generation configuration, test generation, quota, history, and asset serving API."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, Query, Request, Response
from pydantic import BaseModel, ConfigDict

from app.auth.deps import get_container, require_auth
from app.image_gen.service import ImageGenService, etag_matches

router = APIRouter(
    prefix="/api/image-gen",
    dependencies=[Depends(require_auth)],
    tags=["image-gen"],
)


class ImageGenConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    active_backend: str | None = None
    cache_max_mb: int | None = None
    request_timeout: int | None = None
    sta1n: dict[str, Any] | None = None
    nai_native: dict[str, Any] | None = None
    gpt_image: dict[str, Any] | None = None
    moss_image: dict[str, Any] | None = None
    nai_params: dict[str, Any] | None = None
    enable_artist_slots: Any = None
    artist_slots: Any = None
    active_artist_slot: Any = None
    artist_preset: str | None = None
    custom_artist: str | None = None
    negative_prompt: str | None = None
    resolution: str | None = None
    steps: int | None = None
    scale: float | None = None
    cfg_rescale: float | None = None
    sampler: str | None = None
    noise_schedule: str | None = None
    seed: int | None = None
    clear_token: bool = False
    clear_api_key: bool = False
    clear_backup_api_key: bool = False


class ImageGenTestRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    prompt: str = ""
    backend: str | None = None
    backend_override: str | None = None
    kind: str | None = None
    negative_prompt: str | None = None
    overrides: dict[str, Any] | None = None
    character_id: str | None = None
    message_id: int | None = None
    # Convenience top-level single-shot override fields
    model: str | None = None
    size_tier: str | None = None
    resolution: str | None = None
    steps: int | None = None
    scale: float | None = None
    cfg_rescale: float | None = None
    sampler: str | None = None
    noise_schedule: str | None = None
    seed: int | None = None
    enable_artist_slots: bool | None = None
    artist_slots: Any = None
    active_artist_slot: Any = None
    artist_tags: str | None = None
    artist_preset: str | None = None
    custom_artist: str | None = None
    sta1n: dict[str, Any] | None = None
    nai_native: dict[str, Any] | None = None
    gpt_image: dict[str, Any] | None = None
    moss_image: dict[str, Any] | None = None


class ImageGenAssetUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    pinned: bool


class ImageGenQuotaRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    base_url: str | None = None
    token: str | None = None
    bypass_system_proxy: bool | None = None
    request_timeout: int | None = None
    sta1n: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None


class MossLorasFetchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    group: str | None = None
    proxy_url: str | None = None
    moss_image: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None


def _get_image_gen_service(request: Request) -> ImageGenService:
    container = get_container(request)
    svc = getattr(container, "image_gen_service", None)
    if isinstance(svc, ImageGenService):
        return svc

    cached = getattr(request.app.state, "image_gen_service", None)
    if isinstance(cached, ImageGenService) and cached.db is container.db:
        return cached

    svc = ImageGenService(
        db=container.db,
        settings=container.settings,
        secrets=container.secrets,
    )
    request.app.state.image_gen_service = svc
    return svc


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@router.get("/config")
async def get_image_gen_config(request: Request) -> dict[str, Any]:
    return await _get_image_gen_service(request).get_public_config()


@router.put("/config")
async def update_image_gen_config(
    body: ImageGenConfigUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    updates = body.model_dump(exclude_unset=True)
    return await _get_image_gen_service(request).update_config(updates)


# ---------------------------------------------------------------------------
# Test generation & sta1n quota query
# ---------------------------------------------------------------------------


@router.post("/test")
async def test_generate_image(
    body: ImageGenTestRequest,
    request: Request,
) -> dict[str, Any]:
    raw_fields = body.model_dump(exclude_unset=True)
    merged_overrides: dict[str, Any] = {}
    if isinstance(body.overrides, dict):
        merged_overrides.update(body.overrides)
    for key in (
        "model",
        "size_tier",
        "resolution",
        "steps",
        "scale",
        "cfg_rescale",
        "sampler",
        "noise_schedule",
        "seed",
        "enable_artist_slots",
        "artist_slots",
        "active_artist_slot",
        "artist_tags",
        "artist_preset",
        "custom_artist",
        "sta1n",
        "nai_native",
        "gpt_image",
        "moss_image",
    ):
        if key in raw_fields and raw_fields[key] is not None:
            merged_overrides[key] = raw_fields[key]

    return await _get_image_gen_service(request).generate_image(
        body.prompt,
        backend=body.backend,
        backend_override=body.backend_override,
        negative_prompt=body.negative_prompt,
        overrides=merged_overrides or None,
        character_id=body.character_id,
        message_id=body.message_id,
        kind=(body.kind or "test"),
        allow_when_disabled=True,
    )


@router.post("/quota")
async def query_sta1n_quota(
    request: Request,
    body: ImageGenQuotaRequest | None = Body(default=None),
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if body is not None:
        dumped = body.model_dump(exclude_unset=True)
        if isinstance(dumped.get("overrides"), dict):
            overrides.update(dumped["overrides"])
        for key in ("base_url", "token", "bypass_system_proxy", "request_timeout", "sta1n"):
            if key in dumped and dumped[key] is not None:
                overrides[key] = dumped[key]
    return await _get_image_gen_service(request).fetch_sta1n_quota(overrides=overrides or None)


@router.post("/moss/loras")
async def fetch_moss_loras(
    request: Request,
    body: MossLorasFetchRequest | None = Body(default=None),
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if body is not None:
        dumped = body.model_dump(exclude_unset=True)
        if isinstance(dumped.get("overrides"), dict):
            overrides.update(dumped["overrides"])
        for key in ("base_url", "api_key", "model", "group", "proxy_url", "moss_image"):
            if key in dumped and dumped[key] is not None:
                overrides[key] = dumped[key]
    return await _get_image_gen_service(request).fetch_moss_loras(overrides=overrides or None)


# ---------------------------------------------------------------------------
# History & asset serving / deletion (static /assets registered BEFORE /assets/{asset_id})
# ---------------------------------------------------------------------------


@router.get("/history")
async def list_image_gen_history(
    request: Request,
    limit: int = Query(default=24, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    character_id: str | None = Query(default=None),
    kind: str | None = Query(default=None),
    backend_type: str | None = Query(default=None),
    pinned: bool | None = Query(default=None),
    q: str | None = Query(default=None),
) -> dict[str, Any]:
    return await _get_image_gen_service(request).query_history(
        limit=limit,
        offset=offset,
        character_id=character_id,
        kind=kind,
        backend_type=backend_type,
        pinned=pinned,
        q=q,
    )


@router.delete("/assets")
async def clear_image_gen_assets(
    request: Request,
    include_pinned: bool = Query(default=False),
) -> dict[str, Any]:
    return await _get_image_gen_service(request).clear_assets(include_pinned=include_pinned)


@router.get("/assets/{asset_id}")
async def get_image_gen_asset(
    asset_id: str,
    request: Request,
) -> Response:
    raw, media_type, etag = await _get_image_gen_service(request).load_asset(asset_id)
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
    }
    if_none_match = request.headers.get("if-none-match")
    if if_none_match and etag_matches(if_none_match, etag):
        return Response(status_code=304, headers=headers)
    return Response(content=raw, media_type=media_type, headers=headers)


@router.patch("/assets/{asset_id}")
async def update_image_gen_asset(
    asset_id: str,
    body: ImageGenAssetUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    return await _get_image_gen_service(request).update_asset(asset_id, pinned=body.pinned)


@router.delete("/assets/{asset_id}")
async def delete_image_gen_asset(
    asset_id: str,
    request: Request,
) -> dict[str, Any]:
    return await _get_image_gen_service(request).delete_asset(asset_id)
