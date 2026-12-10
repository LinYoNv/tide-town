"""Multi-world CRUD, atomic switching, world-pack import/export, and AI world/asset generation API."""

from __future__ import annotations

import inspect
import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request, Response
from pydantic import BaseModel, ConfigDict

from app.auth.deps import get_container, require_auth
from app.config import AppError
from app.realtime.ws_hub import WSHub
from app.runtime import AppContainer
from app.world.map_service import MapService, get_active_world_id
from app.world.world_service import (
    ZIP_MAX_TOTAL_BYTES,
    WorldService,
    unpack_world_pack_zip,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/worlds",
    dependencies=[Depends(require_auth)],
    tags=["worlds"],
)


class WorldCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    name: str
    badge_char: str | None = None
    subtitle: str = ""
    genre_style: str = "slice_of_life"
    theme_key: str = "warm_paper"
    world_prompt: str = ""
    visual_style_prompt: str = ""
    map_negative_prompt: str = ""
    map_config: dict[str, Any] | None = None
    default_spawn_room_id: str | None = None
    user_bedroom_room_id: str | None = None
    home_place_id: str | None = None
    rules: dict[str, Any] | None = None
    sort_order: int | None = None


class WorldUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    badge_char: str | None = None
    subtitle: str | None = None
    genre_style: str | None = None
    theme_key: str | None = None
    world_prompt: str | None = None
    visual_style_prompt: str | None = None
    map_negative_prompt: str | None = None
    map_config: dict[str, Any] | None = None
    default_spawn_room_id: str | None = None
    user_bedroom_room_id: str | None = None
    home_place_id: str | None = None
    rules: dict[str, Any] | None = None
    sort_order: int | None = None


class WorldAiPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concept: str
    theme_key: str | None = None
    visual_style_hint: str | None = None
    place_count: int = 4
    language: str = "zh"


class WorldBatchGenerateAssetsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_overview: bool = True
    include_floorplans: bool = True
    include_rooms: bool = True
    targets: list[dict[str, Any]] | None = None
    backend_override: str | None = None
    overwrite_existing: bool = False


class WorldSingleGenerateAssetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    target_id: str | None = None
    floor_id: str | None = None
    prompt: str | None = None
    negative_prompt: str | None = None
    backend_override: str | None = None


def _get_ws_hub(container: AppContainer) -> WSHub:
    if container.ws_hub is None:
        container.ws_hub = WSHub()
    return container.ws_hub


def _get_map_service(container: AppContainer) -> MapService:
    if container.map_service is None:
        container.map_service = MapService(
            db=container.db,
            settings=container.settings,
            ws_hub=_get_ws_hub(container),
            transit_service=container.transit_service,
        )
    return container.map_service


def _get_world_service(request: Request) -> WorldService:
    container = get_container(request)
    existing = getattr(container, "world_service", None)
    if isinstance(existing, WorldService) and existing.db is container.db:
        return existing

    cached = getattr(request.app.state, "world_service", None)
    if isinstance(cached, WorldService) and cached.db is container.db:
        setattr(container, "world_service", cached)
        return cached

    svc = WorldService(
        db=container.db,
        settings=container.settings,
        map_service=_get_map_service(container),
        ws_hub=_get_ws_hub(container),
        transit_service=container.transit_service,
    )
    request.app.state.world_service = svc
    setattr(container, "world_service", svc)
    return svc


def _parse_bool_param(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    return default


def _filter_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _import_world_ai_service() -> Any:
    try:
        from app.world import world_ai_service  # noqa: PLC0415
    except ImportError as exc:
        logger.warning("world_ai_service module is unavailable: %r", exc)
        raise AppError(
            "ERR_WORLD_AI_UNAVAILABLE",
            "AI 世界规划与地图生图模块尚未就绪",
            status_code=503,
        ) from exc
    return world_ai_service


def _map_ai_value_error(exc: ValueError) -> AppError:
    raw = str(exc).strip()
    if raw.startswith("IMAGE_GEN_NOT_CONFIGURED"):
        msg = raw.split(":", 1)[1].strip() if ":" in raw else "尚未配置生图引擎，请先配置或使用通用简图"
        return AppError("ERR_IMAGE_GEN_NOT_CONFIGURED", msg, status_code=400)
    return AppError("ERR_WORLD_AI_INVALID", raw or "AI 处理失败", status_code=400)


# ---------------------------------------------------------------------------
# Static & collection routes (registered BEFORE /{world_id})
# ---------------------------------------------------------------------------


@router.get("")
async def list_worlds(request: Request) -> dict[str, Any]:
    svc = _get_world_service(request)
    active_wid = await get_active_world_id(svc.db)
    worlds = await svc.list_worlds()
    return {
        "active_world_id": active_wid,
        "worlds": worlds,
    }


@router.get("/schema")
async def get_world_pack_schema(request: Request) -> dict[str, Any]:
    svc = _get_world_service(request)
    return svc.get_world_pack_schema()


@router.post("/import")
async def import_world_pack(
    request: Request,
    dry_run: bool | None = Query(default=None),
    activate: bool | None = Query(default=None),
    overwrite_world_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """Import a `tide-town-world-pack` via JSON body or multipart/form-data (.json or .zip file upload)."""
    svc = _get_world_service(request)
    content_type = (request.headers.get("content-type") or "").lower()

    eff_dry_run = dry_run if dry_run is not None else False
    eff_activate = activate if activate is not None else False
    eff_overwrite = overwrite_world_id
    asset_files: dict[str, bytes] | None = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        if dry_run is None and "dry_run" in form:
            eff_dry_run = _parse_bool_param(form.get("dry_run"), default=False)
        if activate is None and "activate" in form:
            eff_activate = _parse_bool_param(form.get("activate"), default=False)
        if eff_overwrite is None and "overwrite_world_id" in form:
            raw_ow = str(form.get("overwrite_world_id") or "").strip()
            eff_overwrite = raw_ow or None

        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raw_manifest_str = form.get("manifest") or form.get("payload")
            if isinstance(raw_manifest_str, str) and raw_manifest_str.strip():
                try:
                    payload_dict = json.loads(raw_manifest_str)
                except json.JSONDecodeError as exc:
                    raise AppError("ERR_WORLD_PACK_INVALID", f"JSON 解析失败：{exc}", status_code=400) from exc
            else:
                raise AppError("ERR_WORLD_PACK_INVALID", "multipart 请求必须上传 file（.json 或 .zip）", status_code=400)
        else:
            raw_bytes = await upload.read(ZIP_MAX_TOTAL_BYTES + 1)
            if not raw_bytes:
                raise AppError("ERR_WORLD_PACK_INVALID", "上传的地图包文件为空", status_code=400)
            if len(raw_bytes) > ZIP_MAX_TOTAL_BYTES:
                raise AppError(
                    "ERR_WORLD_PACK_ZIP_LIMIT",
                    f"上传文件体积超过上限（最大 {ZIP_MAX_TOTAL_BYTES // (1024 * 1024)} MiB）",
                    status_code=400,
                )
            filename = str(getattr(upload, "filename", "") or "").lower()
            is_zip = raw_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06")) or filename.endswith(".zip")
            if is_zip:
                payload_dict, asset_files = unpack_world_pack_zip(raw_bytes)
            else:
                try:
                    payload_dict = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise AppError("ERR_WORLD_PACK_INVALID", f"JSON 地图包解析失败：{exc}", status_code=400) from exc
    else:
        raw_body = await request.body()
        if not raw_body:
            raise AppError("ERR_WORLD_PACK_INVALID", "请求体不能为空", status_code=400)
        if len(raw_body) > ZIP_MAX_TOTAL_BYTES:
            raise AppError(
                "ERR_WORLD_PACK_ZIP_LIMIT",
                f"请求体体积超过上限（最大 {ZIP_MAX_TOTAL_BYTES // (1024 * 1024)} MiB）",
                status_code=400,
            )
        if raw_body.startswith((b"PK\x03\x04", b"PK\x05\x06")):
            payload_dict, asset_files = unpack_world_pack_zip(raw_body)
        else:
            try:
                payload_dict = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AppError("ERR_WORLD_PACK_INVALID", f"JSON 请求体解析失败：{exc}", status_code=400) from exc

    return await svc.import_world_pack(
        payload_dict,
        asset_files=asset_files,
        dry_run=eff_dry_run,
        activate=eff_activate,
        overwrite_world_id=eff_overwrite,
    )


@router.post("/ai-plan")
async def ai_plan_world(
    body: WorldAiPlanRequest,
    request: Request,
) -> dict[str, Any]:
    container = get_container(request)
    world_svc = _get_world_service(request)
    ai_mod = _import_world_ai_service()
    fn = getattr(ai_mod, "ai_plan_world")
    call_kwargs = _filter_supported_kwargs(
        fn,
        {
            "theme_key": body.theme_key,
            "visual_style_hint": body.visual_style_hint,
            "place_count": body.place_count,
            "language": body.language,
            "container": container,
            "llm_client": getattr(container, "llm_client", None),
            "world_service": world_svc,
        },
    )
    try:
        res = fn(body.concept, **call_kwargs)
        return await res if inspect.isawaitable(res) else res
    except AppError:
        raise
    except ValueError as exc:
        raise _map_ai_value_error(exc) from exc


@router.post("", status_code=201)
async def create_world(
    body: WorldCreateRequest,
    request: Request,
) -> dict[str, Any]:
    svc = _get_world_service(request)
    return await svc.create_world(body.model_dump(exclude_unset=True))


# ---------------------------------------------------------------------------
# Item routes (/{world_id})
# ---------------------------------------------------------------------------


@router.get("/{world_id}")
async def get_world(world_id: str, request: Request) -> dict[str, Any]:
    svc = _get_world_service(request)
    return await svc.get_world(world_id, include_places=True)


@router.put("/{world_id}")
async def update_world(
    world_id: str,
    body: WorldUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    svc = _get_world_service(request)
    return await svc.update_world(world_id, body.model_dump(exclude_unset=True))


@router.delete("/{world_id}")
async def delete_world(world_id: str, request: Request) -> dict[str, Any]:
    svc = _get_world_service(request)
    return await svc.delete_world(world_id)


@router.post("/{world_id}/activate")
async def activate_world(world_id: str, request: Request) -> dict[str, Any]:
    svc = _get_world_service(request)
    return await svc.activate_world(world_id)


@router.get("/{world_id}/export")
async def export_world_pack(
    world_id: str,
    request: Request,
    export_format: str = Query(default="json", alias="format"),
    include_assets: bool = Query(default=True),
) -> Any:
    fmt = (export_format or "json").strip().lower()
    if fmt not in ("json", "zip"):
        raise AppError(
            "ERR_INVALID_EXPORT_FORMAT",
            f"不支持的导出格式：{export_format}（仅支持 json 或 zip）",
            status_code=400,
        )
    svc = _get_world_service(request)
    result = await svc.export_world_pack(
        world_id,
        as_zip=(fmt == "zip"),
        include_assets=include_assets,
    )
    if fmt == "zip":
        assert isinstance(result, bytes)
        return Response(
            content=result,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{world_id}-world-pack.zip"',
                "Cache-Control": "no-store",
            },
        )
    return result


# ---------------------------------------------------------------------------
# AI batch & single asset generation routes (backed by world_ai_service)
# ---------------------------------------------------------------------------


@router.post("/{world_id}/generate-assets")
async def start_world_asset_batch_job(
    world_id: str,
    body: WorldBatchGenerateAssetsRequest,
    request: Request,
) -> dict[str, Any]:
    container = get_container(request)
    world_svc = _get_world_service(request)
    map_svc = _get_map_service(container)
    await world_svc.get_world(world_id, include_places=False)

    ai_mod = _import_world_ai_service()
    manager = getattr(ai_mod, "world_asset_job_manager")
    fn = manager.start_batch_job
    call_kwargs = _filter_supported_kwargs(
        fn,
        {
            "include_overview": body.include_overview,
            "include_floorplans": body.include_floorplans,
            "include_rooms": body.include_rooms,
            "targets": body.targets,
            "backend_override": body.backend_override,
            "overwrite_existing": body.overwrite_existing,
            "container": container,
            "world_service": world_svc,
            "map_service": map_svc,
            "image_gen_service": getattr(container, "image_gen_service", None),
            "ws_hub": _get_ws_hub(container),
        },
    )
    try:
        res = fn(world_id, **call_kwargs)
        return await res if inspect.isawaitable(res) else res
    except AppError:
        raise
    except ValueError as exc:
        raise _map_ai_value_error(exc) from exc


@router.get("/{world_id}/generate-assets/latest")
async def get_latest_world_asset_job(world_id: str, request: Request) -> dict[str, Any]:
    world_svc = _get_world_service(request)
    await world_svc.get_world(world_id, include_places=False)

    ai_mod = _import_world_ai_service()
    manager = getattr(ai_mod, "world_asset_job_manager")
    res = manager.get_latest_job(world_id)
    job = await res if inspect.isawaitable(res) else res
    return {"job": job}


@router.post("/{world_id}/generate-assets/single")
async def generate_single_world_asset(
    world_id: str,
    body: WorldSingleGenerateAssetRequest,
    request: Request,
) -> dict[str, Any]:
    container = get_container(request)
    world_svc = _get_world_service(request)
    map_svc = _get_map_service(container)
    await world_svc.get_world(world_id, include_places=False)

    ai_mod = _import_world_ai_service()
    fn = getattr(ai_mod, "generate_single_world_asset")
    call_kwargs = _filter_supported_kwargs(
        fn,
        {
            "role": body.role,
            "target_id": body.target_id,
            "floor_id": body.floor_id,
            "prompt": body.prompt,
            "negative_prompt": body.negative_prompt,
            "backend_override": body.backend_override,
            "container": container,
            "world_service": world_svc,
            "map_service": map_svc,
            "image_gen_service": getattr(container, "image_gen_service", None),
            "ws_hub": _get_ws_hub(container),
        },
    )
    try:
        res = fn(world_id, **call_kwargs)
        return await res if inspect.isawaitable(res) else res
    except AppError:
        raise
    except ValueError as exc:
        raise _map_ai_value_error(exc) from exc


@router.get("/{world_id}/generate-assets/{job_id}")
async def get_world_asset_job(
    world_id: str,
    job_id: str,
    request: Request,
) -> dict[str, Any]:
    ai_mod = _import_world_ai_service()
    manager = getattr(ai_mod, "world_asset_job_manager")
    res = manager.get_job(job_id)
    job = await res if inspect.isawaitable(res) else res
    if job is None or (isinstance(job, dict) and job.get("world_id") not in (None, world_id)):
        raise AppError(
            "ERR_ASSET_JOB_NOT_FOUND",
            f"生图任务不存在：{job_id}",
            status_code=404,
            detail={"world_id": world_id, "job_id": job_id},
        )
    return job


@router.post("/{world_id}/generate-assets/{job_id}/cancel")
async def cancel_world_asset_job(
    world_id: str,
    job_id: str,
    request: Request,
) -> dict[str, Any]:
    ai_mod = _import_world_ai_service()
    manager = getattr(ai_mod, "world_asset_job_manager")
    existing = manager.get_job(job_id)
    if inspect.isawaitable(existing):
        existing = await existing
    if existing is None or (isinstance(existing, dict) and existing.get("world_id") not in (None, world_id)):
        raise AppError(
            "ERR_ASSET_JOB_NOT_FOUND",
            f"生图任务不存在：{job_id}",
            status_code=404,
            detail={"world_id": world_id, "job_id": job_id},
        )
    res = manager.cancel_job(job_id)
    cancelled = await res if inspect.isawaitable(res) else res
    if cancelled is None:
        raise AppError(
            "ERR_ASSET_JOB_NOT_FOUND",
            f"生图任务不存在：{job_id}",
            status_code=404,
            detail={"world_id": world_id, "job_id": job_id},
        )
    return cancelled
