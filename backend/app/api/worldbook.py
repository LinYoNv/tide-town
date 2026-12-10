"""Worldbook (Lorebook) REST API — CRUD, hit/budget test, and JSON import/export."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app.auth.deps import get_container, require_auth
from app.config import AppError
from app.worldbook.engine import WorldbookEngine

router = APIRouter(
    prefix="/api",
    dependencies=[Depends(require_auth)],
    tags=["worldbook"],
)


class WorldbookEntryCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str | None = None
    name: str
    content: str
    enabled: bool = True
    trigger_mode: str = "keyword"
    keywords: list[str] = Field(default_factory=list)
    secondary_keys: list[str] = Field(default_factory=list)
    secondary_logic: str = "and_any"
    scan_depth: int = 6
    insertion_slot: str | None = None
    priority: int = 100
    scope_world_id: str | None = None
    scope_character_id: str | None = None
    scope_place_id: str | None = None
    scope_room_id: str | None = None


class WorldbookEntryUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    content: str | None = None
    enabled: bool | None = None
    trigger_mode: str | None = None
    keywords: list[str] | None = None
    secondary_keys: list[str] | None = None
    secondary_logic: str | None = None
    scan_depth: int | None = None
    insertion_slot: str | None = None
    priority: int | None = None
    scope_world_id: str | None = None
    scope_character_id: str | None = None
    scope_place_id: str | None = None
    scope_room_id: str | None = None


class WorldbookTestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    messages: list[str] = Field(default_factory=list)
    scope_world_id: str | None = None
    world_id: str | None = None
    character_id: str | None = None
    place_id: str | None = None
    room_id: str | None = None
    max_chars: int | None = None
    recursion_enabled: bool = True
    recursion_depth: int | None = None
    max_recursion_depth: int | None = None


def _get_worldbook_engine(request: Request) -> WorldbookEngine:
    container = get_container(request)
    engine = getattr(container, "worldbook_engine", None)
    if isinstance(engine, WorldbookEngine):
        return engine

    cached = getattr(request.app.state, "worldbook_engine", None)
    if isinstance(cached, WorldbookEngine) and cached.db is container.db:
        return cached

    engine = WorldbookEngine(db=container.db, settings=container.settings)
    request.app.state.worldbook_engine = engine
    return engine


# ---------------------------------------------------------------------------
# Collection & static-path routes (registered BEFORE /{entry_id})
# ---------------------------------------------------------------------------


@router.get("/worldbook")
async def list_worldbook_entries(
    request: Request,
    world_id: str | None = Query(default=None),
    scope_world_id: str | None = Query(default=None),
    scope_character_id: str | None = Query(default=None),
    scope_place_id: str | None = Query(default=None),
    scope_room_id: str | None = Query(default=None),
    enabled_only: bool = Query(default=False),
    include_global: bool = Query(default=False),
) -> dict[str, Any]:
    engine = _get_worldbook_engine(request)
    effective_scope_world_id = scope_world_id if scope_world_id is not None else world_id
    entries = await engine.list_entries(
        scope_world_id=effective_scope_world_id,
        scope_character_id=scope_character_id,
        scope_place_id=scope_place_id,
        scope_room_id=scope_room_id,
        enabled_only=enabled_only,
        include_global=include_global,
    )
    return {"entries": entries, "total": len(entries)}


@router.post("/worldbook", status_code=201)
async def create_worldbook_entry(
    body: WorldbookEntryCreateRequest,
    request: Request,
) -> dict[str, Any]:
    engine = _get_worldbook_engine(request)
    return await engine.create_entry(body.model_dump())


@router.post("/worldbook/test")
async def test_worldbook_evaluation(
    body: WorldbookTestRequest,
    request: Request,
) -> dict[str, Any]:
    engine = _get_worldbook_engine(request)
    requested_depth = (
        body.recursion_depth
        if body.recursion_depth is not None
        else body.max_recursion_depth
    )
    requested_world_id = (
        body.scope_world_id
        if body.scope_world_id is not None
        else body.world_id
    )
    result = await engine.evaluate(
        body.messages,
        world_id=requested_world_id,
        character_id=body.character_id,
        place_id=body.place_id,
        room_id=body.room_id,
        max_chars=body.max_chars,
        recursion_enabled=body.recursion_enabled,
        max_recursion_depth=requested_depth,
    )
    return result.to_dict()


@router.get("/worldbook/export")
async def export_worldbook_json(request: Request) -> dict[str, Any]:
    engine = _get_worldbook_engine(request)
    return await engine.export_json()


@router.post("/worldbook/import")
async def import_worldbook_json(
    request: Request,
    body: dict[str, Any] = Body(...),
    replace: bool | None = Query(default=None),
) -> dict[str, Any]:
    engine = _get_worldbook_engine(request)

    if replace is not None:
        effective_replace = replace
    elif "replace" in body:
        raw_replace = body["replace"]
        if not isinstance(raw_replace, bool):
            raise AppError(
                "ERR_WORLDBOOK_INVALID_FIELD",
                "replace 必须为布尔值",
                status_code=400,
            )
        effective_replace = raw_replace
    else:
        effective_replace = False

    if "payload" in body and isinstance(body["payload"], dict):
        import_payload: Any = body["payload"]
    elif "data" in body and isinstance(body["data"], dict):
        import_payload = body["data"]
    else:
        import_payload = body

    return await engine.import_json(import_payload, replace=effective_replace)


# ---------------------------------------------------------------------------
# Item routes
# ---------------------------------------------------------------------------


@router.get("/worldbook/{entry_id}")
async def get_worldbook_entry(
    entry_id: str,
    request: Request,
) -> dict[str, Any]:
    engine = _get_worldbook_engine(request)
    return await engine.get_entry(entry_id)


@router.put("/worldbook/{entry_id}")
async def update_worldbook_entry(
    entry_id: str,
    body: WorldbookEntryUpdateRequest,
    request: Request,
) -> dict[str, Any]:
    engine = _get_worldbook_engine(request)
    patch = body.model_dump(exclude_unset=True)
    return await engine.update_entry(entry_id, patch)


@router.delete("/worldbook/{entry_id}")
async def delete_worldbook_entry(
    entry_id: str,
    request: Request,
) -> dict[str, Any]:
    engine = _get_worldbook_engine(request)
    return await engine.delete_entry(entry_id)
