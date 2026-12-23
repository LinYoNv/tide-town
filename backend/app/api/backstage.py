"""Authenticated user-directed character communication and transcript lookup."""
from __future__ import annotations

from typing import Any, Literal
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from app.auth.deps import get_container, require_auth
from app.auth.service import AuthSessionInfo
from app.world.directed_scene_service import DirectedSceneService

router = APIRouter(prefix='/api/backstage', tags=['backstage'])


class DirectedSceneRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    initiator_id: str = Field(min_length=1,max_length=120)
    target_id: str = Field(min_length=1,max_length=120)
    directive: str = Field(min_length=2,max_length=2000)
    transport: Literal['auto','phone','in_person','move'] = 'auto'
    destination_room_id: str | None = Field(default=None,max_length=160)
    wake_target: bool = False
    report_policy: Literal['auto','always','never'] = 'auto'


def _get_service(request: Request) -> DirectedSceneService:
    container = get_container(request)
    service = getattr(container,'directed_scene_service',None)
    if service is None:
        service = DirectedSceneService(db=container.db,settings=container.settings,
            llm_client=container.llm_client,timeline_service=container.timeline_service,
            schedule_service=container.schedule_service,rest_gate=container.rest_gate,
            ws_hub=container.ws_hub,transit_service=container.transit_service,
            push_dispatcher=getattr(container, 'push_dispatcher', None))
        container.directed_scene_service=service
    elif getattr(service, 'push_dispatcher', None) is None and getattr(container, 'push_dispatcher', None) is not None:
        setattr(service, 'push_dispatcher', container.push_dispatcher)
    return service


@router.get('/scenes')
async def list_scenes(request: Request,limit: int=Query(default=30,ge=1,le=100),
                      _: AuthSessionInfo=Depends(require_auth)) -> dict[str,Any]:
    return {'scenes':await _get_service(request).list_scenes(limit)}


@router.post('/scenes')
async def create_scene(body: DirectedSceneRequest,request: Request,
                       _: AuthSessionInfo=Depends(require_auth)) -> dict[str,Any]:
    return await _get_service(request).create_scene(**body.model_dump())


@router.get('/scenes/{scene_id}')
async def get_scene(scene_id: str,request: Request,
                    _: AuthSessionInfo=Depends(require_auth)) -> dict[str,Any]:
    return await _get_service(request).get_scene(scene_id)


@router.post('/scenes/{scene_id}/cancel')
async def cancel_scene(scene_id: str,request: Request,
                       _: AuthSessionInfo=Depends(require_auth)) -> dict[str,Any]:
    return await _get_service(request).cancel_scene(scene_id)
