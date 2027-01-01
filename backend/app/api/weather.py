"""Weather configuration, city search, refresh and temporary override API endpoints."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from app.auth.deps import get_container, require_auth
from app.auth.service import AuthSessionInfo
from app.config import AppError
from app.world import weather_provider, weather_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/weather", tags=["weather"])


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class WeatherLocationInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str = ""
    admin1: str = ""
    country: str = ""
    latitude: float | None = None
    longitude: float | None = None
    timezone: str | None = None


class WeatherConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool | None = None
    provider: str | None = None
    location: WeatherLocationInput | None = None


class WeatherOverrideRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    condition: str | None = None
    weather_code: int | None = None
    temperature_c: float | None = None
    feels_like_c: float | None = None
    is_day: bool | None = None
    label: str = ""
    preset: str = ""
    expires_at: str | None = None
    ttl_minutes: float | None = Field(default=None, ge=1, le=1440)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _db(request: Request) -> Any:
    return get_container(request).db


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("")
async def get_weather(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    """Return the global weather config plus the current effective weather view."""
    db = _db(request)
    config = await weather_service.get_weather_config(db)
    view = await weather_service.get_effective_weather_view(db)
    return {"config": config, "view": view}


@router.put("/config")
async def put_weather_config(
    body: WeatherConfigUpdateRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    db = _db(request)
    payload: dict[str, Any] = {}
    if body.enabled is not None:
        payload["enabled"] = body.enabled
    if body.provider is not None:
        payload["provider"] = body.provider
    if body.location is not None:
        location = body.location.model_dump()
        if weather_service.location_key(location) == "":
            raise AppError(
                "ERR_INVALID_WEATHER_LOCATION",
                "天气地点需要有效的经纬度",
                status_code=422,
                detail={"location": location},
            )
        payload["location"] = location

    config = await weather_service.save_weather_config(db, payload)
    if (
        config["enabled"]
        and weather_service.location_key(config["location"]) != ""
        and not weather_service.active_override(config)
    ):
        try:
            await weather_service.refresh_weather_if_due(db)
        except Exception as exc:
            logger.warning("Weather refresh failed after saving config (%s)", type(exc).__name__)
    config = await weather_service.get_weather_config(db)
    view = await weather_service.get_effective_weather_view(db)
    return {"config": config, "view": view}


@router.get("/cities")
async def search_weather_cities(
    q: str = Query(..., min_length=1, max_length=64),
    count: int = Query(default=8, ge=1, le=20),
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    try:
        cities = await weather_provider.search_cities(q, count=count)
    except weather_provider.WeatherProviderError as exc:
        raise AppError("ERR_WEATHER_PROVIDER", str(exc), status_code=502) from exc
    return {"query": q, "cities": cities}


@router.post("/refresh")
async def refresh_weather(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    db = _db(request)
    config = await weather_service.get_weather_config(db)
    if weather_service.location_key(config["location"]) == "":
        raise AppError(
            "ERR_WEATHER_LOCATION_MISSING",
            "请先配置天气地点再刷新",
            status_code=409,
        )
    requested_revision = config["revision"]
    snapshot = await weather_service.refresh_weather_if_due(db, force=True)
    config = await weather_service.get_weather_config(db)
    if snapshot is None and config["enabled"] and config["revision"] == requested_revision:
        raise AppError(
            "ERR_WEATHER_UNAVAILABLE",
            "天气实况暂时不可用，请稍后重试",
            status_code=503,
        )
    view = await weather_service.get_effective_weather_view(db)
    return {"config": config, "view": view}


@router.put("/override")
async def put_weather_override(
    body: WeatherOverrideRequest,
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    db = _db(request)
    override = await weather_service.set_weather_override(
        db,
        condition=body.condition,
        weather_code=body.weather_code,
        temperature_c=body.temperature_c,
        feels_like_c=body.feels_like_c,
        is_day=body.is_day,
        label=body.label,
        preset=body.preset,
        expires_at=body.expires_at,
        ttl_minutes=body.ttl_minutes,
    )
    config = await weather_service.get_weather_config(db)
    view = await weather_service.get_effective_weather_view(db)
    return {"config": config, "view": view, "override": override}


@router.delete("/override")
async def delete_weather_override(
    request: Request,
    _: AuthSessionInfo = Depends(require_auth),
) -> dict[str, Any]:
    db = _db(request)
    cleared = await weather_service.clear_weather_override(db)
    config = await weather_service.get_weather_config(db)
    view = await weather_service.get_effective_weather_view(db)
    return {"config": config, "view": view, "cleared": cleared}


__all__ = ["router"]
