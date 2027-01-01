"""Weather configuration, caching, refresh throttling and the unified weather view.

Design constraints (see the Wave 1 spec):

* ``local_weather_config`` is a single GLOBAL system_config key — weather is not
  isolated per world, every world shares the same real-world station.
* HTTP calls NEVER run inside a database write transaction: the network round trip
  happens first, then one short write commits the result.
* 20 characters asking for the weather at the same time must produce exactly ONE
  upstream request (single-flight per ``location_key``).
* A late response from a previously configured city must not overwrite the cache of
  the newly configured city — guarded by the persisted config revision.
* 15 minute TTL, 2 hour staleness tolerance, failure backoff of 60s..300s.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

import aiosqlite

from app.config import AppError
from app.db.database import Database, utc_now_iso
from app.world import weather_provider
from app.world.weather_codes import (
    CONDITION_DEFAULT_WMO,
    UNKNOWN,
    condition_label_zh,
    format_short_weather_label,
    normalize_wmo_code,
)

logger = logging.getLogger(__name__)

WEATHER_CONFIG_KEY = "local_weather_config"

DEFAULT_PROVIDER = "open_meteo"
DEFAULT_TIMEZONE = "Asia/Shanghai"

CACHE_TTL_SECONDS = 900
STALE_MAX_SECONDS = 7200
FAILURE_BACKOFF_MIN_SECONDS = 60
FAILURE_BACKOFF_MAX_SECONDS = 300

MIN_TEMPERATURE_C = -50.0
MAX_TEMPERATURE_C = 55.0

MODES = ("real", "override", "virtual")


# ---------------------------------------------------------------------------
# Small time helpers
# ---------------------------------------------------------------------------


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime | None) -> str:
    if value is None:
        return ""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _age_seconds(value: Any, *, now: datetime) -> float | None:
    parsed = _parse_iso(value)
    if parsed is None:
        return None
    return max(0.0, (now - parsed).total_seconds())


# ---------------------------------------------------------------------------
# Configuration shape
# ---------------------------------------------------------------------------


def default_location() -> dict[str, Any]:
    return {
        "name": "",
        "admin1": "",
        "country": "",
        "latitude": None,
        "longitude": None,
        "timezone": DEFAULT_TIMEZONE,
    }


def default_weather_config() -> dict[str, Any]:
    return {
        "enabled": False,
        "revision": 0,
        "provider": DEFAULT_PROVIDER,
        "location": default_location(),
        "override": {},
    }


def _clean_location(raw: Any) -> dict[str, Any]:
    location = default_location()
    if not isinstance(raw, Mapping):
        return location
    for key in ("name", "admin1", "country", "timezone"):
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            location[key] = value.strip()
    if not location["timezone"]:
        location["timezone"] = DEFAULT_TIMEZONE
    lat = raw.get("latitude")
    lon = raw.get("longitude")
    location["latitude"] = _clean_coordinate(lat, limit=90.0)
    location["longitude"] = _clean_coordinate(lon, limit=180.0)
    return location


def _clean_coordinate(value: Any, *, limit: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        return None
    if not -limit <= number <= limit:
        return None
    return round(number, 4)


def location_key(location: Mapping[str, Any] | None) -> str:
    """Stable cache key derived from coordinates + timezone (never from the display name)."""
    loc = location if isinstance(location, Mapping) else {}
    latitude = _clean_coordinate(loc.get("latitude"), limit=90.0)
    longitude = _clean_coordinate(loc.get("longitude"), limit=180.0)
    if latitude is None or longitude is None:
        return ""
    tz = str(loc.get("timezone") or DEFAULT_TIMEZONE).strip() or DEFAULT_TIMEZONE
    return f"{latitude:.4f},{longitude:.4f}@{tz}"


def _clean_override(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    override = dict(raw)
    condition = str(override.get("condition") or "").strip()
    override["condition"] = condition if condition in CONDITION_DEFAULT_WMO else ""
    return override


def normalize_weather_config(raw: Any) -> dict[str, Any]:
    config = default_weather_config()
    if not isinstance(raw, Mapping):
        return config
    revision = raw.get("revision")
    if type(revision) is int and revision >= 0:
        config["revision"] = revision
    config["enabled"] = bool(raw.get("enabled", False))
    provider = str(raw.get("provider") or DEFAULT_PROVIDER).strip() or DEFAULT_PROVIDER
    config["provider"] = provider
    config["location"] = _clean_location(raw.get("location"))
    config["override"] = _clean_override(raw.get("override"))
    return config


# ---------------------------------------------------------------------------
# In-memory coordination state (per-process)
# ---------------------------------------------------------------------------

# _config_generation is bumped whenever the configured station changes so responses
# from a previous station can be recognized and dropped instead of written back.
_config_generation: int = 0
_inflight: dict[tuple[Database, str, int], asyncio.Task[dict[str, Any] | None]] = {}
_failure_backoff_until: dict[str, float] = {}
# Hard references to every live single-flight task: an `asyncio.Task` that has not started
# yet may otherwise be garbage-collected mid-flight, silently aborting the shared refresh.
_inflight_keepalive: set[asyncio.Task[dict[str, Any] | None]] = set()


def _bump_generation() -> int:
    global _config_generation
    _config_generation += 1
    return _config_generation


def reset_weather_runtime_state() -> None:
    """Drop all in-process weather coordination state (used by tests and on full reset)."""
    _bump_generation()
    _inflight.clear()
    _failure_backoff_until.clear()
    _inflight_keepalive.clear()


def _backoff_seconds_for(failures: int) -> float:
    step = FAILURE_BACKOFF_MIN_SECONDS * max(1, failures)
    return float(min(FAILURE_BACKOFF_MAX_SECONDS, step))


# ---------------------------------------------------------------------------
# Config read / write
# ---------------------------------------------------------------------------


async def get_weather_config(db: Database) -> dict[str, Any]:
    raw = await db.get_config(WEATHER_CONFIG_KEY, None)
    config = normalize_weather_config(raw)
    config["override"] = active_override(config)
    return config


async def _persist_config(conn: aiosqlite.Connection, config: dict[str, Any]) -> None:
    config["revision"] += 1
    config["override"] = active_override(config)
    await conn.execute(
        """INSERT INTO system_config (key, value_json, updated_at) VALUES (?, ?, ?)
           ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at""",
        (WEATHER_CONFIG_KEY, json.dumps(config, ensure_ascii=False), utc_now_iso()),
    )


async def save_weather_config(db: Database, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Persist the global weather configuration; switching station clears the old cache."""
    async with db.write_transaction() as conn:
        current = await get_weather_config(db)
        incoming = normalize_weather_config({**current, **dict(payload or {})})
        incoming["revision"] = current["revision"]
        if not incoming["enabled"]:
            incoming["override"] = {}
        if incoming["provider"] != DEFAULT_PROVIDER:
            raise AppError(
                "ERR_INVALID_WEATHER_PROVIDER",
                f"不支持的天气提供方：{incoming['provider']}",
                status_code=400,
                detail={"provider": incoming["provider"], "allowed": [DEFAULT_PROVIDER]},
            )
        old_key = location_key(current["location"])
        new_key = location_key(incoming["location"])
        if old_key and new_key != old_key:
            await conn.execute("DELETE FROM weather_cache WHERE location_key = ?", (old_key,))
        await _persist_config(conn, incoming)
    if new_key != old_key:
        _failure_backoff_until.pop(old_key, None)
        _bump_generation()
    return incoming


# ---------------------------------------------------------------------------
# Override (2A)
# ---------------------------------------------------------------------------


def _validate_override_payload(
    *,
    condition: str | None,
    weather_code: int | None,
    temperature_c: float | None,
    feels_like_c: float | None,
) -> dict[str, Any]:
    resolved_condition = str(condition or "").strip()
    if resolved_condition and resolved_condition not in CONDITION_DEFAULT_WMO:
        raise AppError(
            "ERR_INVALID_WEATHER_CONDITION",
            f"非法天气类型：{resolved_condition}",
            status_code=400,
            detail={"condition": resolved_condition, "allowed": list(CONDITION_DEFAULT_WMO)},
        )

    if temperature_c is None and feels_like_c is None:
        raise AppError(
            "ERR_INVALID_WEATHER_OVERRIDE",
            "临时天气覆盖必须同时给出温度（温度或体感温度至少一项）",
            status_code=400,
            detail={"reason": "missing_temperature"},
        )

    for name, value in (("temperature_c", temperature_c), ("feels_like_c", feels_like_c)):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AppError(
                "ERR_INVALID_WEATHER_OVERRIDE",
                f"{name} 必须为数字",
                status_code=400,
                detail={"field": name},
            )
        if not MIN_TEMPERATURE_C <= float(value) <= MAX_TEMPERATURE_C:
            raise AppError(
                "ERR_INVALID_WEATHER_OVERRIDE",
                f"{name} 超出允许范围（{MIN_TEMPERATURE_C:g}..{MAX_TEMPERATURE_C:g}°C）",
                status_code=400,
                detail={
                    "field": name,
                    "min": MIN_TEMPERATURE_C,
                    "max": MAX_TEMPERATURE_C,
                    "value": value,
                },
            )

    code = weather_code
    if code is not None:
        if isinstance(code, bool) or not isinstance(code, int) or not 0 <= code <= 99:
            raise AppError(
                "ERR_INVALID_WEATHER_OVERRIDE",
                "weather_code 必须为 0..99 的 WMO 整数",
                status_code=400,
                detail={"weather_code": weather_code},
            )
    elif resolved_condition:
        code = CONDITION_DEFAULT_WMO[resolved_condition]

    if not resolved_condition and code is None:
        raise AppError(
            "ERR_INVALID_WEATHER_OVERRIDE",
            "临时天气覆盖必须给出天气类型（condition 或 weather_code）",
            status_code=400,
            detail={"reason": "missing_condition"},
        )

    resolved_temperature = float(temperature_c) if temperature_c is not None else float(feels_like_c)
    resolved_feels = float(feels_like_c) if feels_like_c is not None else resolved_temperature
    info = normalize_wmo_code(code)
    normalized_condition = resolved_condition or info.condition
    if normalized_condition == UNKNOWN:
        raise AppError(
            "ERR_INVALID_WEATHER_CONDITION",
            "无法识别该 weather_code 对应的天气类型",
            status_code=400,
            detail={"weather_code": code},
        )

    return {
        "condition": normalized_condition,
        "weather_code": int(code) if code is not None else CONDITION_DEFAULT_WMO[normalized_condition],
        "temperature_c": round(resolved_temperature, 1),
        "feels_like_c": round(resolved_feels, 1),
        "is_day": None,
        "label": "",
    }


def _resolve_expires_at(expires_at: Any, ttl_minutes: Any) -> str:
    if isinstance(expires_at, str) and expires_at.strip():
        parsed = _parse_iso(expires_at)
        if parsed is None:
            raise AppError("ERR_INVALID_WEATHER_OVERRIDE", "expires_at 不是合法的 ISO 时间", status_code=400)
        if parsed <= _utc_now():
            raise AppError("ERR_INVALID_WEATHER_OVERRIDE", "expires_at 必须晚于当前时间", status_code=400)
        return _iso(parsed)
    if isinstance(expires_at, (int, float)) and not isinstance(expires_at, bool):
        return _iso(_utc_now() + timedelta(seconds=float(expires_at)))
    minutes = 120.0
    if isinstance(ttl_minutes, (int, float)) and not isinstance(ttl_minutes, bool):
        minutes = float(ttl_minutes)
    minutes = max(1.0, min(minutes, 24.0 * 60.0))
    return _iso(_utc_now() + timedelta(minutes=minutes))


async def set_weather_override(
    db: Database,
    *,
    condition: str | None = None,
    weather_code: int | None = None,
    temperature_c: float | None = None,
    feels_like_c: float | None = None,
    is_day: bool | None = None,
    label: str = "",
    preset: str = "",
    expires_at: Any = None,
    ttl_minutes: Any = None,
) -> dict[str, Any]:
    """Install a temporary (2A) weather override that expires on its own."""
    cleaned = _validate_override_payload(
        condition=condition,
        weather_code=weather_code,
        temperature_c=temperature_c,
        feels_like_c=feels_like_c,
    )
    if is_day is not None:
        cleaned["is_day"] = bool(is_day)
    cleaned["label"] = str(label or "").strip()[:24]
    cleaned["preset"] = str(preset or "").strip()[:32]
    cleaned["expires_at"] = _resolve_expires_at(expires_at, ttl_minutes)

    async with db.write_transaction() as conn:
        config = await get_weather_config(db)
        if not config.get("enabled"):
            raise AppError("ERR_WEATHER_DISABLED", "请先启用当地真实天气后再设置临时覆盖", status_code=409)
        config["override"] = cleaned
        await _persist_config(conn, config)
    return cleaned


async def clear_weather_override(db: Database) -> bool:
    async with db.write_transaction() as conn:
        config = await get_weather_config(db)
        had = bool(config.get("override"))
        config["override"] = {}
        await _persist_config(conn, config)
    return had


def active_override(config: Mapping[str, Any] | None, *, now: datetime | None = None) -> dict[str, Any]:
    """Return the override when it is still in effect, otherwise an empty dict."""
    if not isinstance(config, Mapping) or not config.get("enabled"):
        return {}
    override = config.get("override")
    if not isinstance(override, Mapping) or not override:
        return {}
    expires = _parse_iso(override.get("expires_at"))
    if expires is None:
        return {}
    if expires <= (now or _utc_now()):
        return {}
    return dict(override)


# ---------------------------------------------------------------------------
# Cache row <-> snapshot
# ---------------------------------------------------------------------------


def _row_to_snapshot(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    raw = row["snapshot_json"] if isinstance(row, (Mapping,)) else row[2]
    try:
        parsed = json.loads(raw or "{}")
    except TypeError:
        parsed = {}
    except ValueError:
        parsed = {}
    return parsed if isinstance(parsed, dict) and parsed else None


async def _read_cache_row(db: Database, key: str) -> Mapping[str, Any] | None:
    if not key:
        return None
    return await db.fetchone(
        "SELECT location_key, provider, snapshot_json, observed_at, fetched_at, expires_at, last_error_at "
        "FROM weather_cache WHERE location_key = ?",
        (key,),
    )


async def _write_cache_row(db: Database, key: str, snapshot: Mapping[str, Any]) -> None:
    async with db.write_transaction() as conn:
        await _write_cache_in_conn(conn, key, snapshot)


async def _write_cache_in_conn(conn: aiosqlite.Connection, key: str, snapshot: Mapping[str, Any]) -> None:
    observed_at = str(snapshot.get("observed_at") or "")
    fetched_at = str(snapshot.get("fetched_at") or utc_now_iso())
    expires_at = _iso(_utc_now() + timedelta(seconds=CACHE_TTL_SECONDS))
    payload = json.dumps(snapshot, ensure_ascii=False)
    await conn.execute(
        """
        INSERT INTO weather_cache
          (location_key, provider, snapshot_json, observed_at, fetched_at, expires_at, last_error_at)
        VALUES (?, ?, ?, ?, ?, ?, NULL)
        ON CONFLICT(location_key) DO UPDATE SET
          provider = excluded.provider,
          snapshot_json = excluded.snapshot_json,
          observed_at = excluded.observed_at,
          fetched_at = excluded.fetched_at,
          expires_at = excluded.expires_at,
          last_error_at = NULL
        """,
        (key, str(snapshot.get("provider") or DEFAULT_PROVIDER), payload, observed_at, fetched_at, expires_at),
    )


async def _mark_cache_error(conn: aiosqlite.Connection, key: str) -> None:
    if not key:
        return
    await conn.execute(
        """
        INSERT INTO weather_cache
          (location_key, provider, snapshot_json, observed_at, fetched_at, expires_at, last_error_at)
        VALUES (?, ?, '{}', '', '', '', ?)
        ON CONFLICT(location_key) DO UPDATE SET last_error_at = excluded.last_error_at
        """,
        (key, DEFAULT_PROVIDER, utc_now_iso()),
    )


# ---------------------------------------------------------------------------
# Refresh (single-flight, network outside any write transaction)
# ---------------------------------------------------------------------------


async def _fetch_and_store(
    db: Database, key: str, location: Mapping[str, Any], generation: int, expected_revision: int,
) -> dict[str, Any] | None:
    """Keep HTTP outside the transaction; validate both successes and failures before writing."""
    try:
        snapshot = await weather_provider.fetch_open_meteo_snapshot(location)
    except Exception as exc:
        status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
        logger.warning(
            "weather refresh failed loc_hash=%s error=%s status=%s",
            hashlib.sha256(key.encode()).hexdigest()[:8], type(exc.__cause__ or exc).__name__,
            status if isinstance(status, int) else "-",
        )
        snapshot = None

    async with db.write_transaction() as conn:
        current = await get_weather_config(db)
        if (
            generation != _config_generation
            or not current["enabled"]
            or location_key(current["location"]) != key
            or current["revision"] != expected_revision
        ):
            return None
        if snapshot is None:
            await _mark_cache_error(conn, key)
        else:
            snapshot.setdefault("fetched_at", _iso(_utc_now()))
            await _write_cache_in_conn(conn, key, snapshot)
    if snapshot is None:
        _failure_backoff_until[key] = time.monotonic() + FAILURE_BACKOFF_MIN_SECONDS
    else:
        _failure_backoff_until.pop(key, None)
    return snapshot


async def refresh_weather_if_due(db: Database, *, force: bool = False) -> dict[str, Any] | None:
    """Refresh the cached snapshot when it is due, coalescing concurrent callers."""
    config = await get_weather_config(db)
    key = location_key(config["location"])
    if not key:
        return None

    if not config["enabled"]:
        return None

    # Fast path: the cache is still warm, so no lock and no network are needed.
    if not force:
        row = await _read_cache_row(db, key)
        cached = _row_to_snapshot(row)
        if cached is not None:
            age = _age_seconds(cached.get("fetched_at"), now=_utc_now())
            if age is not None and age < CACHE_TTL_SECONDS:
                return cached
        backoff_until = _failure_backoff_until.get(key)
        if backoff_until is not None and time.monotonic() < backoff_until:
            return cached

    # No await between lookup and publication. Only completion owns removal, never a waiter.
    flight = (db, key, config["revision"])
    task = _inflight.get(flight)
    if task is None or task.done():
        task = asyncio.create_task(
            _fetch_and_store(db, key, config["location"], _config_generation, config["revision"])
        )
        _inflight[flight] = task
        _inflight_keepalive.add(task)

        def finished(done: asyncio.Task[dict[str, Any] | None]) -> None:
            _inflight_keepalive.discard(done)
            if _inflight.get(flight) is done:
                _inflight.pop(flight, None)
            if not done.cancelled():
                done.exception()  # Retrieve failures even if all waiters were cancelled.

        task.add_done_callback(finished)
    return await asyncio.shield(task)


async def get_weather_snapshot(
    db: Database,
    *,
    allow_refresh: bool = False,
    force: bool = False,
) -> dict[str, Any] | None:
    """Return a usable snapshot (cached, or refreshed on demand) or ``None`` when too stale."""
    config = await get_weather_config(db)
    if not config.get("enabled"):
        return None
    key = location_key(config["location"])
    if not key:
        return None

    if force:
        refreshed = await refresh_weather_if_due(db, force=True)
        return refreshed

    row = await _read_cache_row(db, key)
    snapshot = _row_to_snapshot(row)
    if snapshot is not None:
        age = _age_seconds(snapshot.get("fetched_at"), now=_utc_now())
        if age is not None:
            if age < CACHE_TTL_SECONDS:
                return snapshot
            if age <= STALE_MAX_SECONDS:
                if allow_refresh:
                    refreshed = await refresh_weather_if_due(db)
                    if refreshed is not None:
                        return refreshed
                return snapshot
            # Beyond 2h: treat as unusable, fall through to a refresh attempt.
        elif allow_refresh:
            refreshed = await refresh_weather_if_due(db)
            if refreshed is not None:
                return refreshed
            return snapshot
        else:
            return snapshot

    if allow_refresh:
        return await refresh_weather_if_due(db)
    return None


def snapshot_is_fresh(snapshot: Mapping[str, Any] | None, *, now: datetime | None = None) -> bool:
    if not isinstance(snapshot, Mapping) or not snapshot:
        return False
    age = _age_seconds(snapshot.get("fetched_at"), now=now or _utc_now())
    return age is not None and age <= CACHE_TTL_SECONDS


def snapshot_is_stale(snapshot: Mapping[str, Any] | None, *, now: datetime | None = None) -> bool:
    """True when the snapshot is older than the 15m TTL but still inside the 2h tolerance."""
    if not isinstance(snapshot, Mapping) or not snapshot:
        return False
    age = _age_seconds(snapshot.get("fetched_at"), now=now or _utc_now())
    return age is not None and CACHE_TTL_SECONDS < age <= STALE_MAX_SECONDS


# ---------------------------------------------------------------------------
# Unified effective weather view
# ---------------------------------------------------------------------------


def _override_snapshot(override: Mapping[str, Any]) -> dict[str, Any]:
    condition = str(override.get("condition") or UNKNOWN)
    weather_code = override.get("weather_code")
    temperature = override.get("temperature_c")
    feels_like = override.get("feels_like_c")
    if feels_like is None:
        feels_like = temperature
    timestamp = utc_now_iso()
    return {
        "provider": "override",
        "observed_at": timestamp,
        "fetched_at": timestamp,
        "label": str(override.get("label") or ""),
        "condition": condition,
        "current": {
            "weather_code": weather_code,
            "temperature_c": temperature,
            "feels_like_c": feels_like,
            "is_day": override.get("is_day"),
        },
        "today": {},
        "location": {},
    }


def _virtual_view(local_date: str | None) -> dict[str, Any]:
    return {
        "mode": "virtual",
        "text": "",
        "weather_code": None,
        "is_day": None,
        "condition": UNKNOWN,
        "temperature_c": None,
        "feels_like_c": None,
        "today": {},
        "snapshot": None,
        "is_fresh": False,
        "override": {},
        "fetched_at": "",
        "observed_at": "",
        "location": {},
        "last_error": "",
        "local_date": local_date or "",
    }


async def get_effective_weather_view(
    db: Database,
    *,
    local_date: str | None = None,
    allow_refresh: bool = False,
) -> dict[str, Any]:
    """Single entry point used by composers: real observation, override, or nothing."""
    config = await get_weather_config(db)
    if not config.get("enabled"):
        return _virtual_view(local_date)
    now = _utc_now()
    override = active_override(config, now=now)
    base = _virtual_view(local_date)
    key = location_key(config["location"])
    row = await _read_cache_row(db, key) if key else None
    snapshot = _row_to_snapshot(row)
    last_error = str(row["last_error_at"] or "") if row is not None else ""

    if override:
        view = dict(base)
        effective = _override_snapshot(override)
        effective["location"] = dict(config["location"])
        view.update(
            {
                "mode": "override",
                "snapshot": effective,
                "observed_at": effective["observed_at"],
                "fetched_at": effective["fetched_at"],
                "override": override,
                "condition": effective["condition"],
                **effective["current"],
                "location": dict(config["location"]),
                "last_error": last_error,
                "text": format_short_weather_label(effective),
                "is_fresh": True,
            }
        )
        return view

    if snapshot is not None:
        age = _age_seconds(snapshot.get("fetched_at"), now=now)
        if age is not None and age > STALE_MAX_SECONDS:
            snapshot = None

    if snapshot is None and allow_refresh and key:
        await get_weather_snapshot(db, allow_refresh=True)
        # Re-read after the network wait: the station, override or master switch may have changed.
        return await get_effective_weather_view(db, local_date=local_date, allow_refresh=False)

    if snapshot is None:
        view = dict(base)
        view["location"] = dict(config["location"])
        view["last_error"] = last_error
        return view

    current = snapshot.get("current") or {}
    today = snapshot.get("today") or {}
    is_fresh = snapshot_is_fresh(snapshot, now=now)
    view = dict(base)
    view.update(
        {
            "mode": "real",
            "snapshot": snapshot,
            "condition": str(snapshot.get("condition") or normalize_wmo_code(current.get("weather_code")).condition),
            "weather_code": current.get("weather_code"),
            "temperature_c": current.get("temperature_c"),
            "feels_like_c": current.get("feels_like_c"),
            "is_day": current.get("is_day"),
            "today": today,
            "is_fresh": is_fresh,
            "fetched_at": str(snapshot.get("fetched_at") or ""),
            "observed_at": str(snapshot.get("observed_at") or ""),
            "location": dict(snapshot.get("location") or config["location"]),
            "last_error": last_error,
            "text": format_short_weather_label(snapshot),
        }
    )
    view["snapshot"] = dict(snapshot)
    view["snapshot"].setdefault("condition", view["condition"])
    return view


def describe_condition(condition: str | None) -> str:
    return condition_label_zh(condition)


__all__ = [
    "CACHE_TTL_SECONDS",
    "DEFAULT_PROVIDER",
    "DEFAULT_TIMEZONE",
    "FAILURE_BACKOFF_MAX_SECONDS",
    "FAILURE_BACKOFF_MIN_SECONDS",
    "MAX_TEMPERATURE_C",
    "MIN_TEMPERATURE_C",
    "MODES",
    "STALE_MAX_SECONDS",
    "WEATHER_CONFIG_KEY",
    "active_override",
    "clear_weather_override",
    "default_location",
    "default_weather_config",
    "describe_condition",
    "get_effective_weather_view",
    "get_weather_config",
    "get_weather_snapshot",
    "location_key",
    "normalize_weather_config",
    "refresh_weather_if_due",
    "reset_weather_runtime_state",
    "save_weather_config",
    "set_weather_override",
    "snapshot_is_fresh",
    "snapshot_is_stale",
]
