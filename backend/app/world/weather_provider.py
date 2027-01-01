"""Open-Meteo weather provider: fixed endpoints, hard response caps, no redirects.

Security posture mirrors the reference implementation: the only hosts ever contacted are
the two hard-coded Open-Meteo URLs, redirects are refused, every response is bounded to
``MAX_RESPONSE_BYTES``, and every request carries a 5 second timeout. Nothing here touches
the database.
"""

from __future__ import annotations

import asyncio
import json
import logging
import zlib
from datetime import datetime, timezone
from typing import Any, Mapping

import httpx

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DEFAULT_TIMEOUT_SECONDS = 5.0
TOTAL_REQUEST_TIMEOUT_SECONDS = 5.0
MAX_RESPONSE_BYTES = 512 * 1024
DEFAULT_TIMEZONE = "Asia/Shanghai"
MAX_HOURLY_POINTS = 48

_CURRENT_FIELDS = (
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "weather_code",
    "wind_speed_10m",
    "precipitation",
    "is_day",
)
_HOURLY_FIELDS = (
    "temperature_2m",
    "apparent_temperature",
    "weather_code",
    "precipitation_probability",
    "wind_speed_10m",
)

# Local-hour windows used to summarize the day into morning/noon/evening/night feels-like.
_SLOT_HOURS: dict[str, range] = {
    "morning_feels_c": range(6, 10),
    "noon_feels_c": range(11, 15),
    "evening_feels_c": range(17, 21),
    "night_feels_c": range(21, 24),
}


class WeatherProviderError(RuntimeError):
    """Raised when the upstream provider is unreachable, malformed or over the size cap."""

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _timestamp(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()
    return None


def _iso(value: float | None) -> str:
    if value is None:
        return ""
    return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()


def _col(raw: Mapping[str, Any], name: str) -> list[Any]:
    value = raw.get(name)
    return list(value) if isinstance(value, list) else []


def _at(column: list[Any], index: int) -> Any:
    return column[index] if 0 <= index < len(column) else None


def _slice_hourly(raw: Mapping[str, Any], *, day_start_ts: float) -> list[dict[str, Any]]:
    """Return up to 48 trimmed hourly points starting at the local day that contains ``day_start_ts``.

    The first point is local midnight of the forecast's first day, so the slice must keep
    the whole today window (not just the hours after "now") for the daily summary.
    """
    times = _col(raw, "time")
    if not times:
        return []
    columns = {name: _col(raw, name) for name in _HOURLY_FIELDS}
    points: list[dict[str, Any]] = []
    for index, raw_time in enumerate(times):
        ts = _timestamp(raw_time)
        if ts is None or ts < day_start_ts:
            continue
        points.append(
            {
                "time": _iso(ts),
                "timestamp": int(ts),
                "temperature_c": _num(_at(columns["temperature_2m"], index)),
                "feels_like_c": _num(_at(columns["apparent_temperature"], index)),
                "weather_code": _int(_at(columns["weather_code"], index)),
                "precipitation_probability_pct": _num(
                    _at(columns["precipitation_probability"], index)
                ),
                "wind_kmh": _num(_at(columns["wind_speed_10m"], index)),
            }
        )
        if len(points) >= MAX_HOURLY_POINTS:
            break
    return points


def _slot_average(
    points: list[dict[str, Any]],
    *,
    local_hour_of: Any,
    hours: range,
) -> float | None:
    """Average the feels-like temperature of the points whose local hour falls in ``hours``."""
    values: list[float] = []
    for point in points:
        hour = local_hour_of(point)
        if hour is None or hour not in hours:
            continue
        feels = point.get("feels_like_c")
        if isinstance(feels, (int, float)) and not isinstance(feels, bool):
            values.append(float(feels))
    if not values:
        return None
    return round(sum(values) / len(values), 1)


def parse_open_meteo_payload(
    raw: Mapping[str, Any],
    location: Mapping[str, Any] | None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Parse an Open-Meteo ``/v1/forecast`` payload into the canonical snapshot dict.

    Pure function: no network, no clock reads when ``now_utc`` is provided.
    """
    if not isinstance(raw, Mapping) or not isinstance(raw.get("current"), Mapping) or not raw["current"]:
        raise WeatherProviderError("Open-Meteo payload missing `current`")

    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now_ts = now.timestamp()
    offset_seconds = int(_num(raw.get("utc_offset_seconds")) or 0)

    current_raw = raw["current"]
    observed_ts = _timestamp(current_raw.get("time")) or now_ts

    weather_code = _int(current_raw.get("weather_code"))
    temperature = _num(current_raw.get("temperature_2m"))
    feels_like = _num(current_raw.get("apparent_temperature"))
    wind = _num(current_raw.get("wind_speed_10m"))
    humidity = _num(current_raw.get("relative_humidity_2m"))
    precipitation = _num(current_raw.get("precipitation"))
    is_day_raw = current_raw.get("is_day")
    is_day = bool(_int(is_day_raw)) if is_day_raw is not None else None

    today_day_start = int((observed_ts + offset_seconds) // 86400) * 86400 - offset_seconds
    hourly_raw = raw.get("hourly")
    hourly = _slice_hourly(hourly_raw, day_start_ts=today_day_start) if isinstance(hourly_raw, Mapping) else []

    def _local_hour(point: Mapping[str, Any]) -> int | None:
        ts = point.get("timestamp")
        if not isinstance(ts, (int, float)):
            return None
        return int(((float(ts) + offset_seconds) % 86400) // 3600)

    # Today's local-day window, expressed as UTC timestamps.
    today_day_end = today_day_start + 86400
    today_points = [
        point
        for point in hourly
        if isinstance(point.get("timestamp"), (int, float))
        and today_day_start <= int(point["timestamp"]) < today_day_end
    ]
    temps = [
        float(point["temperature_c"])
        for point in today_points
        if isinstance(point.get("temperature_c"), (int, float))
        and not isinstance(point.get("temperature_c"), bool)
    ]
    if not temps:
        raw_daily_min = _num((raw.get("daily") or {}).get("temperature_2m_min", [None])[0])
        raw_daily_max = _num((raw.get("daily") or {}).get("temperature_2m_max", [None])[0])
        temps = [value for value in (raw_daily_min, raw_daily_max) if value is not None]

    min_c = round(min(temps), 1) if temps else None
    max_c = round(max(temps), 1) if temps else None
    range_c = round(max_c - min_c, 1) if min_c is not None and max_c is not None else None

    probs = [
        float(point["precipitation_probability_pct"])
        for point in today_points
        if isinstance(point.get("precipitation_probability_pct"), (int, float))
        and not isinstance(point.get("precipitation_probability_pct"), bool)
    ]
    peak_rain = round(max(probs)) if probs else None
    next_two_h = [
        point["precipitation_probability_pct"]
        for point in hourly
        if point["precipitation_probability_pct"] is not None
        and observed_ts <= point["timestamp"] < observed_ts + 7200
    ]
    next_two_rain = round(max(next_two_h)) if next_two_h else None

    today = {
        "min_c": min_c,
        "max_c": max_c,
        "range_c": range_c,
        "morning_feels_c": _slot_average(today_points, local_hour_of=_local_hour, hours=_SLOT_HOURS["morning_feels_c"]),
        "noon_feels_c": _slot_average(today_points, local_hour_of=_local_hour, hours=_SLOT_HOURS["noon_feels_c"]),
        "evening_feels_c": _slot_average(today_points, local_hour_of=_local_hour, hours=_SLOT_HOURS["evening_feels_c"]),
        "night_feels_c": _slot_average(today_points, local_hour_of=_local_hour, hours=_SLOT_HOURS["night_feels_c"]),
        "peak_rain_probability_pct": peak_rain,
        "next_2h_rain_probability_pct": next_two_rain,
    }

    loc = dict(location or {})
    timezone_name = str(loc.get("timezone") or DEFAULT_TIMEZONE)

    return {
        "provider": "open_meteo",
        "location": {
            "name": str(loc.get("name") or ""),
            "admin1": str(loc.get("admin1") or ""),
            "country": str(loc.get("country") or ""),
            "latitude": _num(loc.get("latitude")),
            "longitude": _num(loc.get("longitude")),
            "timezone": timezone_name,
        },
        "observed_at": _iso(observed_ts),
        "observed_ts": int(observed_ts),
        "fetched_at": _iso(now_ts),
        "utc_offset_seconds": offset_seconds,
        "timezone": timezone_name,
        "current": {
            "temperature_c": temperature,
            "feels_like_c": feels_like,
            "relative_humidity_pct": humidity,
            "weather_code": weather_code,
            "wind_kmh": wind,
            "precipitation_mm": precipitation,
            "is_day": is_day,
        },
        "today": today,
        "hourly": hourly,
    }


def snapshot_observed_at(snapshot: Mapping[str, Any] | None) -> str:
    if not isinstance(snapshot, Mapping):
        return ""
    return str(snapshot.get("observed_at") or "")


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


def _omit_weather_request_log(record: logging.LogRecord) -> bool:
    # HTTPX emits request.url (including coordinates) at INFO before returning the response.
    # Limit filtering to the two provider endpoints, including requests via injected clients.
    return not any(
        isinstance(arg, httpx.URL) and str(arg).partition("?")[0] in (FORECAST_URL, GEOCODING_URL)
        for arg in record.args or ()
    )


logging.getLogger("httpx").addFilter(_omit_weather_request_log)


def _new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=DEFAULT_TIMEOUT_SECONDS,
        headers={"Accept-Encoding": "identity"},
        follow_redirects=False,
    )


async def _get_json(client: httpx.AsyncClient, url: str, params: Mapping[str, Any]) -> Any:
    async def request() -> Any:
        async with client.stream("GET", url, params=dict(params), follow_redirects=False) as response:
            status = response.status_code
            if status != 200:
                raise WeatherProviderError(f"Open-Meteo 返回非 200 状态码：{status}", status_code=status)
            declared = response.headers.get("content-length")
            if declared is not None:
                if not declared.isascii() or not declared.isdecimal():
                    raise WeatherProviderError("Open-Meteo 响应长度无效", status_code=status)
                if len(declared) > 20 or int(declared) > MAX_RESPONSE_BYTES:
                    raise WeatherProviderError("Open-Meteo 响应体超过 512 KB 上限", status_code=status)
            enc = response.headers.get("content-encoding", "").strip().lower()
            read_raw = getattr(response, "aiter_raw", None)
            decoder = None
            if enc in ("", "identity"):
                chunks = (read_raw or response.aiter_bytes)()
            elif enc in ("gzip", "deflate") and read_raw is not None:
                chunks = read_raw()
                decoder = zlib.decompressobj(16 + zlib.MAX_WBITS if enc == "gzip" else zlib.MAX_WBITS)
            else:
                raise WeatherProviderError("Open-Meteo 响应编码不受支持", status_code=status)

            body = bytearray()
            raw_size = 0
            async for chunk in chunks:
                raw_size += len(chunk)
                if raw_size > MAX_RESPONSE_BYTES:
                    raise WeatherProviderError("Open-Meteo 响应体超过 512 KB 上限", status_code=status)
                if decoder is not None:
                    remaining = MAX_RESPONSE_BYTES - len(body)
                    try:
                        chunk = decoder.decompress(chunk, max_length=remaining + 1)
                    except zlib.error as exc:
                        raise WeatherProviderError("Open-Meteo 压缩响应无效", status_code=status) from exc
                    if len(chunk) > remaining:
                        raise WeatherProviderError("Open-Meteo 响应体超过 512 KB 上限", status_code=status)
                    if decoder.unused_data:
                        raise WeatherProviderError("Open-Meteo 压缩响应含多余数据", status_code=status)
                body.extend(chunk)
            if decoder is not None and not decoder.eof:
                raise WeatherProviderError("Open-Meteo 压缩响应不完整", status_code=status)
            try:
                return json.loads(body)
            except ValueError as exc:
                raise WeatherProviderError("Open-Meteo 响应不是合法 JSON", status_code=status) from exc

    try:
        return await asyncio.wait_for(request(), timeout=TOTAL_REQUEST_TIMEOUT_SECONDS)
    except asyncio.TimeoutError as exc:
        raise WeatherProviderError("Open-Meteo 请求超时") from exc


async def search_cities(
    query: str,
    *,
    language: str = "zh",
    count: int = 8,
    http_client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]]:
    """Resolve a city name to candidate locations through the fixed geocoding endpoint."""
    cleaned = str(query or "").strip()
    if not cleaned:
        return []
    safe_count = max(1, min(int(count or 8), 20))
    params = {"name": cleaned, "count": safe_count, "language": language, "format": "json"}

    owned: httpx.AsyncClient | None = None
    client = http_client
    if client is None or getattr(client, "is_closed", False):
        owned = _new_client()
        client = owned
    try:
        payload = await _get_json(client, GEOCODING_URL, params)
    except httpx.HTTPError as exc:
        raise WeatherProviderError(f"城市检索失败：{type(exc).__name__}") from exc
    finally:
        if owned is not None:
            await owned.aclose()

    results = payload.get("results") if isinstance(payload, Mapping) else None
    if not isinstance(results, list):
        return []

    candidates: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, Mapping):
            continue
        latitude = _num(item.get("latitude"))
        longitude = _num(item.get("longitude"))
        if latitude is None or longitude is None:
            continue
        candidates.append(
            {
                "name": str(item.get("name") or ""),
                "admin1": str(item.get("admin1") or ""),
                "country": str(item.get("country") or ""),
                "latitude": latitude,
                "longitude": longitude,
                "timezone": str(item.get("timezone") or DEFAULT_TIMEZONE),
                "population": _num(item.get("population")) or 0,
            }
        )
    candidates.sort(key=lambda item: (-float(item.get("population") or 0.0), item["name"]))
    return candidates


async def fetch_open_meteo_snapshot(
    location: Mapping[str, Any],
    *,
    http_client: httpx.AsyncClient | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fetch + parse a single Open-Meteo forecast call for ``location``."""
    latitude = _num((location or {}).get("latitude"))
    longitude = _num((location or {}).get("longitude"))
    if latitude is None or longitude is None:
        raise WeatherProviderError("缺少有效经纬度，无法查询实况天气")
    timezone_name = str((location or {}).get("timezone") or DEFAULT_TIMEZONE)

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": ",".join(_CURRENT_FIELDS),
        "hourly": ",".join(_HOURLY_FIELDS),
        "forecast_days": 2,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "timeformat": "unixtime",
        "timezone": timezone_name,
    }

    owned: httpx.AsyncClient | None = None
    client = http_client
    if client is None or getattr(client, "is_closed", False):
        owned = _new_client()
        client = owned
    try:
        payload = await _get_json(client, FORECAST_URL, params)
    except httpx.HTTPError as exc:
        raise WeatherProviderError(f"天气实况请求失败：{type(exc).__name__}") from exc
    finally:
        if owned is not None:
            await owned.aclose()

    return parse_open_meteo_payload(payload, location, now_utc=now_utc)


__all__ = [
    "DEFAULT_TIMEZONE",
    "FORECAST_URL",
    "GEOCODING_URL",
    "MAX_RESPONSE_BYTES",
    "TOTAL_REQUEST_TIMEOUT_SECONDS",
    "WeatherProviderError",
    "fetch_open_meteo_snapshot",
    "parse_open_meteo_payload",
    "search_cities",
    "snapshot_observed_at",
]
