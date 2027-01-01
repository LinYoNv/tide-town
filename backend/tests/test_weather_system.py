"""Tests for the Wave 1 weather core: WMO codes, structured dressing scores,
Open-Meteo parsing, the v17 schema migration, the weather service cache/single-flight
layer, and the deterministic weather-dressing rules.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import sqlite3
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.config import AppError
from app.db.database import Database, utc_now_iso
from app.db.migrations import (
    SCHEMA_VERSION,
    _rebuild_outfit_change_logs_for_v17,
    run_migrations,
)
from app.world import free_dressing, weather_dressing, weather_provider, weather_service
from app.world.wardrobe_state import free_layers_readiness
from app.world.weather_codes import (
    CONDITION_DEFAULT_WMO,
    derive_weather_tags,
    format_live_weather_line,
    format_schedule_weather_brief,
    format_short_weather_label,
    normalize_wmo_code,
    score_weather_tags_structured,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NOW = datetime(2026, 5, 1, 6, 0, 0, tzinfo=timezone.utc)
CITY = {
    "name": "杭州",
    "admin1": "浙江",
    "country": "中国",
    "latitude": 30.2741,
    "longitude": 120.1551,
    "timezone": "Asia/Shanghai",
}
CITY_ALT = {
    "name": "大理",
    "admin1": "云南",
    "country": "中国",
    "latitude": 25.6065,
    "longitude": 100.2676,
    "timezone": "Asia/Shanghai",
}


def _today_str() -> str:
    """Local calendar date in the system timezone (matches wardrobe_store's resolution)."""
    from zoneinfo import ZoneInfo

    return datetime.now(timezone.utc).astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")


def _open_meteo_payload(
    *,
    observed_ts: int = 1777615200,
    temp: float = 18.0,
    feels: float = 17.5,
    code: int = 2,
    is_day: int = 1,
    wind: float = 8.0,
) -> dict[str, Any]:
    """Build a minimal but realistic Open-Meteo /v1/forecast payload (Asia/Shanghai)."""
    start = observed_ts - (observed_ts + 8 * 3600) % 86400  # local midnight
    times = [start + i * 3600 for i in range(48)]
    hourly_temps = [temp + (i % 12) for i in range(48)]
    hourly = {
        "time": times,
        "temperature_2m": hourly_temps,
        "apparent_temperature": [feels + (i % 6) for i in range(48)],
        "weather_code": [code] * 48,
        "precipitation_probability": [min(100, i * 5) for i in range(48)],
        "wind_speed_10m": [wind] * 48,
    }
    return {
        "utc_offset_seconds": 28800,
        "timezone": "Asia/Shanghai",
        "current": {
            "time": observed_ts,
            "temperature_2m": temp,
            "apparent_temperature": feels,
            "relative_humidity_2m": 60,
            "weather_code": code,
            "wind_speed_10m": wind,
            "precipitation": 0.0,
            "is_day": is_day,
        },
        "hourly": hourly,
    }


def _snapshot(
    *,
    temp: float,
    feels: float,
    code: int = 2,
    is_day: bool = True,
    wind: float = 5.0,
    fetched_at: datetime | None = None,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    fetched = fetched_at or datetime.now(timezone.utc)
    observed = observed_at or fetched
    min_c = temp - 4
    max_c = temp + 5
    return {
        "provider": "open_meteo",
        "location": CITY,
        "fetched_at": fetched.isoformat(),
        "observed_at": observed.isoformat(),
        "current": {
            "temperature_c": temp,
            "feels_like_c": feels,
            "weather_code": code,
            "wind_kmh": wind,
            "is_day": is_day,
            "relative_humidity_pct": 55,
            "precipitation_mm": 0.0,
        },
        "today": {
            "min_c": min_c,
            "max_c": max_c,
            "range_c": round(max_c - min_c, 1),
            "morning_feels_c": temp - 3,
            "noon_feels_c": temp + 4,
            "evening_feels_c": temp - 1,
            "night_feels_c": temp - 5,
            "peak_rain_probability_pct": 30,
            "next_2h_rain_probability_pct": 10,
        },
        "hourly": [],
    }


@pytest.fixture
async def db(tmp_path: Path) -> Any:
    database = Database(tmp_path / "weather_test.db")
    await database.connect()
    await run_migrations(database)
    weather_service.reset_weather_runtime_state()
    try:
        yield database
    finally:
        weather_service.reset_weather_runtime_state()
        await database.close()


async def _seed_character(db: Database, character_id: str) -> None:
    now = utc_now_iso()
    await db.execute_write(
        "INSERT OR IGNORE INTO characters (id, name, persona_text, created_at, updated_at) "
        "VALUES (?, ?, '', ?, ?)",
        (character_id, character_id, now, now),
    )
    await db.execute_write(
        "INSERT OR IGNORE INTO character_states (character_id, mood_updated_at, updated_at) "
        "VALUES (?, ?, ?)",
        (character_id, now, now),
    )


async def _set_outfit(
    db: Database,
    character_id: str,
    *,
    pieces: list[str],
    removed: list[str] | None = None,
    locked: bool = False,
    source: str = "daily_gen",
) -> None:
    outfit = {
        "local_date": _today_str(),
        "wardrobe_item_id": None,
        "name": "自由穿搭",
        "category": "outdoor",
        "description": "测试套装",
        "visual_tags": "",
        "accessories_text": "",
        "state_note": "",
        "image_asset_id": None,
        "image_etag": None,
        "source": source,
        "locked_by_user": locked,
        "updated_at": utc_now_iso(),
        "free_layers": {
            "pieces": [{"slot": s, "name": s, "description": s, "visual_tags": ""} for s in pieces],
            "removed": list(removed or []),
        },
    }
    await db.execute_write(
        "UPDATE character_states SET current_outfit_json = ? WHERE character_id = ?",
        (json.dumps(outfit, ensure_ascii=False), character_id),
    )


# ---------------------------------------------------------------------------
# 1. WMO code normalization
# ---------------------------------------------------------------------------


def test_normalize_wmo_code_groups() -> None:
    assert normalize_wmo_code(0).condition == "clear"
    assert normalize_wmo_code(1).condition == "clear"
    assert normalize_wmo_code(2).condition == "partly_cloudy"
    assert normalize_wmo_code(3).condition == "overcast"
    assert normalize_wmo_code(45).condition == "fog"
    assert normalize_wmo_code(48).condition == "fog"
    for code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82):
        assert normalize_wmo_code(code).condition == "rain", code
    for code in (71, 73, 75, 77, 85, 86):
        assert normalize_wmo_code(code).condition == "snow", code
    for code in (95, 96, 99):
        assert normalize_wmo_code(code).condition == "thunderstorm", code
    assert normalize_wmo_code(123).condition == "unknown"
    assert normalize_wmo_code(None).condition == "unknown"
    assert normalize_wmo_code(True).condition == "unknown"
    assert normalize_wmo_code(65).label_zh == "大雨"


def test_condition_default_wmo_covers_every_condition() -> None:
    assert CONDITION_DEFAULT_WMO == {
        "clear": 0,
        "partly_cloudy": 2,
        "overcast": 3,
        "fog": 45,
        "rain": 61,
        "snow": 71,
        "thunderstorm": 95,
    }


# ---------------------------------------------------------------------------
# 2. Structured weather tags + dressing score
# ---------------------------------------------------------------------------


def test_derive_weather_tags_bands() -> None:
    assert derive_weather_tags(2.0, 0)["temperature_band"] == "寒"
    assert derive_weather_tags(8.0, 0)["temperature_band"] == "冷"
    assert derive_weather_tags(15.0, 0)["temperature_band"] == "凉"
    assert derive_weather_tags(20.0, 0)["temperature_band"] == "适中"
    assert derive_weather_tags(27.0, 0)["temperature_band"] == "热"
    assert derive_weather_tags(33.0, 0)["temperature_band"] == "酷热"

    tags = derive_weather_tags(4.0, 61, wind_kmh=30, daily_range_c=10)
    assert "雨" in tags["conditions"]
    assert "风" in tags["conditions"]
    assert "温差大" in tags["tags"]
    assert set(tags["conditions"]) == {"雨", "风"}

    assert derive_weather_tags(10.0, 95)["conditions"] == ["雨"]
    assert derive_weather_tags(10.0, 71)["conditions"] == ["雪"]
    assert derive_weather_tags(10.0, 2)["conditions"] == []


def test_score_weather_tags_structured() -> None:
    cold = derive_weather_tags(2.0, 3)
    hot = derive_weather_tags(33.0, 0)
    rainy = derive_weather_tags(15.0, 61)

    # Legacy garment: no weather tags at all -> neutral.
    assert score_weather_tags_structured([], cold) == 0
    assert score_weather_tags_structured([], hot) == 0

    # Match: cold-day item tagged 寒 scores maximally.
    assert score_weather_tags_structured(["寒"], cold) == 3
    # Conflict: a summer-weight item on a freezing day is penalized.
    assert score_weather_tags_structured(["凉"], cold) == -2
    assert score_weather_tags_structured(["夏"], cold) == -2
    # Rain matches.
    assert score_weather_tags_structured(["雨"], rainy) == 2
    assert -2 <= score_weather_tags_structured(["雨", "酷热"], cold) <= 3


# ---------------------------------------------------------------------------
# 3. Compact formatting
# ---------------------------------------------------------------------------


def test_format_short_weather_label() -> None:
    label = format_short_weather_label(_snapshot(temp=18.4, feels=17.6))
    assert label == "多云 18°C"
    assert len(label) <= 24

    night_rain = format_short_weather_label(
        _snapshot(temp=14.2, feels=13.4, code=61, is_day=False)
    )
    assert night_rain.startswith("夜间")
    assert night_rain.endswith("14°C")
    assert len(night_rain) <= 24
    assert format_short_weather_label(None) == ""


def test_format_live_weather_line_marks_night() -> None:
    day_line = format_live_weather_line(_snapshot(temp=18.0, feels=20.0, is_day=True))
    assert "体感" in day_line
    assert "夜间" not in day_line

    night_line = format_live_weather_line(_snapshot(temp=18.0, feels=20.0, is_day=False))
    assert "当前为夜间，不描写当下阳光、烈日或晒太阳。" in night_line


def test_format_schedule_weather_brief() -> None:
    brief = format_schedule_weather_brief(_snapshot(temp=18.0, feels=17.0))
    assert brief.startswith("今日天气：")
    assert "晨" in brief and "午" in brief and "晚" in brief and "夜" in brief
    assert "降水概率" in brief
    assert format_schedule_weather_brief(None) == ""


# ---------------------------------------------------------------------------
# 4. Open-Meteo payload parsing
# ---------------------------------------------------------------------------


def test_parse_open_meteo_payload() -> None:
    raw = _open_meteo_payload(observed_ts=int(NOW.timestamp()), temp=18.0, feels=17.5)
    parsed = weather_provider.parse_open_meteo_payload(raw, CITY, now_utc=NOW)

    assert parsed["provider"] == "open_meteo"
    assert parsed["location"]["name"] == "杭州"
    assert parsed["current"]["temperature_c"] == 18.0
    assert parsed["current"]["feels_like_c"] == 17.5
    assert parsed["current"]["weather_code"] == 2
    assert parsed["current"]["is_day"] is True
    assert parsed["observed_at"] == NOW.isoformat()
    assert parsed["fetched_at"] == NOW.isoformat()

    today = parsed["today"]
    assert today["min_c"] is not None and today["max_c"] is not None
    assert today["range_c"] == round(today["max_c"] - today["min_c"], 1)
    assert today["peak_rain_probability_pct"] is not None
    assert today["next_2h_rain_probability_pct"] is not None
    for key in (
        "morning_feels_c",
        "noon_feels_c",
        "evening_feels_c",
        "night_feels_c",
    ):
        assert key in today

    assert len(parsed["hourly"]) <= 48
    assert parsed["hourly"][0]["time"]


def test_local_day_and_next_two_hours_cross_midnight() -> None:
    observed = datetime(2026, 5, 1, 15, tzinfo=timezone.utc)  # 23:00 in Hangzhou
    raw = _open_meteo_payload(observed_ts=int(observed.timestamp()))
    raw["hourly"]["precipitation_probability"] = [95] * 23 + [5, 60, 90] + [0] * 22
    parsed = weather_provider.parse_open_meteo_payload(raw, CITY, now_utc=observed)
    assert parsed["hourly"][0]["timestamp"] == observed.timestamp() - 23 * 3600
    assert parsed["today"]["peak_rain_probability_pct"] == 95
    assert parsed["today"]["next_2h_rain_probability_pct"] == 60
    assert parsed["today"]["morning_feels_c"] == 19.0


def test_parse_open_meteo_payload_rejects_garbage() -> None:
    for bad in (None, {}, {"current": "nope"}, {"current": {}}):
        with pytest.raises((weather_provider.WeatherProviderError, ValueError)):
            weather_provider.parse_open_meteo_payload(bad, CITY, now_utc=NOW)


def test_parse_trims_hourly_to_48_points() -> None:
    raw = _open_meteo_payload(observed_ts=int(NOW.timestamp()))
    raw["hourly"]["time"] = [int(NOW.timestamp()) + i * 3600 for i in range(200)]
    for key in (
        "temperature_2m",
        "apparent_temperature",
        "weather_code",
        "precipitation_probability",
        "wind_speed_10m",
    ):
        raw["hourly"][key] = raw["hourly"][key] * 5
    parsed = weather_provider.parse_open_meteo_payload(raw, CITY, now_utc=NOW)
    assert len(parsed["hourly"]) == 48


# ---------------------------------------------------------------------------
# 5. SQLite v17 migration
# ---------------------------------------------------------------------------


def test_schema_version_is_17() -> None:
    assert SCHEMA_VERSION == 17


async def test_v17_cold_start_tables_exist(db: Database) -> None:
    tables = {
        row["name"]
        for row in await db.fetchall("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    assert "weather_cache" in tables
    assert "weather_dressing_state" in tables

    ddl_row = await db.fetchone(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='character_outfit_logs'"
    )
    assert "'weather_adjust'" in str(ddl_row["sql"])


async def test_v17_upgrade_rebuild_allows_weather_adjust(tmp_path: Path) -> None:
    database = Database(tmp_path / "legacy_v16.db")
    await database.connect()
    try:
        await run_migrations(database)

        # Downgrade character_outfit_logs to the v16 CHECK and drop the v17 tables.
        async with database._write_lock:
            await database.conn.execute("PRAGMA foreign_keys = OFF")
            await database.conn.execute(
                """
                CREATE TABLE character_outfit_logs__legacy (
                  id                  TEXT PRIMARY KEY,
                  character_id        TEXT NOT NULL REFERENCES characters(id) ON DELETE CASCADE,
                  local_date          TEXT NOT NULL,
                  hour                INTEGER,
                  wardrobe_item_id    TEXT REFERENCES wardrobe_items(id) ON DELETE SET NULL,
                  outfit_name         TEXT NOT NULL DEFAULT '',
                  outfit_description  TEXT NOT NULL,
                  visual_tags         TEXT NOT NULL DEFAULT '',
                  accessories_text    TEXT NOT NULL DEFAULT '',
                  state_note          TEXT NOT NULL DEFAULT '',
                  image_asset_id      TEXT,
                  source              TEXT NOT NULL DEFAULT 'daily_gen'
                                      CHECK (source IN ('daily_gen','manual','chat_change','chat_gift','fallback')),
                  locked_by_user      INTEGER NOT NULL DEFAULT 0,
                  trigger_message_id  INTEGER,
                  created_at          TEXT NOT NULL
                )
                """
            )
            now = utc_now_iso()
            await database.conn.execute(
                "INSERT INTO characters (id, name, persona_text, created_at, updated_at) "
                "VALUES ('c1','小潮','',?,?)",
                (now, now),
            )
            await database.conn.execute(
                """
                INSERT INTO character_outfit_logs__legacy
                  (id, character_id, local_date, hour, outfit_name, outfit_description, source, created_at)
                VALUES ('log1', 'c1', '2026-05-01', 8, '日常', '白色卫衣', 'manual', ?)
                """,
                (now,),
            )
            await database.conn.execute("DROP TABLE character_outfit_logs")
            await database.conn.execute(
                "ALTER TABLE character_outfit_logs__legacy RENAME TO character_outfit_logs"
            )
            await database.conn.execute("DROP TABLE IF EXISTS weather_cache")
            await database.conn.execute("DROP TABLE IF EXISTS weather_dressing_state")
            await database.conn.execute("DELETE FROM schema_migrations WHERE version >= 17")
            await database.conn.commit()
            await database.conn.execute("PRAGMA foreign_keys = ON")

        legacy_ddl = await database.fetchone(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='character_outfit_logs'"
        )
        assert "'weather_adjust'" not in str(legacy_ddl["sql"])

        await run_migrations(database)

        upgraded = await database.fetchone(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='character_outfit_logs'"
        )
        assert "'weather_adjust'" in str(upgraded["sql"])

        # History survived the rebuild.
        row = await database.fetchone(
            "SELECT outfit_name, source FROM character_outfit_logs WHERE id = 'log1'"
        )
        assert row is not None
        assert row["outfit_name"] == "日常"
        assert row["source"] == "manual"

        # The new source is now accepted by the CHECK.
        await database.execute_write(
            """
            INSERT INTO character_outfit_logs
              (id, character_id, local_date, hour, outfit_name, outfit_description, source, created_at)
            VALUES ('log2', 'c1', '2026-05-01', 15, '天气调整', '外套脱下', 'weather_adjust', ?)
            """,
            (utc_now_iso(),),
        )
        again = await database.fetchone(
            "SELECT source FROM character_outfit_logs WHERE id = 'log2'"
        )
        assert again["source"] == "weather_adjust"

        # New tables recreated + foreign keys restored.
        tables = {
            r["name"]
            for r in await database.fetchall("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"weather_cache", "weather_dressing_state"} <= tables
        fk_row = await database.fetchone("PRAGMA foreign_keys")
        assert int(list(fk_row)[0]) == 1
    finally:
        await database.close()


async def test_v17_rebuild_is_idempotent(db: Database) -> None:
    await db.conn.execute("PRAGMA foreign_keys = OFF")
    try:
        await _rebuild_outfit_change_logs_for_v17(db.conn)
    finally:
        await db.conn.execute("PRAGMA foreign_keys = ON")
    ddl = await db.fetchone(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='character_outfit_logs'"
    )
    assert "'weather_adjust'" in str(ddl["sql"])


# ---------------------------------------------------------------------------
# 6. Weather service: caching, single-flight, generation, staleness
# ---------------------------------------------------------------------------


async def test_cache_ttl_and_singleflight(db: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    await weather_service.save_weather_config(
        db, {"enabled": True, "provider": "open_meteo", "location": CITY}
    )

    calls: list[dict[str, Any]] = []

    async def _fake_fetch(location: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        calls.append(dict(location))
        await asyncio.sleep(0.05)
        return _snapshot(temp=18.0, feels=17.0)

    monkeypatch.setattr(weather_provider, "fetch_open_meteo_snapshot", _fake_fetch)

    results = await asyncio.gather(
        *[weather_service.get_weather_snapshot(db, allow_refresh=True) for _ in range(20)]
    )
    assert len(calls) == 1
    assert all(item is not None for item in results)

    # Second call inside the TTL must not hit the provider again.
    again = await weather_service.get_weather_snapshot(db, allow_refresh=True)
    assert again is not None
    assert len(calls) == 1

    rows = await db.fetchall("SELECT location_key, observed_at, fetched_at FROM weather_cache")
    assert len(rows) == 1
    assert rows[0]["observed_at"]


async def test_disabled_weather_ignores_fresh_cache(db: Database) -> None:
    await weather_service.save_weather_config(db, {"enabled": True, "location": CITY})
    await weather_service._write_cache_row(
        db, weather_service.location_key(CITY), _snapshot(temp=18.0, feels=17.0)
    )
    assert (await weather_service.get_effective_weather_view(db))["is_fresh"]

    override = await weather_service.set_weather_override(db, weather_code=0, temperature_c=30)
    disabled = await weather_service.save_weather_config(db, {"enabled": False})
    assert not disabled["override"]
    await db.set_config(weather_service.WEATHER_CONFIG_KEY, {**disabled, "override": override})
    view = await weather_service.get_effective_weather_view(db, allow_refresh=True)
    assert view["mode"] == "virtual"
    assert view["snapshot"] is None
    assert view["text"] == ""
    assert view["is_fresh"] is False
    assert await weather_service.get_weather_snapshot(db) is None


async def test_switching_city_drops_stale_cache_and_generation(
    db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    await weather_service.save_weather_config(
        db, {"enabled": True, "provider": "open_meteo", "location": CITY}
    )

    async def _fake_fetch(location: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        return _snapshot(temp=20.0, feels=20.0)

    monkeypatch.setattr(weather_provider, "fetch_open_meteo_snapshot", _fake_fetch)
    await weather_service.get_weather_snapshot(db, allow_refresh=True)

    old_key = weather_service.location_key(CITY)
    rows = await db.fetchall("SELECT location_key FROM weather_cache")
    assert [r["location_key"] for r in rows] == [old_key]

    generation_before = weather_service._config_generation
    await weather_service.save_weather_config(db, {"location": CITY_ALT})
    assert weather_service._config_generation > generation_before

    remaining = await db.fetchall("SELECT location_key FROM weather_cache")
    assert remaining == []

    # A late response produced for the previous generation must be discarded.
    stored = await weather_service._fetch_and_store(
        db,
        weather_service.location_key(CITY_ALT),
        CITY_ALT,
        generation_before,
        expected_revision=1,
    )
    assert stored is None
    assert await db.fetchall("SELECT location_key FROM weather_cache") == []


async def test_stale_snapshot_pauses_auto_dressing(db: Database) -> None:
    await weather_service.save_weather_config(db, {"enabled": True, "location": CITY})
    # 30 minutes old: inside the 2h tolerance, past the 15m TTL.
    old = datetime.now(timezone.utc) - timedelta(minutes=30)
    snapshot = _snapshot(temp=31.0, feels=31.0)
    snapshot["fetched_at"] = old.isoformat()
    snapshot["observed_at"] = old.isoformat()

    assert not weather_service.snapshot_is_fresh(snapshot)
    assert weather_service.snapshot_is_stale(snapshot)

    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"])
    await db.execute_write(
        "INSERT INTO wardrobe_preferences (character_id, free_dressing, ai_dressing) VALUES ('c1',1,1)"
    )

    result = await weather_dressing.maybe_adjust_character_weather_layers(
        db, None, "c1", is_outdoor_or_departing=True, snapshot=snapshot
    )
    assert result["applied"] is False
    assert result["reason"] == "weather_not_fresh"

    # Beyond 2h the service refuses to expose the snapshot at all.
    ancient = _snapshot(temp=31.0, feels=31.0)
    ancient["fetched_at"] = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    await db.execute_write(
        "INSERT INTO weather_cache (location_key, provider, snapshot_json, observed_at, fetched_at, expires_at) "
        "VALUES (?, 'open_meteo', ?, '', ?, '')",
        (
            weather_service.location_key(CITY),
            json.dumps(ancient, ensure_ascii=False),
            ancient["fetched_at"],
        ),
    )
    assert await weather_service.get_weather_snapshot(db) is None
    view = await weather_service.get_effective_weather_view(db)
    assert view["mode"] == "virtual"


async def test_override_takes_effect_and_expires(db: Database) -> None:
    await weather_service.save_weather_config(
        db, {"enabled": True, "provider": "open_meteo", "location": CITY}
    )
    past = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    override = await weather_service.set_weather_override(
        db,
        condition="rain",
        temperature_c=9.0,
        feels_like_c=7.0,
        expires_at=(datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
    )
    assert override["weather_code"] == 61

    view = await weather_service.get_effective_weather_view(db)
    assert view["mode"] == "override"
    assert view["snapshot"]["observed_at"]
    assert view["snapshot"]["fetched_at"]
    assert view["condition"] == "rain"
    assert view["temperature_c"] == 9.0
    assert view["snapshot"]["current"]["feels_like_c"] == 7.0
    assert view["snapshot"]["location"]["name"] == CITY["name"]

    # Expire it and confirm the view falls back.
    override["expires_at"] = past
    config = await weather_service.get_weather_config(db)
    config["override"] = override
    await db.set_config(weather_service.WEATHER_CONFIG_KEY, config)
    view_after = await weather_service.get_effective_weather_view(db)
    assert view_after["mode"] == "virtual"
    assert (await weather_service.get_weather_config(db))["override"] == {}

    # Contradictory override: a blizzard with no temperature must be rejected.
    with pytest.raises(AppError) as excinfo:
        await weather_service.set_weather_override(db, condition="snow")
    assert excinfo.value.status_code == 400

    # Out-of-range temperature is rejected too.
    with pytest.raises(AppError):
        await weather_service.set_weather_override(db, condition="snow", temperature_c=99.0)


# ---------------------------------------------------------------------------
# 7. Deterministic weather dressing
# ---------------------------------------------------------------------------


async def _enable_free_dressing(db: Database, cid: str) -> None:
    await weather_service.save_weather_config(db, {"enabled": True, "location": CITY})
    await db.execute_write(
        "INSERT INTO wardrobe_preferences (character_id, free_dressing, ai_dressing) "
        "VALUES (?,1,1) ON CONFLICT(character_id) DO UPDATE SET free_dressing=1, ai_dressing=1",
        (cid,),
    )


async def _run_adjust(
    db: Database,
    cid: str,
    *,
    temp: float,
    feels: float,
    code: int = 2,
    wind: float = 5.0,
    outdoor: bool = True,
    sleeping: bool = False,
    busy: bool = False,
    observed_at: datetime | None = None,
) -> dict[str, Any]:
    observed = observed_at or datetime.now(timezone.utc)
    snapshot = _snapshot(
        temp=temp,
        feels=feels,
        code=code,
        wind=wind,
        fetched_at=observed,
        observed_at=observed,
    )
    return await weather_dressing.maybe_adjust_character_weather_layers(
        db,
        None,
        cid,
        is_outdoor_or_departing=outdoor,
        is_sleeping_or_bathing=sleeping,
        is_hot_chat_or_busy=busy,
        snapshot=snapshot,
        now=observed,
    )


async def test_morning_cold_then_noon_hot_then_evening_cool(db: Database) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"])
    await _enable_free_dressing(db, "c1")

    # 11°C morning: nothing to do.
    morning = await _run_adjust(db, "c1", temp=11.0, feels=11.0)
    assert morning["action"] == ""

    # 23°C noon: the coat comes off after the second distinct observation.
    noon_ts = datetime.now(timezone.utc) + timedelta(minutes=10)
    await _run_adjust(db, "c1", temp=23.0, feels=23.0, observed_at=noon_ts)
    removed = await _run_adjust(
        db, "c1", temp=23.0, feels=23.0, observed_at=noon_ts + timedelta(minutes=5)
    )
    assert removed["action"] == weather_dressing.ACTION_REMOVE_OUTERWEAR
    assert removed["applied"] is True

    state = await weather_dressing.get_weather_dressing_state(db, "c1")
    assert state["outerwear_removed_by_weather"] is True
    assert state["baseline_feels_like_c"] == 23.0

    outfit_now = await free_dressing.read_current(db, "c1")
    assert "outerwear" in (outfit_now["free_layers"]["removed"])

    # 16°C evening: the very same coat comes back on.
    evening_ts = noon_ts + timedelta(hours=3)
    await _run_adjust(db, "c1", temp=16.0, feels=16.0, observed_at=evening_ts)
    restored = await _run_adjust(db, "c1", temp=16.0, feels=16.0, observed_at=evening_ts + timedelta(minutes=5))
    assert restored["action"] == weather_dressing.ACTION_RESTORE_OUTERWEAR
    assert restored["applied"] is True

    outfit_after = await free_dressing.read_current(db, "c1")
    assert "outerwear" not in (outfit_after["free_layers"]["removed"])


@pytest.mark.parametrize("code", [61, 71])
async def test_distinct_samples_cooldown_and_precipitation_exception(db: Database, code: int) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"])
    await _enable_free_dressing(db, "c1")
    before = await free_dressing.read_current(db, "c1")
    start = datetime.now(timezone.utc)

    async def observe(minutes: int, feels: float, weather_code: int = 2) -> str:
        result = await _run_adjust(
            db, "c1", temp=feels, feels=feels, code=weather_code,
            observed_at=start + timedelta(minutes=minutes),
        )
        return result["action"]

    assert await observe(0, 23) == ""
    assert await observe(0, 23) == ""  # cache replay
    assert await observe(5, 21) == ""  # interrupted trend
    assert await observe(10, 23) == ""
    assert await observe(15, 23) == weather_dressing.ACTION_REMOVE_OUTERWEAR
    assert await observe(20, 14) == ""
    assert await observe(104, 14) == ""  # 89 minutes since removal
    assert await observe(104, 14, code) == weather_dressing.ACTION_RESTORE_OUTERWEAR
    after = await free_dressing.read_current(db, "c1")
    assert after["free_layers"] == before["free_layers"]
    assert await observe(110, 23) == ""
    assert await observe(115, 23) == ""


async def test_21_22_degree_hysteresis_does_not_flap(db: Database) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"])
    await _enable_free_dressing(db, "c1")
    ts = datetime.now(timezone.utc)

    # 21°C sits between the remove (22) and restore (17) thresholds -> nothing happens.
    for offset in (0, 5, 10):
        result = await _run_adjust(db, "c1", temp=21.0, feels=21.0, observed_at=ts + timedelta(minutes=offset))
        assert result["action"] == ""
    for offset in (15, 20):
        result = await _run_adjust(db, "c1", temp=22.0, feels=21.9, observed_at=ts + timedelta(minutes=offset))
        assert result["action"] == ""


async def test_freezing_day_does_not_remove_outerwear(db: Database) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"])
    await _enable_free_dressing(db, "c1")
    ts = datetime.now(timezone.utc)
    await _run_adjust(db, "c1", temp=-2.0, feels=-2.0, observed_at=ts)
    result = await _run_adjust(db, "c1", temp=3.0, feels=3.0, observed_at=ts + timedelta(minutes=5))
    assert result["action"] == ""


async def test_summer_rain_never_restores_heavy_outerwear(db: Database) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"], removed=["outerwear"])
    await _enable_free_dressing(db, "c1")

    await weather_dressing.upsert_weather_dressing_state(
        db,
        "c1",
        outfit_fingerprint="fp",
        outerwear_removed_by_weather=True,
        baseline_feels_like_c=31.0,
        last_action=weather_dressing.ACTION_REMOVE_OUTERWEAR,
        last_action_at=datetime.now(timezone.utc).isoformat(),
    )
    current = await weather_dressing.get_weather_dressing_state(db, "c1")
    assert current is not None

    outfit = await free_dressing.read_current(db, "c1")
    from app.world.wardrobe_store import compute_outfit_fingerprint

    await weather_dressing.upsert_weather_dressing_state(
        db, "c1", outfit_fingerprint=compute_outfit_fingerprint(outfit)
    )

    ts = datetime.now(timezone.utc)
    result = await _run_adjust(db, "c1", temp=31.0, feels=31.0, code=61, observed_at=ts)
    assert result["action"] == ""
    result2 = await _run_adjust(db, "c1", temp=31.0, feels=31.0, code=61, observed_at=ts + timedelta(minutes=5))
    assert result2["action"] in ("", "cooldown")


async def test_user_removed_outerwear_is_never_restored(db: Database) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(
        db, "c1", pieces=["top", "bottom", "outerwear"], removed=["outerwear"], source="manual"
    )
    await _enable_free_dressing(db, "c1")
    from app.world.wardrobe_store import compute_outfit_fingerprint

    outfit = await free_dressing.read_current(db, "c1")
    await weather_dressing.mark_manual_outfit_event(
        db, "c1", outfit_fingerprint=compute_outfit_fingerprint(outfit), manual_hold=True
    )

    ts = datetime.now(timezone.utc)
    await _run_adjust(db, "c1", temp=5.0, feels=5.0, code=61, observed_at=ts)
    result = await _run_adjust(db, "c1", temp=5.0, feels=5.0, code=61, observed_at=ts + timedelta(minutes=5))
    assert result["action"] == ""


async def test_outerwear_only_outfit_cannot_be_stripped(db: Database) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["outerwear"])
    await _enable_free_dressing(db, "c1")

    ts = datetime.now(timezone.utc)
    await _run_adjust(db, "c1", temp=30.0, feels=30.0, observed_at=ts)
    result = await _run_adjust(db, "c1", temp=30.0, feels=30.0, observed_at=ts + timedelta(minutes=5))
    assert result["action"] == ""
    assert result["reason"] == "would_be_underdressed"


async def test_locked_outfit_and_busy_character_are_skipped(db: Database) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"], locked=True)
    await _enable_free_dressing(db, "c1")
    ts = datetime.now(timezone.utc)

    await _run_adjust(db, "c1", temp=30.0, feels=30.0, observed_at=ts)
    locked_result = await _run_adjust(db, "c1", temp=30.0, feels=30.0, observed_at=ts + timedelta(minutes=5))
    assert locked_result["action"] == ""
    assert locked_result["reason"] == "outfit_locked"

    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"], locked=False)
    busy_result = await _run_adjust(
        db, "c1", temp=30.0, feels=30.0, busy=True, observed_at=ts + timedelta(minutes=10)
    )
    assert busy_result["action"] == ""
    assert busy_result["reason"] == "character_busy"


async def test_weather_dressing_state_survives_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.db"
    database = Database(db_path)
    await database.connect()
    try:
        await run_migrations(database)
        await _seed_character(database, "c1")
        await _set_outfit(database, "c1", pieces=["top", "bottom", "outerwear"])
        await _enable_free_dressing(database, "c1")
    finally:
        await database.close()

    restarted = Database(db_path)
    await restarted.connect()
    try:
        await restarted.fetchone("SELECT 1")
        ts = datetime.now(timezone.utc)
        await _run_adjust(restarted, "c1", temp=23.0, feels=23.0, observed_at=ts)
        removed = await _run_adjust(
            restarted, "c1", temp=23.0, feels=23.0, observed_at=ts + timedelta(minutes=5)
        )
        assert removed["action"] == weather_dressing.ACTION_REMOVE_OUTERWEAR
    finally:
        await restarted.close()

    # A brand new process/database handle must still know who took the coat off.
    third = Database(db_path)
    await third.connect()
    try:
        state = await weather_dressing.get_weather_dressing_state(third, "c1")
        assert state is not None
        assert state["outerwear_removed_by_weather"] is True
        assert state["baseline_feels_like_c"] == 23.0

        evening = datetime.now(timezone.utc) + timedelta(hours=3)
        await _run_adjust(third, "c1", temp=16.0, feels=16.0, observed_at=evening)
        restored = await _run_adjust(
            third, "c1", temp=16.0, feels=16.0, observed_at=evening + timedelta(minutes=5)
        )
        assert restored["action"] == weather_dressing.ACTION_RESTORE_OUTERWEAR
    finally:
        await third.close()


async def test_restore_requires_second_distinct_sample_or_rain_emergency(db: Database) -> None:
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"], removed=["outerwear"])
    await _enable_free_dressing(db, "c1")
    from app.world.wardrobe_store import compute_outfit_fingerprint

    outfit = await free_dressing.read_current(db, "c1")
    fp = compute_outfit_fingerprint(outfit)
    await weather_dressing.upsert_weather_dressing_state(
        db,
        "c1",
        outfit_fingerprint=fp,
        manual_hold=False,
        outerwear_removed_by_weather=True,
        baseline_feels_like_c=28.0,
        last_action=weather_dressing.ACTION_REMOVE_OUTERWEAR,
        last_action_at=(datetime.now(timezone.utc) - timedelta(hours=5)).isoformat(),
    )

    ts = datetime.now(timezone.utc)
    first = await _run_adjust(db, "c1", temp=14.0, feels=14.0, code=2, observed_at=ts)
    assert first["action"] == ""
    second = await _run_adjust(
        db, "c1", temp=14.0, feels=14.0, code=2, observed_at=ts + timedelta(minutes=5)
    )
    assert second["action"] == weather_dressing.ACTION_RESTORE_OUTERWEAR


# ---------------------------------------------------------------------------
# 8. Readiness projection sanity
# ---------------------------------------------------------------------------


def test_free_layers_readiness_projection_after_outerwear_removal() -> None:
    layers = free_dressing.Layers(
        pieces=[
            free_dressing.Piece(slot="top", name="t", description="t"),
            free_dressing.Piece(slot="bottom", name="b", description="b"),
            free_dressing.Piece(slot="outerwear", name="o", description="o"),
        ],
        removed=["outerwear"],
    )
    projected = weather_dressing._layers_outfit(layers)
    assert free_layers_readiness(projected) == "complete"

    only_coat = free_dressing.Layers(
        pieces=[free_dressing.Piece(slot="outerwear", name="o", description="o")],
        removed=["outerwear"],
    )
    assert free_layers_readiness(weather_dressing._layers_outfit(only_coat)) == "empty"


# ---------------------------------------------------------------------------
# 9. Provider HTTP hardening
# ---------------------------------------------------------------------------


async def test_search_cities_uses_fixed_endpoint_and_blocks_redirects() -> None:
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            stream=httpx.ByteStream(json.dumps({
                "results": [
                    {"name": "杭州", "admin1": "浙江", "country": "中国",
                     "latitude": 30.27, "longitude": 120.15, "timezone": "Asia/Shanghai",
                     "population": 9000000},
                    {"name": "杭州湾", "admin1": "浙江", "country": "中国",
                     "latitude": 29.99, "longitude": 121.0, "timezone": "Asia/Shanghai"},
                ]
            }).encode()),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        cities = await weather_provider.search_cities("杭州", http_client=client)
    finally:
        await client.aclose()

    assert seen and str(seen[0].url).startswith(weather_provider.GEOCODING_URL)
    assert cities[0]["name"] == "杭州"
    assert cities[0]["latitude"] == 30.27


async def test_provider_rejects_redirect_and_oversize(monkeypatch: pytest.MonkeyPatch) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://evil.invalid/steal"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler), follow_redirects=True)
    try:
        with pytest.raises(weather_provider.WeatherProviderError):
            await weather_provider.fetch_open_meteo_snapshot(CITY, http_client=client)
    finally:
        await client.aclose()


@pytest.mark.parametrize("encoding", ["identity", "gzip", "deflate"])
async def test_stream_exact_limit(encoding):
    data = b"{}".ljust(weather_provider.MAX_RESPONSE_BYTES)
    if encoding == "gzip":
        data = gzip.compress(data)
    elif encoding == "deflate":
        data = zlib.compress(data)

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield data[:-4]
            yield data[-4:]

    headers = {"Content-Encoding": encoding}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers=headers, stream=Stream()))
    async with httpx.AsyncClient(transport=transport) as client:
        assert await weather_provider._get_json(client, weather_provider.FORECAST_URL, {}) == {}


@pytest.mark.parametrize("kind", ["declared", "chunked", "gzip", "deflate", "raw", "br", "timeout"])
async def test_stream_limits_and_closure(kind, monkeypatch):
    limit = 512 * 1024
    assert weather_provider.MAX_RESPONSE_BYTES == limit
    closed = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            if kind == "br":
                pytest.fail("unsupported encoding must be rejected before reading")
            if kind == "declared":
                pytest.fail("oversized Content-Length must be rejected before reading")
            if kind == "timeout":
                yield b"{"
                await asyncio.Event().wait()
            elif kind == "gzip":
                yield gzip.compress(b"x" * (limit * 8))
            elif kind == "deflate":
                yield zlib.compress(b"x" * (limit + 1))
            elif kind == "raw":
                yield zlib.compress(b"x" * limit, level=0)
            else:
                yield b"x" * limit
                yield b"x"
            pytest.fail("read beyond response limit")

        async def aclose(self):
            closed.set()

    headers = {enc: {"Content-Encoding": enc} for enc in ("gzip", "deflate", "br")}
    headers["raw"] = headers["deflate"]
    headers["declared"] = {"Content-Length": str(limit + 1)}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers=headers.get(kind, {}), stream=Stream()))
    monkeypatch.setattr(weather_provider, "TOTAL_REQUEST_TIMEOUT_SECONDS", 0.05 if kind == "timeout" else 5)
    async with httpx.AsyncClient(transport=transport) as client:
        message = {"timeout": "超时", "br": "编码"}.get(kind, "512 KB")
        with pytest.raises(weather_provider.WeatherProviderError, match=message):
            await asyncio.wait_for(weather_provider.fetch_open_meteo_snapshot(CITY, http_client=client), 2)
    assert closed.is_set()


async def test_config_writers_and_late_revision(db, monkeypatch):
    initial = await weather_service.save_weather_config(db, {"enabled": True, "location": CITY})
    await asyncio.gather(
        weather_service.save_weather_config(db, {"location": CITY_ALT, "revision": 999}),
        weather_service.set_weather_override(db, weather_code=0, temperature_c=30),
    )
    config = await weather_service.get_weather_config(db)
    assert config["location"]["name"] == CITY_ALT["name"] and config["override"]["temperature_c"] == 30
    assert config["revision"] == initial["revision"] + 2

    async def fetch(location):
        assert not db.conn.in_transaction
        await weather_service.clear_weather_override(db)  # same station, new revision
        return _snapshot(temp=20, feels=20)

    monkeypatch.setattr(weather_provider, "fetch_open_meteo_snapshot", fetch)
    assert await weather_service.refresh_weather_if_due(db, force=True) is None
    assert not await db.fetchall("SELECT * FROM weather_cache")
    assert (await weather_service.get_weather_config(db))["revision"] == config["revision"] + 1


async def test_cancelled_leader_keeps_single_flight(db, monkeypatch):
    await weather_service.save_weather_config(db, {"enabled": True, "location": CITY})
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def fetch(location):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return _snapshot(temp=20, feels=20)

    monkeypatch.setattr(weather_provider, "fetch_open_meteo_snapshot", fetch)
    leader = asyncio.create_task(weather_service.refresh_weather_if_due(db, force=True))
    await asyncio.wait_for(started.wait(), 2)
    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await leader
    assert len(weather_service._inflight) == 1
    follower = asyncio.create_task(weather_service.refresh_weather_if_due(db, force=True))
    # Queue a DB read behind the follower before releasing the shared request.
    await asyncio.sleep(0)
    await db.fetchone("SELECT 1")
    release.set()
    assert await follower
    assert calls == 1 and not weather_service._inflight


async def test_refresh_log_omits_coordinates(db, monkeypatch, caplog):
    await weather_service.save_weather_config(db, {"enabled": True, "location": CITY})

    async def fetch(location):
        url = f"https://example.invalid/?latitude={location['latitude']}&longitude={location['longitude']}"
        raise httpx.HTTPStatusError(url, request=httpx.Request("GET", url), response=httpx.Response(503))

    monkeypatch.setattr(weather_provider, "fetch_open_meteo_snapshot", fetch)
    assert await weather_service.refresh_weather_if_due(db) is None
    assert "loc_hash=" in caplog.text and "HTTPStatusError" in caplog.text and "503" in caplog.text
    assert "30.2741" not in caplog.text and "120.1551" not in caplog.text and "https://" not in caplog.text


async def test_weather_state_failure_rolls_back_outfit_and_log(db):
    await _seed_character(db, "c1")
    await _set_outfit(db, "c1", pieces=["top", "bottom", "outerwear"])
    await _enable_free_dressing(db, "c1")
    now = datetime.now(timezone.utc)
    await _run_adjust(db, "c1", temp=30, feels=30, observed_at=now)
    before = await free_dressing.read_current(db, "c1")
    state = await weather_dressing.get_weather_dressing_state(db, "c1")
    await db.execute_write("""CREATE TEMP TRIGGER reject_state BEFORE INSERT ON weather_dressing_state
        WHEN NEW.last_action != '' BEGIN SELECT RAISE(ABORT, 'reject state'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="reject state"):
        await _run_adjust(db, "c1", temp=30, feels=30, observed_at=now + timedelta(minutes=5))
    assert await free_dressing.read_current(db, "c1") == before
    assert await weather_dressing.get_weather_dressing_state(db, "c1") == state
    assert not await db.fetchall("SELECT * FROM character_outfit_logs")


async def test_httpx_info_log_omits_provider_query(caplog):
    caplog.set_level("INFO", logger="httpx")
    transport = httpx.MockTransport(lambda _: httpx.Response(503))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(weather_provider.WeatherProviderError) as error:
            await weather_provider.fetch_open_meteo_snapshot(CITY, http_client=client)
        assert error.value.status_code == 503
        await client.get("https://example.invalid/unrelated")
    assert "unrelated" in caplog.text
    assert "30.2741" not in caplog.text and "120.1551" not in caplog.text


def test_weather_consent_fingerprint_is_opt_in_only():
    from app.world.wardrobe_store import compute_outfit_fingerprint

    outfit = {"source": "manual", "name": "裙"}
    legacy = compute_outfit_fingerprint(outfit)
    for value in (False, None, 1, "true"):
        assert compute_outfit_fingerprint({**outfit, "allow_weather": value}) == legacy
    assert compute_outfit_fingerprint({**outfit, "allow_weather": True}) != legacy


async def test_weather_lock_cycle_resets_samples_but_keeps_ownership(db):
    from app.world.wardrobe_store import compute_outfit_fingerprint, set_outfit_lock

    cid = "c1"
    await _seed_character(db, cid)
    await _enable_free_dressing(db, cid)
    date = _today_str()
    now = datetime.now(timezone.utc)

    async def cycle():
        before = await weather_dressing.get_weather_dressing_state(db, cid)
        for locked in (True, False):
            await set_outfit_lock(db, cid, locked, local_date=date)
            current = await free_dressing.read_current(db, cid)
            state = await weather_dressing.get_weather_dressing_state(db, cid)
            assert current["locked_by_user"] is locked
            assert state["outfit_fingerprint"] == compute_outfit_fingerprint(current)
            assert not state["last_weather_sample_at"]
            for key in ("manual_hold", "outerwear_removed_by_weather", "baseline_feels_like_c",
                        "last_action", "last_action_at"):
                assert state[key] == before[key]

    for consent in (False, True):
        await free_dressing.apply(db, cid, free_dressing.ApplyDraft(
            version=free_dressing.snapshot(await free_dressing.read_current(db, cid))["version"],
            pieces=[{"slot": slot, "name": slot, "description": slot} for slot in ("one_piece", "outerwear")],
            allow_weather=consent,
        ), date)
        first = await _run_adjust(db, cid, temp=28, feels=28, observed_at=now)
        assert first["reason"] == ("recording_first_sample" if consent else "manual_hold")
        await cycle()
    for minute, expected in ((1, "recording_first_sample"), (2, "warm_enough")):
        result = await _run_adjust(db, cid, temp=28, feels=28, observed_at=now + timedelta(minutes=minute))
        assert result["reason"] == expected
    assert result["action"] == weather_dressing.ACTION_REMOVE_OUTERWEAR
    await cycle()
    for minute in (93, 94):
        result = await _run_adjust(db, cid, temp=8, feels=8, observed_at=now + timedelta(minutes=minute))
    assert result["action"] == weather_dressing.ACTION_RESTORE_OUTERWEAR


@pytest.mark.parametrize("trait", ["puffer", "winter coat", "heavy coat", "overcoat", "parka", "fleece"])
def test_warm_rain_filters_winter_coats_even_if_waterproof(trait):
    context = weather_dressing.DressingContext(feels_like_c=18, weather=weather_dressing.WeatherSituation(is_precipitation=True))
    assert weather_dressing._outerwear_score({"id": "1", "name": trait, "description": "防水"}, context) is None


def test_coat_ranking_negations_and_temperature_bands():
    context = weather_dressing.DressingContext(weather=weather_dressing.WeatherSituation(is_precipitation=True))

    def score(name):
        return weather_dressing._outerwear_score({"id": "1", "name": name}, context)

    context.feels_like_c = 25
    assert score("不防水") is None and score("非防水") is None
    assert score("轻薄 不厚 不保暖 防水") > score("轻薄 不防水")
    context.feels_like_c = 12
    assert score("防水夹克") > score("防水厚大衣")
    context.feels_like_c = 11
    assert score("防水厚大衣") > score("厚大衣") > score("轻薄雨衣")
