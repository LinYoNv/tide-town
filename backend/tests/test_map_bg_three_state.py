"""Tests for Wave 1A: DB v4 idempotent migration + Bug #7 town map three-state background."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import struct
import zlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.api import map as map_api
from app.auth.service import AuthService
from app.config import AppError, Settings
from app.db.crypto import SecretManager
from app.db.database import Database, utc_now_iso
from app.db.migrations import BUILTIN_TIDE_TOWN_WORLD_ID, SCHEMA_VERSION, run_migrations
from app.realtime.ws_hub import WSHub
from app.runtime import AppContainer
from app.world import map_service as map_service_module
from app.world.map_service import (
    PRESET_TOWN_BG_DAY_ID,
    PRESET_TOWN_BG_NIGHT_ID,
    MapService,
)


def _make_png(rgb: tuple[int, int, int] = (40, 140, 220)) -> bytes:
    """Build a valid 1x1 PNG with the specified RGB pixel."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _build_map_test_app(tmp_path: Path) -> FastAPI:
    """Create an isolated FastAPI test app with auth + map routers and an empty map_assets_dir."""
    cfg = Settings(
        data_dir=tmp_path / "data",
        admin_password="MapThreeState!2026",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg.ensure_data_dirs()
        db = Database(cfg.db_path)
        await db.connect()
        await run_migrations(db)

        secrets = SecretManager(cfg.secret_path)
        auth_service = AuthService(db=db, settings=cfg)
        await auth_service.ensure_password_initialized()

        ws_hub = WSHub()
        map_service = MapService(db=db, settings=cfg, ws_hub=ws_hub)

        app.state.container = AppContainer(
            settings=cfg,
            db=db,
            secrets=secrets,
            auth_service=auth_service,
            ws_hub=ws_hub,
            map_service=map_service,
        )
        try:
            yield
        finally:
            await db.close()

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(AppError)
    async def _handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    app.include_router(auth_api.router)
    app.include_router(map_api.router)
    return app


def _login(client: TestClient) -> str:
    resp = client.post(
        "/api/auth/login",
        json={"password": "MapThreeState!2026", "device_name": "pytest", "issue_token": True},
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    assert isinstance(token, str) and token
    return token


# ---------------------------------------------------------------------------
# 1. DB v4 fresh initialization + idempotency + FK behavior
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_fresh_db_v4_schema_columns_indexes_and_idempotency(tmp_path: Path) -> None:
    assert SCHEMA_VERSION >= 4

    db = Database(tmp_path / "fresh_v4.db")
    await db.connect()
    try:
        await run_migrations(db)
        await run_migrations(db)

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert {1, 2, 3, 4}.issubset(versions)
        assert SCHEMA_VERSION in versions

        tm_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(timeline_messages)")}
        assert "reply_to_message_id" in tm_cols

        char_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(characters)")}
        assert {"ref_image_asset_id", "ref_image_etag", "appearance_tags"}.issubset(char_cols)

        gi_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(generated_images)")}
        assert "kind" in gi_cols

        indexes = {
            str(r["name"])
            for r in await db.fetchall("SELECT name FROM sqlite_master WHERE type='index'")
        }
        assert {
            "idx_timeline_reply_to",
            "idx_generated_images_kind_created",
            "idx_generated_images_char_created",
        }.issubset(indexes)

        # Verify default column values and ON DELETE SET NULL on timeline_messages.reply_to_message_id
        now = utc_now_iso()
        await db.execute_write(
            "INSERT INTO characters (id, name, persona_text, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("char_v4", "白桃", "元气室友", now, now),
        )
        char_row = await db.fetchone(
            "SELECT ref_image_asset_id, ref_image_etag, appearance_tags FROM characters WHERE id = ?",
            ("char_v4",),
        )
        assert char_row is not None
        assert char_row["ref_image_asset_id"] is None
        assert char_row["ref_image_etag"] is None
        assert char_row["appearance_tags"] == ""

        msg1_id = await db.execute_write(
            """
            INSERT INTO timeline_messages
              (seq, channel, room_key, sender_type, sender_id, visible_char_ids_json, content, created_at)
            VALUES (1, 'phone', 'phone:dm:char_v4', 'character', 'char_v4', '["char_v4"]', '原消息', ?)
            """,
            (now,),
        )
        msg2_id = await db.execute_write(
            """
            INSERT INTO timeline_messages
              (seq, channel, room_key, sender_type, sender_id, visible_char_ids_json, content, reply_to_message_id, created_at)
            VALUES (2, 'phone', 'phone:dm:char_v4', 'user', 'user', '["char_v4"]', '引用回复', ?, ?)
            """,
            (msg1_id, now),
        )

        # Deleting the quoted message must SET NULL rather than failing or deleting the reply
        await db.execute_write("DELETE FROM timeline_messages WHERE id = ?", (msg1_id,))
        reply_row = await db.fetchone(
            "SELECT id, reply_to_message_id FROM timeline_messages WHERE id = ?",
            (msg2_id,),
        )
        assert reply_row is not None
        assert reply_row["reply_to_message_id"] is None

        # Verify generated_images.kind defaults to 'unknown' when omitted on insert
        await db.execute_write(
            """
            INSERT INTO generated_images
              (id, character_id, message_id, backend_type, prompt, created_at)
            VALUES ('gen_default_kind', 'char_v4', NULL, 'nai_native', '1girl', ?)
            """,
            (now,),
        )
        gi_row = await db.fetchone("SELECT kind FROM generated_images WHERE id = 'gen_default_kind'")
        assert gi_row is not None
        assert gi_row["kind"] == "unknown"
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 2. DB v3 -> v4 idempotent upgrade + legacy generated_images.kind backfill
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v3_to_v4_migration_idempotent_and_generated_images_kind_backfill(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_path = tmp_path / "legacy_v3.db"
    now = utc_now_iso()

    # Construct a genuine legacy v3 database lacking v4 columns and indexes
    raw = sqlite3.connect(db_path)
    try:
        raw.executescript(
            f"""
            CREATE TABLE schema_migrations (
              version INTEGER PRIMARY KEY,
              applied_at TEXT NOT NULL
            );
            INSERT INTO schema_migrations (version, applied_at) VALUES (1, '{now}');
            INSERT INTO schema_migrations (version, applied_at) VALUES (2, '{now}');
            INSERT INTO schema_migrations (version, applied_at) VALUES (3, '{now}');

            CREATE TABLE characters (
              id TEXT PRIMARY KEY,
              name TEXT NOT NULL,
              aliases_json TEXT NOT NULL DEFAULT '[]',
              avatar_url TEXT,
              short_bio TEXT NOT NULL DEFAULT '',
              persona_text TEXT NOT NULL,
              default_routine_json TEXT NOT NULL DEFAULT '{{}}',
              tts_provider TEXT NOT NULL DEFAULT 'fish_audio',
              tts_voice_id TEXT,
              tts_config_json TEXT NOT NULL DEFAULT '{{}}',
              sort_order INTEGER NOT NULL DEFAULT 0,
              enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );

            CREATE TABLE timeline_messages (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              seq INTEGER NOT NULL UNIQUE,
              channel TEXT NOT NULL CHECK (channel IN ('in_person', 'phone', 'backstage')),
              room_key TEXT NOT NULL,
              room_id TEXT,
              sender_type TEXT NOT NULL CHECK (sender_type IN ('user', 'character', 'system_event')),
              sender_id TEXT NOT NULL,
              visible_char_ids_json TEXT NOT NULL DEFAULT '[]',
              content TEXT NOT NULL,
              attachments_json TEXT NOT NULL DEFAULT '[]',
              thought_content TEXT,
              raw_reasoning TEXT,
              audio_asset_id TEXT,
              is_proactive INTEGER NOT NULL DEFAULT 0,
              recalled_at TEXT,
              trace_id TEXT,
              created_at TEXT NOT NULL
            );

            CREATE TABLE generated_images (
              id TEXT PRIMARY KEY,
              character_id TEXT REFERENCES characters(id) ON DELETE SET NULL,
              message_id INTEGER REFERENCES timeline_messages(id) ON DELETE SET NULL,
              backend_type TEXT NOT NULL,
              model_id TEXT NOT NULL DEFAULT '',
              prompt TEXT NOT NULL,
              negative_prompt TEXT NOT NULL DEFAULT '',
              params_json TEXT NOT NULL DEFAULT '{{}}',
              file_ext TEXT NOT NULL DEFAULT 'png',
              mime TEXT NOT NULL DEFAULT 'image/png',
              byte_size INTEGER NOT NULL DEFAULT 0,
              etag TEXT NOT NULL DEFAULT '',
              width INTEGER,
              height INTEGER,
              seed INTEGER,
              pinned INTEGER NOT NULL DEFAULT 0,
              created_at TEXT NOT NULL
            );

            INSERT INTO characters (id, name, persona_text, created_at, updated_at)
            VALUES ('char_a', '小晴', '保留原文人设  ', '{now}', '{now}');

            INSERT INTO timeline_messages
              (id, seq, channel, room_key, sender_type, sender_id, visible_char_ids_json, content, attachments_json, created_at)
            VALUES
              (101, 1, 'phone', 'phone:dm:char_a', 'character', 'char_a', '["char_a"]', '自拍1',
               '[{{"asset_id": "gen_selfie_asset_key", "mode": "selfie"}}]', '{now}'),
              (102, 2, 'phone', 'phone:dm:char_a', 'character', 'char_a', '["char_a"]', '自拍2',
               '[{{"id": "gen_selfie_id_key", "mode": "selfie"}}]', '{now}'),
              (103, 3, 'in_person', 'room:home_living', 'character', 'char_a', '["char_a"]', '场景图',
               '[{{"id": "gen_scene_explicit", "mode": "scene"}}]', '{now}'),
              (104, 4, 'in_person', 'room:home_living', 'character', 'char_a', '["char_a"]', '无匹配附件',
               '[{{"id": "gen_other", "mode": "selfie"}}]', '{now}'),
              (105, 5, 'phone', 'phone:dm:char_a', 'character', 'char_a', '["char_a"]', '坏JSON',
               '{{malformed-json', '{now}');

            INSERT INTO generated_images
              (id, character_id, message_id, backend_type, prompt, created_at)
            VALUES
              ('gen_selfie_asset_key', 'char_a', 101, 'nai_native', '1girl, selfie', '{now}'),
              ('gen_selfie_id_key', 'char_a', 102, 'nai_native', '1girl, mirror selfie', '{now}'),
              ('gen_scene_explicit', 'char_a', 103, 'sta1n', '1girl, living room', '{now}'),
              ('gen_scene_unmatched', 'char_a', 104, 'sta1n', '1girl, cafe', '{now}'),
              ('gen_scene_badjson', 'char_a', 105, 'gpt_image', '1girl, park', '{now}'),
              ('gen_test_orphan', NULL, NULL, 'nai_native', 'test prompt', '{now}');
            """
        )
        raw.commit()
    finally:
        raw.close()

    db = Database(db_path)
    await db.connect()
    try:
        with caplog.at_level(logging.WARNING, logger="app.db.migrations"):
            await run_migrations(db)

        # Malformed attachments_json must log a clear warning while falling back to 'chat_scene'
        assert any(
            "gen_scene_badjson" in rec.message and "chat_scene" in rec.message
            for rec in caplog.records
        )

        # Second run must be strictly idempotent
        await run_migrations(db)

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert {1, 2, 3, 4}.issubset(versions)
        assert SCHEMA_VERSION in versions

        # Verify all v4 columns exist and legacy rows are preserved untouched
        tm_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(timeline_messages)")}
        assert "reply_to_message_id" in tm_cols

        char_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(characters)")}
        assert {"ref_image_asset_id", "ref_image_etag", "appearance_tags"}.issubset(char_cols)
        char_row = await db.fetchone(
            "SELECT persona_text, ref_image_asset_id, ref_image_etag, appearance_tags FROM characters WHERE id = 'char_a'"
        )
        assert char_row is not None
        assert char_row["persona_text"] == "保留原文人设  "
        assert char_row["ref_image_asset_id"] is None
        assert char_row["ref_image_etag"] is None
        assert char_row["appearance_tags"] == ""

        indexes = {
            str(r["name"])
            for r in await db.fetchall("SELECT name FROM sqlite_master WHERE type='index'")
        }
        assert {
            "idx_timeline_reply_to",
            "idx_generated_images_kind_created",
            "idx_generated_images_char_created",
        }.issubset(indexes)

        # Exact per-row kind backfill verification
        rows = await db.fetchall("SELECT id, kind FROM generated_images")
        actual_kinds = {str(r["id"]): str(r["kind"]) for r in rows}
        expected_kinds = {
            "gen_selfie_asset_key": "chat_selfie",
            "gen_selfie_id_key": "chat_selfie",
            "gen_scene_explicit": "chat_scene",
            "gen_scene_unmatched": "chat_scene",
            "gen_scene_badjson": "chat_scene",
            "gen_test_orphan": "test",
        }
        assert actual_kinds == expected_kinds, f"diff={set(actual_kinds.items()) ^ set(expected_kinds.items())}"

        # Re-running migrations must NEVER overwrite already-classified kinds (e.g. character_ref)
        await db.execute_write(
            "UPDATE generated_images SET kind = 'character_ref' WHERE id = 'gen_test_orphan'"
        )
        await run_migrations(db)
        still_ref = await db.fetchone("SELECT kind FROM generated_images WHERE id = 'gen_test_orphan'")
        assert still_ref is not None and still_ref["kind"] == "character_ref"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_v1_legacy_db_upgrades_cleanly_to_v4(tmp_path: Path) -> None:
    """Ensure even a v1 DB (no v2/v3/v4 columns or tables) upgrades smoothly to v4."""
    db_path = tmp_path / "legacy_v1.db"
    now = utc_now_iso()

    raw = sqlite3.connect(db_path)
    try:
        raw.executescript(
            f"""
            CREATE TABLE schema_migrations (
              version INTEGER PRIMARY KEY,
              applied_at TEXT NOT NULL
            );
            INSERT INTO schema_migrations (version, applied_at) VALUES (1, '{now}');

            CREATE TABLE characters (
              id TEXT PRIMARY KEY,
              name TEXT NOT NULL,
              aliases_json TEXT NOT NULL DEFAULT '[]',
              avatar_url TEXT,
              short_bio TEXT NOT NULL DEFAULT '',
              persona_text TEXT NOT NULL,
              default_routine_json TEXT NOT NULL DEFAULT '{{}}',
              tts_provider TEXT NOT NULL DEFAULT 'fish_audio',
              tts_voice_id TEXT,
              tts_config_json TEXT NOT NULL DEFAULT '{{}}',
              sort_order INTEGER NOT NULL DEFAULT 0,
              enabled INTEGER NOT NULL DEFAULT 1,
              created_at TEXT NOT NULL,
              updated_at TEXT NOT NULL
            );

            CREATE TABLE character_states (
              character_id TEXT PRIMARY KEY,
              room_id TEXT,
              activity_text TEXT NOT NULL DEFAULT '',
              activity_basis TEXT NOT NULL DEFAULT 'planned',
              energy INTEGER NOT NULL DEFAULT 80,
              mood_joy REAL NOT NULL DEFAULT 6.0,
              mood_anger REAL NOT NULL DEFAULT 6.0,
              mood_sorrow REAL NOT NULL DEFAULT 6.0,
              mood_fear REAL NOT NULL DEFAULT 6.0,
              mood_updated_at TEXT NOT NULL,
              sleep_state TEXT NOT NULL DEFAULT 'awake',
              busy_until TEXT,
              conditions_json TEXT NOT NULL DEFAULT '[]',
              input_epoch INTEGER NOT NULL DEFAULT 0,
              updated_at TEXT NOT NULL
            );

            CREATE TABLE timeline_messages (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              seq INTEGER NOT NULL UNIQUE,
              channel TEXT NOT NULL,
              room_key TEXT NOT NULL,
              room_id TEXT,
              sender_type TEXT NOT NULL,
              sender_id TEXT NOT NULL,
              visible_char_ids_json TEXT NOT NULL DEFAULT '[]',
              content TEXT NOT NULL,
              attachments_json TEXT NOT NULL DEFAULT '[]',
              thought_content TEXT,
              raw_reasoning TEXT,
              audio_asset_id TEXT,
              is_proactive INTEGER NOT NULL DEFAULT 0,
              recalled_at TEXT,
              trace_id TEXT,
              created_at TEXT NOT NULL
            );
            """
        )
        raw.commit()
    finally:
        raw.close()

    db = Database(db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await run_migrations(db)

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert {1, 2, 3, 4}.issubset(versions)
        assert SCHEMA_VERSION in versions

        cs_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(character_states)")}
        assert "current_outfit_json" in cs_cols

        tm_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(timeline_messages)")}
        assert "reply_to_message_id" in tm_cols

        char_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(characters)")}
        assert {"ref_image_asset_id", "ref_image_etag", "appearance_tags"}.issubset(char_cols)

        gi_cols = {str(r["name"]) for r in await db.fetchall("PRAGMA table_info(generated_images)")}
        assert "kind" in gi_cols
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Bug #7: Empty map_assets_dir auto-discovers built-in watercolor presets
# ---------------------------------------------------------------------------


def test_empty_map_assets_dir_auto_discovers_builtin_presets(tmp_path: Path) -> None:
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        # Unauthenticated restore-preset must also be rejected with 401
        assert client.post("/api/map/assets/town-bg/restore-preset").status_code == 401

        _login(client)
        container: AppContainer = app.state.container
        # Confirm data map_assets_dir itself is completely empty
        assert list(container.settings.map_assets_dir.iterdir()) == []

        town_resp = client.get("/api/map/town")
        assert town_resp.status_code == 200
        cfg = town_resp.json()["map_config"]

        assert cfg["has_preset_bg"] is True
        assert cfg["bg_cleared"] is False
        assert cfg["bg_mode"] == "preset"
        assert cfg["bg_asset_id"] == PRESET_TOWN_BG_DAY_ID
        assert cfg["bg_image_url"] == f"/api/map/assets/{PRESET_TOWN_BG_DAY_ID}"
        assert cfg["bg_night_asset_id"] == PRESET_TOWN_BG_NIGHT_ID
        assert cfg["bg_night_image_url"] == f"/api/map/assets/{PRESET_TOWN_BG_NIGHT_ID}"

        # Built-in preset day & night PNGs must actually be servable with ETag & private, no-cache
        for preset_url in (cfg["bg_image_url"], cfg["bg_night_image_url"]):
            res = client.get(preset_url)
            assert res.status_code == 200
            assert res.headers["content-type"] == "image/png"
            assert res.headers["cache-control"] == "private, no-cache"
            assert res.content.startswith(b"\x89PNG\r\n\x1a\n")
            etag = res.headers.get("etag")
            assert etag

            res_304 = client.get(preset_url, headers={"If-None-Match": etag})
            assert res_304.status_code == 304
            assert res_304.headers["etag"] == etag


# ---------------------------------------------------------------------------
# 4. Bug #7: Full three-state lifecycle (preset <-> svg <-> custom)
# ---------------------------------------------------------------------------


def test_town_bg_full_three_state_lifecycle(tmp_path: Path) -> None:
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)
        container: AppContainer = app.state.container
        assert container.map_service is not None

        # Set a time_of_day_override to verify three-state transitions preserve it
        client.portal.call(lambda: container.map_service.update_map_config(time_of_day_override="dusk"))

        # State 1: Default -> preset
        t0 = client.get("/api/map/town").json()["map_config"]
        assert t0["bg_mode"] == "preset"
        assert t0["bg_cleared"] is False
        assert t0["has_preset_bg"] is True
        assert t0["bg_asset_id"] == PRESET_TOWN_BG_DAY_ID
        assert t0["bg_night_asset_id"] == PRESET_TOWN_BG_NIGHT_ID
        assert t0["time_of_day_override"] == "dusk"

        # State 2: clear_town_bg() -> svg (flat vector)
        clr_resp = client.delete("/api/map/assets/town-bg")
        assert clr_resp.status_code == 200
        clr_body = clr_resp.json()
        assert clr_body["cleared"] is True
        assert clr_body["bg_mode"] == "svg"
        assert clr_body["bg_cleared"] is True
        assert clr_body["has_preset_bg"] is True

        clr_cfg = clr_body["map_config"]
        assert clr_cfg["bg_mode"] == "svg"
        assert clr_cfg["bg_cleared"] is True
        assert clr_cfg["has_preset_bg"] is True
        assert clr_cfg["bg_asset_id"] is None
        assert clr_cfg["bg_image_url"] is None
        assert clr_cfg["bg_night_asset_id"] is None
        assert clr_cfg["bg_night_image_url"] is None
        assert clr_cfg["time_of_day_override"] == "dusk"

        t1 = client.get("/api/map/town").json()["map_config"]
        assert t1 == clr_cfg

        # State 3: restore_preset_town_bg() -> preset (built-in watercolor restored)
        rest1_resp = client.post("/api/map/assets/town-bg/restore-preset")
        assert rest1_resp.status_code == 200
        rest1_body = rest1_resp.json()
        assert rest1_body["restored"] is True
        assert rest1_body["bg_mode"] == "preset"
        assert rest1_body["bg_cleared"] is False
        assert rest1_body["has_preset_bg"] is True

        rest1_cfg = rest1_body["map_config"]
        assert rest1_cfg["bg_mode"] == "preset"
        assert rest1_cfg["bg_cleared"] is False
        assert rest1_cfg["has_preset_bg"] is True
        assert rest1_cfg["bg_asset_id"] == PRESET_TOWN_BG_DAY_ID
        assert rest1_cfg["bg_image_url"] == f"/api/map/assets/{PRESET_TOWN_BG_DAY_ID}"
        assert rest1_cfg["bg_night_asset_id"] == PRESET_TOWN_BG_NIGHT_ID
        assert rest1_cfg["bg_night_image_url"] == f"/api/map/assets/{PRESET_TOWN_BG_NIGHT_ID}"
        assert rest1_cfg["time_of_day_override"] == "dusk"

        t2 = client.get("/api/map/town").json()["map_config"]
        assert t2 == rest1_cfg

        # State 4: Upload custom day town_bg -> custom
        custom_day_png = _make_png((230, 120, 40))
        up_day = client.post(
            "/api/map/assets",
            files={"file": ("custom_day.png", custom_day_png, "image/png")},
            data={"role": "town_bg"},
        )
        assert up_day.status_code == 200
        up_day_body = up_day.json()
        custom_day_id = up_day_body["asset_id"]
        custom_day_url = up_day_body["url"]
        assert up_day_body["map_config"]["bg_mode"] == "custom"
        assert up_day_body["map_config"]["bg_cleared"] is False
        assert up_day_body["map_config"]["has_preset_bg"] is True
        assert up_day_body["map_config"]["bg_asset_id"] == custom_day_id

        t3 = client.get("/api/map/town").json()["map_config"]
        assert t3["bg_mode"] == "custom"
        assert t3["bg_cleared"] is False
        assert t3["has_preset_bg"] is True
        assert t3["bg_asset_id"] == custom_day_id
        assert t3["bg_image_url"] == custom_day_url
        assert t3["bg_night_asset_id"] is None
        assert t3["time_of_day_override"] == "dusk"

        # State 5: SVG hides both bindings without changing the saved artwork.
        night = client.post(
            "/api/map/assets",
            files={"file": ("night.png", _make_png((20, 30, 80)), "image/png")},
            data={"role": "town_bg_night"},
        ).json()
        saved = night["map_config"]
        assert saved["has_custom_bg"] is True
        assert saved["bg_asset_id"] == custom_day_id
        assert saved["bg_night_asset_id"] == night["asset_id"]
        assets = container.settings.map_assets_dir
        paths = [assets / f"{asset_id}.png" for asset_id in (custom_day_id, night["asset_id"])]
        hidden = client.delete("/api/map/assets/town-bg").json()
        assert hidden["bg_mode"] == "svg"
        assert hidden["has_custom_bg"] is hidden["map_config"]["has_custom_bg"] is True
        assert hidden["has_preset_bg"] is True
        for key in ("bg_asset_id", "bg_image_url", "bg_night_asset_id", "bg_night_image_url"):
            assert hidden["map_config"][key] is None
        assert all(path.is_file() for path in paths)
        restored = client.post("/api/map/assets/town-bg/restore-preset").json()
        assert restored["bg_mode"] == "custom"
        assert restored["map_config"] == saved

        # Only an explicit reset should collect both uploads.
        rest2_resp = client.post("/api/map/assets/town-bg/restore-preset?delete_custom=true")
        assert rest2_resp.status_code == 200
        rest2_body = rest2_resp.json()
        assert rest2_body["restored"] is True
        assert rest2_body["has_custom_bg"] is False
        assert not any(path.exists() for path in paths)
        assert client.get(f"/api/map/assets/{PRESET_TOWN_BG_NIGHT_ID}").status_code == 200
        assert rest2_body["bg_mode"] == "preset"
        assert rest2_body["bg_cleared"] is False
        assert rest2_body["has_preset_bg"] is True
        assert rest2_body["map_config"]["bg_asset_id"] == PRESET_TOWN_BG_DAY_ID
        assert rest2_body["map_config"]["bg_night_asset_id"] == PRESET_TOWN_BG_NIGHT_ID

        # Custom uploaded file must be cleaned up (404), while built-in preset remains intact (200)
        assert client.get(custom_day_url).status_code == 404
        assert client.get(f"/api/map/assets/{PRESET_TOWN_BG_DAY_ID}").status_code == 200

        # State 6: Uploading only a custom night bg also transitions to custom (mixed preset day + custom night)
        custom_night_png = _make_png((20, 30, 80))
        up_night = client.post(
            "/api/map/assets",
            files={"file": ("custom_night.png", custom_night_png, "image/png")},
            data={"role": "town_bg_night"},
        )
        assert up_night.status_code == 200
        custom_night_id = up_night.json()["asset_id"]
        custom_night_url = up_night.json()["url"]
        assert up_night.json()["map_config"]["bg_mode"] == "custom"
        assert up_night.json()["map_config"]["bg_night_asset_id"] == custom_night_id

        # State 7: clear_town_bg() from custom -> svg & cleans custom night asset
        assert up_night.json()["map_config"]["has_custom_bg"] is True
        clr2 = client.delete("/api/map/assets/town-bg?delete_custom=true")
        assert clr2.status_code == 200
        assert clr2.json()["bg_mode"] == "svg"
        assert clr2.json()["bg_cleared"] is True
        assert client.get(custom_night_url).status_code == 404

        # State 8: Uploading custom bg directly from svg state exits bg_cleared -> custom
        up_from_svg = client.post(
            "/api/map/assets",
            files={"file": ("from_svg.png", _make_png((90, 200, 120)), "image/png")},
            data={"role": "town_bg"},
        )
        assert up_from_svg.status_code == 200
        assert up_from_svg.json()["map_config"]["bg_mode"] == "custom"
        assert up_from_svg.json()["map_config"]["bg_cleared"] is False


# ---------------------------------------------------------------------------
# 5. Edge case: When no built-in presets exist anywhere, fall back honestly to svg
# ---------------------------------------------------------------------------


def test_no_presets_available_falls_back_honestly_to_svg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_preset_dir = tmp_path / "no_presets_here"
    empty_preset_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(map_service_module, "DEFAULT_MAP_ASSETS_PRESET_DIR", empty_preset_dir)

    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)

        t0 = client.get("/api/map/town").json()["map_config"]
        assert t0["has_preset_bg"] is False
        assert t0["bg_cleared"] is False
        assert t0["bg_mode"] == "svg"
        assert t0["bg_asset_id"] is None
        assert t0["bg_image_url"] is None

        # Restoring preset when none exist still honestly reports svg + has_preset_bg=False
        rest = client.post("/api/map/assets/town-bg/restore-preset").json()
        assert rest["restored"] is True
        assert rest["bg_mode"] == "svg"
        assert rest["bg_cleared"] is False
        assert rest["has_preset_bg"] is False

        # Uploading custom image still works -> custom
        up = client.post(
            "/api/map/assets",
            files={"file": ("only_custom.png", _make_png((10, 20, 30)), "image/png")},
            data={"role": "town_bg"},
        )
        assert up.status_code == 200
        assert up.json()["map_config"]["bg_mode"] == "custom"
        assert up.json()["map_config"]["has_preset_bg"] is False

        # Clearing returns to svg
        clr = client.delete("/api/map/assets/town-bg").json()
        assert clr["bg_mode"] == "svg"
        assert clr["bg_cleared"] is True
        assert clr["has_preset_bg"] is False
        assert clr["has_custom_bg"] is True
        (app.state.container.settings.map_assets_dir / f"{up.json()['asset_id']}.png").unlink()
        assert client.get("/api/map/town").json()["map_config"]["has_custom_bg"] is False
        restored = client.post("/api/map/assets/town-bg/restore-preset").json()
        assert restored["has_custom_bg"] is False
        assert restored["bg_mode"] == "svg"


@pytest.mark.parametrize("missing_file", [False, True])
def test_floorplan_view_preserves_custom_until_reset(tmp_path: Path, missing_file: bool) -> None:
    app = _build_map_test_app(tmp_path)
    with TestClient(app) as client:
        _login(client)
        url = "/api/map/assets/floorplan/home/1f"
        upload = client.post(
            "/api/map/assets",
            data={"role": "place_floorplan", "target_id": "home", "floor_id": "1f"},
            files={"file": ("plan.png", _make_png(), "image/png")},
        )
        assert upload.status_code == 200
        path = app.state.container.settings.map_assets_dir / "floorplan_home_1f.png"
        if missing_file:
            path.unlink()
        hidden = client.delete(url).json()
        assert hidden["bg_mode"] == "svg"
        assert hidden["image_url"] is None
        assert hidden["has_custom"] is hidden["floor"]["has_custom"] is (not missing_file)
        assert path.is_file() is (not missing_file)
        restored = client.post(f"{url}/restore-preset").json()
        if not missing_file:
            assert restored["bg_mode"] == "custom"
            assert restored["has_custom"] is True
            assert restored["image_url"] == upload.json()["image_url"]
            restored = client.post(f"{url}/restore-preset?delete_custom=true").json()
        assert restored["bg_mode"] == "preset"
        assert restored["has_custom"] is False
        assert not path.exists()
        assert client.get(restored["image_url"]).status_code == 200


# ---------------------------------------------------------------------------
# 6. Concurrency: upload must never interleave with delete_custom
# ---------------------------------------------------------------------------


def _floorplan_custom_files(assets_dir: Path, stem: str) -> list[Path]:
    """Every custom floorplan file present in the world asset dir (flat legacy layout included)."""
    dirs = (assets_dir, assets_dir / "tide_town")
    exts = ("png", "jpg", "jpeg", "webp", "gif")
    return [d / f"{stem}.{ext}" for d in dirs for ext in exts if (d / f"{stem}.{ext}").is_file()]


async def _read_floor(service: MapService, place_id: str, floor_id: str) -> dict[str, Any]:
    """Resolve one floor exactly as the API does (DB floors_json + current disk state)."""
    row = await service.db.fetchone("SELECT world_id, floors_json FROM town_places WHERE id = ?", (place_id,))
    assert row is not None
    world_id = str(row["world_id"] or "tide_town")
    floors = map_service_module._resolve_place_floors(
        service.settings, place_id, row["floors_json"], world_id=world_id
    )
    return next(f for f in floors if f["id"] == floor_id)


async def _read_persisted_floor_entry(
    service: MapService, place_id: str, floor_id: str
) -> dict[str, Any]:
    """Read the raw persisted town_places.floors_json entry for one floor (no disk resolution)."""
    row = await service.db.fetchone(
        "SELECT floors_json FROM town_places WHERE id = ?", (place_id,)
    )
    assert row is not None
    assert row["floors_json"], f"floors_json for place_id={place_id} must not be empty"
    parsed = map_service_module._parse_raw_floors_json(place_id, row["floors_json"])
    return next(f for f in parsed if f["id"] == floor_id)


@pytest.mark.asyncio
async def test_concurrent_floorplan_upload_and_delete_keep_db_and_disk_consistent(tmp_path: Path) -> None:
    """A floorplan upload racing `delete_custom=True` must land on a coherent DB + disk state."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password="MapConcurrency!2026")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        service = MapService(db=db, settings=cfg, ws_hub=None)
        place_id, floor_id = "home", "1f"
        stem = f"floorplan_{place_id}_{floor_id}"

        for round_idx in range(12):
            pixel = (40 + round_idx, 140, 220)
            upload = asyncio.create_task(
                service.save_map_asset("plan.png", _make_png(pixel), role="place_floorplan", target_id=place_id, floor_id=floor_id)
            )
            clear = asyncio.create_task(service.clear_floorplan_asset(place_id, floor_id, delete_custom=True))
            # No swallowed exceptions: a racing pair must both succeed, never "fail silently".
            for res in await asyncio.gather(upload, clear):
                assert not isinstance(res, BaseException), f"round={round_idx} unexpected error: {res!r}"

            floor = await _read_floor(service, place_id, floor_id)
            entry = await _read_persisted_floor_entry(service, place_id, floor_id)
            files = _floorplan_custom_files(cfg.map_assets_dir, stem)

            # DB view and disk must agree: 'custom' <=> the file really exists, and it is unique.
            assert floor["has_custom"] is bool(files), f"round={round_idx} floor={floor} files={files}"
            assert len(files) <= 1, f"round={round_idx} 残留多个自定义平面图文件：{files}"
            if not files:
                assert floor["bg_mode"] == "svg", f"round={round_idx} floor={floor}"
                assert floor["bg_cleared"] is True
                assert floor["image_url"] is None
                assert entry["bg_cleared"] is True, f"round={round_idx} entry={entry}"
                assert "custom_etag" not in entry, f"round={round_idx} entry={entry}"
            else:
                assert len(files) == 1, f"round={round_idx} files={files}"
                assert floor["bg_mode"] == "custom", f"round={round_idx} floor={floor}"
                assert floor["bg_cleared"] is False
                assert entry["bg_cleared"] is False, f"round={round_idx} entry={entry}"
                assert entry.get("custom_etag"), f"round={round_idx} entry={entry}"
                assert floor["image_url"].split("?")[0] == f"/api/map/assets/{stem}.png"
                raw, _mime, _etag = service.load_map_asset(f"{stem}.png")
                assert raw == _make_png(pixel), f"round={round_idx} 读回的像素不是本轮上传内容"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_concurrent_town_bg_upload_survives_lossless_clear(tmp_path: Path) -> None:
    """A town_bg upload must never be overwritten by a concurrent `clear_town_bg(delete_custom=False)`."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password="MapConcurrency!2026")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        service = MapService(db=db, settings=cfg, ws_hub=None)

        for round_idx in range(12):
            upload = asyncio.create_task(
                service.save_map_asset("bg.png", _make_png((230, 120, 40)), role="town_bg")
            )
            clear = asyncio.create_task(service.clear_town_bg(delete_custom=False))
            uploaded, cleared = await asyncio.gather(upload, clear)
            assert not isinstance(uploaded, BaseException), f"round={round_idx} upload failed: {uploaded!r}"
            assert not isinstance(cleared, BaseException), f"round={round_idx} clear failed: {cleared!r}"
            assert cleared["bg_mode"] == "svg"

            asset_id = uploaded["asset_id"]
            # The freshly uploaded custom bg binding must still be persisted (no lost read-modify-write).
            map_config = await service.get_map_config()
            # The persisted raw binding must be exactly this round's upload, never a previous one.
            raw_config = await service._load_raw_map_config()
            assert raw_config["bg_asset_id"] == asset_id, (
                f"round={round_idx} raw_config={raw_config} uploaded={asset_id}"
            )
            assert map_config["has_custom_bg"] is True, f"round={round_idx} map_config={map_config}"
            if map_config["bg_cleared"] is True:
                # The lossless clear committed AFTER the upload: the custom binding is retained
                # ("keep day/night bindings while hidden") but the SVG view masks it.
                assert map_config["bg_mode"] == "svg", f"round={round_idx} map_config={map_config}"
                assert map_config["bg_asset_id"] is None, (
                    f"round={round_idx} map_config={map_config} uploaded={asset_id}"
                )
                restored = await service.restore_preset_town_bg(delete_custom=False)
                assert restored["bg_mode"] == "custom", f"round={round_idx} restored={restored}"
                assert restored["map_config"]["bg_asset_id"] == asset_id, (
                    f"round={round_idx} restored={restored} uploaded={asset_id}"
                )
            else:
                # The upload committed AFTER the clear: it re-opens the custom bg view.
                assert map_config["bg_mode"] == "custom", f"round={round_idx} map_config={map_config}"
                assert map_config["bg_asset_id"] == asset_id, (
                    f"round={round_idx} map_config={map_config} uploaded={asset_id}"
                )
            # Only the newest upload is bound; its file must exist and must never have been GC'd.
            referenced = service.resolve_map_asset(asset_id)
            assert referenced[0].is_file(), f"round={round_idx} asset file was deleted: {referenced[0]}"
        raw_config = await service._load_raw_map_config()
        assert raw_config["bg_asset_id"] is not None
        assert service.resolve_map_asset(raw_config["bg_asset_id"])[0].is_file()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_concurrent_update_map_config_and_town_bg_upload_do_not_clobber_each_other(
    tmp_path: Path,
) -> None:
    """`update_map_config` must not clobber a racing town_bg upload's binding (and vice versa)."""
    cfg = Settings(data_dir=tmp_path / "data", admin_password="MapConcurrency!2026")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        service = MapService(db=db, settings=cfg, ws_hub=None)

        for round_idx in range(12):
            day_prompt = f"round-{round_idx} 白天色调"
            override = "dusk" if round_idx % 2 == 0 else "morning"
            upload = asyncio.create_task(
                service.save_map_asset("bg.png", _make_png((230, 120, 40)), role="town_bg")
            )
            config_update = asyncio.create_task(
                service.update_map_config(time_of_day_override=override, day_prompt=day_prompt)
            )
            uploaded, updated = await asyncio.gather(upload, config_update)
            assert not isinstance(uploaded, BaseException), f"round={round_idx} upload failed: {uploaded!r}"
            assert not isinstance(updated, BaseException), f"round={round_idx} config failed: {updated!r}"

            asset_id = uploaded["asset_id"]
            raw_config = await service._load_raw_map_config()
            # Neither side of the race may lose its write: both the new asset binding AND the
            # new prompt/override must survive in the same persisted config.
            assert raw_config["bg_asset_id"] == asset_id, (
                f"round={round_idx} lost bg_asset_id: raw_config={raw_config} uploaded={asset_id}"
            )
            assert raw_config["day_prompt"] == day_prompt, (
                f"round={round_idx} lost day_prompt: raw_config={raw_config} expected={day_prompt!r}"
            )
            assert raw_config["time_of_day_override"] == override, (
                f"round={round_idx} lost time_of_day_override: raw_config={raw_config}"
            )
            assert service.resolve_map_asset(asset_id)[0].is_file(), (
                f"round={round_idx} uploaded asset file was deleted"
            )

        final_config = await service.get_map_config()
        assert final_config["bg_asset_id"] is not None
        assert final_config["day_prompt"] == "round-11 白天色调"
        assert final_config["time_of_day_override"] == "morning"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_load_raw_map_config_waits_for_world_switch_transaction_commit(
    tmp_path: Path,
) -> None:
    """P1-03-B: map_config reads must never see an uncommitted mid-switch state.

    ``WorldService.switch_world`` updates ``active_world_id`` and ``town_map_config`` in two
    statements inside one ``write_transaction`` on the SAME aiosqlite connection that
    ``MapService`` reads from. Before the fix, a plain ``db.fetchall`` read the committed
    A-mirror paired with the uncommitted ``active_world_id = B`` (cross-world pollution).
    """
    cfg = Settings(data_dir=tmp_path / "data", admin_password="MapConcurrency!2026")
    cfg.ensure_data_dirs()
    db = Database(cfg.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        service = MapService(db=db, settings=cfg, ws_hub=None)

        world_a = BUILTIN_TIDE_TOWN_WORLD_ID
        world_b = "custom_world_b"
        now = utc_now_iso()
        cfg_a = {"day_prompt": "WORLD_A_ONLY", "bg_cleared": False}
        cfg_b = {"day_prompt": "WORLD_B_ONLY", "bg_cleared": False}
        payload_a = json.dumps(cfg_a, ensure_ascii=False)
        payload_b = json.dumps(cfg_b, ensure_ascii=False)

        async with db.write_transaction() as conn:
            await conn.execute(
                "UPDATE worlds SET map_config_json = ?, updated_at = ? WHERE id = ?",
                (payload_a, now, world_a),
            )
            await conn.execute(
                """
                INSERT INTO worlds (
                  id, name, badge_char, subtitle, genre_style, theme_key,
                  world_prompt, visual_style_prompt, map_negative_prompt, map_config_json,
                  rules_json, is_builtin, sort_order, created_at, updated_at
                ) VALUES (?, ?, 'B', '', 'slice_of_life', 'warm_paper', '', '', '', ?, '{}', 0, 1, ?, ?)
                """,
                (world_b, "自定义世界 B", payload_b, now, now),
            )
            for cfg_key, cfg_payload in (
                ("active_world_id", json.dumps(world_a)),
                ("town_map_config", payload_a),
            ):
                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (cfg_key, cfg_payload, now),
                )

        started = asyncio.Event()
        reader_started = asyncio.Event()
        load_task: asyncio.Task[dict[str, Any]] | None = None

        async def _reader() -> dict[str, Any]:
            reader_started.set()
            return await service._load_raw_map_config(world_id=world_b)

        async def _wait_for_reader_blocked(task: asyncio.Task[dict[str, Any]]) -> None:
            """Deterministically wait until the reader is parked on db._write_lock."""
            await reader_started.wait()
            waiters = getattr(db._write_lock, "_waiters", None)
            for _ in range(100):
                if waiters and any(not w.done() for w in list(waiters)):
                    return
                await asyncio.sleep(0)
            raise AssertionError(
                f"reader never parked on db._write_lock: done={task.done()} "
                f"waiters={getattr(db._write_lock, '_waiters', None)!r}"
            )

        async with db.write_transaction() as conn:
            # Half-done switch: active_world_id already points at B, but town_map_config is
            # still world A's mirror (exactly what switch_world's step 3 does, uncommitted).
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('active_world_id', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (json.dumps(world_b), now),
            )
            started.set()
            await started.wait()
            load_task = asyncio.create_task(_reader())
            await _wait_for_reader_blocked(load_task)
            # The reader must block on the open write transaction instead of dirty-reading
            # world A's town_map_config mirror through the shared connection.
            assert not load_task.done(), (
                f"load_raw_map_config dirty-read while a world switch was uncommitted: "
                f"{load_task.result() if load_task.done() else None!r}"
            )
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('town_map_config', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (payload_b, now),
            )
        # Transaction committed: the waiting reader now sees world B's own config.
        loaded = await load_task
        assert loaded["day_prompt"] == "WORLD_B_ONLY", loaded
        assert (await service.get_map_config(world_id=world_b))["day_prompt"] == "WORLD_B_ONLY"
        assert (await service.get_map_config(world_id=world_a))["day_prompt"] == "WORLD_A_ONLY"

        # --- Rollback scenario -------------------------------------------------------
        # active_world_id is temporarily switched to B inside a transaction that then rolls
        # back. A `get_map_config()` that resolves the default world id OUTSIDE
        # db._write_lock would observe the uncommitted B and return world B's config.
        # The commit above left active_world_id = B and town_map_config = B behind, so restore
        # both to world A in a committed transaction before starting the rollback scenario.
        async with db.write_transaction() as conn:
            for cfg_key, cfg_payload in (
                ("active_world_id", json.dumps(world_a)),
                ("town_map_config", payload_a),
            ):
                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (cfg_key, cfg_payload, now),
                )
        assert await service.get_active_world_id() == BUILTIN_TIDE_TOWN_WORLD_ID, (
            "rollback scenario must start from world A as the active world"
        )

        switch_wid_started = asyncio.Event()
        default_reader_started = asyncio.Event()
        default_task: asyncio.Task[dict[str, Any]] | None = None

        async def _default_reader() -> dict[str, Any]:
            default_reader_started.set()
            return await service.get_map_config()

        async def _wait_for_default_reader_blocked(task: asyncio.Task[dict[str, Any]]) -> None:
            await default_reader_started.wait()
            waiters = getattr(db._write_lock, "_waiters", None)
            for _ in range(100):
                if waiters and any(not w.done() for w in list(waiters)):
                    return
                await asyncio.sleep(0)
            raise AssertionError(
                f"get_map_config never parked on db._write_lock: done={task.done()} "
                f"waiters={getattr(db._write_lock, '_waiters', None)!r}"
            )

        with pytest.raises(RuntimeError, match="forced world-switch rollback"):
            async with db.write_transaction() as conn:
                await conn.execute(
                    """
                    INSERT INTO system_config (key, value_json, updated_at)
                    VALUES ('active_world_id', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                    """,
                    (json.dumps(world_b), now),
                )
                switch_wid_started.set()
                await switch_wid_started.wait()
                default_task = asyncio.create_task(_default_reader())
                await _wait_for_default_reader_blocked(default_task)
                assert not default_task.done(), (
                    f"get_map_config read an uncommitted active_world_id: "
                    f"{default_task.result() if default_task.done() else None!r}"
                )
                raise RuntimeError("forced world-switch rollback")

        assert default_task is not None
        rolled_back = await default_task
        assert rolled_back["day_prompt"] == "WORLD_A_ONLY", rolled_back
        assert (await service._load_raw_map_config())["day_prompt"] == "WORLD_A_ONLY"
        assert await service.get_active_world_id() == world_a
    finally:
        await db.close()
