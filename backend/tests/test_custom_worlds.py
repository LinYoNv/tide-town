"""Full-stack test suite for custom worlds, Schema v10 migration, atomic switching,
semantic decoupling, world-pack import/export security, AI planning, and batch map-asset queue.

All database & API tests run against real SQLite + real FastAPI routes (``create_app``).
External LLM and image-generation backends are explicitly marked ``[STUB: LLM]`` / ``[STUB: ImageGen]``.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import re
import sqlite3
import struct
import time
import zipfile
import zlib
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import httpx
import pytest

from app.api.system import PUBLIC_CONFIG_KEYS
from app.chat.timeline_service import TimelineService
from app.config import AppError, Settings
from app.db.database import Database, utc_now_iso
from app.db.migrations import (
    BUILTIN_TIDE_TOWN_WORLD_ID,
    DEFAULT_FLOORPLAN_PROMPTS,
    DEFAULT_ROOM_BG_PROMPTS,
    DEFAULT_ROOM_ROLES,
    DEFAULT_TIDE_TOWN_DAY_PROMPT,
    DEFAULT_TIDE_TOWN_MAP_NEGATIVE_PROMPT,
    DEFAULT_TIDE_TOWN_NIGHT_PROMPT,
    SCHEMA_VERSION,
    run_migrations,
)
from app.image_gen.chat_image import (
    _build_image_system_prompt,
    _load_room_info,
    compose_image_prompt_with_chat_main,
    extract_scene_anchor_from_bg_prompt,
)
from app.llm.client import LLMResult
from app.main import create_app
from app.world import world_ai_service
from app.world.map_service import MapService, _parse_safe_asset_id
from app.world.schedule_service import (
    ScheduleService,
    _resolve_user_bedroom_room_id,
    is_auto_schedule_excluded_room,
    load_active_world_meta,
)
from app.world.transit_service import CharacterTransitService
from app.world.world_ai_service import (
    DEFAULT_MAP_NEGATIVE_PROMPT,
    GPT_IMAGE_NO_PEOPLE_SUFFIX,
    WorldAssetJobManager,
    ai_plan_world,
    augment_prompt_for_backend,
    build_map_generation_overrides,
)
from app.world.world_service import (
    ALLOWED_ROOM_ROLES,
    ALLOWED_THEME_KEYS,
    WORLD_PACK_FORMAT,
    WORLD_PACK_SCHEMA_VERSION,
    WorldService,
)
from app.worldbook.engine import WorldbookEngine

TEST_PASSWORD = "CustomWorldsTest!2026"
TZ = ZoneInfo("Asia/Shanghai")
REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Shared Helpers & Explicit External Doubles
# ---------------------------------------------------------------------------


def _make_png(rgb: tuple[int, int, int] = (48, 160, 220)) -> bytes:
    """Build a minimal valid 1x1 PNG image with real PNG magic bytes and CRC."""

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes([0, rgb[0], rgb[1], rgb[2]]))
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _make_png_data_uri(rgb: tuple[int, int, int] = (48, 160, 220)) -> str:
    return f"data:image/png;base64,{base64.b64encode(_make_png(rgb)).decode('ascii')}"


def _build_zip_bytes(files: dict[str, bytes], *, symlink_entries: list[str] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
        for sym_name in symlink_entries or []:
            info = zipfile.ZipInfo(sym_name)
            info.create_system = 3  # Unix
            info.external_attr = (0o120777 << 16)
            zf.writestr(info, b"/etc/passwd")
    return buf.getvalue()


class _RecordingWSHub:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append((event_type, dict(payload)))

    def by_type(self, event_type: str) -> list[dict[str, Any]]:
        return [payload for et, payload in self.events if et == event_type]


class _StubLLM:
    """[STUB: LLM] Deterministic LLM double capturing prompts & returning scripted responses."""

    def __init__(self, responses: list[dict[str, Any] | str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        purpose: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        manifest: dict[str, Any] | None = None,
        character_id: str | None = None,
        **_kwargs: Any,
    ) -> LLMResult:
        self.calls.append(
            {
                "purpose": purpose,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "manifest": manifest,
                "character_id": character_id,
            }
        )
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        raw = self._responses[idx]
        content = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
        return LLMResult(
            content=content,
            thought_content="",
            raw_reasoning="",
            trace_id=f"stub_world_{len(self.calls)}",
            provider_id="stub_provider",
            model_id="stub_model",
        )


@asynccontextmanager
async def _open_test_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    walk_seconds_per_hop: str = "0",
) -> AsyncIterator[tuple[Any, Any, httpx.AsyncClient, dict[str, str]]]:
    """Boot real create_app() with isolated SQLite + data_dir and authenticated AsyncClient."""
    monkeypatch.setenv("RP_TOWN_DISABLE_SCHEDULER", "1")
    monkeypatch.setenv("RP_TOWN_WALK_SECONDS_PER_HOP", walk_seconds_per_hop)

    cfg = Settings(
        data_dir=tmp_path / "data",
        admin_password=TEST_PASSWORD,
    )
    app = create_app(settings=cfg)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            login_resp = await client.post(
                "/api/auth/login",
                json={"password": TEST_PASSWORD, "device_name": "pytest-worlds", "issue_token": True},
            )
            assert login_resp.status_code == 200
            token = login_resp.json()["token"]
            headers = {"Authorization": f"Bearer {token}"}
            yield app, app.state.container, client, headers


async def _table_info(db: Database, table_name: str) -> list[tuple[Any, ...]]:
    rows = await db.fetchall(f"PRAGMA table_info({table_name})")
    return [
        (int(r["cid"]), str(r["name"]), str(r["type"]), int(r["notnull"]), r["dflt_value"], int(r["pk"]))
        for r in rows
    ]


def _make_cyber_world_pack(
    *,
    world_id: str = "cyber_neon_city",
    with_assets: bool = False,
) -> dict[str, Any]:
    """Build a valid minimal custom world pack ('赛博霓虹城')."""
    overview_day = _make_png_data_uri((18, 220, 240)) if with_assets else None
    floor_fp = _make_png_data_uri((40, 30, 90)) if with_assets else None
    room_bg = _make_png_data_uri((210, 40, 180)) if with_assets else None
    return {
        "format": WORLD_PACK_FORMAT,
        "schema_version": WORLD_PACK_SCHEMA_VERSION,
        "world": {
            "id": world_id,
            "name": "赛博霓虹城",
            "badge_char": "霓",
            "subtitle": "雨夜全息霓虹与空中公寓",
            "genre_style": "cyberpunk",
            "theme_key": "cyber_neon",
            "world_prompt": "高耸入云的雨夜赛博都市，霓虹光影倒映在潮湿金属街道上。",
            "visual_style_prompt": "cyberpunk neon city, moody rain, holographic reflections",
            "map_negative_prompt": "medieval castle, rural farmland",
            "home_place_id": "neon_loft",
            "default_spawn_room_id": "neon_living",
            "user_bedroom_room_id": "neon_my_bed",
        },
        "overview": {
            "day_asset": overview_day,
            "night_asset": None,
            "day_prompt": "top-down cyberpunk neon city diorama map, moody rain, no humans, no text",
            "night_prompt": "top-down cyberpunk neon city at midnight, glowing rain streets, no humans, no text",
        },
        "places": [
            {
                "id": "neon_loft",
                "name": "高空安全屋",
                "description": "位于 68 层的全景落地窗空中公寓。",
                "category": "residential",
                "map_x": 26.0,
                "map_y": 32.0,
                "icon": "home",
                "sort_order": 1,
                "enabled": True,
                "floors": [
                    {
                        "id": "1f",
                        "name": "下层起居区",
                        "sort_order": 1,
                        "floorplan_asset": floor_fp,
                        "floorplan_prompt": "2D top-down architectural cutaway floorplan of cyberpunk loft, no humans, no text",
                    },
                    {
                        "id": "2f",
                        "name": "上层寝室区",
                        "sort_order": 2,
                        "floorplan_prompt": "2D top-down architectural cutaway floorplan of cyberpunk bedrooms, no humans, no text",
                    },
                ],
                "rooms": [
                    {
                        "id": "neon_living",
                        "floor_id": "1f",
                        "name": "全息客厅",
                        "description": "雨滴敲打落地窗的宽敞客厅。",
                        "room_role": "living",
                        "auto_schedule_excluded": False,
                        "room_x": 30.0,
                        "room_y": 50.0,
                        "bg_asset": room_bg,
                        "bg_prompt": "cyberpunk loft living room interior, moody rain window, no humans, no text",
                    },
                    {
                        "id": "neon_my_bed",
                        "floor_id": "2f",
                        "name": "主控卧室",
                        "description": "主角专属卧室。",
                        "room_role": "user_bedroom",
                        "auto_schedule_excluded": False,
                        "room_x": 25.0,
                        "room_y": 40.0,
                        "bg_prompt": "cyberpunk personal bedroom interior, no humans, no text",
                    },
                    {
                        "id": "neon_bed_1",
                        "floor_id": "2f",
                        "name": "东翼舱室",
                        "description": "同伴一号独立寝室。",
                        "room_role": "char_bedroom",
                        "auto_schedule_excluded": False,
                        "room_x": 60.0,
                        "room_y": 35.0,
                        "bg_prompt": "cyberpunk companion bedroom 1, no humans, no text",
                    },
                    {
                        "id": "neon_bed_2",
                        "floor_id": "2f",
                        "name": "西翼舱室",
                        "description": "同伴二号独立寝室。",
                        "room_role": "char_bedroom",
                        "auto_schedule_excluded": False,
                        "room_x": 75.0,
                        "room_y": 70.0,
                        "bg_prompt": "cyberpunk companion bedroom 2, no humans, no text",
                    },
                ],
            },
            {
                "id": "neon_arcade",
                "name": "雨街霓虹吧",
                "description": "合成波音乐与霓虹招牌交错的夜街酒吧。",
                "category": "commercial",
                "map_x": 74.0,
                "map_y": 64.0,
                "icon": "coffee",
                "sort_order": 2,
                "enabled": True,
                "floors": [
                    {
                        "id": "1f",
                        "name": "一层酒吧",
                        "sort_order": 1,
                        "floorplan_prompt": "2D top-down architectural cutaway floorplan of neon bar, no humans, no text",
                    }
                ],
                "rooms": [
                    {
                        "id": "neon_bar",
                        "floor_id": "1f",
                        "name": "合成波吧台",
                        "description": "微光流动的金属吧台。",
                        "room_role": "public",
                        "auto_schedule_excluded": False,
                        "room_x": 50.0,
                        "room_y": 50.0,
                        "bg_prompt": "cyberpunk neon bar interior, rain window, no humans, no text",
                    }
                ],
            },
        ],
        "worldbook_entries": [
            {
                "id": "wb_cyber_rain",
                "name": "雨夜能源管制",
                "content": "赛博霓虹城每晚十点进入低噪全息模式。",
                "enabled": True,
                "trigger_mode": "keyword",
                "keywords": ["全息", "霓虹"],
                "priority": 90,
                "scope_place_id": "neon_arcade",
                "scope_room_id": "neon_bar",
            }
        ],
    }


def _build_legacy_v9_db_sync(db_path: Path, *, now: str, custom_world_prompt: str) -> None:
    """Downgrade a fresh DB file in-place to authentic Schema v9 state with realistic user data."""
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=OFF;")
        conn.executescript(
            f"""
            DROP TABLE IF EXISTS character_world_profiles;
            DROP TABLE IF EXISTS worlds;
            DROP TABLE IF EXISTS worldbook_entries;
            DROP TABLE IF EXISTS rooms;
            DROP TABLE IF EXISTS town_places;

            CREATE TABLE town_places (
              id              TEXT PRIMARY KEY,
              name            TEXT NOT NULL,
              description     TEXT NOT NULL DEFAULT '',
              category        TEXT NOT NULL DEFAULT 'residential',
              map_x           REAL NOT NULL DEFAULT 50.0,
              map_y           REAL NOT NULL DEFAULT 50.0,
              cover_image_url TEXT,
              icon            TEXT,
              sort_order      INTEGER NOT NULL DEFAULT 0,
              enabled         INTEGER NOT NULL DEFAULT 1,
              created_at      TEXT NOT NULL,
              floors_json     TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE rooms (
              id              TEXT PRIMARY KEY,
              place_id        TEXT NOT NULL REFERENCES town_places(id) ON DELETE CASCADE,
              name            TEXT NOT NULL,
              description     TEXT NOT NULL DEFAULT '',
              room_x          REAL NOT NULL DEFAULT 50.0,
              room_y          REAL NOT NULL DEFAULT 50.0,
              bg_image_url    TEXT,
              icon            TEXT,
              sort_order      INTEGER NOT NULL DEFAULT 0,
              enabled         INTEGER NOT NULL DEFAULT 1,
              created_at      TEXT NOT NULL,
              floor_id        TEXT NOT NULL DEFAULT '1f'
            );
            CREATE INDEX idx_rooms_place ON rooms(place_id, sort_order);

            CREATE TABLE worldbook_entries (
              id                  TEXT PRIMARY KEY,
              name                TEXT NOT NULL,
              content             TEXT NOT NULL,
              enabled             INTEGER NOT NULL DEFAULT 1,
              trigger_mode        TEXT NOT NULL DEFAULT 'keyword' CHECK (trigger_mode IN ('constant', 'keyword', 'regex')),
              keywords_json       TEXT NOT NULL DEFAULT '[]',
              secondary_keys_json TEXT NOT NULL DEFAULT '[]',
              secondary_logic     TEXT NOT NULL DEFAULT 'and_any' CHECK (secondary_logic IN ('and_any', 'and_all', 'not_any')),
              scan_depth          INTEGER NOT NULL DEFAULT 6,
              insertion_slot      TEXT NOT NULL DEFAULT 'dynamic_tail' CHECK (insertion_slot IN ('static_prefix', 'dynamic_tail')),
              priority            INTEGER NOT NULL DEFAULT 100,
              scope_character_id  TEXT REFERENCES characters(id) ON DELETE CASCADE,
              scope_place_id      TEXT REFERENCES town_places(id) ON DELETE CASCADE,
              scope_room_id       TEXT REFERENCES rooms(id) ON DELETE CASCADE,
              updated_at          TEXT NOT NULL
            );

            DELETE FROM schema_migrations WHERE version >= 10;
            DELETE FROM system_config WHERE key IN (
              'active_world_id', 'builtin_tide_town_seeded', 'builtin_tide_town_prompts_seeded'
            );
            """
        )

        conn.execute(
            """
            INSERT INTO system_config (key, value_json, updated_at)
            VALUES ('town_world_prompt', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (json.dumps(custom_world_prompt, ensure_ascii=False), now),
        )
        conn.execute(
            """
            INSERT INTO system_config (key, value_json, updated_at)
            VALUES ('town_map_config', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (json.dumps({"time_of_day_override": "dusk", "bg_cleared": False}, ensure_ascii=False), now),
        )

        home_floors = json.dumps(
            [
                {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1, "bg_cleared": False},
                {"id": "2f", "name": "二楼 · 卧室区", "sort_order": 2, "bg_cleared": False},
                {"id": "b1", "name": "负一楼 · 秘密地下室", "sort_order": 3, "bg_cleared": False},
            ],
            ensure_ascii=False,
        )
        single_floor = json.dumps(
            [{"id": "1f", "name": "一楼", "sort_order": 1, "bg_cleared": False}],
            ensure_ascii=False,
        )
        conn.executemany(
            """
            INSERT INTO town_places
              (id, name, description, category, map_x, map_y, icon, sort_order, enabled, created_at, floors_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            [
                ("home", "主角的家", "两层海滨住宅", "residential", 10.5, 22.0, "home", 1, now, home_floors),
                ("cafe", "街角咖啡馆", "木质咖啡馆", "commercial", 89.5, 21.0, "coffee", 2, now, single_floor),
                ("park", "中心公园", "环湖公园", "outdoor", 83.5, 52.0, "trees", 3, now, single_floor),
                ("bookstore", "小镇书店", "独立书店", "public", 44.5, 80.0, "book-open", 4, now, single_floor),
            ],
        )
        conn.executemany(
            """
            INSERT INTO rooms
              (id, place_id, name, description, room_x, room_y, icon, sort_order, enabled, created_at, floor_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            [
                ("home_living", "home", "客厅", "公共起居室", 27.0, 52.0, "sofa", 1, now, "1f"),
                ("home_kitchen", "home", "厨房", "开放式厨房", 73.0, 30.0, "utensils", 2, now, "1f"),
                ("home_bath", "home", "浴室", "洁净浴室", 73.0, 74.0, "bath", 3, now, "1f"),
                ("home_my_bedroom", "home", "我的卧室", "主角主卧", 34.0, 28.0, "bed", 4, now, "2f"),
                ("home_char_a_bedroom", "home", "角色A的卧室", "A独立卧室", 73.0, 28.0, "bed-double", 5, now, "2f"),
                ("home_char_b_bedroom", "home", "角色B的卧室", "B独立卧室", 74.0, 70.0, "bed-double", 6, now, "2f"),
                ("home_star_bedroom", "home", "星野的卧室", "自定义角色卧室", 50.0, 62.0, "bed-double", 7, now, "2f"),
                ("home_secret_basement", "home", "秘密地下室", "隐秘收藏间", 50.0, 50.0, "lock", 8, now, "b1"),
                ("cafe_bar", "cafe", "吧台座位", "高脚凳吧台", 31.0, 54.0, "cup-soda", 1, now, "1f"),
                ("cafe_window", "cafe", "窗边卡座", "落地窗卡座", 71.0, 52.0, "armchair", 2, now, "1f"),
                ("park_lake", "park", "湖边长椅", "面朝湖面", 73.0, 52.0, "waves", 1, now, "1f"),
                ("park_path", "park", "树荫步道", "梧桐树小路", 25.0, 50.0, "footprints", 2, now, "1f"),
                ("bookstore_reading", "bookstore", "静读区", "阅读角", 29.0, 50.0, "book-open", 1, now, "1f"),
                ("bookstore_terrace", "bookstore", "二楼露台", "露天阳台", 72.0, 50.0, "sun", 2, now, "1f"),
            ],
        )

        routine_a = json.dumps(
            {
                "wake_hour": 7,
                "sleep_hour": 23,
                "bedroom_room_id": "home_char_a_bedroom",
                "favorite_rooms": ["cafe_window", "bookstore_reading"],
            },
            ensure_ascii=False,
        )
        routine_star = json.dumps(
            {
                "wake_hour": 8,
                "sleep_hour": 23,
                "bedroom_room_id": "home_star_bedroom",
                "favorite_rooms": ["park_lake"],
            },
            ensure_ascii=False,
        )
        conn.executemany(
            """
            INSERT INTO characters
              (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            [
                ("char_a", "林汐", "温婉室友", "你是林汐，温和细心。", routine_a, 1, now, now),
                ("char_star", "星野", "观星爱好者", "你是星野，喜欢晚风与星图。", routine_star, 2, now, now),
            ],
        )
        conn.executemany(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, activity_basis, sleep_state, mood_updated_at, updated_at)
            VALUES (?, ?, ?, 'planned', 'awake', ?, ?)
            """,
            [
                ("char_a", "cafe_window", "品尝手冲咖啡", now, now),
                ("char_star", "home_star_bedroom", "整理天文笔记", now, now),
            ],
        )
        conn.execute(
            """
            INSERT INTO worldbook_entries
              (id, name, content, enabled, trigger_mode, keywords_json, secondary_keys_json,
               secondary_logic, scan_depth, insertion_slot, priority,
               scope_character_id, scope_place_id, scope_room_id, updated_at)
            VALUES ('wb_v9_living', '客厅旧茶壶', '茶几上永远放着温热的柑橘红茶。', 1, 'keyword',
                    '["红茶"]', '[]', 'and_any', 6, 'dynamic_tail', 100,
                    NULL, 'home', 'home_living', ?)
            """,
            (now,),
        )
        conn.executemany(
            """
            INSERT INTO timeline_messages
              (seq, channel, room_key, room_id, sender_type, sender_id, visible_char_ids_json, content, created_at)
            VALUES (?, 'in_person', ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (1, "room:home_living", "home_living", "user", "user", '["char_a"]', "今天客厅真暖和", now),
                (2, "room:cafe_window", "cafe_window", "character", "char_a", '["char_a"]', "刚冲好一壶耶加雪菲", now),
            ],
        )
        conn.commit()
    finally:
        conn.close()


async def _seed_character(
    db: Database,
    *,
    char_id: str,
    name: str,
    room_id: str,
    bedroom_room_id: str | None,
    favorite_rooms: list[str] | None = None,
    sleep_state: str = "awake",
    sort_order: int = 1,
) -> None:
    now = utc_now_iso()
    routine = {
        "wake_hour": 7,
        "sleep_hour": 23,
        "bedroom_room_id": bedroom_room_id,
        "favorite_rooms": list(favorite_rooms or []),
    }
    async with db.write_transaction() as conn:
        await conn.execute(
            """
            INSERT INTO characters
              (id, name, short_bio, persona_text, default_routine_json, sort_order, enabled, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                char_id,
                name,
                f"{name}的简介",
                f"你是{name}，性格温柔细腻，喜欢独立安排生活。",
                json.dumps(routine, ensure_ascii=False),
                sort_order,
                now,
                now,
            ),
        )
        await conn.execute(
            """
            INSERT INTO character_states
              (character_id, room_id, activity_text, activity_basis, sleep_state, mood_updated_at, updated_at)
            VALUES (?, ?, '日常活动', 'planned', ?, ?, ?)
            """,
            (char_id, room_id, sleep_state, now, now),
        )


# ===========================================================================
# Group 1: Schema v10 迁移与防复活
# ===========================================================================


@pytest.mark.asyncio
async def test_v10_cold_start_defaults_and_semantic_roles(tmp_path: Path) -> None:
    """Cold start creates SCHEMA_VERSION == 16, built-in tide_town, 4 places, 12 rooms & exact roles."""
    assert SCHEMA_VERSION == 16
    db = Database(tmp_path / "cold_v10.db")
    await db.connect()
    try:
        await run_migrations(db)
        await run_migrations(db)  # strictly idempotent

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        world_rows = await db.fetchall("SELECT * FROM worlds")
        assert [str(r["id"]) for r in world_rows] == [BUILTIN_TIDE_TOWN_WORLD_ID]
        tt = world_rows[0]
        assert tt["name"] == "潮汐小镇"
        assert int(tt["is_builtin"]) == 1
        assert tt["theme_key"] == "warm_paper"
        assert tt["home_place_id"] == "home"
        assert tt["default_spawn_room_id"] == "home_living"
        assert tt["user_bedroom_room_id"] == "home_my_bedroom"

        assert await db.get_config("active_world_id") == BUILTIN_TIDE_TOWN_WORLD_ID
        assert await db.get_config("builtin_tide_town_seeded") == "1"

        places = await db.fetchall("SELECT id, world_id FROM town_places")
        assert {(str(r["id"]), str(r["world_id"])) for r in places} == {
            ("home", "tide_town"),
            ("cafe", "tide_town"),
            ("park", "tide_town"),
            ("bookstore", "tide_town"),
        }

        rooms = await db.fetchall("SELECT id, room_role, auto_schedule_excluded FROM rooms")
        assert len(rooms) == 12
        actual_roles = {
            str(r["id"]): (str(r["room_role"]), int(r["auto_schedule_excluded"]))
            for r in rooms
        }
        assert actual_roles == DEFAULT_ROOM_ROLES
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_v9_to_v10_lossless_migration_backfill_and_parity(tmp_path: Path) -> None:
    """Upgrading a real v9 DB preserves all custom data, backfills profiles & roles, and matches fresh schema."""
    now = utc_now_iso()
    custom_prompt = "  保留原始空白与换行\n潮汐小镇·旧档专属设定。  "

    # Fresh v10 reference DB for strict PRAGMA table_info parity
    fresh_db = Database(tmp_path / "fresh_v10.db")
    await fresh_db.connect()
    try:
        await run_migrations(fresh_db)
        fresh_schemas = {
            tbl: await _table_info(fresh_db, tbl)
            for tbl in ("town_places", "rooms", "worldbook_entries", "worlds", "character_world_profiles")
        }
    finally:
        await fresh_db.close()

    # Build authentic v9 DB and upgrade twice
    legacy_path = tmp_path / "legacy_v9.db"
    setup_db = Database(legacy_path)
    await setup_db.connect()
    await run_migrations(setup_db)
    await setup_db.close()

    _build_legacy_v9_db_sync(legacy_path, now=now, custom_world_prompt=custom_prompt)

    db = Database(legacy_path)
    await db.connect()
    try:
        await run_migrations(db)
        await run_migrations(db)  # idempotency check

        versions = {int(r["version"]) for r in await db.fetchall("SELECT version FROM schema_migrations")}
        assert versions == set(range(1, SCHEMA_VERSION + 1))

        # 100% column parity with cold-started v10 DB
        for tbl, expected_info in fresh_schemas.items():
            assert await _table_info(db, tbl) == expected_info, f"PRAGMA table_info mismatch for {tbl}"

        # Built-in tide_town world row preserves custom prompt verbatim + map_config
        world = await db.fetchone("SELECT * FROM worlds WHERE id = 'tide_town'")
        assert world is not None
        assert world["world_prompt"] == custom_prompt
        assert json.loads(world["map_config_json"])["time_of_day_override"] == "dusk"

        # Semantic room roles inferred accurately for default + custom rooms + secret basement
        rooms = {
            str(r["id"]): (str(r["room_role"]), int(r["auto_schedule_excluded"]))
            for r in await db.fetchall("SELECT id, room_role, auto_schedule_excluded FROM rooms")
        }
        assert rooms["home_secret_basement"] == ("private_excluded", 1)
        assert rooms["home_star_bedroom"] == ("char_bedroom", 0)
        assert rooms["home_my_bedroom"] == ("user_bedroom", 0)
        assert rooms["home_living"] == ("living", 0)
        assert rooms["cafe_window"] == ("public", 0)

        # character_world_profiles backfilled cleanly for all existing characters
        profiles = {
            str(r["character_id"]): dict(r)
            for r in await db.fetchall(
                "SELECT * FROM character_world_profiles WHERE world_id = 'tide_town'"
            )
        }
        assert set(profiles.keys()) == {"char_a", "char_star"}
        assert profiles["char_a"]["room_id"] == "cafe_window"
        assert profiles["char_a"]["bedroom_room_id"] == "home_char_a_bedroom"
        assert json.loads(profiles["char_a"]["favorite_rooms_json"]) == ["cafe_window", "bookstore_reading"]
        assert profiles["char_star"]["room_id"] == "home_star_bedroom"
        assert profiles["char_star"]["bedroom_room_id"] == "home_star_bedroom"
        assert json.loads(profiles["char_star"]["favorite_rooms_json"]) == ["park_lake"]

        # Existing worldbook_entries & timeline_messages 100% preserved
        wb = await db.fetchone("SELECT * FROM worldbook_entries WHERE id = 'wb_v9_living'")
        assert wb is not None
        assert wb["scope_room_id"] == "home_living"
        assert wb["scope_world_id"] is None

        msgs = await db.fetchall("SELECT seq, room_id, content FROM timeline_messages ORDER BY seq ASC")
        assert [(int(m["seq"]), str(m["room_id"]), str(m["content"])) for m in msgs] == [
            (1, "home_living", "今天客厅真暖和"),
            (2, "cafe_window", "刚冲好一壶耶加雪菲"),
        ]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_v10_migration_anti_resurrection_after_deleting_default_place_and_room(
    tmp_path: Path,
) -> None:
    """Deleting a default place or room never resurrects on subsequent run_migrations() calls."""
    now = utc_now_iso()

    # Case A: Cold-started v10 DB
    cold_db = Database(tmp_path / "cold_anti_res.db")
    await cold_db.connect()
    try:
        await run_migrations(cold_db)
        await cold_db.execute_write("DELETE FROM rooms WHERE id = 'cafe_bar'")
        await cold_db.execute_write("DELETE FROM town_places WHERE id = 'bookstore'")

        await run_migrations(cold_db)
        await run_migrations(cold_db)

        place_ids = {str(r["id"]) for r in await cold_db.fetchall("SELECT id FROM town_places")}
        room_ids = {str(r["id"]) for r in await cold_db.fetchall("SELECT id FROM rooms")}
        assert place_ids == {"home", "cafe", "park"}
        assert "bookstore" not in place_ids
        assert "cafe_bar" not in room_ids
        assert "bookstore_reading" not in room_ids
        assert "bookstore_terrace" not in room_ids
    finally:
        await cold_db.close()

    # Case B: Upgraded v9 -> v10 DB
    v9_path = tmp_path / "v9_anti_res.db"
    setup_db = Database(v9_path)
    await setup_db.connect()
    await run_migrations(setup_db)
    await setup_db.close()
    _build_legacy_v9_db_sync(v9_path, now=now, custom_world_prompt="旧世界设定")

    v9_db = Database(v9_path)
    await v9_db.connect()
    try:
        await run_migrations(v9_db)
        assert await v9_db.get_config("builtin_tide_town_seeded") == "1"

        await v9_db.execute_write("DELETE FROM rooms WHERE id = 'cafe_bar'")
        await v9_db.execute_write("DELETE FROM town_places WHERE id = 'park'")

        await run_migrations(v9_db)
        await run_migrations(v9_db)

        place_ids = {str(r["id"]) for r in await v9_db.fetchall("SELECT id FROM town_places")}
        room_ids = {str(r["id"]) for r in await v9_db.fetchall("SELECT id FROM rooms")}
        assert place_ids == {"home", "cafe", "bookstore"}
        assert "park" not in place_ids
        assert "park_lake" not in room_ids
        assert "cafe_bar" not in room_ids
    finally:
        await v9_db.close()


@pytest.mark.asyncio
async def test_v10_system_config_exposes_active_world_and_protects_readonly_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/system/config exposes active_world_id & active_world; PUT rejects overwriting them."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        resp = await client.get("/api/system/config", headers=headers)
        assert resp.status_code == 200
        cfg = resp.json()
        assert set(cfg.keys()) == set(PUBLIC_CONFIG_KEYS)
        assert cfg["active_world_id"] == BUILTIN_TIDE_TOWN_WORLD_ID
        assert cfg["active_world"]["id"] == BUILTIN_TIDE_TOWN_WORLD_ID
        assert cfg["active_world"]["theme_key"] == "warm_paper"
        assert cfg["active_world"]["is_builtin"] is True

        for ro_key, bad_val in (("active_world_id", "cyber_neon_city"), ("active_world", {"id": "x"})):
            bad = await client.put("/api/system/config", json={ro_key: bad_val}, headers=headers)
            assert bad.status_code == 400
            assert bad.json()["error"]["code"] == "ERR_INVALID_CONFIG"


# ===========================================================================
# Group 2: 多世界 CRUD 与原子切换 (activate_world)
# ===========================================================================


@pytest.mark.asyncio
async def test_world_crud_and_deletion_protection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """World CRUD lifecycle: create/update/protect builtin & active/delete inactive + clean disk dir."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        # 1. List worlds includes built-in tide_town
        list_resp = await client.get("/api/worlds", headers=headers)
        assert list_resp.status_code == 200
        body = list_resp.json()
        assert body["active_world_id"] == "tide_town"
        assert [w["id"] for w in body["worlds"]] == ["tide_town"]
        assert body["worlds"][0]["place_count"] == 4
        assert body["worlds"][0]["room_count"] == 12

        # 2. Create custom world '赛博霓虹城'
        raw_prompt = "  雨夜赛博都市，霓虹与全息广告交织。  \n"
        create_resp = await client.post(
            "/api/worlds",
            json={
                "id": "cyber_neon_city",
                "name": "赛博霓虹城",
                "badge_char": "霓",
                "subtitle": "雨夜全息都市",
                "genre_style": "cyberpunk",
                "theme_key": "cyber_neon",
                "world_prompt": raw_prompt,
                "visual_style_prompt": "cyberpunk neon city, moody rain",
            },
            headers=headers,
        )
        assert create_resp.status_code == 201
        created = create_resp.json()
        assert created["id"] == "cyber_neon_city"
        assert created["theme_key"] == "cyber_neon"
        assert created["visual_style_prompt"] == "cyberpunk neon city, moody rain"
        assert created["world_prompt"] == raw_prompt  # raw whitespace preserved
        assert created["is_builtin"] is False
        assert created["is_active"] is False

        # Add a place, room, and real uploaded PNG asset into cyber_neon_city's isolated asset dir
        p_resp = await client.post(
            "/api/places",
            json={
                "id": "neon_loft",
                "world_id": "cyber_neon_city",
                "name": "高空安全屋",
                "category": "residential",
            },
            headers=headers,
        )
        assert p_resp.status_code == 201
        r_resp = await client.post(
            "/api/rooms",
            json={
                "id": "neon_living",
                "place_id": "neon_loft",
                "name": "全息客厅",
                "room_role": "living",
            },
            headers=headers,
        )
        assert r_resp.status_code == 201

        up_resp = await client.post(
            "/api/map/assets",
            data={"role": "town_bg", "world_id": "cyber_neon_city"},
            files={"file": ("overview.png", _make_png((20, 220, 255)), "image/png")},
            headers=headers,
        )
        assert up_resp.status_code == 200
        world_asset_dir = container.settings.map_assets_dir / "cyber_neon_city"
        assert world_asset_dir.is_dir() and any(world_asset_dir.iterdir())

        # 3. Cannot delete built-in tide_town (400)
        del_builtin = await client.delete("/api/worlds/tide_town", headers=headers)
        assert del_builtin.status_code == 400
        assert del_builtin.json()["error"]["code"] == "ERR_WORLD_BUILTIN_PROTECTED"

        # 4. Activate cyber_neon_city -> cannot delete active world (400)
        act_resp = await client.post("/api/worlds/cyber_neon_city/activate", headers=headers)
        assert act_resp.status_code == 200
        assert act_resp.json()["activated"] is True

        del_active = await client.delete("/api/worlds/cyber_neon_city", headers=headers)
        assert del_active.status_code == 400
        assert del_active.json()["error"]["code"] == "ERR_WORLD_ACTIVE_PROTECTED"

        # 5. Switch back to tide_town, then delete inactive custom world + verify isolated dir removed
        back_resp = await client.post("/api/worlds/tide_town/activate", headers=headers)
        assert back_resp.status_code == 200

        del_ok = await client.delete("/api/worlds/cyber_neon_city", headers=headers)
        assert del_ok.status_code == 200
        assert del_ok.json() == {"deleted": True, "id": "cyber_neon_city"}
        assert not world_asset_dir.exists()

        # Verify DB rows cleaned and tide_town intact
        assert (await client.get("/api/worlds/cyber_neon_city", headers=headers)).status_code == 404
        tt_places = await container.db.fetchall("SELECT id FROM town_places WHERE world_id = 'tide_town'")
        assert {str(r["id"]) for r in tt_places} == {"home", "cafe", "park", "bookstore"}


@pytest.mark.asyncio
async def test_activate_world_map_isolation_and_no_preset_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching to a custom world isolates /api/map/town and never leaks tide_town defaults or presets."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        pack = _make_cyber_world_pack(with_assets=False)
        imp = await client.post("/api/worlds/import?activate=true", json=pack, headers=headers)
        assert imp.status_code == 200
        assert imp.json()["activated"] is True

        town_resp = await client.get("/api/map/town", headers=headers)
        assert town_resp.status_code == 200
        town = town_resp.json()

        # Only custom world's places exist; zero tide_town leak
        place_ids = {p["id"] for p in town["places"]}
        assert place_ids == {"neon_loft", "neon_arcade"}
        assert place_ids.isdisjoint({"home", "cafe", "park", "bookstore"})

        # Strict SVG degradation — NEVER falls back to backend/assets/map-defaults/
        mc = town["map_config"]
        assert mc["bg_mode"] == "svg"
        assert mc["has_preset_bg"] is False
        assert mc["bg_asset_id"] is None
        assert mc["bg_image_url"] is None
        assert "town-overview-afternoon" not in town_resp.text
        assert "town-overview-night" not in town_resp.text
        assert town["world"]["id"] == "cyber_neon_city"
        assert town["world"]["theme_key"] == "cyber_neon"
        assert town["user_room_id"] == "neon_living"

        # L2 place detail also uses SVG with zero preset fallback, and tide_town 'home' returns 404
        loft_resp = await client.get("/api/map/places/neon_loft", headers=headers)
        assert loft_resp.status_code == 200
        loft = loft_resp.json()
        assert all(fl["bg_mode"] == "svg" and fl["has_preset"] is False for fl in loft["place"]["floors"])
        assert all(rm["bg_image_url"] is None for rm in loft["rooms"])
        assert (await client.get("/api/map/places/home", headers=headers)).status_code == 404


@pytest.mark.asyncio
async def test_activate_world_preserves_worldbook_entries_without_cascade_and_no_cross_trigger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching worlds never cascade-deletes tide_town room-scoped worldbook entries and blocks cross-trigger."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        wb_engine = WorldbookEngine(db=container.db, settings=container.settings)
        await wb_engine.create_entry(
            {
                "id": "wb_tide_living_secret",
                "name": "客厅壁炉记忆",
                "content": "潮汐小镇客厅的壁炉旁刻着旧年的潮汐刻度。",
                "trigger_mode": "keyword",
                "keywords": ["壁炉"],
                "scope_room_id": "home_living",
            }
        )
        await wb_engine.create_entry(
            {
                "id": "wb_tide_living_const",
                "name": "客厅常驻氛围",
                "content": "海风从潮汐小镇客厅落地窗轻轻吹进来。",
                "trigger_mode": "constant",
                "scope_room_id": "home_living",
            }
        )

        # Import & activate custom world
        imp = await client.post(
            "/api/worlds/import?activate=true",
            json=_make_cyber_world_pack(with_assets=False),
            headers=headers,
        )
        assert imp.status_code == 200

        # Old tide_town entries STILL exist in DB (NOT deleted by ON DELETE CASCADE)
        still_present = await container.db.fetchall(
            "SELECT id FROM worldbook_entries WHERE id IN ('wb_tide_living_secret', 'wb_tide_living_const')"
        )
        assert {str(r["id"]) for r in still_present} == {
            "wb_tide_living_secret",
            "wb_tide_living_const",
        }

        # Under active cyber_neon_city: neither entry triggers (even if caller passes home_living!)
        eval_new = await wb_engine.evaluate(["看看壁炉和全息投影"], room_id="neon_living")
        assert {e["id"] for e in eval_new.matched_entries}.isdisjoint(
            {"wb_tide_living_secret", "wb_tide_living_const"}
        )
        eval_cross_room = await wb_engine.evaluate(["壁炉"], room_id="home_living")
        assert {e["id"] for e in eval_cross_room.matched_entries}.isdisjoint(
            {"wb_tide_living_secret", "wb_tide_living_const"}
        )

        # Switch back to tide_town -> both entries trigger normally again in home_living
        back = await client.post("/api/worlds/tide_town/activate", headers=headers)
        assert back.status_code == 200
        eval_back = await wb_engine.evaluate(["壁炉"], room_id="home_living")
        assert {"wb_tide_living_secret", "wb_tide_living_const"}.issubset(
            {e["id"] for e in eval_back.matched_entries}
        )


@pytest.mark.asyncio
async def test_activate_world_preserves_historical_timeline_messages_room_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Historical timeline_messages keep old world's room_name & place_name via LEFT JOIN rooms."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_character(
            container.db,
            char_id="char_a",
            name="林汐",
            room_id="home_living",
            bedroom_room_id="home_char_a_bedroom",
        )
        timeline = TimelineService(db=container.db, settings=container.settings)

        await timeline.append_message(
            channel="in_person",
            room_key="room:home_living",
            room_id="home_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="在潮汐客厅喝早茶",
        )
        await timeline.append_message(
            channel="in_person",
            room_key="room:cafe_window",
            room_id="cafe_window",
            sender_type="character",
            sender_id="char_a",
            visible_char_ids=["char_a"],
            content="在咖啡馆窗边等你",
        )

        # Switch to custom world and append a new message
        imp = await client.post(
            "/api/worlds/import?activate=true",
            json=_make_cyber_world_pack(with_assets=False),
            headers=headers,
        )
        assert imp.status_code == 200

        await timeline.append_message(
            channel="in_person",
            room_key="room:neon_living",
            room_id="neon_living",
            sender_type="user",
            sender_id="user",
            visible_char_ids=["char_a"],
            content="来到霓虹全息客厅啦",
        )

        all_msgs = await timeline.list_messages(limit=20)
        by_content = {m["content"]: m for m in all_msgs}
        assert by_content["在潮汐客厅喝早茶"]["room_name"] == "客厅"
        assert by_content["在潮汐客厅喝早茶"]["place_name"] == "主角的家"
        assert by_content["在咖啡馆窗边等你"]["room_name"] == "窗边卡座"
        assert by_content["在咖啡馆窗边等你"]["place_name"] == "街角咖啡馆"
        assert by_content["来到霓虹全息客厅啦"]["room_name"] == "全息客厅"
        assert by_content["来到霓虹全息客厅啦"]["place_name"] == "高空安全屋"


@pytest.mark.asyncio
async def test_activate_world_character_profiles_auto_assign_and_roundtrip_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Switching worlds auto-assigns char_bedrooms & spawn positions, and switching back restores exact profiles."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_character(
            container.db,
            char_id="char_a",
            name="林汐",
            room_id="cafe_window",
            bedroom_room_id="home_char_a_bedroom",
            favorite_rooms=["cafe_window", "bookstore_reading"],
            sleep_state="awake",
            sort_order=1,
        )
        await _seed_character(
            container.db,
            char_id="char_b",
            name="白桃",
            room_id="park_lake",
            bedroom_room_id="home_char_b_bedroom",
            favorite_rooms=["park_lake"],
            sleep_state="asleep",
            sort_order=2,
        )

        # Import & activate cyber_neon_city
        imp = await client.post(
            "/api/worlds/import?activate=true",
            json=_make_cyber_world_pack(with_assets=False),
            headers=headers,
        )
        assert imp.status_code == 200

        async def _char_snapshot(cid: str) -> tuple[str | None, str | None, list[str]]:
            row = await container.db.fetchone(
                """
                SELECT cs.room_id, c.default_routine_json
                FROM characters c
                JOIN character_states cs ON cs.character_id = c.id
                WHERE c.id = ?
                """,
                (cid,),
            )
            assert row is not None
            routine = json.loads(row["default_routine_json"] or "{}")
            return row["room_id"], routine.get("bedroom_room_id"), list(routine.get("favorite_rooms") or [])

        # In cyber_neon_city: awake char_a -> default_spawn (neon_living) + unique char_bedroom;
        # asleep char_b -> its newly assigned unique char_bedroom
        room_a_cyber, bed_a_cyber, _ = await _char_snapshot("char_a")
        room_b_cyber, bed_b_cyber, _ = await _char_snapshot("char_b")
        assert room_a_cyber == "neon_living"
        assert {bed_a_cyber, bed_b_cyber} == {"neon_bed_1", "neon_bed_2"}
        assert bed_a_cyber != bed_b_cyber
        assert room_b_cyber == bed_b_cyber

        # Move char_a inside cyber_neon_city & set favorite_rooms to verify 2nd switch restores it
        await container.db.execute_write(
            "UPDATE character_states SET room_id = 'neon_bar' WHERE character_id = 'char_a'"
        )
        routine_a_cyber = {
            "wake_hour": 7,
            "sleep_hour": 23,
            "bedroom_room_id": bed_a_cyber,
            "favorite_rooms": ["neon_bar"],
        }
        await container.db.execute_write(
            "UPDATE characters SET default_routine_json = ? WHERE id = 'char_a'",
            (json.dumps(routine_a_cyber, ensure_ascii=False),),
        )

        # Switch back to tide_town -> exact original positions, bedrooms, and favorite_rooms restored!
        back = await client.post("/api/worlds/tide_town/activate", headers=headers)
        assert back.status_code == 200

        room_a_tt, bed_a_tt, favs_a_tt = await _char_snapshot("char_a")
        room_b_tt, bed_b_tt, favs_b_tt = await _char_snapshot("char_b")
        assert (room_a_tt, bed_a_tt, favs_a_tt) == (
            "cafe_window",
            "home_char_a_bedroom",
            ["cafe_window", "bookstore_reading"],
        )
        assert (room_b_tt, bed_b_tt, favs_b_tt) == (
            "park_lake",
            "home_char_b_bedroom",
            ["park_lake"],
        )

        # Switch back into cyber_neon_city -> char_a restores to neon_bar with favorite_rooms=['neon_bar']
        again = await client.post("/api/worlds/cyber_neon_city/activate", headers=headers)
        assert again.status_code == 200
        assert await _char_snapshot("char_a") == ("neon_bar", bed_a_cyber, ["neon_bar"])


@pytest.mark.asyncio
async def test_activate_world_atomically_cancels_in_flight_walks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-flight character walks are atomically cancelled on activate_world with zero cross-world arrival."""
    async with _open_test_app(tmp_path, monkeypatch, walk_seconds_per_hop="0.3") as (
        _app,
        container,
        client,
        headers,
    ):
        await _seed_character(
            container.db,
            char_id="char_a",
            name="林汐",
            room_id="home_living",
            bedroom_room_id="home_char_a_bedroom",
        )
        imp = await client.post(
            "/api/worlds/import?activate=false",
            json=_make_cyber_world_pack(with_assets=False),
            headers=headers,
        )
        assert imp.status_code == 200

        transit: CharacterTransitService = container.transit_service
        assert transit.is_enabled() is True

        # Start a real multi-hop walk in tide_town (home_living -> cafe_window)
        walk = await transit.start_walk(
            "char_a",
            "home_living",
            "cafe_window",
            target_activity="去咖啡馆看书",
        )
        assert walk is not None
        assert transit.get_transit("char_a") is not None

        # Atomically switch to cyber_neon_city while walk is in flight
        act = await client.post("/api/worlds/cyber_neon_city/activate", headers=headers)
        assert act.status_code == 200

        assert transit.get_transit("char_a") is None
        assert transit.get_all_transits() == {}

        # Wait past potential orphan timer window and confirm char_a remains in cyber_neon_city
        await asyncio.sleep(0.25)
        state = await container.db.fetchone(
            "SELECT room_id FROM character_states WHERE character_id = 'char_a'"
        )
        assert state is not None
        assert state["room_id"] == "neon_living"


# ===========================================================================
# Group 3: 语义解耦验证
# ===========================================================================


@pytest.mark.asyncio
async def test_semantic_private_excluded_room_blocked_regardless_of_name(tmp_path: Path) -> None:
    """Rooms marked private_excluded or auto_schedule_excluded=1 are excluded even without basement/地下室 names."""
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        ws_hub = _RecordingWSHub()
        world_svc = WorldService(db=db, settings=settings, ws_hub=ws_hub)

        sky_pack = {
            "format": WORLD_PACK_FORMAT,
            "schema_version": WORLD_PACK_SCHEMA_VERSION,
            "world": {
                "id": "sky_citadel",
                "name": "云端要塞",
                "badge_char": "云",
                "theme_key": "starry_academy",
                "home_place_id": "sky_hall",
                "default_spawn_room_id": "sky_living",
                "user_bedroom_room_id": "commander_suite",
            },
            "places": [
                {
                    "id": "sky_hall",
                    "name": "云端主殿",
                    "category": "residential",
                    "floors": [
                        {"id": "1f", "name": "一层", "sort_order": 1},
                        {"id": "3f", "name": "三层顶楼", "sort_order": 2},
                    ],
                    "rooms": [
                        {
                            "id": "sky_living",
                            "floor_id": "1f",
                            "name": "云廊大厅",
                            "room_role": "living",
                            "auto_schedule_excluded": False,
                        },
                        {
                            "id": "commander_suite",
                            "floor_id": "3f",
                            "name": "指挥官套房",
                            "room_role": "user_bedroom",
                            "auto_schedule_excluded": False,
                        },
                        {
                            "id": "wing_a_quarters",
                            "floor_id": "3f",
                            "name": "东翼居室",
                            "room_role": "char_bedroom",
                            "auto_schedule_excluded": False,
                        },
                        {
                            "id": "sky_vault",
                            "floor_id": "3f",
                            "name": "苍穹金库",
                            "room_role": "private_excluded",
                            "auto_schedule_excluded": True,
                        },
                        {
                            "id": "zen_garden",
                            "floor_id": "1f",
                            "name": "静心花庭",
                            "room_role": "general",
                            "auto_schedule_excluded": True,
                        },
                    ],
                },
                {
                    "id": "sky_plaza_place",
                    "name": "浮空广场",
                    "category": "outdoor",
                    "floors": [{"id": "1f", "name": "广场层", "sort_order": 1}],
                    "rooms": [
                        {
                            "id": "sky_plaza",
                            "floor_id": "1f",
                            "name": "云海观景台",
                            "room_role": "public",
                            "auto_schedule_excluded": False,
                        }
                    ],
                },
            ],
        }
        await world_svc.import_world_pack(sky_pack, activate=True)
        await _seed_character(
            db,
            char_id="char_sky",
            name="星铃",
            room_id="sky_living",
            bedroom_room_id="wing_a_quarters",
            favorite_rooms=["sky_plaza", "sky_vault"],
        )

        # Direct predicate checks (no 'basement'/'地下室'/'密室'/'b1' in ID/floor/name!)
        assert is_auto_schedule_excluded_room(
            {"id": "sky_vault", "floor_id": "3f", "name": "苍穹金库", "room_role": "private_excluded"}
        ) is True
        assert is_auto_schedule_excluded_room(
            {"id": "zen_garden", "floor_id": "1f", "name": "静心花庭", "room_role": "general", "auto_schedule_excluded": 1}
        ) is True
        assert is_auto_schedule_excluded_room(
            {"id": "sky_plaza", "floor_id": "1f", "name": "云海观景台", "room_role": "public", "auto_schedule_excluded": 0}
        ) is False

        # [STUB: LLM] Attempt to hallucinate sky_vault (hour 14) and zen_garden (hour 15)
        hallucinated_slots = []
        for h in range(24):
            if h < 7 or h == 23:
                rid, act = "wing_a_quarters", "深度睡眠"
            elif h == 14:
                rid, act = "sky_vault", "去苍穹金库巡视"
            elif h == 15:
                rid, act = "zen_garden", "在静心花庭独处"
            elif 10 <= h <= 13:
                rid, act = "sky_plaza", "在观景台吹风看云海"
            else:
                rid, act = "sky_living", "在云廊大厅整理星图"
            hallucinated_slots.append(
                {"hour": h, "room_id": rid, "activity": act, "detail_note": "", "companion_with": []}
            )

        stub_llm = _StubLLM(
            [
                {
                    "town_weather": "浮云晴朗",
                    "daily_outfit": "银白短斗篷配深蓝百褶裙",
                    "outfit_item_id": None,
                    "slots": hallucinated_slots,
                }
            ]
        )
        sched = ScheduleService(db=db, settings=settings, llm_client=stub_llm, ws_hub=ws_hub)
        await sched.generate_daily_schedule(
            "char_sky",
            local_date="2026-12-20",
            force_unlocked=True,
            now=datetime(2026, 12, 19, 10, 0, tzinfo=TZ),
        )

        # Catalog sent to LLM must omit BOTH sky_vault and zen_garden
        assert len(stub_llm.calls) == 1
        prompt_text = stub_llm.calls[0]["messages"][0]["content"]
        assert "sky_vault" not in prompt_text
        assert "zen_garden" not in prompt_text
        assert "sky_plaza" in prompt_text

        # Persisted slots must NEVER contain sky_vault or zen_garden
        saved_rows = await db.fetchall(
            "SELECT hour, room_id FROM schedule_slots WHERE character_id = 'char_sky' AND local_date = '2026-12-20'"
        )
        assert len(saved_rows) == 24
        saved_by_hour = {int(r["hour"]): str(r["room_id"]) for r in saved_rows}
        assert "sky_vault" not in saved_by_hour.values()
        assert "zen_garden" not in saved_by_hour.values()
        assert saved_by_hour[14] == "sky_living"
        assert saved_by_hour[15] == "sky_living"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_semantic_user_bedroom_recognized_by_room_role_regardless_of_id(tmp_path: Path) -> None:
    """room_role='user_bedroom' (even when id='commander_suite') is enforced by planner guard & revisor."""
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        world_svc = WorldService(db=db, settings=settings)

        # Deliberately omit world.user_bedroom_room_id to ALSO verify pure room_role='user_bedroom' detection
        pack = {
            "format": WORLD_PACK_FORMAT,
            "schema_version": WORLD_PACK_SCHEMA_VERSION,
            "world": {
                "id": "fleet_station",
                "name": "星港空间站",
                "badge_char": "港",
                "theme_key": "cyber_neon",
                "home_place_id": "habitat_deck",
                "default_spawn_room_id": "deck_lounge",
            },
            "places": [
                {
                    "id": "habitat_deck",
                    "name": "居住甲板",
                    "category": "residential",
                    "floors": [{"id": "1f", "name": "居住层", "sort_order": 1}],
                    "rooms": [
                        {"id": "deck_lounge", "floor_id": "1f", "name": "甲板大厅", "room_role": "living"},
                        {"id": "commander_suite", "floor_id": "1f", "name": "指挥官套房", "room_role": "user_bedroom"},
                        {"id": "wing_a_quarters", "floor_id": "1f", "name": "乘员A舱", "room_role": "char_bedroom"},
                    ],
                },
                {
                    "id": "obs_bridge",
                    "name": "观星舰桥",
                    "category": "scifi",
                    "floors": [{"id": "1f", "name": "舰桥层", "sort_order": 1}],
                    "rooms": [
                        {"id": "bridge_deck", "floor_id": "1f", "name": "全景舰桥", "room_role": "public"},
                    ],
                },
            ],
        }
        await world_svc.import_world_pack(pack, activate=True)
        await _seed_character(
            db,
            char_id="char_nav",
            name="零号导航员",
            room_id="deck_lounge",
            bedroom_room_id="wing_a_quarters",
            favorite_rooms=["bridge_deck"],
        )

        # Verify pure room_role fallback resolution (even with world_meta user_bedroom_room_id=None)
        sched_probe = ScheduleService(db=db, settings=settings, llm_client=_StubLLM([]))
        valid_rooms = await sched_probe._load_valid_rooms()
        world_meta = await load_active_world_meta(db)
        assert _resolve_user_bedroom_room_id(valid_rooms, world_meta) == "commander_suite"
        assert _resolve_user_bedroom_room_id(valid_rooms, {"user_bedroom_room_id": None}) == "commander_suite"

        # [STUB: LLM] Draft #1 wrongly occupies commander_suite for 6 hours -> guard triggers rewrite!
        bad_draft = [
            {
                "hour": h,
                "room_id": "commander_suite" if h < 6 else ("bridge_deck" if 10 <= h <= 15 else "deck_lounge"),
                "activity": "睡觉" if h < 6 else "甲板日常活动",
                "detail_note": "",
                "companion_with": [],
            }
            for h in range(24)
        ]
        good_rewrite = [
            {
                "hour": h,
                "room_id": "wing_a_quarters" if h < 6 or h == 23 else ("bridge_deck" if 10 <= h <= 15 else "deck_lounge"),
                "activity": "深度睡眠" if h < 6 or h == 23 else "甲板日常活动",
                "detail_note": "",
                "companion_with": [],
            }
            for h in range(24)
        ]
        stub_llm = _StubLLM(
            [
                {"town_weather": "星云微光", "daily_outfit": "深蓝舰装外套", "outfit_item_id": None, "slots": bad_draft},
                {"town_weather": "星云微光", "daily_outfit": "深蓝舰装外套", "outfit_item_id": None, "slots": good_rewrite},
            ]
        )
        sched = ScheduleService(db=db, settings=settings, llm_client=stub_llm)
        await sched.generate_daily_schedule(
            "char_nav",
            local_date="2026-12-20",
            force_unlocked=True,
            now=datetime(2026, 12, 19, 10, 0, tzinfo=TZ),
        )

        # Planner prompt tagged commander_suite as user's bedroom AND triggered automatic rewrite
        assert len(stub_llm.calls) == 2
        assert "commander_suite" in stub_llm.calls[0]["system_prompt"]
        assert "home_my_bedroom" not in stub_llm.calls[0]["system_prompt"]
        assert "用户的卧室，非约定勿默认占用" in stub_llm.calls[0]["messages"][0]["content"]
        assert "commander_suite" in stub_llm.calls[1]["messages"][0]["content"]

        # Final persisted schedule uses wing_a_quarters instead of commander_suite
        slots = await db.fetchall(
            "SELECT hour, room_id FROM schedule_slots WHERE character_id = 'char_nav' AND local_date = '2026-12-20'"
        )
        slot_map = {int(r["hour"]): str(r["room_id"]) for r in slots}
        assert all(slot_map[h] == "wing_a_quarters" for h in range(6))

        # Also verify interactive schedule revisor injects commander_suite (not home_my_bedroom)
        revisor_llm = _StubLLM([{"should_revise": False, "revisions": []}])
        sched_rev = ScheduleService(db=db, settings=settings, llm_client=revisor_llm)
        await sched_rev.revise_from_interaction(
            "char_nav",
            "今晚22点来指挥官套房一起睡吧",
            reply_content="好呀，今晚去指挥官套房陪你睡。",
            now=datetime(2026, 12, 20, 18, 0, tzinfo=TZ),
        )
        assert len(revisor_llm.calls) == 1
        rev_sys = revisor_llm.calls[0]["system_prompt"]
        assert "commander_suite" in rev_sys
        assert "home_my_bedroom" not in rev_sys
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_image_injects_custom_world_visual_style_prompt(tmp_path: Path) -> None:
    """chat_image.py injects custom world visual_style_prompt instead of hardcoded anime/slice-of-life."""
    # Direct unit check of _build_image_system_prompt baseline vs custom world
    default_gpt = _build_image_system_prompt(mode="scene", backend_type="gpt_image", has_companions=False)
    assert "anime/slice-of-life" in default_gpt

    custom_style = "cyberpunk neon city, moody rain, holographic reflections"
    custom_gpt = _build_image_system_prompt(
        mode="scene",
        backend_type="gpt_image",
        has_companions=False,
        world_name="赛博霓虹城",
        visual_style_prompt=custom_style,
        genre_style="cyberpunk",
    )
    assert custom_style in custom_gpt
    assert "赛博霓虹城" in custom_gpt
    assert "anime/slice-of-life" not in custom_gpt

    # Full DB-backed compose_image_prompt_with_chat_main verification
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        world_svc = WorldService(db=db, settings=settings)
        await world_svc.import_world_pack(_make_cyber_world_pack(with_assets=False), activate=True)
        await _seed_character(
            db,
            char_id="char_a",
            name="林汐",
            room_id="neon_living",
            bedroom_room_id="neon_bed_1",
        )

        # [STUB: LLM] Capture prompts for both gpt_image and nai_native
        stub_llm = _StubLLM(
            [
                {
                    "framing_mode": "solo_scene",
                    "includes_protagonist": False,
                    "prompt": "A silver-haired girl standing beside rain-streaked holographic glass in a cyberpunk loft.",
                    "char_captions": [],
                },
                {
                    "framing_mode": "solo_scene",
                    "includes_protagonist": False,
                    "prompt": "1girl, solo, silver hair, neon window, cyberpunk loft, moody rain",
                    "char_captions": [],
                },
            ]
        )
        primary_char = {
            "id": "char_a",
            "name": "林汐",
            "appearance_tags": "silver hair, violet eyes",
            "persona_text": "你是林汐，银发紫眸。",
        }
        target_msg = {"id": 1, "sender_id": "char_a", "sender_name": "林汐", "content": "窗外的霓虹雨幕真好看。"}
        room_info = {"place_name": "高空安全屋", "room_name": "全息客厅", "room_description": "雨滴敲打落地窗。"}

        await compose_image_prompt_with_chat_main(
            db,
            stub_llm,
            mode="scene",
            backend_type="gpt_image",
            target_msg=target_msg,
            primary_char=primary_char,
            room_info=room_info,
        )
        await compose_image_prompt_with_chat_main(
            db,
            stub_llm,
            mode="scene",
            backend_type="nai_native",
            target_msg=target_msg,
            primary_char=primary_char,
            room_info=room_info,
        )

        assert len(stub_llm.calls) == 2
        gpt_call, nai_call = stub_llm.calls[0], stub_llm.calls[1]

        assert custom_style in gpt_call["system_prompt"]
        assert "anime/slice-of-life" not in gpt_call["system_prompt"]
        assert custom_style in gpt_call["messages"][0]["content"]

        assert custom_style in nai_call["system_prompt"]
        assert "动漫/二次元" not in nai_call["system_prompt"]
        assert f"当前世界与视觉画风：赛博霓虹城（{custom_style}）" in nai_call["messages"][0]["content"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_worldbook_scope_world_id_exact_isolation(tmp_path: Path) -> None:
    """worldbook_entries.scope_world_id isolates entries precisely per world while preserving global entries."""
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        world_svc = WorldService(db=db, settings=settings)
        await world_svc.import_world_pack(_make_cyber_world_pack(with_assets=False), activate=False)

        wb = WorldbookEngine(db=db, settings=settings)
        await wb.create_entry(
            {
                "id": "wb_global_star",
                "name": "通用星光",
                "content": "通用星光设定。",
                "trigger_mode": "keyword",
                "keywords": ["星光"],
                "scope_world_id": None,
            }
        )
        await wb.create_entry(
            {
                "id": "wb_tide_star",
                "name": "潮汐星光",
                "content": "潮汐小镇专属星光设定。",
                "trigger_mode": "keyword",
                "keywords": ["星光"],
                "scope_world_id": "tide_town",
            }
        )
        await wb.create_entry(
            {
                "id": "wb_cyber_star",
                "name": "霓虹星光",
                "content": "赛博霓虹城专属星光设定。",
                "trigger_mode": "keyword",
                "keywords": ["星光"],
                "scope_world_id": "cyber_neon_city",
            }
        )

        # Cross-world place scope mismatch must be rejected
        with pytest.raises(AppError) as exc_info:
            await wb.create_entry(
                {
                    "id": "wb_mismatch",
                    "name": "错配词条",
                    "content": "不应允许创建。",
                    "trigger_mode": "constant",
                    "scope_world_id": "cyber_neon_city",
                    "scope_place_id": "home",  # belongs to tide_town!
                }
            )
        assert exc_info.value.code == "ERR_WORLDBOOK_INVALID_SCOPE"

        # Under tide_town -> global + tide_town only
        res_tt = await wb.evaluate(["今晚的星光很亮"])
        assert {e["id"] for e in res_tt.matched_entries} == {"wb_global_star", "wb_tide_star"}

        # Switch to cyber_neon_city -> global + cyber_neon_city only
        await world_svc.activate_world("cyber_neon_city")
        res_cyber = await wb.evaluate(["今晚的星光很亮"])
        assert {e["id"] for e in res_cyber.matched_entries} == {"wb_global_star", "wb_cyber_star"}

        # list_entries(include_global=False) strictly isolates cyber_neon_city
        cyber_only = await wb.list_entries(scope_world_id="cyber_neon_city", include_global=False)
        assert {e["id"] for e in cyber_only} == {"wb_cyber_star", "wb_cyber_rain"}
    finally:
        await db.close()


# ===========================================================================
# Group 4: 标准地图包导入导出与安全反向验证
# ===========================================================================


@pytest.mark.asyncio
async def test_worlds_schema_endpoint_returns_complete_json_schema_and_enums(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/worlds/schema exposes valid JSON Schema, all 5 theme_keys, all 8 room_roles, and runnable example."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        resp = await client.get("/api/worlds/schema", headers=headers)
        assert resp.status_code == 200
        data = resp.json()

        assert data["format"] == WORLD_PACK_FORMAT
        assert data["schema_version"] == WORLD_PACK_SCHEMA_VERSION

        expected_themes = {"warm_paper", "cyber_neon", "ink_wash", "starry_academy", "gothic_crimson"}
        expected_roles = {
            "general",
            "living",
            "kitchen",
            "bath",
            "user_bedroom",
            "char_bedroom",
            "public",
            "private_excluded",
        }
        assert set(data["enums"]["theme_keys"]) == expected_themes
        assert len(data["enums"]["theme_keys"]) == 5
        assert set(data["enums"]["room_roles"]) == expected_roles
        assert len(data["enums"]["room_roles"]) == 8
        assert set(ALLOWED_THEME_KEYS) == expected_themes
        assert set(ALLOWED_ROOM_ROLES) == expected_roles

        js = data["json_schema"]
        assert "$schema" in js
        assert set(js["required"]) >= {"format", "schema_version", "world", "places"}
        assert set(js["properties"]["world"]["properties"]["theme_key"]["enum"]) == expected_themes
        room_props = js["properties"]["places"]["items"]["properties"]["rooms"]["items"]["properties"]
        assert set(room_props["room_role"]["enum"]) == expected_roles

        # Built-in example must pass dry_run validation cleanly
        dry = await client.post("/api/worlds/import?dry_run=true", json=data["example"], headers=headers)
        assert dry.status_code == 200
        assert dry.json()["valid"] is True
        assert dry.json()["errors"] == []


@pytest.mark.asyncio
async def test_import_dry_run_valid_zero_writes_and_invalid_exact_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dry_run=true validates without writing DB; invalid packs report precise {path, message} errors."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        # 1. Valid pack dry_run -> valid=True and ZERO DB writes
        valid_pack = _make_cyber_world_pack(with_assets=False)
        dry_ok = await client.post("/api/worlds/import?dry_run=true", json=valid_pack, headers=headers)
        assert dry_ok.status_code == 200
        ok_body = dry_ok.json()
        assert ok_body["valid"] is True
        assert ok_body["dry_run"] is True
        assert ok_body["errors"] == []
        assert ok_body["summary"]["place_count"] == 2
        assert ok_body["summary"]["room_count"] == 5

        assert await container.db.fetchone("SELECT id FROM worlds WHERE id = 'cyber_neon_city'") is None
        assert await container.db.fetchone("SELECT id FROM town_places WHERE world_id = 'cyber_neon_city'") is None

        # 2. Invalid pack dry_run -> valid=False with exact {path, message} entries
        bad_pack = {
            "format": "wrong-format",
            "schema_version": 99,
            "world": {
                "id": "broken_world",
                "name": "残缺世界",
                "theme_key": "nonexistent_theme",
                "default_spawn_room_id": "missing_room_id",
            },
            "places": [
                {
                    "id": "bad_place",
                    "name": "异常地点",
                    "map_x": 150.0,
                    "floors": [{"id": "1f", "name": "一楼"}],
                    "rooms": [
                        {
                            "id": "bad_room",
                            "floor_id": "9f",
                            "name": "悬空房",
                            "room_role": "invalid_role",
                        }
                    ],
                }
            ],
        }
        dry_bad = await client.post("/api/worlds/import?dry_run=true", json=bad_pack, headers=headers)
        assert dry_bad.status_code == 200
        bad_body = dry_bad.json()
        assert bad_body["valid"] is False
        assert all(isinstance(e.get("path"), str) and isinstance(e.get("message"), str) and e["message"] for e in bad_body["errors"])

        error_paths = {e["path"] for e in bad_body["errors"]}
        expected_paths = {
            "format",
            "schema_version",
            "world.theme_key",
            "world.default_spawn_room_id",
            "places[0].map_x",
            "places[0].rooms[0].floor_id",
            "places[0].rooms[0].room_role",
        }
        assert expected_paths.issubset(error_paths), f"Missing error paths: {expected_paths - error_paths}"

        # Real import (dry_run=false) of invalid pack returns HTTP 400 ERR_WORLD_PACK_INVALID
        real_bad = await client.post("/api/worlds/import", json=bad_pack, headers=headers)
        assert real_bad.status_code == 400
        assert real_bad.json()["error"]["code"] == "ERR_WORLD_PACK_INVALID"
        assert await container.db.fetchone("SELECT id FROM worlds WHERE id = 'broken_world'") is None


@pytest.mark.asyncio
async def test_docs_world_pack_spec_astral_academy_example_imports_out_of_the_box(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real '星轨学院' JSON example in docs/WORLD_PACK_SPEC.md imports & activates out of the box."""
    spec_path = REPO_ROOT / "docs" / "WORLD_PACK_SPEC.md"
    assert spec_path.is_file(), f"Missing spec doc at {spec_path}"
    doc_text = spec_path.read_text(encoding="utf-8")

    json_blocks = re.findall(r"```json\s*([\s\S]*?)```", doc_text)
    astral_pack: dict[str, Any] | None = None
    for block in json_blocks:
        try:
            parsed = json.loads(block)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(parsed, dict)
            and parsed.get("format") == WORLD_PACK_FORMAT
            and isinstance(parsed.get("world"), dict)
            and parsed["world"].get("id") == "astral_academy"
        ):
            astral_pack = parsed
            break
    assert astral_pack is not None, "Could not locate 'astral_academy' JSON example in docs/WORLD_PACK_SPEC.md"

    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        dry = await client.post("/api/worlds/import?dry_run=true", json=astral_pack, headers=headers)
        assert dry.status_code == 200
        assert dry.json()["valid"] is True
        assert dry.json()["errors"] == []

        imp = await client.post("/api/worlds/import?activate=true", json=astral_pack, headers=headers)
        assert imp.status_code == 200
        imp_body = imp.json()
        assert imp_body["imported"] is True
        assert imp_body["activated"] is True
        assert imp_body["world_id"] == "astral_academy"

        town = (await client.get("/api/map/town", headers=headers)).json()
        assert town["world"]["id"] == "astral_academy"
        assert town["world"]["theme_key"] == "starry_academy"
        assert {p["id"] for p in town["places"]} == {
            "starlight_dorm",
            "celestial_observatory",
            "courtyard_tea_pavilion",
        }
        all_rooms = {r["id"]: r for p in town["places"] for r in p["rooms"]}
        assert len(all_rooms) == 9
        assert all_rooms["obs_vault"]["room_role"] == "private_excluded"
        assert all_rooms["obs_vault"]["auto_schedule_excluded"] is True
        assert all_rooms["dorm_my_room"]["room_role"] == "user_bedroom"

        wbs = await container.db.fetchall(
            "SELECT id, scope_world_id, scope_place_id FROM worldbook_entries WHERE scope_world_id = 'astral_academy'"
        )
        assert len(wbs) == 2


@pytest.mark.asyncio
async def test_import_id_conflict_auto_remapping_preserves_tide_town(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing a custom pack with colliding home/home_living IDs auto-remaps all refs without touching tide_town."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        # Seed a colliding worldbook entry in tide_town as well
        wb_engine = WorldbookEngine(db=container.db, settings=container.settings)
        await wb_engine.create_entry(
            {
                "id": "wb_shared_rule",
                "name": "潮汐原版词条",
                "content": "原版潮汐小镇词条绝不被覆盖。",
                "trigger_mode": "constant",
                "scope_world_id": "tide_town",
            }
        )

        colliding_pack = {
            "format": WORLD_PACK_FORMAT,
            "schema_version": WORLD_PACK_SCHEMA_VERSION,
            "world": {
                "id": "mirror_world",
                "name": "镜像世界",
                "badge_char": "镜",
                "theme_key": "gothic_crimson",
                "home_place_id": "home",
                "default_spawn_room_id": "home_living",
                "user_bedroom_room_id": "home_my_bedroom",
            },
            "places": [
                {
                    "id": "home",
                    "name": "镜像古堡",
                    "description": "红绒与烛火点亮的镜像主居所。",
                    "category": "residential",
                    "floors": [
                        {
                            "id": "1f",
                            "name": "古堡一层",
                            "sort_order": 1,
                            "floorplan_asset": _make_png_data_uri((140, 20, 40)),
                        }
                    ],
                    "rooms": [
                        {
                            "id": "home_living",
                            "floor_id": "1f",
                            "name": "镜像大厅",
                            "room_role": "living",
                            "bg_asset": _make_png_data_uri((180, 30, 50)),
                        },
                        {
                            "id": "home_my_bedroom",
                            "floor_id": "1f",
                            "name": "镜像主卧",
                            "room_role": "user_bedroom",
                        },
                        {
                            "id": "home_char_a_bedroom",
                            "floor_id": "1f",
                            "name": "镜像客房",
                            "room_role": "char_bedroom",
                        },
                    ],
                }
            ],
            "worldbook_entries": [
                {
                    "id": "wb_shared_rule",
                    "name": "镜像客厅守则",
                    "content": "进入镜像大厅时烛火会自动燃起。",
                    "trigger_mode": "keyword",
                    "keywords": ["烛火"],
                    "scope_place_id": "home",
                    "scope_room_id": "home_living",
                }
            ],
        }

        imp = await client.post("/api/worlds/import", json=colliding_pack, headers=headers)
        assert imp.status_code == 200
        body = imp.json()
        assert body["imported"] is True

        remaps = body["id_remaps"]
        assert remaps["places"] == {"home": "mirror_world__home"}
        assert remaps["rooms"] == {
            "home_living": "mirror_world__home_living",
            "home_my_bedroom": "mirror_world__home_my_bedroom",
            "home_char_a_bedroom": "mirror_world__home_char_a_bedroom",
        }
        assert remaps["worldbook_entries"] == {"wb_shared_rule": "mirror_world__wb_shared_rule"}

        # World-level pointers synchronized to remapped IDs
        world = body["world"]
        assert world["home_place_id"] == "mirror_world__home"
        assert world["default_spawn_room_id"] == "mirror_world__home_living"
        assert world["user_bedroom_room_id"] == "mirror_world__home_my_bedroom"

        # Worldbook entry references remapped place & room IDs
        wb_row = await container.db.fetchone(
            "SELECT * FROM worldbook_entries WHERE id = 'mirror_world__wb_shared_rule'"
        )
        assert wb_row is not None
        assert wb_row["scope_world_id"] == "mirror_world"
        assert wb_row["scope_place_id"] == "mirror_world__home"
        assert wb_row["scope_room_id"] == "mirror_world__home_living"

        # Original tide_town rows remain 100% intact
        tt_home = await container.db.fetchone("SELECT name, world_id FROM town_places WHERE id = 'home'")
        tt_living = await container.db.fetchone("SELECT name, place_id FROM rooms WHERE id = 'home_living'")
        tt_wb = await container.db.fetchone("SELECT name, content FROM worldbook_entries WHERE id = 'wb_shared_rule'")
        assert tt_home["name"] == "主角的家" and tt_home["world_id"] == "tide_town"
        assert tt_living["name"] == "客厅" and tt_living["place_id"] == "home"
        assert tt_wb["name"] == "潮汐原版词条" and "绝不被覆盖" in tt_wb["content"]


@pytest.mark.asyncio
async def test_export_tide_town_zip_and_reimport_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exporting tide_town as ZIP bundles manifest.json + assets/*; custom ZIP export->reimport round-trips cleanly."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        # 1. Export built-in tide_town as ZIP with assets
        exp_tt = await client.get(
            "/api/worlds/tide_town/export",
            params={"format": "zip", "include_assets": "true"},
            headers=headers,
        )
        assert exp_tt.status_code == 200
        assert "application/zip" in exp_tt.headers.get("content-type", "")

        with zipfile.ZipFile(io.BytesIO(exp_tt.content), "r") as zf:
            names = set(zf.namelist())
            assert "manifest.json" in names
            asset_names = [n for n in names if n.startswith("assets/")]
            assert len(asset_names) >= 1
            assert "assets/overview_day.png" in names
            assert "assets/floorplan_home_1f.jpg" in names
            assert "assets/room_home_living.png" in names

            tt_manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert tt_manifest["format"] == WORLD_PACK_FORMAT
            assert tt_manifest["world"]["id"] == "tide_town"
            assert tt_manifest["overview"]["day_asset"] == "assets/overview_day.png"
            assert zf.read("assets/overview_day.png").startswith(b"\x89PNG\r\n\x1a\n")

        # 2. Full export -> reimport ZIP round-trip with a custom world carrying 3 distinct PNG assets
        src_pack = _make_cyber_world_pack(world_id="cyber_src", with_assets=True)
        imp_src = await client.post("/api/worlds/import", json=src_pack, headers=headers)
        assert imp_src.status_code == 200
        assert imp_src.json()["summary"]["asset_count"] == 3

        exp_src = await client.get(
            "/api/worlds/cyber_src/export",
            params={"format": "zip", "include_assets": "true"},
            headers=headers,
        )
        assert exp_src.status_code == 200

        # Rewrite world.id inside exported ZIP to 'cyber_clone' and re-import via multipart file upload
        repacked_files: dict[str, bytes] = {}
        with zipfile.ZipFile(io.BytesIO(exp_src.content), "r") as zf:
            for item in zf.namelist():
                raw = zf.read(item)
                if item == "manifest.json":
                    m = json.loads(raw.decode("utf-8"))
                    m["world"]["id"] = "cyber_clone"
                    m["world"]["name"] = "赛博霓虹城·复刻"
                    raw = json.dumps(m, ensure_ascii=False).encode("utf-8")
                repacked_files[item] = raw
        clone_zip = _build_zip_bytes(repacked_files)

        reimp = await client.post(
            "/api/worlds/import",
            files={"file": ("cyber_clone.zip", clone_zip, "application/zip")},
            headers=headers,
        )
        assert reimp.status_code == 200
        reimp_body = reimp.json()
        assert reimp_body["imported"] is True
        assert reimp_body["world_id"] == "cyber_clone"
        assert reimp_body["summary"]["asset_count"] == 3
        assert reimp_body["id_remaps"]["places"]["neon_loft"] == "cyber_clone__neon_loft"

        # Cloned overview asset is readable via /api/map/assets/{aid} and matches original PNG bytes
        clone_bg_url = reimp_body["world"]["map_config"]["bg_image_url"]
        assert isinstance(clone_bg_url, str) and clone_bg_url.startswith("/api/map/assets/w_cyber_clone__")
        asset_resp = await client.get(clone_bg_url, headers=headers)
        assert asset_resp.status_code == 200
        assert asset_resp.content == _make_png((18, 220, 240))


@pytest.mark.asyncio
async def test_security_zip_slip_path_traversal_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reverse security: ZIP archives with ../evil.png, absolute paths, or symlinks are rejected (400)."""
    valid_manifest = json.dumps(_make_cyber_world_pack(with_assets=False), ensure_ascii=False).encode("utf-8")
    png_bytes = _make_png()

    malicious_zips = [
        ("relative_zip_slip", _build_zip_bytes({"manifest.json": valid_manifest, "../evil.png": png_bytes})),
        ("nested_zip_slip", _build_zip_bytes({"manifest.json": valid_manifest, "assets/../../evil.png": png_bytes})),
        ("absolute_path", _build_zip_bytes({"manifest.json": valid_manifest, "/etc/evil.png": png_bytes})),
        ("symlink_entry", _build_zip_bytes({"manifest.json": valid_manifest}, symlink_entries=["assets/link.png"])),
    ]

    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        for label, zbytes in malicious_zips:
            resp = await client.post(
                "/api/worlds/import",
                files={"file": (f"{label}.zip", zbytes, "application/zip")},
                headers=headers,
            )
            assert resp.status_code == 400, f"{label} should be rejected with 400, got {resp.status_code}"
            assert resp.json()["error"]["code"] == "ERR_WORLD_PACK_UNSAFE_ZIP", f"Unexpected code for {label}"

        assert not (container.settings.data_dir / "evil.png").exists()
        assert not (container.settings.map_assets_dir / "evil.png").exists()


@pytest.mark.asyncio
async def test_security_fake_png_magic_bytes_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reverse security: forged .png extension carrying plain text (bad magic bytes) is rejected."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        # 1. Forged .png inside ZIP archive
        pack = _make_cyber_world_pack(world_id="forged_zip_world", with_assets=False)
        pack["overview"]["day_asset"] = "assets/fake.png"
        fake_zip = _build_zip_bytes(
            {
                "manifest.json": json.dumps(pack, ensure_ascii=False).encode("utf-8"),
                "assets/fake.png": b"THIS IS PLAIN TEXT NOT A REAL PNG IMAGE",
            }
        )
        zip_resp = await client.post(
            "/api/worlds/import",
            files={"file": ("forged.zip", fake_zip, "application/zip")},
            headers=headers,
        )
        assert zip_resp.status_code == 400
        assert zip_resp.json()["error"]["code"] == "ERR_INVALID_IMAGE"

        # 2. Forged data:image/png;base64 inline URI in JSON import
        pack_inline = _make_cyber_world_pack(world_id="forged_inline_world", with_assets=False)
        fake_b64 = base64.b64encode(b"plain text pretending to be png").decode("ascii")
        pack_inline["overview"]["day_asset"] = f"data:image/png;base64,{fake_b64}"

        dry_resp = await client.post("/api/worlds/import?dry_run=true", json=pack_inline, headers=headers)
        assert dry_resp.status_code == 200
        assert dry_resp.json()["valid"] is False
        assert any(e["path"] == "overview.day_asset" for e in dry_resp.json()["errors"])

        real_resp = await client.post("/api/worlds/import", json=pack_inline, headers=headers)
        assert real_resp.status_code == 400


@pytest.mark.asyncio
async def test_security_map_assets_path_traversal_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reverse security: GET /api/map/assets/..%2F... and direct load_map_asset block all traversal vectors."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        # Plant a real PNG canary outside map_assets_dir to prove it can NEVER be read
        canary_bytes = _make_png((255, 0, 255))
        canary_path = container.settings.data_dir / "canary_secret.png"
        canary_path.write_bytes(canary_bytes)

        http_vectors = [
            "/api/map/assets/..%2Fcanary_secret.png",
            "/api/map/assets/..%2F..%2Fsecret.key",
            "/api/map/assets/w_..__canary_secret",
            "/api/map/assets/w_cyber__..%2Fcanary_secret",
            "/api/map/assets/..%5Ccanary_secret.png",
        ]
        for url in http_vectors:
            resp = await client.get(url, headers=headers)
            assert resp.status_code in (400, 404), f"Traversal vector {url} returned {resp.status_code}"
            assert resp.content != canary_bytes

        # Direct MapService + parser defense-in-depth checks
        map_svc: MapService = container.map_service
        direct_vectors = [
            "../canary_secret.png",
            "../../secret.key",
            "w_cyber__../canary_secret.png",
            "w_..__canary_secret",
            "subdir/image.png",
            "bad\x00name.png",
        ]
        for bad_id in direct_vectors:
            assert _parse_safe_asset_id(bad_id) is None
            with pytest.raises(AppError) as exc_info:
                map_svc.load_map_asset(bad_id)
            assert exc_info.value.status_code == 404
            assert exc_info.value.code == "ERR_MAP_ASSET_NOT_FOUND"


# ===========================================================================
# Group 5: AI 规划与批量生图队列
# ===========================================================================


@pytest.mark.asyncio
async def test_ai_plan_world_retry_on_dirty_output_and_coordinate_deoverlap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ai_plan_world retries once on dirty LLM output, clamps/de-overlaps coords into [12, 88], and passes dry_run."""
    # Attempt 1: completely dirty non-JSON response; Attempt 2: fenced JSON with trailing comma,
    # overlapping out-of-bounds coordinates, and missing char_bedroom / user_bedroom
    dirty_first = "抱歉，我先介绍一下这个世界观，忘记输出 JSON 了……"
    second_with_overlaps = """```json
    {
      "format": "tide-town-world-pack",
      "schema_version": 1,
      "world": {
        "id": "mist_harbor",
        "name": "雾港浮城",
        "badge_char": "雾",
        "subtitle": "蒸汽与海雾交织的悬崖港湾",
        "genre_style": "steampunk",
        "theme_key": "warm_paper",
        "world_prompt": "建于悬崖之上的温暖海雾港口，钟楼与咖啡香气交织。"
      },
      "places": [
        {
          "id": "cliff_house",
          "name": "悬崖木屋",
          "category": "residential",
          "map_x": 2,
          "map_y": 3,
          "floors": [{"id": "1f", "name": "一楼"}],
          "rooms": [
            {"id": "house_hall", "floor_id": "1f", "name": "壁炉客厅", "room_role": "living", "room_x": 50, "room_y": 50},
            {"id": "house_study", "floor_id": "1f", "name": "海景书房", "room_role": "general", "room_x": 50, "room_y": 50},
          ]
        },
        {
          "id": "harbor_pier",
          "name": "蒸汽码头",
          "category": "outdoor",
          "map_x": 3,
          "map_y": 3,
          "rooms": [
            {"id": "pier_deck", "name": "栈桥甲板", "room_role": "public", "room_x": 98, "room_y": 99}
          ]
        },
        {
          "id": "clock_cafe",
          "name": "钟楼茶馆",
          "category": "commercial",
          "map_x": 99,
          "map_y": 99,
          "rooms": [
            {"id": "cafe_hall", "name": "齿轮吧台", "room_role": "public", "room_x": 5, "room_y": 5}
          ]
        },
      ],
    }
    ```"""

    stub_llm = _StubLLM([dirty_first, second_with_overlaps])  # [STUB: LLM]
    draft = await ai_plan_world(
        "蒸汽与海雾交织的悬崖港口",
        theme_key="warm_paper",
        visual_style_hint="watercolor steampunk harbor",
        place_count=3,
        llm_client=stub_llm,
    )

    # Triggered exactly 1 corrective retry after dirty attempt #1
    assert len(stub_llm.calls) == 2
    assert len(stub_llm.calls[1]["messages"]) == 3  # original user + failed assistant + correction prompt

    assert draft["format"] == WORLD_PACK_FORMAT
    assert draft["schema_version"] == WORLD_PACK_SCHEMA_VERSION
    assert len(draft["places"]) == 3

    # Coordinates strictly clamped into [12, 88] and repelled apart
    place_coords = [(p["map_x"], p["map_y"]) for p in draft["places"]]
    for mx, my in place_coords:
        assert 12.0 <= mx <= 88.0
        assert 12.0 <= my <= 88.0
    for i in range(len(place_coords)):
        for j in range(i + 1, len(place_coords)):
            dist = math.hypot(place_coords[j][0] - place_coords[i][0], place_coords[j][1] - place_coords[i][1])
            assert dist >= 15.0, f"Places {i} & {j} still overlap: dist={dist:.2f}"

    # Same-floor rooms in cliff_house are also clamped & separated, and required roles auto-synthesized
    home_rooms = draft["places"][0]["rooms"]
    home_roles = {r["room_role"] for r in home_rooms}
    assert {"living", "user_bedroom", "char_bedroom"}.issubset(home_roles)
    for rm in home_rooms:
        assert 12.0 <= rm["room_x"] <= 88.0
        assert 12.0 <= rm["room_y"] <= 88.0
    for i in range(len(home_rooms)):
        for j in range(i + 1, len(home_rooms)):
            rdist = math.hypot(
                home_rooms[j]["room_x"] - home_rooms[i]["room_x"],
                home_rooms[j]["room_y"] - home_rooms[i]["room_y"],
            )
            assert rdist >= 12.0, f"Rooms {i} & {j} overlap: dist={rdist:.2f}"

    # End-to-end verification: AI-planned draft passes real /api/worlds/import?dry_run=true!
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        dry = await client.post("/api/worlds/import?dry_run=true", json=draft, headers=headers)
        assert dry.status_code == 200
        assert dry.json()["valid"] is True
        assert dry.json()["errors"] == []


def test_build_map_generation_overrides_and_gpt_image_prompt_guards() -> None:
    """build_map_generation_overrides enforces landscape ratios, disables artist_slots, and guards gpt_image."""
    # 1. NAI native wide roles (1344x768) vs room/cover roles (1216x832)
    for role in ("town_bg", "town_bg_night", "place_floorplan"):
        ov = build_map_generation_overrides(
            role,
            world_visual_style="cyberpunk watercolor",
            world_negative_prompt="cars, no humans, 1girl, skyscrapers",
            backend="nai_native",
        )
        assert ov["width"] == 1344 and ov["height"] == 768
        assert ov["resolution"] == "1344x768"
        assert ov["enable_artist_slots"] is False
        assert ov["artist_tags"] == "cyberpunk watercolor"
        # Negative prompt deduplicates 'no humans'/'1girl' while keeping world additions
        neg_tokens = [t.strip().lower() for t in ov["negative_prompt"].split(",")]
        assert neg_tokens.count("no humans") == 1
        assert neg_tokens.count("1girl") == 1
        assert "cars" in neg_tokens and "skyscrapers" in neg_tokens

    for role in ("room_bg", "place_cover"):
        ov = build_map_generation_overrides(role, world_visual_style="", backend="nai_native")
        assert ov["width"] == 1216 and ov["height"] == 832
        assert ov["resolution"] == "1216x832"
        assert ov["enable_artist_slots"] is False
        assert ov["artist_tags"] == ""  # explicit empty string blocks default character artist slots

    # 2. sta1n forces landscape tier '横图'
    ov_sta1n = build_map_generation_overrides("town_bg", backend="sta1n")
    assert ov_sta1n["backend"] == "sta1n"
    assert ov_sta1n["size_tier"] == "横图"
    assert ov_sta1n["sta1n"] == {"size_tier": "横图"}
    assert ov_sta1n["enable_artist_slots"] is False
    assert ov_sta1n["artist_tags"] == ""

    # 3. gpt_image forces 1536x1024 landscape & positive anti-people prompt suffix
    ov_gpt = build_map_generation_overrides("room_bg", backend="gpt_image")
    assert ov_gpt["backend"] == "gpt_image"
    assert ov_gpt["size"] == "1536x1024"
    assert ov_gpt["gpt_image"] == {"size": "1536x1024"}
    assert ov_gpt["enable_artist_slots"] is False
    assert DEFAULT_MAP_NEGATIVE_PROMPT.split(",")[0].strip() in ov_gpt["negative_prompt"]

    gpt_prompt = augment_prompt_for_backend("cozy library interior, warm lamp light", "gpt_image", "room_bg")
    assert GPT_IMAGE_NO_PEOPLE_SUFFIX in gpt_prompt
    # Idempotent if applied twice
    assert augment_prompt_for_backend(gpt_prompt, "gpt_image", "room_bg") == gpt_prompt
    # Tag backends stay untouched
    assert augment_prompt_for_backend("cozy library interior", "nai_native", "room_bg") == "cozy library interior"
    assert augment_prompt_for_backend("cozy library interior", "sta1n", "room_bg") == "cozy library interior"


@pytest.mark.asyncio
async def test_generate_assets_unconfigured_returns_400_err_image_gen_not_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling batch or single world asset generation without configured ImageGen returns 400 ERR_IMAGE_GEN_NOT_CONFIGURED."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        batch_resp = await client.post(
            "/api/worlds/tide_town/generate-assets",
            json={"include_overview": True, "include_floorplans": False, "include_rooms": False},
            headers=headers,
        )
        assert batch_resp.status_code == 400
        assert batch_resp.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"

        single_resp = await client.post(
            "/api/worlds/tide_town/generate-assets/single",
            json={"role": "town_bg"},
            headers=headers,
        )
        assert single_resp.status_code == 400
        assert single_resp.json()["error"]["code"] == "ERR_IMAGE_GEN_NOT_CONFIGURED"


@pytest.mark.asyncio
async def test_batch_generate_assets_serial_isolation_and_partial_failure_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch queue executes serially, isolates files into map-assets/{world_id}/, and continues after single failure."""
    isolated_mgr = WorldAssetJobManager(inter_item_delay_s=0.01)
    monkeypatch.setattr(world_ai_service, "world_asset_job_manager", isolated_mgr)

    class _StubImageGenService:
        """[STUB: ImageGen] Tracks concurrency, validates map overrides, and fails item #2."""

        def __init__(self) -> None:
            self.active_now = 0
            self.max_concurrent = 0
            self.calls: list[dict[str, Any]] = []
            self._blobs: dict[str, bytes] = {}

        async def get_public_config(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "active_backend": "nai_native",
                "configured_backends": {"nai_native": True, "sta1n": False, "gpt_image": False},
            }

        async def generate_image(
            self,
            prompt: str,
            *,
            backend_override: str | None = None,
            negative_prompt: str | None = None,
            overrides: dict[str, Any] | None = None,
            kind: str | None = None,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            self.active_now += 1
            self.max_concurrent = max(self.max_concurrent, self.active_now)
            call_num = len(self.calls) + 1
            self.calls.append(
                {
                    "prompt": prompt,
                    "backend_override": backend_override,
                    "negative_prompt": negative_prompt,
                    "overrides": dict(overrides or {}),
                    "kind": kind,
                }
            )
            try:
                await asyncio.sleep(0.01)
                if call_num == 2:
                    raise RuntimeError("simulated upstream 503 on night overview")
                aid = f"img_stub_{call_num:02d}"
                self._blobs[aid] = _make_png((call_num * 30 % 255, 140, 220))
                return {
                    "asset_id": aid,
                    "mime_type": "image/png",
                    "file_ext": "png",
                    "backend": backend_override or "nai_native",
                    "final_prompt": prompt,
                }
            finally:
                self.active_now -= 1

        async def read_asset_bytes(self, asset_id: str) -> tuple[bytes, str] | None:
            raw = self._blobs.get(asset_id)
            return (raw, "image/png") if raw is not None else None

    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        # Create compact 1-place, 1-floor, 2-room custom world -> 5 batch targets total
        compact_pack = _make_cyber_world_pack(world_id="cyber_batch", with_assets=False)
        compact_pack["places"] = [
            {
                "id": "neon_loft",
                "name": "高空安全屋",
                "category": "residential",
                "floors": [{"id": "1f", "name": "一层", "sort_order": 1}],
                "rooms": [
                    {"id": "neon_living", "floor_id": "1f", "name": "全息客厅", "room_role": "living"},
                    {"id": "neon_bar", "floor_id": "1f", "name": "霓虹吧台", "room_role": "public"},
                ],
            }
        ]
        compact_pack["world"]["user_bedroom_room_id"] = None
        compact_pack["worldbook_entries"] = []

        imp = await client.post("/api/worlds/import", json=compact_pack, headers=headers)
        assert imp.status_code == 200

        stub_img = _StubImageGenService()
        container.image_gen_service = stub_img

        start_resp = await client.post(
            "/api/worlds/cyber_batch/generate-assets",
            json={"include_overview": True, "include_floorplans": True, "include_rooms": True},
            headers=headers,
        )
        assert start_resp.status_code == 200
        job_id = start_resp.json()["job_id"]
        assert start_resp.json()["total"] == 5

        # Poll until terminal state (deadline 5s)
        final_job: dict[str, Any] | None = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            poll = await client.get(f"/api/worlds/cyber_batch/generate-assets/{job_id}", headers=headers)
            assert poll.status_code == 200
            snap = poll.json()
            if snap["status"] in ("completed", "failed", "cancelled"):
                final_job = snap
                break
            await asyncio.sleep(0.02)

        assert final_job is not None, "Batch job did not finish within timeout"
        assert final_job["status"] == "completed"
        assert final_job["total"] == 5
        assert final_job["succeeded"] == 4
        assert final_job["failed"] == 1
        assert final_job["processed"] == 5
        assert stub_img.max_concurrent == 1  # strictly serial!

        # Verify every call received landscape overrides with artist slots suppressed
        assert len(stub_img.calls) == 5
        for c in stub_img.calls:
            assert c["overrides"]["enable_artist_slots"] is False
            assert c["overrides"]["width"] > c["overrides"]["height"]
            assert c["overrides"]["artist_tags"] == compact_pack["world"]["visual_style_prompt"]

        # Item #2 failed gracefully without stopping items #3..#5
        items = final_job["items"]
        assert items[0]["status"] == "succeeded"
        assert items[1]["status"] == "failed"
        assert "simulated upstream 503" in (items[1]["error"] or "")
        assert all(items[i]["status"] == "succeeded" for i in (2, 3, 4))

        # All 4 generated PNGs persisted into isolated map-assets/cyber_batch/ (NOT root dir)
        world_dir = container.settings.map_assets_dir / "cyber_batch"
        assert world_dir.is_dir()
        written_files = list(world_dir.glob("*.png"))
        assert len(written_files) == 4
        assert list(container.settings.map_assets_dir.glob("*.png")) == []

        # Map API reflects the persisted world-isolated URLs and serves real PNG bytes
        town_cyber = (await client.get("/api/map/town", params={"world_id": "cyber_batch"}, headers=headers)).json()
        assert town_cyber["map_config"]["bg_mode"] == "custom"
        bg_url = town_cyber["map_config"]["bg_image_url"]
        assert isinstance(bg_url, str) and bg_url.startswith("/api/map/assets/w_cyber_batch__")
        img_resp = await client.get(bg_url, headers=headers)
        assert img_resp.status_code == 200
        assert img_resp.content.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.asyncio
async def test_batch_generate_assets_cancel_job_stops_remaining_items(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/worlds/{id}/generate-assets/{job_id}/cancel stops queued items cleanly after active item."""
    isolated_mgr = WorldAssetJobManager(inter_item_delay_s=0.05)
    monkeypatch.setattr(world_ai_service, "world_asset_job_manager", isolated_mgr)

    first_started = asyncio.Event()
    allow_first_finish = asyncio.Event()

    class _BlockingImageGenService:
        """[STUB: ImageGen] Pauses item #1 on an Event so cancellation can be issued deterministically."""

        def __init__(self) -> None:
            self.call_count = 0

        async def get_public_config(self) -> dict[str, Any]:
            return {
                "enabled": True,
                "active_backend": "nai_native",
                "configured_backends": {"nai_native": True},
            }

        async def generate_image(self, prompt: str, **_kwargs: Any) -> dict[str, Any]:
            self.call_count += 1
            if self.call_count == 1:
                first_started.set()
                await allow_first_finish.wait()
            return {
                "asset_id": f"cancel_stub_{self.call_count}",
                "image_bytes": _make_png((90, 200, 140)),
                "mime_type": "image/png",
                "file_ext": "png",
                "backend": "nai_native",
                "final_prompt": prompt,
            }

    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        pack = _make_cyber_world_pack(world_id="cyber_cancel", with_assets=False)
        imp = await client.post("/api/worlds/import", json=pack, headers=headers)
        assert imp.status_code == 200

        stub_img = _BlockingImageGenService()
        container.image_gen_service = stub_img

        start_resp = await client.post(
            "/api/worlds/cyber_cancel/generate-assets",
            json={"include_overview": True, "include_floorplans": True, "include_rooms": True},
            headers=headers,
        )
        assert start_resp.status_code == 200
        job_id = start_resp.json()["job_id"]
        assert start_resp.json()["total"] >= 5

        # Wait deterministically until item #1 is inside generate_image
        await asyncio.wait_for(first_started.wait(), timeout=3.0)

        cancel_resp = await client.post(
            f"/api/worlds/cyber_cancel/generate-assets/{job_id}/cancel",
            headers=headers,
        )
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancelled"] is True
        assert cancel_resp.json()["status"] == "cancelled"

        # Unblock item #1 and verify remaining items never execute
        allow_first_finish.set()
        final_job: dict[str, Any] | None = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = (
                await client.get(f"/api/worlds/cyber_cancel/generate-assets/{job_id}", headers=headers)
            ).json()
            if snap["finished_at"] is not None:
                final_job = snap
                break
            await asyncio.sleep(0.02)

        assert final_job is not None, "Cancelled job did not finalize within timeout"
        assert final_job["status"] == "cancelled"
        assert final_job["cancelled"] is True
        assert stub_img.call_count == 1
        assert final_job["succeeded"] == 1
        assert all(item["status"] == "cancelled" for item in final_job["items"][1:])

        # Latest endpoint also reports the cancelled job snapshot
        latest = (await client.get("/api/worlds/cyber_cancel/generate-assets/latest", headers=headers)).json()
        assert latest["job"]["job_id"] == job_id
        assert latest["job"]["status"] == "cancelled"


# ===========================================================================
# Group 6: 审计修复专项回归用例 (P0-2 / P1-1 / P1-2 / P1-4)
# ===========================================================================


@pytest.mark.asyncio
async def test_regression_overwrite_active_world_rebalances_characters_and_clears_unlocked_schedules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P0-2] Overwriting the active custom world (activate=False and activate=True) never leaves room_id=NULL."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        await _seed_character(
            container.db,
            char_id="char_a",
            name="林汐",
            room_id="home_living",
            bedroom_room_id="home_char_a_bedroom",
            sleep_state="awake",
            sort_order=1,
        )
        await _seed_character(
            container.db,
            char_id="char_b",
            name="白桃",
            room_id="home_char_b_bedroom",
            bedroom_room_id="home_char_b_bedroom",
            sleep_state="asleep",
            sort_order=2,
        )

        # Initial import & activation of cyber_neon_city
        imp = await client.post(
            "/api/worlds/import?activate=true",
            json=_make_cyber_world_pack(world_id="cyber_neon_city", with_assets=False),
            headers=headers,
        )
        assert imp.status_code == 200

        async def _insert_schedule_slot(hour: int, room_id: str, locked: int) -> None:
            now = utc_now_iso()
            await container.db.execute_write(
                """
                INSERT INTO schedule_slots (
                  character_id, local_date, hour, start_minute, duration_minutes,
                  room_id, activity, detail_note, companion_with_json,
                  status, source, locked_by_user, updated_at
                ) VALUES ('char_a', '2099-12-31', ?, 0, 60, ?, '未来日程', '', '[]', 'planned', 'daily_gen', ?, ?)
                """,
                (hour, room_id, locked, now),
            )

        # Seed 1 unlocked future slot and 1 user-locked slot pointing to old room IDs
        await _insert_schedule_slot(14, "neon_bar", 0)
        await _insert_schedule_slot(15, "neon_living", 1)

        # Sub-case A: Overwrite active world with brand-new room IDs and activate=False
        v2_pack = {
            "format": WORLD_PACK_FORMAT,
            "schema_version": WORLD_PACK_SCHEMA_VERSION,
            "world": {
                "id": "cyber_neon_city",
                "name": "赛博霓虹城 v2",
                "badge_char": "霓",
                "theme_key": "cyber_neon",
                "home_place_id": "v2_tower",
                "default_spawn_room_id": "v2_atrium",
                "user_bedroom_room_id": "v2_my_suite",
            },
            "places": [
                {
                    "id": "v2_tower",
                    "name": "双子星塔",
                    "category": "residential",
                    "floors": [{"id": "1f", "name": "高空主层", "sort_order": 1}],
                    "rooms": [
                        {"id": "v2_atrium", "floor_id": "1f", "name": "全景中庭", "room_role": "living"},
                        {"id": "v2_my_suite", "floor_id": "1f", "name": "指挥套房", "room_role": "user_bedroom"},
                        {"id": "v2_pod_a", "floor_id": "1f", "name": "休息舱A", "room_role": "char_bedroom"},
                        {"id": "v2_pod_b", "floor_id": "1f", "name": "休息舱B", "room_role": "char_bedroom"},
                    ],
                }
            ],
        }
        ow_false = await client.post(
            "/api/worlds/import",
            params={"overwrite_world_id": "cyber_neon_city", "activate": "false"},
            json=v2_pack,
            headers=headers,
        )
        assert ow_false.status_code == 200
        assert await container.db.get_config("user_room_id") == "v2_atrium"

        states_v2 = {
            str(r["character_id"]): r["room_id"]
            for r in await container.db.fetchall("SELECT character_id, room_id FROM character_states")
        }
        assert all(rid is not None for rid in states_v2.values())
        assert states_v2["char_a"] == "v2_atrium"
        assert states_v2["char_b"] in {"v2_pod_a", "v2_pod_b"}

        profiles_v2 = {
            str(r["character_id"]): dict(r)
            for r in await container.db.fetchall(
                "SELECT character_id, room_id, bedroom_room_id FROM character_world_profiles WHERE world_id = 'cyber_neon_city'"
            )
        }
        assert {profiles_v2["char_a"]["bedroom_room_id"], profiles_v2["char_b"]["bedroom_room_id"]} == {
            "v2_pod_a",
            "v2_pod_b",
        }
        assert profiles_v2["char_b"]["room_id"] == profiles_v2["char_b"]["bedroom_room_id"]

        # Unlocked future slot was cleared; locked slot survived
        rem_slots = await container.db.fetchall(
            "SELECT hour, locked_by_user FROM schedule_slots WHERE character_id = 'char_a' AND local_date = '2099-12-31'"
        )
        assert [(int(r["hour"]), int(r["locked_by_user"])) for r in rem_slots] == [(15, 1)]

        # Sub-case B: Overwrite active world again with activate=True and another set of brand-new room IDs
        await _insert_schedule_slot(16, "v2_atrium", 0)
        v3_pack = {
            "format": WORLD_PACK_FORMAT,
            "schema_version": WORLD_PACK_SCHEMA_VERSION,
            "world": {
                "id": "cyber_neon_city",
                "name": "赛博霓虹城 v3",
                "badge_char": "霓",
                "theme_key": "cyber_neon",
                "home_place_id": "v3_citadel",
                "default_spawn_room_id": "v3_hall",
                "user_bedroom_room_id": "v3_my_room",
            },
            "places": [
                {
                    "id": "v3_citadel",
                    "name": "浮空核心区",
                    "category": "residential",
                    "floors": [{"id": "1f", "name": "核心层", "sort_order": 1}],
                    "rooms": [
                        {"id": "v3_hall", "floor_id": "1f", "name": "核心大厅", "room_role": "living"},
                        {"id": "v3_my_room", "floor_id": "1f", "name": "主卧", "room_role": "user_bedroom"},
                        {"id": "v3_bed_1", "floor_id": "1f", "name": "星云卧1", "room_role": "char_bedroom"},
                        {"id": "v3_bed_2", "floor_id": "1f", "name": "星云卧2", "room_role": "char_bedroom"},
                    ],
                }
            ],
        }
        ow_true = await client.post(
            "/api/worlds/import",
            params={"overwrite_world_id": "cyber_neon_city", "activate": "true"},
            json=v3_pack,
            headers=headers,
        )
        assert ow_true.status_code == 200
        assert await container.db.get_config("user_room_id") == "v3_hall"

        states_v3 = {
            str(r["character_id"]): r["room_id"]
            for r in await container.db.fetchall("SELECT character_id, room_id FROM character_states")
        }
        assert all(rid is not None for rid in states_v3.values())
        assert states_v3["char_a"] == "v3_hall"
        assert states_v3["char_b"] in {"v3_bed_1", "v3_bed_2"}

        rem_slots_v3 = await container.db.fetchall(
            "SELECT hour, locked_by_user FROM schedule_slots WHERE character_id = 'char_a' AND local_date = '2099-12-31'"
        )
        assert [(int(r["hour"]), int(r["locked_by_user"])) for r in rem_slots_v3] == [(15, 1)]

        # Map endpoint shows both characters present on the overwritten active world map
        town_v3 = (await client.get("/api/map/town", headers=headers)).json()
        assert town_v3["user_room_id"] == "v3_hall"
        assert len(town_v3["places"]) == 1
        assert {c["id"] for c in town_v3["places"][0]["characters"]} == {"char_a", "char_b"}


@pytest.mark.asyncio
async def test_regression_ai_plan_world_collapses_double_underscores_and_reserved_tide_town(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P1-1] ai_plan_world folds consecutive underscores in world.id (incl. tide__town) and passes dry_run import."""

    def _raw_plan_with_world_id(raw_wid: str) -> dict[str, Any]:
        return {
            "format": WORLD_PACK_FORMAT,
            "schema_version": WORLD_PACK_SCHEMA_VERSION,
            "world": {
                "id": raw_wid,
                "name": "霓虹浮空港",
                "badge_char": "港",
                "subtitle": "雨夜港湾",
                "theme_key": "cyber_neon",
                "world_prompt": "高悬于雨幕之上的霓虹浮空港口。",
            },
            "places": [
                {
                    "id": "home__hub",
                    "name": "港湾居所",
                    "category": "residential",
                    "floors": [{"id": "1f", "name": "一层"}],
                    "rooms": [
                        {"id": "hub__living", "floor_id": "1f", "name": "公共客厅", "room_role": "living"},
                        {"id": "hub__my_bed", "floor_id": "1f", "name": "我的卧室", "room_role": "user_bedroom"},
                        {"id": "hub__char_bed", "floor_id": "1f", "name": "同伴卧室", "room_role": "char_bedroom"},
                    ],
                },
                {
                    "id": "sky__pier",
                    "name": "霓虹栈桥",
                    "category": "outdoor",
                    "floors": [{"id": "1f", "name": "栈桥层"}],
                    "rooms": [
                        {"id": "pier__deck", "floor_id": "1f", "name": "观雨甲板", "room_role": "public"},
                    ],
                },
            ],
        }

    # Case 1: 'cyber__city' -> 'cyber_city' (zero '__')
    draft_cyber = await ai_plan_world(
        "赛博浮空港",
        theme_key="cyber_neon",
        place_count=2,
        llm_client=_StubLLM([_raw_plan_with_world_id("cyber__city")]),  # [STUB: LLM]
    )
    assert draft_cyber["world"]["id"] == "cyber_city"
    assert "__" not in draft_cyber["world"]["id"]

    # Case 2: 'tide__town' collapses to reserved 'tide_town' -> auto-rewritten to 'custom_*'
    draft_reserved = await ai_plan_world(
        "另一座海滨港口",
        theme_key="warm_paper",
        place_count=2,
        llm_client=_StubLLM([_raw_plan_with_world_id("tide__town")]),  # [STUB: LLM]
    )
    assert draft_reserved["world"]["id"] != BUILTIN_TIDE_TOWN_WORLD_ID
    assert draft_reserved["world"]["id"].startswith("custom_")
    assert "__" not in draft_reserved["world"]["id"]

    # Both drafts pass real POST /api/worlds/import?dry_run=true with zero errors
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        for draft in (draft_cyber, draft_reserved):
            dry = await client.post("/api/worlds/import?dry_run=true", json=draft, headers=headers)
            assert dry.status_code == 200
            assert dry.json()["valid"] is True
            assert dry.json()["errors"] == []


@pytest.mark.asyncio
async def test_regression_worldbook_rest_api_scope_world_id_crud_list_and_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P1-2] Worldbook REST API accepts scope_world_id / world_id across POST/GET/PUT/test without 422."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, _container, client, headers):
        imp = await client.post(
            "/api/worlds/import?activate=false",
            json=_make_cyber_world_pack(world_id="cyber_neon_city", with_assets=False),
            headers=headers,
        )
        assert imp.status_code == 200

        # 1. POST /api/worldbook with scope_world_id (must NOT raise Pydantic 422 extra_forbidden)
        create_cyber = await client.post(
            "/api/worldbook",
            json={
                "id": "wb_rest_cyber",
                "name": "赛博暗号词条",
                "content": "只有赛博霓虹城会响起的雨夜暗号。",
                "trigger_mode": "keyword",
                "keywords": ["霓虹暗号"],
                "scope_world_id": "cyber_neon_city",
            },
            headers=headers,
        )
        assert create_cyber.status_code == 201
        assert create_cyber.json()["scope_world_id"] == "cyber_neon_city"

        create_tide = await client.post(
            "/api/worldbook",
            json={
                "id": "wb_rest_tide",
                "name": "潮汐词条",
                "content": "潮汐小镇专属设定。",
                "trigger_mode": "keyword",
                "keywords": ["海潮暗号"],
                "scope_world_id": "tide_town",
            },
            headers=headers,
        )
        assert create_tide.status_code == 201
        assert create_tide.json()["scope_world_id"] == "tide_town"

        # 2. GET /api/worldbook?world_id=cyber_neon_city filters strictly to cyber_neon_city
        list_cyber = await client.get(
            "/api/worldbook",
            params={"world_id": "cyber_neon_city"},
            headers=headers,
        )
        assert list_cyber.status_code == 200
        cyber_ids = {e["id"] for e in list_cyber.json()["entries"]}
        assert "wb_rest_cyber" in cyber_ids
        assert "wb_rest_tide" not in cyber_ids

        # 3. POST /api/worldbook/test honors scope_world_id & world_id without 422
        hit_cyber = await client.post(
            "/api/worldbook/test",
            json={"messages": ["说出霓虹暗号"], "scope_world_id": "cyber_neon_city"},
            headers=headers,
        )
        assert hit_cyber.status_code == 200
        assert "wb_rest_cyber" in {e["id"] for e in hit_cyber.json()["matched_entries"]}

        miss_tide = await client.post(
            "/api/worldbook/test",
            json={"messages": ["说出霓虹暗号"], "world_id": "tide_town"},
            headers=headers,
        )
        assert miss_tide.status_code == 200
        assert "wb_rest_cyber" not in {e["id"] for e in miss_tide.json()["matched_entries"]}

        # 4. PUT /api/worldbook/{id} updates scope_world_id cleanly
        upd = await client.put(
            "/api/worldbook/wb_rest_cyber",
            json={"scope_world_id": "tide_town"},
            headers=headers,
        )
        assert upd.status_code == 200
        assert upd.json()["scope_world_id"] == "tide_town"

        hit_after_move = await client.post(
            "/api/worldbook/test",
            json={"messages": ["说出霓虹暗号"], "world_id": "tide_town"},
            headers=headers,
        )
        assert hit_after_move.status_code == 200
        assert "wb_rest_cyber" in {e["id"] for e in hit_after_move.json()["matched_entries"]}

        miss_after_move = await client.post(
            "/api/worldbook/test",
            json={"messages": ["说出霓虹暗号"], "scope_world_id": "cyber_neon_city"},
            headers=headers,
        )
        assert miss_after_move.status_code == 200
        assert "wb_rest_cyber" not in {e["id"] for e in miss_after_move.json()["matched_entries"]}


@pytest.mark.asyncio
async def test_custom_world_floorplan_restore_without_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        imported = await client.post(
            "/api/worlds/import?activate=true",
            json=_make_cyber_world_pack(world_id="cyber_floor", with_assets=True),
            headers=headers,
        )
        assert imported.status_code == 200
        url = "/api/map/assets/floorplan/neon_loft/1f"
        path = container.settings.map_assets_dir / "cyber_floor" / "floorplan_neon_loft_1f.png"
        hidden = (await client.delete(url, headers=headers)).json()
        assert hidden["bg_mode"] == "svg"
        assert hidden["has_custom"] is True
        assert hidden["has_preset"] is False
        assert path.is_file()
        restored = (await client.post(f"{url}/restore-preset", headers=headers)).json()
        assert restored["bg_mode"] == "custom"
        assert restored["has_custom"] is True
        assert (await client.get(restored["image_url"], headers=headers)).content == path.read_bytes()

        reset = await client.post(f"{url}/restore-preset?delete_custom=true", headers=headers)
        assert reset.status_code == 404
        assert reset.json()["error"]["code"] == "ERR_FLOORPLAN_PRESET_NOT_FOUND"
        assert path.is_file()
        deleted = (await client.delete(f"{url}?delete_custom=true", headers=headers)).json()
        assert deleted["has_custom"] is False
        assert not path.exists()
        missing = await client.post(f"{url}/restore-preset", headers=headers)
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "ERR_FLOORPLAN_PRESET_NOT_FOUND"


@pytest.mark.asyncio
async def test_regression_inactive_world_clear_town_bg_gc_and_tide_town_restore_preset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P1-4] Inactive world DELETE only collects uploads on explicit request; inactive tide_town restores preset."""
    async with _open_test_app(tmp_path, monkeypatch) as (_app, container, client, headers):
        # 1. Clear active tide_town overview -> svg mode
        clr_tt = await client.delete("/api/map/assets/town-bg", headers=headers)
        assert clr_tt.status_code == 200
        assert clr_tt.json()["bg_mode"] == "svg"

        # 2. Import & activate cyber_active (with custom PNG overview); tide_town becomes INACTIVE
        imp_active = await client.post(
            "/api/worlds/import?activate=true",
            json=_make_cyber_world_pack(world_id="cyber_active", with_assets=True),
            headers=headers,
        )
        assert imp_active.status_code == 200

        # 3. Import a second INACTIVE custom world with a custom uploaded overview PNG
        imp_inactive = await client.post(
            "/api/worlds/import?activate=false",
            json=_make_cyber_world_pack(world_id="cyber_inactive", with_assets=False),
            headers=headers,
        )
        assert imp_inactive.status_code == 200

        up_inactive = await client.post(
            "/api/map/assets",
            data={"role": "town_bg", "world_id": "cyber_inactive"},
            files={"file": ("inactive_overview.png", _make_png((250, 120, 40)), "image/png")},
            headers=headers,
        )
        assert up_inactive.status_code == 200
        inactive_dir = container.settings.map_assets_dir / "cyber_inactive"
        pngs_before = list(inactive_dir.glob("*.png"))
        assert len(pngs_before) == 1

        # 4. Toggle the inactive world without losing its upload, then explicitly delete it.
        clr_inactive = await client.delete(
            "/api/map/assets/town-bg",
            params={"world_id": "cyber_inactive"},
            headers=headers,
        )
        assert clr_inactive.status_code == 200
        assert clr_inactive.json()["cleared"] is True
        assert clr_inactive.json()["bg_mode"] == "svg"
        assert clr_inactive.json()["has_custom_bg"] is True
        assert pngs_before[0].is_file()
        restored = await client.post(
            "/api/map/assets/town-bg/restore-preset",
            params={"world_id": "cyber_inactive"},
            headers=headers,
        )
        assert restored.json()["bg_mode"] == "custom"
        assert restored.json()["map_config"] == up_inactive.json()["map_config"]
        deleted = await client.delete(
            "/api/map/assets/town-bg",
            params={"world_id": "cyber_inactive", "delete_custom": True},
            headers=headers,
        )
        assert deleted.json()["has_custom_bg"] is False
        assert not pngs_before[0].exists()

        # Active cyber_active remains untouched in custom mode
        active_town = (await client.get("/api/map/town", headers=headers)).json()
        assert active_town["world"]["id"] == "cyber_active"
        assert active_town["map_config"]["bg_mode"] == "custom"

        # 5. POST /api/map/assets/town-bg/restore-preset?world_id=tide_town works while tide_town is INACTIVE
        rest_tt = await client.post(
            "/api/map/assets/town-bg/restore-preset",
            params={"world_id": "tide_town"},
            headers=headers,
        )
        assert rest_tt.status_code == 200
        rest_body = rest_tt.json()
        assert rest_body["restored"] is True
        assert rest_body["bg_mode"] == "preset"
        assert rest_body["map_config"]["bg_asset_id"] == "town-overview-afternoon"

        tt_town = (await client.get("/api/map/town", params={"world_id": "tide_town"}, headers=headers)).json()
        assert tt_town["map_config"]["bg_mode"] == "preset"
        # Active world still cyber_active with custom overview
        active_after = (await client.get("/api/map/town", headers=headers)).json()
        assert active_after["world"]["id"] == "cyber_active"
        assert active_after["map_config"]["bg_mode"] == "custom"


# ===========================================================================
# Group 7: 内置潮汐小镇固定场景提示词回填 & 聊天生图场景一致性闭环
# ===========================================================================


@pytest.mark.asyncio
async def test_cold_start_tide_town_default_prompts_and_empty_visual_style(tmp_path: Path) -> None:
    """Cold start populates all 12 Tide Town room bg_prompts, 5 floorplan_prompts, overview prompts,
    map_negative_prompt, and builtin_tide_town_prompts_seeded='1' while keeping visual_style_prompt=''."""
    assert SCHEMA_VERSION == 16
    db = Database(tmp_path / "cold_prompts.db")
    await db.connect()
    try:
        await run_migrations(db)
        await run_migrations(db)  # strictly idempotent

        assert await db.get_config("builtin_tide_town_prompts_seeded") == "1"

        world = await db.fetchone("SELECT * FROM worlds WHERE id = ?", (BUILTIN_TIDE_TOWN_WORLD_ID,))
        assert world is not None
        assert world["visual_style_prompt"] == ""
        assert world["map_negative_prompt"] == DEFAULT_TIDE_TOWN_MAP_NEGATIVE_PROMPT
        assert len(world["map_negative_prompt"]) > 50

        world_mc = json.loads(str(world["map_config_json"]))
        assert world_mc["day_prompt"] == DEFAULT_TIDE_TOWN_DAY_PROMPT
        assert world_mc["night_prompt"] == DEFAULT_TIDE_TOWN_NIGHT_PROMPT

        sys_mc = await db.get_config("town_map_config")
        assert isinstance(sys_mc, dict)
        assert sys_mc["day_prompt"] == DEFAULT_TIDE_TOWN_DAY_PROMPT
        assert sys_mc["night_prompt"] == DEFAULT_TIDE_TOWN_NIGHT_PROMPT

        # All 12 built-in rooms have non-empty exact default bg_prompts
        room_rows = await db.fetchall("SELECT id, bg_prompt FROM rooms")
        actual_room_prompts = {str(r["id"]): str(r["bg_prompt"] or "") for r in room_rows}
        assert set(actual_room_prompts.keys()) == set(DEFAULT_ROOM_BG_PROMPTS.keys())
        assert all(val.strip() for val in actual_room_prompts.values())
        assert actual_room_prompts == DEFAULT_ROOM_BG_PROMPTS
        assert "wooden countertop" in actual_room_prompts["home_kitchen"]

        # All 5 built-in floors include floorplan_prompt with top-down cutaway & no humans, no text
        place_rows = await db.fetchall(
            "SELECT id, floors_json FROM town_places WHERE world_id = ?",
            (BUILTIN_TIDE_TOWN_WORLD_ID,),
        )
        found_floor_prompts: dict[tuple[str, str], str] = {}
        for prow in place_rows:
            pid = str(prow["id"])
            for fl in json.loads(str(prow["floors_json"])):
                fid = str(fl["id"])
                found_floor_prompts[(pid, fid)] = str(fl.get("floorplan_prompt") or "")

        assert set(found_floor_prompts.keys()) == set(DEFAULT_FLOORPLAN_PROMPTS.keys())
        for key, prompt_val in found_floor_prompts.items():
            assert prompt_val == DEFAULT_FLOORPLAN_PROMPTS[key]
            assert "2D top-down architectural cutaway floorplan" in prompt_val
            assert "no humans, no text" in prompt_val
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_existing_v10_db_backfills_empty_prompts_preserves_custom_and_never_resurrects(
    tmp_path: Path,
) -> None:
    """Upgrading an existing v10 DB backfills only empty prompts, preserves user overrides,
    and NEVER resurrects prompts explicitly cleared by the user after seeding."""
    now = utc_now_iso()
    db = Database(tmp_path / "existing_v10_backfill.db")
    await db.connect()
    try:
        await run_migrations(db)

        # Simulate a pre-existing v10 production DB before builtin_tide_town_prompts_seeded existed
        home_floors_legacy = json.dumps(
            [
                {"id": "1f", "name": "一楼 · 公共区", "sort_order": 1, "bg_cleared": False},
                {
                    "id": "2f",
                    "name": "二楼 · 卧室区",
                    "sort_order": 2,
                    "bg_cleared": False,
                    "floorplan_prompt": "custom 2f floorplan prompt",
                },
            ],
            ensure_ascii=False,
        )
        legacy_mc = json.dumps(
            {
                "time_of_day_override": "dusk",
                "bg_cleared": False,
                "day_prompt": "custom user day prompt",
                "night_prompt": "",
            },
            ensure_ascii=False,
        )
        async with db.write_transaction() as conn:
            await conn.execute(
                "DELETE FROM system_config WHERE key = 'builtin_tide_town_prompts_seeded'"
            )
            await conn.execute(
                "UPDATE rooms SET bg_prompt = '' WHERE id = 'home_kitchen'"
            )
            await conn.execute(
                "UPDATE rooms SET bg_prompt = 'custom user sofa' WHERE id = 'home_living'"
            )
            await conn.execute(
                "UPDATE town_places SET floors_json = ? WHERE id = 'home'",
                (home_floors_legacy,),
            )
            await conn.execute(
                """
                UPDATE worlds
                SET map_negative_prompt = '', map_config_json = ?, visual_style_prompt = ''
                WHERE id = ?
                """,
                (legacy_mc, BUILTIN_TIDE_TOWN_WORLD_ID),
            )
            await conn.execute(
                """
                INSERT INTO system_config (key, value_json, updated_at)
                VALUES ('town_map_config', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (legacy_mc, now),
            )

        # First run_migrations() performs one-time non-destructive backfill
        await run_migrations(db)

        assert await db.get_config("builtin_tide_town_prompts_seeded") == "1"

        kitchen = await db.fetchone("SELECT bg_prompt FROM rooms WHERE id = 'home_kitchen'")
        living = await db.fetchone("SELECT bg_prompt FROM rooms WHERE id = 'home_living'")
        assert kitchen is not None and kitchen["bg_prompt"] == DEFAULT_ROOM_BG_PROMPTS["home_kitchen"]
        assert "wooden countertop" in kitchen["bg_prompt"]
        assert living is not None and living["bg_prompt"] == "custom user sofa"

        world = await db.fetchone(
            "SELECT visual_style_prompt, map_negative_prompt, map_config_json FROM worlds WHERE id = ?",
            (BUILTIN_TIDE_TOWN_WORLD_ID,),
        )
        assert world is not None
        assert world["visual_style_prompt"] == ""
        assert world["map_negative_prompt"] == DEFAULT_TIDE_TOWN_MAP_NEGATIVE_PROMPT
        world_mc = json.loads(str(world["map_config_json"]))
        assert world_mc["time_of_day_override"] == "dusk"
        assert world_mc["day_prompt"] == "custom user day prompt"
        assert world_mc["night_prompt"] == DEFAULT_TIDE_TOWN_NIGHT_PROMPT

        sys_mc = await db.get_config("town_map_config")
        assert isinstance(sys_mc, dict)
        assert sys_mc["time_of_day_override"] == "dusk"
        assert sys_mc["day_prompt"] == "custom user day prompt"
        assert sys_mc["night_prompt"] == DEFAULT_TIDE_TOWN_NIGHT_PROMPT

        home_row = await db.fetchone("SELECT floors_json FROM town_places WHERE id = 'home'")
        assert home_row is not None
        home_floors = {fl["id"]: fl for fl in json.loads(str(home_row["floors_json"]))}
        assert home_floors["1f"]["floorplan_prompt"] == DEFAULT_FLOORPLAN_PROMPTS[("home", "1f")]
        assert home_floors["2f"]["floorplan_prompt"] == "custom 2f floorplan prompt"

        # User explicitly clears home_kitchen.bg_prompt & map_negative_prompt -> subsequent restarts NEVER resurrect!
        await db.execute_write("UPDATE rooms SET bg_prompt = '' WHERE id = 'home_kitchen'")
        await db.execute_write(
            "UPDATE worlds SET map_negative_prompt = '' WHERE id = ?",
            (BUILTIN_TIDE_TOWN_WORLD_ID,),
        )
        await run_migrations(db)
        await run_migrations(db)

        kitchen_after = await db.fetchone("SELECT bg_prompt FROM rooms WHERE id = 'home_kitchen'")
        world_after = await db.fetchone(
            "SELECT map_negative_prompt FROM worlds WHERE id = ?",
            (BUILTIN_TIDE_TOWN_WORLD_ID,),
        )
        assert kitchen_after is not None and kitchen_after["bg_prompt"] == ""
        assert world_after is not None and world_after["map_negative_prompt"] == ""
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_existing_v10_backfill_when_other_world_active_does_not_overwrite_active_town_map_config(
    tmp_path: Path,
) -> None:
    """When a custom world is active during backfill, tide_town worlds/rooms backfill without touching active world's config."""
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        world_svc = WorldService(db=db, settings=settings)
        await world_svc.import_world_pack(_make_cyber_world_pack(with_assets=False), activate=True)

        cyber_sys_mc_before = await db.get_config("town_map_config")
        assert isinstance(cyber_sys_mc_before, dict)
        assert "cyberpunk" in str(cyber_sys_mc_before.get("day_prompt") or "")

        # Reset tide_town prompts + flag while cyber_neon_city remains active
        async with db.write_transaction() as conn:
            await conn.execute(
                "DELETE FROM system_config WHERE key = 'builtin_tide_town_prompts_seeded'"
            )
            await conn.execute("UPDATE rooms SET bg_prompt = '' WHERE id = 'home_kitchen'")
            await conn.execute(
                "UPDATE worlds SET map_config_json = '{}', map_negative_prompt = '' WHERE id = ?",
                (BUILTIN_TIDE_TOWN_WORLD_ID,),
            )

        await run_migrations(db)

        # tide_town backfilled cleanly
        tt_world = await db.fetchone(
            "SELECT map_config_json, map_negative_prompt FROM worlds WHERE id = ?",
            (BUILTIN_TIDE_TOWN_WORLD_ID,),
        )
        assert tt_world is not None
        assert tt_world["map_negative_prompt"] == DEFAULT_TIDE_TOWN_MAP_NEGATIVE_PROMPT
        tt_mc = json.loads(str(tt_world["map_config_json"]))
        assert tt_mc["day_prompt"] == DEFAULT_TIDE_TOWN_DAY_PROMPT
        assert tt_mc["night_prompt"] == DEFAULT_TIDE_TOWN_NIGHT_PROMPT

        # Active cyber_neon_city's system_config.town_map_config remained completely untouched
        cyber_sys_mc_after = await db.get_config("town_map_config")
        assert cyber_sys_mc_after == cyber_sys_mc_before
    finally:
        await db.close()


def test_extract_scene_anchor_from_bg_prompt_strips_forbidden_and_preserves_decor() -> None:
    """extract_scene_anchor_from_bg_prompt removes anti-human, quality, watercolor/storybook,
    and map-view prefixes while preserving clean unwrapped furniture/architecture tags."""
    # 1. Real built-in home_kitchen prompt
    kitchen_anchor = extract_scene_anchor_from_bg_prompt(DEFAULT_ROOM_BG_PROMPTS["home_kitchen"])
    assert len(kitchen_anchor) <= 400
    for expected in (
        "cozy tidy Japanese open kitchen interior",
        "clean wooden countertop",
        "kettle",
        "ceramic mugs",
        "glass spice jars",
        "lace curtain",
        "warm cream tiles",
        "fresh herbs in small pot",
    ):
        assert expected in kitchen_anchor
    lowered_kitchen = kitchen_anchor.lower()
    for forbidden in (
        "no humans",
        "masterpiece",
        "best quality",
        "very aesthetic",
        "watercolor",
        "hand-painted",
        "background art",
    ):
        assert forbidden not in lowered_kitchen

    # 2. Adversarial mixed prompt with weights, casing, anti-human variants, map/UI tags, and duplicates
    mixed_prompt = (
        "NO HUMANS, Nobody, Empty Room, empty interior, no people, no characters, no person, "
        "without people, without humans, uninhabited, deserted, "
        "masterpiece, best quality, very aesthetic, absurdres, highres, "
        "1.1::watercolor (medium)::, colored pencil, storybook illustration, "
        "hand-painted anime background art, anime background, background art, "
        "2D top-down, top-down, bird's-eye view, architectural cutaway, floorplan, "
        "top-down floorplan, diorama, no text, no watermark, no UI, no UI overlay, "
        "no logo, no signature, border, frame, "
        "1.2::warm oak table::, (ceramic mugs:1.15), Warm Oak Table, brass reading lamp. "
        "No people, no characters, no text, no watermark, no UI overlay."
    )
    cleaned = extract_scene_anchor_from_bg_prompt(mixed_prompt)
    assert cleaned == "warm oak table, ceramic mugs, brass reading lamp"
    assert "1.2::" not in cleaned
    assert ":1.15" not in cleaned

    # 3. Sweep all 12 built-in room prompts: every anchor non-empty, <= 400 chars, zero forbidden leakage
    for rid, raw_prompt in DEFAULT_ROOM_BG_PROMPTS.items():
        anchor = extract_scene_anchor_from_bg_prompt(raw_prompt)
        assert anchor, f"Empty scene anchor for {rid}"
        assert len(anchor) <= 400, f"Scene anchor exceeded 400 chars for {rid}: {len(anchor)}"
        low = anchor.lower()
        assert "no humans" not in low
        assert "nobody" not in low
        assert "watercolor" not in low
        assert "masterpiece" not in low
        assert "background art" not in low


def test_extract_scene_anchor_from_bg_prompt_empty_and_length_cap_safety() -> None:
    """Empty, whitespace-only, forbidden-only, and over-long inputs are handled safely within 400 chars."""
    assert extract_scene_anchor_from_bg_prompt("") == ""
    assert extract_scene_anchor_from_bg_prompt("   \n\t  ") == ""
    assert (
        extract_scene_anchor_from_bg_prompt(
            "no humans, nobody, 1.1::watercolor (medium)::, masterpiece, 2D top-down floorplan, no text"
        )
        == ""
    )

    # Many valid decor tags > 800 chars -> bounded <= 400 chars without mid-tag truncation
    many_tags = ", ".join(f"vintage oak shelf item {idx}" for idx in range(1, 50))
    bounded = extract_scene_anchor_from_bg_prompt(many_tags)
    assert 0 < len(bounded) <= 400
    assert not bounded.endswith(",")
    assert bounded.startswith("vintage oak shelf item 1")

    # Single comma-less paragraph > 500 chars -> safely bounded <= 400 chars
    long_prose = " ".join(["warm sunlit oak cabinetry"] * 30)
    bounded_prose = extract_scene_anchor_from_bg_prompt(long_prose)
    assert 0 < len(bounded_prose) <= 400


@pytest.mark.asyncio
async def test_chat_image_scene_and_selfie_inject_cleaned_room_scene_anchor(tmp_path: Path) -> None:
    """Both scene and selfie chat image prompt planning receive cleaned fixed room decor from rooms.bg_prompt
    without 'no humans' or 'watercolor', and _sanitize_nai_tags strips any echoed 'no humans'."""
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await _seed_character(
            db,
            char_id="char_a",
            name="林汐",
            room_id="home_kitchen",
            bedroom_room_id="home_char_a_bedroom",
        )

        # Verify SQL loader includes rooms.bg_prompt
        room_info = await _load_room_info(db, "home_kitchen", "char_a")
        assert room_info is not None
        assert room_info["room_bg_prompt"] == DEFAULT_ROOM_BG_PROMPTS["home_kitchen"]

        # [STUB: LLM] Return scene JSON (with deliberate echoed 'no humans' to verify defense-in-depth) + selfie tags
        stub_llm = _StubLLM(
            [
                {
                    "framing_mode": "solo_scene",
                    "includes_protagonist": False,
                    "prompt": (
                        "1girl, solo, silver hair, brewing tea, no humans, "
                        "cozy tidy Japanese open kitchen interior, clean wooden countertop, kettle, ceramic mugs"
                    ),
                    "char_captions": [],
                },
                (
                    "1girl, solo, selfie, looking at viewer, silver hair, holding ceramic mug, "
                    "cozy tidy Japanese open kitchen interior, clean wooden countertop, kettle"
                ),
            ]
        )
        primary_char = {
            "id": "char_a",
            "name": "林汐",
            "appearance_tags": "silver hair, violet eyes",
            "persona_text": "你是林汐，银发紫眸，温和细心。",
        }
        target_msg = {
            "id": 101,
            "sender_id": "char_a",
            "sender_name": "林汐",
            "room_id": "home_kitchen",
            "content": "刚烧好水，在厨房给你泡杯热茶呀。",
        }

        scene_res = await compose_image_prompt_with_chat_main(
            db,
            stub_llm,
            mode="scene",
            backend_type="nai_native",
            target_msg=target_msg,
            primary_char=primary_char,
            room_info=room_info,
            local_hour=21,
        )
        selfie_res = await compose_image_prompt_with_chat_main(
            db,
            stub_llm,
            mode="selfie",
            backend_type="nai_native",
            target_msg=target_msg,
            primary_char=primary_char,
            room_info=room_info,
            local_hour=21,
        )

        assert len(stub_llm.calls) == 2
        for call in stub_llm.calls:
            user_ctx = call["messages"][0]["content"]
            sys_prompt = call["system_prompt"]
            assert "固定场景视觉锚点 (Room Fixed Decor)" in user_ctx
            assert "cozy tidy Japanese open kitchen interior" in user_ctx
            assert "clean wooden countertop" in user_ctx
            assert "kettle" in user_ctx
            assert "ceramic mugs" in user_ctx
            assert "no humans" not in user_ctx.lower()
            assert "watercolor" not in user_ctx.lower()
            assert "hand-painted anime background art" not in user_ctx.lower()
            assert "固定场景视觉锚点 (Room Fixed Decor)" in sys_prompt

        # Defense-in-depth: even if LLM echoed 'no humans', sanitizer strips it from final prompt
        assert "no humans" not in scene_res.prompt.lower()
        assert "clean wooden countertop" in scene_res.prompt
        assert "no humans" not in selfie_res.prompt.lower()
        assert "clean wooden countertop" in selfie_res.prompt
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_chat_image_empty_room_bg_prompt_has_zero_regression(tmp_path: Path) -> None:
    """When a room's bg_prompt is empty, chat image planning omits the Room Fixed Decor line cleanly."""
    settings = Settings(data_dir=tmp_path / "data", admin_password=TEST_PASSWORD)
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    await db.connect()
    try:
        await run_migrations(db)
        await db.execute_write("UPDATE rooms SET bg_prompt = '' WHERE id = 'home_kitchen'")
        await _seed_character(
            db,
            char_id="char_a",
            name="林汐",
            room_id="home_kitchen",
            bedroom_room_id="home_char_a_bedroom",
        )

        room_info = await _load_room_info(db, "home_kitchen", "char_a")
        assert room_info is not None
        assert room_info["room_bg_prompt"] == ""

        stub_llm = _StubLLM(
            [
                {
                    "framing_mode": "solo_scene",
                    "includes_protagonist": False,
                    "prompt": "1girl, solo, silver hair, standing in kitchen, warm lighting",
                    "char_captions": [],
                },
                "1girl, solo, selfie, looking at viewer, silver hair, warm kitchen lighting",
            ]
        )
        primary_char = {
            "id": "char_a",
            "name": "林汐",
            "appearance_tags": "silver hair, violet eyes",
            "persona_text": "你是林汐。",
        }
        target_msg = {
            "id": 102,
            "sender_id": "char_a",
            "sender_name": "林汐",
            "room_id": "home_kitchen",
            "content": "来看看晚饭吃什么吧。",
        }

        scene_res = await compose_image_prompt_with_chat_main(
            db,
            stub_llm,
            mode="scene",
            backend_type="nai_native",
            target_msg=target_msg,
            primary_char=primary_char,
            room_info=room_info,
        )
        selfie_res = await compose_image_prompt_with_chat_main(
            db,
            stub_llm,
            mode="selfie",
            backend_type="nai_native",
            target_msg=target_msg,
            primary_char=primary_char,
            room_info=room_info,
        )

        assert len(stub_llm.calls) == 2
        for call in stub_llm.calls:
            assert "固定场景视觉锚点" not in call["messages"][0]["content"]
        assert "1girl" in scene_res.prompt
        assert "selfie" in selfie_res.prompt
    finally:
        await db.close()
